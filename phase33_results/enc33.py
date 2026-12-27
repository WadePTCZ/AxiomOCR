"""Phase 33（262）：不用 VLM、也不用生成式語言模型的配對模型。
骨幹 = EuroBERT（Apache-2.0）：用「遮字」訓練的雙向多語編碼器（15 種語言），只把 OCR 的文字變成向量，不會產生文字、也不看影像。
版面嵌入、四個頭（切分 / 角色 / 合併 / 連結）、擾動、損失、解碼全部沿用 kvllm33；差別：整個編碼器一起訓練（不是 LoRA），詞嵌入凍結。
沒有 NVIDIA 顯卡時：編碼器各層的矩陣運算在 Intel 內建顯示晶片（--dev xpu），詞嵌入、版面嵌入、所有的頭、取編號 / 遮罩的運算留在 CPU（那些運算會讓 Intel 驅動出錯）；一次一份文件，累積 bs 份更新一次。
train   ：python -I enc33.py train --model D:/p33/models/EuroBERT-210m --out D:/p33/runs/E1 --data a.jsonl,… --val 名稱=b.jsonl,… --docs 22000 --dev xpu
          建立 <out>/STOP → 存檔停止，同一個指令再跑一次 = 接續；存最後一個模型（步數事先定好，不挑）；curve.jsonl = 訓練曲線（curves33.py）
predict ：python -I enc33.py predict --run E1 --data pages.jsonl --out raw.pt --views 4 --dev xpu     輸出格式和 cpuinfer33 相同（post33.decode、strata.py 直接可用）；--run A,B = 多個模型的機率平均（對到字元位置，詞表不同也可以）
join    ：python -I enc33.py join --run S2,E1 --data zS2.pt,zE1.pt --w 1,1 --out raw.pt     不同架構（詞表不同）的模型合併；特徵檔 = predict --z 或 cpuinfer33 --z"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
import torch                                              # noqa: E402
import torch.nn as nn                                     # noqa: E402
import torch.nn.functional as F                           # noqa: E402
import kvllm33 as K                                       # noqa: E402
from cachetrain33 import evaluate, read                   # noqa: E402
from cpuinfer33 import HEAD, jitter, merge                # noqa: E402

P33 = Path(os.environ.get("P33", "D:/p33"))               # 權重與底模的資料夾；cfg.json 的 "model" 是相對路徑時從這裡找
CK = 900                                                  # 超過這麼多 token 的頁面用 gradient checkpointing（注意力的矩陣是 T² × 頭數）


class Enc(nn.Module):
    def __init__(s, cfg, dev="cpu", amp=""):
        super().__init__()
        from safetensors import safe_open
        from transformers import AutoConfig
        from transformers.models.eurobert.modeling_eurobert import EuroBertDecoderLayer, EuroBertRotaryEmbedding
        s.cfg, s.dev, s.amp = cfg, dev, amp                         # amp = float16：編碼器各層的矩陣運算用半精度（權重與梯度仍是 float32）
        c = AutoConfig.from_pretrained(cfg["model"]); c._attn_implementation = "sdpa"
        D, d, n = c.hidden_size, cfg["d"], c.num_hidden_layers
        s.layers = nn.ModuleList()
        with safe_open(str(Path(cfg["model"]) / "model.safetensors"), "pt") as f:
            s.emb = f.get_tensor("model.embed_tokens.weight").to(torch.bfloat16)                # 不是參數 → 不訓練、不存
            for k in range(n):
                l = EuroBertDecoderLayer(c, k); l.load_state_dict({q: f.get_tensor(f"model.layers.{k}.{q}").float() for q in l.state_dict()})
                s.layers.append(l.to(dev))
        s.rot = EuroBertRotaryEmbedding(c)
        s.en = float(s.emb[1000:20000].float().norm(dim=1).median())
        s.lay = nn.Sequential(nn.Linear(8 * 17, 512), nn.GELU(), nn.Linear(512, D)); s.gate = nn.Parameter(torch.tensor([0.4, 1.0]))
        s.taps = sorted({n, max(1, round(n * 0.85)), max(1, round(n * 0.7)), max(1, round(n * 0.5))})
        s.mix, s.tn = nn.Parameter(torch.zeros(len(s.taps))), nn.ModuleList([nn.LayerNorm(D) for _ in s.taps])
        s.proj, s.dp = nn.Linear(D, d), nn.Dropout(0.1)
        s.H = K.KVLLM({**cfg, "heads_only": True})

    def forward(s, T, i, keep=None, x=None, c=None):
        """T[i] = (頁, 編碼, …) → 每個文字 token 的特徵 [t, d]（CPU）；後面三個參數只是為了和 cachetrain33.evaluate 的呼叫方式相同"""
        r, e = T[i][:2]; it = K.item(s.H, None, r, e); g = s.gate.clamp(-1, 1)
        u = s.lay(K.fourier(K.box_feats(it["box"])))
        h = (s.emb[it["ids"]].float() + torch.where(it["sep"], g[1], 0.5 * g[0])[:, None] * s.en * u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6))[None]
        t = h.size(1); pe = tuple(y.to(s.dev) for y in s.rot(h, torch.arange(t)[None])); h = h.to(s.dev); w, o = torch.softmax(s.mix, 0), 0
        for k, l in enumerate(s.layers, 1):
            with torch.autocast(s.dev, getattr(torch, s.amp or "bfloat16"), enabled=bool(s.amp)):
                if s.training and t > CK:
                    h = torch.utils.checkpoint.checkpoint(l, h, attention_mask=None, position_embeddings=pe, use_reentrant=False)
                else:
                    h = l(h, attention_mask=None, position_embeddings=pe)
            if k in s.taps:
                q = s.taps.index(k); o = o + w[q] * s.tn[q](h[0].cpu().float())
        return s.dp(F.gelu(s.proj(o)))[it["keep"]]


def tokenizer(path):
    """EuroBERT：原本的詞表。LiLT：SentencePiece（XLM-R 的詞表），另外指定換行 / 同一列的分隔 token 與來源標記（詞表最後面很少用到的字）"""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    if "lilt" not in Path(path).name.lower():
        return AutoTokenizer.from_pretrained(path)
    t = PreTrainedTokenizerFast(tokenizer_file=str(Path(path) / "tokenizer.json"), bos_token="<s>", eos_token="</s>", sep_token="</s>", unk_token="<unk>", pad_token="<pad>")
    t.seps, t.skip, t.styles = (2, 6), 6, list(range(249000, 249012)); return t


def build(cfg, dev="cpu", amp=""):
    return (EncL if "lilt" in Path(cfg["model"]).name.lower() else Enc)(cfg, dev, amp)


class EncL(nn.Module):
    """骨幹 = LiLT（MIT 授權；XLM-R 系的多語編碼器，預訓練時就學過版面；純編碼器，不看影像、不生成文字）。
    每一層有兩條：文字流 768 維、版面流 192 維，兩邊的注意力分數相加。一次最多 510 個 token → 長的頁面切成一樣長、互相重疊的視窗，重疊處依「離視窗邊緣多遠」加權平均。"""
    WIN = 510

    def __init__(s, cfg, dev="cpu", amp=""):
        super().__init__()
        from transformers import LiltModel
        s.cfg, s.dev, s.amp = cfg, dev, amp; M = LiltModel.from_pretrained(cfg["model"], add_pooling_layer=False, dtype=torch.float32); c = M.config; D, n, d = c.hidden_size + c.hidden_size // c.channel_shrink_ratio, c.num_hidden_layers, cfg["d"]
        t = M.embeddings; s.emb = t.word_embeddings.weight.detach().to(torch.bfloat16)       # 詞嵌入凍結、不存
        s.pre = nn.ModuleDict({"pos": t.position_embeddings, "norm": t.LayerNorm, "lay": M.layout_embeddings}); s.tt = t.token_type_embeddings.weight.detach()[0].clone(); s.layers = nn.ModuleList([l.to(dev) for l in M.encoder.layer])
        s.taps = sorted({n, max(1, round(n * 0.85)), max(1, round(n * 0.7)), max(1, round(n * 0.5))}); s.mix, s.tn = nn.Parameter(torch.zeros(len(s.taps))), nn.ModuleList([nn.LayerNorm(D) for _ in s.taps])
        s.lay, s.gate = nn.ModuleList(), nn.Parameter(torch.zeros(1)); s.proj, s.dp = nn.Linear(D, d), nn.Dropout(0.1); s.H = K.KVLLM({**cfg, "heads_only": True})

    def forward(s, T, i, keep=None, x=None, c=None):
        r, e = T[i][:2]; it = K.item(s.H, None, r, e); ids, box = it["ids"], (it["box"].clamp(0, 1) * 1000).round().long(); t = len(ids); L = min(t, s.WIN)
        q = max(1, -(-(t - L) // (L // 2))); a = [round(k * (t - L) / q) for k in range(q + 1)] if t > L else [0]          # 每個視窗的起點；最後一個剛好到結尾
        ix = torch.tensor(a)[:, None] + torch.arange(L)[None]; p = torch.arange(L)[None].expand(len(a), L) + 2; b = box[ix]; b = torch.cat([b[..., :2], torch.maximum(b[..., 2:], b[..., :2])], -1)
        h = s.pre["norm"](s.emb[ids[ix]].float() + s.tt + s.pre["pos"](p)); g = s.pre["lay"](b, p); h, g = h.to(s.dev), g.to(s.dev); w, o = torch.softmax(s.mix, 0), 0
        for k, l in enumerate(s.layers, 1):
            if s.training and len(a) > 1:
                h, g = torch.utils.checkpoint.checkpoint(lambda u, v, l=l: tuple(l(u, v)[:2]), h, g, use_reentrant=False)
            else:
                h, g = l(h, g)[:2]
            if k in s.taps:
                q = s.taps.index(k); o = o + w[q] * s.tn[q](torch.cat([h, g], -1).cpu().float())
        if len(a) > 1:
            v = torch.minimum(torch.arange(L) + 1, L - torch.arange(L)).float()[None, :, None].expand(len(a), L, 1); j = ix.reshape(-1)
            o = torch.zeros(t, o.size(-1)).index_add(0, j, (o * v).reshape(-1, o.size(-1))) / torch.zeros(t, 1).index_add(0, j, v.reshape(-1, 1))
        else:
            o = o[0]
        return s.dp(F.gelu(s.proj(o)))[it["keep"]]


def docs(tr, rng, a, tok):
    """每一輪重新抽樣 ＋ 擾動（和 kvllm33 相同），一份一份給"""
    while True:
        for r in K.sample_epoch(tr, rng, a):
            r = K.augment(r, rng); e = K.encode_page(tok, r, max_tok=a.max_tok, style=a.style)
            if e["ids"]:
                yield r, e, K.label_page(r, e, rng, 0.0 if r["ds"].startswith(K.NO_GROUP) or rng.random() < 0.5 else a.psplit)


def train(a):
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads); K.AUG2 = True; K.INL = a.inline
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = {"model": a.model, "d": a.d, "span_layers": 2, "ranks": 1, "rules": a.rules, "style": a.style, "enc": 1}
    (out / "cfg.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8"); (out / "args.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")
    tok, m = tokenizer(a.model), build(cfg, a.dev, a.amp)
    if a.init:
        m.load_state_dict({k: v.float() for k, v in torch.load(Path(a.init) / "best.pt", map_location="cpu", weights_only=True).items()})
    tr, enc = read(a.data), lambda r: K.encode_page(tok, r, style=a.style)
    if a.gt:                                               # 驗證曲線多看幾份別的答案檔（第一輪驗收的 95 份，沒達標之後是開發資料；只看趨勢、不訓練）
        import vlm33
        g0, X = vlm33.answers, {k: [(p["key"], p["value"]) for p in v["pairs"] if p.get("key") and p.get("value")] for f in a.gt.split(",") for k, v in json.loads(Path(f).read_text(encoding="utf-8"))["docs"].items()}
        vlm33.answers = lambda: {**g0(), **X, **{f"b4_{k}": v for k, v in X.items()}}
    V = {"docs": [d for n, f in (x.split("=") for x in a.val.split(",") if x) for r in read(f) if (d := (dict(r, set=n), enc(r), None))[1]["ids"]]}; V["T"], V["keep"] = V["docs"], [None] * len(V["docs"])

    def note(d):
        with open(out / "curve.jsonl", "a", encoding="utf-8") as fo:
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")

    def ev(pred=None):
        s = str(evaluate(m, V, pred)); note({"split": "val", "seen": seen, **V["curve"]}); return s
    bb = [*m.layers.parameters(), *(m.pre.parameters() if hasattr(m, "pre") else ())]; big = [p for p in bb if p.dim() > 1]; small = [p for p in bb if p.dim() <= 1]
    lay = [*m.lay.parameters(), m.gate]; ids = {id(p) for p in big + small + lay}; hp = [p for p in m.parameters() if id(p) not in ids]; P = big + small + lay + hp
    print(json.dumps({"訓練": len(tr), "驗證": len(V["docs"]), "編碼器 M": round(sum(p.numel() for p in big + small) / 1e6, 1), "頭 M": round(sum(p.numel() for p in lay + hp) / 1e6, 1), "一輪": len(K.sample_epoch(tr, random.Random(1), a))}, ensure_ascii=False), flush=True)
    opt = torch.optim.AdamW([{"params": big, "lr": a.lr, "weight_decay": 0.01}, {"params": small, "lr": a.lr, "weight_decay": 0.0}, {"params": lay, "lr": a.lr * 4, "weight_decay": 0.0}, {"params": hp, "lr": a.lr_head, "weight_decay": 0.01}])
    total = math.ceil(a.docs / a.bs); warm = max(20, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda q: (q + 1) / warm if q < warm else max(0.02, 0.5 * (1 + math.cos(math.pi * (q - warm) / max(1, total - warm)))))
    seen, sec, rng, state, halt = 0, 0.0, random.Random(a.seed), out / "state.pt", out / "STOP"
    if state.exists():
        x = torch.load(state, map_location="cpu", weights_only=False)
        m.load_state_dict(x["m"]); opt.load_state_dict(x["opt"]); sched.load_state_dict(x["sched"]); torch.set_rng_state(x["rng"]); seen, sec = x["seen"], x["sec"]; rng = random.Random(a.seed + seen); del x
        print(json.dumps({"接續": seen}, ensure_ascii=False), flush=True)
    SC, bad = 4096.0 if a.amp == "float16" else 1.0, 0      # 半精度：損失先放大再反向（小梯度才不會變成 0），更新前除回來；出現無限大 → 這一步不更新
    hits, acc, t0 = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0.0, 0]), time.time() - sec
    m.train()
    for d in docs(tr, rng, a, tok):
        ac = {}; ls = K.losses(m.H, *d, m([d], 0), ac)
        for k, v in ac.items():
            hits[k][0] += v[0]; hits[k][1] += v[1]
        for k, v in ls.items():
            acc[k][0] += float(v.detach()); acc[k][1] += 1
        if ls:
            (sum(ls.values()) * SC / a.bs).backward()
        seen += 1
        if seen % a.bs == 0:
            if SC != 1:
                for p in P:
                    if p.grad is not None:
                        p.grad.div_(SC)
            if torch.isfinite(torch.nn.utils.clip_grad_norm_(P, 1.0)):
                opt.step()
            else:
                bad += 1; print(json.dumps({"跳過的步": bad, "seen": seen}, ensure_ascii=False), flush=True)
            sched.step(); opt.zero_grad(set_to_none=True)
            if a.dev == "xpu" and seen % (4 * a.bs) == 0:
                torch.xpu.empty_cache()
            if seen % 160 == 0:
                q = {k: round(v[0] / max(1, v[1]), 4) for k, v in acc.items()}
                print(json.dumps({"seen": seen, "of": a.docs, "sec": round(time.time() - t0), **q}), flush=True)
                note({"split": "train", "seen": seen, "sec": round(time.time() - t0), "lr": opt.param_groups[0]["lr"], "loss": q, "acc": {k: round(v[0] / max(1, v[1]), 4) for k, v in hits.items()}}); acc.clear(); hits.clear()
            if halt.exists() or seen % a.save_every == 0:
                torch.save({"m": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": torch.get_rng_state(), "seen": seen, "sec": time.time() - t0}, str(state) + ".tmp"); Path(str(state) + ".tmp").replace(state)
                if halt.exists():
                    halt.unlink(); print(json.dumps({"停止": seen}, ensure_ascii=False), flush=True); return
            if seen % a.eval_every == 0 and seen < a.docs:
                print(seen, ev(), flush=True)
        if seen >= a.docs:
            break
    torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, out / "best.pt")
    print("最後", ev(f"D:/p33/pred/{out.name}_val.raw.pt"), json.dumps({"done": seen, "sec": round(time.time() - t0)}), flush=True)
    state.unlink(missing_ok=True)


def weights(q):
    """公開的版本是 model.safetensors（張量和 best.pt 相同），本機訓練的是 best.pt"""
    if (q / "model.safetensors").exists():
        from safetensors.torch import load_file
        return load_file(str(q / "model.safetensors"))
    return torch.load(q / "best.pt", map_location="cpu", weights_only=True)


@torch.no_grad()
def predict(a):
    torch.set_num_threads(a.threads); R, M, t0 = read(a.data), [], time.time()
    for run in a.run.split(","):
        q = P33 / "runs" / run; cfg = json.loads((q / "cfg.json").read_text(encoding="utf-8")); cfg["model"] = str(P33 / cfg["model"]); tok = tokenizer(cfg["model"])
        m = build(cfg, a.dev, a.amp); m.load_state_dict({k: v.float() for k, v in weights(q).items()}); m.eval(); d = defaultdict(list); M.append((m.H, d))
        for r0 in R:
            for v in range(a.views):
                r = jitter(r0, random.Random(f"{r0['id']}|{v}")) if v else r0; e = K.encode_page(tok, r, style=cfg["style"])
                if e["ids"]:
                    d[f"{r0['ds']}|{r0['id']}"].append((r, e, m([(r, e)], 0)))
    if a.z:
        torch.save([{"k": k, "r": r, "e": e, "z": z.half()} for _, d in M for k, q in d.items() for r, e, z in q], a.z)
    if a.out:                                              # 一個模型 → 四個視角逐 token 平均；好幾個 → fuse（和 join 相同，開發時就是用 join 評估）
        torch.save(fuse(M, [1.0] * len(M)) if len(M) > 1 else {k: {q: (v.half() if torch.is_tensor(v) else v) for q, v in merge([(H, *x) for H, d in M for x in d[k]]).items()} for k in M[0][1]}, a.out)
    print(f"完成 {len(R)} 頁 {time.time() - t0:.0f} s")


def heads(run):
    """只載入一個模型的段落層級的頭（kvllm33 或 enc33 都可以）"""
    q = P33 / "runs" / run; cfg = json.loads((q / "cfg.json").read_text(encoding="utf-8")); sd = weights(q); pre = "H." if cfg.get("enc") else ""
    H = K.KVLLM({**cfg, "heads_only": True}).eval(); x = H.load_state_dict({k[len(pre):]: v.float() for k, v in sd.items() if k.startswith(pre) and k[len(pre):].split(".")[0] in HEAD}, strict=False)
    assert not x.missing_keys and not x.unexpected_keys, x
    return H


def fuse(M, W):
    """不同架構（詞表不同）的模型合併；M = [(頭, {頁: [(頁, 編碼, 特徵)…]})…]，W = 權重。
    切分機率：每個模型先平均自己的各次擾動，再對到（行、字元位置）；兩個模型都有 token 從那裡開始的位置才平均、才可以切。段落固定之後，角色 / 前一段 / 連結的機率依權重平均。"""
    W, out = [w / sum(W) for w in W], {}
    for k in M[0][1]:
        P = []
        for H, d in M:
            e = d[k][0][1]; pc = torch.stack([torch.sigmoid(H.cut_logits(z)) for _, _, z in d[k]]).mean(0).tolist(); P.append(dict(reversed([((l, c), p) for l, c, p, f in zip(e["tl"], e["ta"], pc, e["first"]) if not f])))      # 一個中文字可能拆成好幾個 token（起點相同）→ 用第一個 token 的機率
        both_ = set.intersection(*(set(p) for p in P)); cut = {q: sum(w * p[q] for w, p in zip(W, P)) for q in both_}; O = []
        for w, (H, d) in zip(W, M):
            for r, e, z in d[k]:
                O.append((w / len(d[k]), K.infer(H, r, e, z, pc=[cut.get(q, 0.0) if q != p else 0.0 for p, q in zip([None, *zip(e["tl"], e["ta"])], zip(e["tl"], e["ta"]))])))
        assert len({len(o["segs"]) for _, o in O}) == 1, k
        out[k] = {"segs": O[0][1]["segs"], **{q: sum(w * o[q] for w, o in O).half() for q in O[0][1] if q != "segs"}}
    return out


@torch.no_grad()
def join(a):
    """--run A,B --data A 的特徵檔,B 的特徵檔 [--w 1,1]（特徵檔 = predict --z 或 cpuinfer33 --z）"""
    M = []
    for run, f in zip(a.run.split(","), a.data.split(",")):
        d = defaultdict(list)
        for x in torch.load(f, weights_only=False):
            d[x["k"]].append((x["r"], x["e"], x["z"].float()))
        M.append((heads(run), d))
    out = fuse(M, [float(x) for x in a.w.split(",")]); torch.save(out, a.out); print("合併", a.run, len(out), "頁")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict", "join"]); ap.add_argument("--model", default="D:/p33/models/EuroBERT-210m"); ap.add_argument("--out", default=""); ap.add_argument("--run", default=""); ap.add_argument("--init", default="", help="從這個資料夾的 best.pt 開始")
    ap.add_argument("--data", default=""); ap.add_argument("--val", default="", help="名稱=檔案,…"); ap.add_argument("--gt", default="", help="驗證用的其他答案檔（逗號分開）"); ap.add_argument("--docs", type=int, default=22000); ap.add_argument("--dev", default="cpu"); ap.add_argument("--amp", default="", help="float16 = 編碼器半精度運算"); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--views", type=int, default=1); ap.add_argument("--z", default="", help="predict：另外存 token 特徵（join 用）"); ap.add_argument("--w", default="1,1", help="join：各模型的權重")
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--lr_head", type=float, default=5e-4); ap.add_argument("--d", type=int, default=768); ap.add_argument("--rules", type=int, default=1); ap.add_argument("--style", type=int, default=1)
    ap.add_argument("--caps", default="kvp10k=700,synth_tw=400,synth_fmt=300"); ap.add_argument("--fatura", type=int, default=100); ap.add_argument("--cord", type=int, default=300); ap.add_argument("--wild", type=int, default=300); ap.add_argument("--sroie", type=int, default=60); ap.add_argument("--extra", type=int, default=1000); ap.add_argument("--form_rep", type=int, default=1); ap.add_argument("--tw_rep", type=int, default=3)
    ap.add_argument("--psplit", type=float, default=0.01); ap.add_argument("--inline", type=float, default=0.0, help="train：這個比例的頁面把冒號拿掉、標籤與值併成一行（kvllm33.inline）"); ap.add_argument("--max_tok", type=int, default=2400); ap.add_argument("--seed", type=int, default=20261225); ap.add_argument("--save_every", type=int, default=2000); ap.add_argument("--eval_every", type=int, default=2000)
    a = ap.parse_args(_a[1:])
    {"train": train, "predict": predict, "join": join}[a.cmd](a)
