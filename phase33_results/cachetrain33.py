"""Phase 33（200）：沒有 NVIDIA 顯卡時，從 M1 接著微調上面幾層（M1b）。
下面 F 層不動 → 每份訓練文件（抽樣、擾動先決定好）第 F 層的輸出只要算一次（cache：逐層推論，可用 Intel 內建顯示晶片）→ 存檔；
上面的層（LoRA）＋所有的頭用一般的反向傳播訓練（train：float32，一次一份文件，累積 bs 份更新一次）。
train --dev xpu：只有那幾層的矩陣運算在內建顯示晶片上（比 CPU 快 3.7 倍；梯度與 CPU 差 < 3e-6）；LoRA 的參數、最佳化、所有的頭與取編號 / 遮罩的運算都留在 CPU（那些運算會讓 Intel 驅動出錯）。抽樣、擾動、損失都用 kvllm33 的，差別：每份文件只看一次、下面 F 層與版面嵌入不動。
--vis <資料夾>：加影像分支（cpuinfer33.Eye；特徵先用 vis33 算好），訓練時隨機拿掉 vdrop 的影像（換過標籤的頁面：影像還是舊的字 → 拿掉一半）→ 驗證時「有影像」「沒影像」各報一次。
--dict 1：加字典提示（cpuinfer33.Hint、gaz33；訓練時字典留一、隨機拿掉 gdrop 的提示），同樣分開報。
兩步可以同時跑：train 會等 cache 寫好下一塊。建立 <out>/STOP → 做完這一步存檔結束，再跑一次就接續。驗證只用來看趨勢，存的是最後一個模型（步數事先定好，不挑）。
/d/p33/venv_xpu/Scripts/python.exe -I cachetrain33.py cache --init D:/p33/runs/M1 --cache D:/p33/cache/M1b --dev xpu --docs 4000 --data a.jsonl,… --val x=a.jsonl,…
/d/p33/venv_xpu/Scripts/python.exe -I cachetrain33.py train --init D:/p33/runs/M1 --cache D:/p33/cache/M1b --out D:/p33/runs/M1b --docs 4000 --dev xpu"""
import argparse
import json
import math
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
from cpuinfer33 import HEAD, VF, Eye, Hint, Net, both, look # noqa: E402
from gaz33 import codes                                   # noqa: E402

B16 = torch.bfloat16


def read(fs):
    return [json.loads(l) for f in fs.split(",") if f for l in open(f, encoding="utf-8")]


# ------------------------------------------------------------------ 下面 F 層：算一次存起來
@torch.no_grad()
def low(M, docs, a, path):
    if path.exists():
        return
    t0, hs, keep = time.time(), [], []
    for r, e, _ in docs:
        x, k = M.embed(r, e); hs.append(x[None]); keep.append(k)
    T = {k: [None] * len(docs) for k in sorted({a.freeze, *(t for t in M.taps if t <= a.freeze)})}

    def tap(k, i, h):
        if k in T:
            T[k][i] = h.to(B16)
    M.run(hs, range(a.freeze), tap, a.dev)
    if a.freeze not in M.taps:
        T[a.freeze] = [h[0].to(B16) for h in hs]
    torch.save({"docs": docs, "keep": keep, "T": T}, str(path) + ".tmp"); Path(str(path) + ".tmp").replace(path)
    print(f"{path.name} {len(docs)} 份 {sum(h.size(1) for h in hs)} token {time.time() - t0:.0f} s", flush=True)


def cache(a):
    M, out = Net(a.init), Path(a.cache); out.mkdir(parents=True, exist_ok=True)
    enc = lambda r: K.encode_page(M.tok, r, style=M.cfg.get("style", 0))                      # noqa: E731
    val = [(dict(r, set=n), enc(r), None) for n, f in (x.split("=") for x in a.val.split(",") if x) for r in read(f)]
    if val:
        low(M, [d for d in val if d[1]["ids"]], a, out / "val.pt")
    K.AUG2, K.INL, tr, rng, ep = True, a.inline, read(a.data), random.Random(a.seed), []
    while len(ep) < a.docs:
        ep += K.sample_epoch(tr, rng, a)
    ep = ep[:a.docs]; del tr                               # 公開資料集的全部文件佔 1 GB 以上
    n = defaultdict(int)
    for r in ep:
        n[r["ds"]] += 1
    print(dict(n), flush=True)
    for c in range(0, len(ep), a.chunk):
        g, docs = random.Random(a.seed * 1000 + c), []     # 每一塊自己的亂數 → 中斷後重跑結果相同
        for r in ep[c:c + a.chunk]:
            r = K.augment(r, g); e = enc(r)
            if e["ids"]:
                docs.append((r, e, K.label_page(r, e, g, 0.0 if r["ds"].startswith(K.NO_GROUP) or g.random() < 0.5 else a.psplit)))
        low(M, docs, a, out / f"{c // a.chunk:03d}.pt")


# ------------------------------------------------------------------ 上面的層 ＋ 頭：訓練
class LoRA(K.LoRA):
    """A、B 留在 CPU，前向時搬到那一層所在的裝置（反向時梯度自動搬回來）；沒有 dropout"""
    def forward(s, x):
        return s.base(x) + F.linear(F.linear(x, s.A.to(x.device)), s.B.to(x.device)) * s.s


class Top(nn.Module):
    def __init__(s, M, freeze, dev="cpu", vis=False, hint=False):
        super().__init__()
        assert freeze == VF; s.eye = M.eye or (Eye(M.tc.hidden_size, M.cfg["d"]) if vis else None); s.hint = M.hint or (Hint(M.tc.hidden_size, M.cfg["d"]) if hint else None)
        c, s.dev = M.cfg, dev
        s.F, s.taps, s.tn, s.proj, s.H, s.pe = freeze, M.taps, M.tn, M.proj, M.H, M.pe
        s.mix, s.dp, s.layers = nn.Parameter(M.sd["mix"].float().clone()), nn.Dropout(0.1), nn.ModuleList()
        for k in range(freeze, c["layers"]):
            l = M.layer(); l.load_state_dict(M.weights(k, l.state_dict(), lora=False)); l.requires_grad_(False)
            for p, names in (("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")), ("mlp", ("gate_proj", "up_proj", "down_proj"))):
                for nm in names:
                    m = getattr(l, p); q = (K.LoRA if dev == "cpu" else LoRA)(getattr(m, nm), c["r"], c["alpha"], c["drop"]); q.base.to(dev)
                    q.A.data.copy_(M.sd[f"lm.layers.{k}.{p}.{nm}.A"]); q.B.data.copy_(M.sd[f"lm.layers.{k}.{p}.{nm}.B"]); setattr(m, nm, q)
            for q in (l.input_layernorm, l.post_attention_layernorm, l.self_attn.q_norm, l.self_attn.k_norm):
                q.to(dev)
            s.layers.append(l)

    def forward(s, T, i, keep, x=None, c=None):
        """x = 每個 token 的視覺特徵（look）、c = 字典旗標（gaz33.codes）；None = 這一頁不給"""
        w, o = torch.softmax(s.mix, 0), 0; a, b = both(s.eye, s.hint, x, c) if x is not None or c is not None else (0, 0)
        for q, k in enumerate(s.taps):
            if k <= s.F:
                o = o + w[q] * s.tn[q](T[k][i].float())
        h = (T[s.F][i].float() + a)[None]; pe = tuple(x.to(s.dev) for x in s.pe(h.size(1))); h = h.to(s.dev)
        for j, l in enumerate(s.layers):
            h = l(h, attention_mask=None, position_embeddings=pe)
            if s.F + j + 1 in s.taps:
                q = s.taps.index(s.F + j + 1); o = o + w[q] * s.tn[q](h[0].cpu())
        return (s.dp(F.gelu(s.proj(o))) + b)[keep]

    def export(s, sd):
        """→ 和 kvllm33 的 best.pt 相同的格式（沒訓練的部分照舊）"""
        x = dict(sd)
        x.update({f"lm.layers.{s.F + j}.{n}": p.detach().clone() for j, l in enumerate(s.layers) for n, p in l.named_parameters() if p.requires_grad})
        x.update({n: p.clone() for n, p in s.H.state_dict().items() if n.split(".")[0] in HEAD})
        x.update({f"tn.{n}": p.clone() for n, p in s.tn.state_dict().items()}); x.update({f"proj.0.{n}": p.clone() for n, p in s.proj.state_dict().items()})
        x["mix"] = s.mix.detach().clone()
        assert set(x) == set(sd), set(x) ^ set(sd)
        for q in ("eye", "hint"):
            if getattr(s, q) is not None:
                x.update({f"{q}.{n}": p.clone() for n, p in getattr(s, q).state_dict().items()})
        return x


@torch.no_grad()
def evaluate(m, V, pred=None, X=None, Q=None):
    """驗證頁 → post33 規則 → 驗收的算法：每組 召回 / 精確 / F1（讀得到時的配對）；V["curve"] = 這一次的數字（各組的召回、精確、F1，以及驗證頁的 loss、acc）"""
    from accept33 import doc, score
    from metric33 import prf
    from post33 import decode, labels
    from vlm33 import answers
    G, L, Z, raw = answers(), labels(), defaultdict(lambda: [0] * 5), {}; ls_, ac_ = defaultdict(list), defaultdict(lambda: [0, 0])
    if "lab" not in V:
        V["lab"] = [K.label_page(r, e, random.Random(0), 0.0) for r, e, _ in V["docs"]]
    m.eval()
    for i, (r, e, _) in enumerate(V["docs"]):
        z, ac = m(V["T"], i, V["keep"][i], X[i] if X else None, Q[i] if Q else None), {}; o = K.infer(m.H, r, e, z)
        for k, v in K.losses(m.H, r, e, V["lab"][i], z, ac).items():
            ls_[k].append(float(v))
        for k, v in ac.items():
            ac_[k] = [x + y for x, y in zip(ac_[k], v)]
        raw[f"{r['ds']}|{r['id']}"] = {k: (v.half() if torch.is_tensor(v) else v) for k, v in o.items()}
        q = score(doc([{"key": k, "value": v} for k, v in G[r["doc"]]], r["lines"]), decode(r, o, 0.5, L=L))[:5]
        for s in (r["set"], "合計"):
            Z[s] = [x + y for x, y in zip(Z[s], q)]
    m.train()
    if pred:
        torch.save(raw, pred)
    V["curve"] = {"loss": {k: round(sum(v) / len(v), 4) for k, v in ls_.items()}, "acc": {k: round(a / max(1, b), 4) for k, (a, b) in ac_.items()}, "set": {s: dict(zip("PRF", (round(100 * x, 1) for x in prf(*z[:3]))), pair=round(100 * z[4] / max(1, z[3]), 1)) for s, z in Z.items()}}
    f = lambda p, r, f1: f"{100 * r:.1f} / {100 * p:.1f} / {100 * f1:.1f}"                     # noqa: E731
    return {s: f(*prf(*z[:3])) + f"（{100 * z[4] / max(1, z[3]):.1f}）" for s, z in Z.items()}


V1 = {json.loads(l)["id"] for l in open("D:/p33/tw/v1.jsonl", encoding="utf-8")} if Path("D:/p33/tw/v1.jsonl").exists() else set()


def base(r):
    """文件 id（去掉換標籤的編號）"""
    return str(r["id"]).split("~w")[0]


def group(r):
    """--pick 用的分組：合成、換標籤（id 以 ~w 編號）、我們自己標的、公開資料集"""
    if base(r) in V1:                                      # 第一輪驗收的 95 份（沒達標之後併入訓練）：原頁 v1、換標籤 v1w
        return "v1w" if "~w" in str(r["id"]) else "v1"
    return r["ds"] if r["ds"].startswith("synth") or r["ds"] in ("swap", "tw", "intl", "pl") else "pubswap" if "~w" in r["id"] else "pub"


def plan(C, a):
    """--pick 組=每輪幾份,…（沒列的組不用）→ 從快取的各塊裡抽（記憶體對映，不整塊載入）、每輪重新抽樣洗牌，直到 --docs 份"""
    X = [torch.load(f, weights_only=False, mmap=True) for f in sorted(C.glob("[0-9]*.pt"))]; by, caps = defaultdict(list), {k: int(v) for k, v in (x.split("=") for x in a.pick.split(","))}
    out = set(json.loads(Path(a.skip).read_text(encoding="utf-8"))) if a.skip else set()      # 交叉驗證：留下來的文件（和它的換標籤版本）不訓練
    for c, x in enumerate(X):
        for i, (r, _, _) in enumerate(x["docs"]):
            if base(r) not in out:
                by[group(r)].append((c, i))
    rng, order = random.Random(a.seed), []
    while len(order) < a.docs:
        ep = [t for g, n in caps.items() for t in rng.sample(by[g], min(n, len(by[g])))]; rng.shuffle(ep); order += ep
    print(json.dumps({"快取": {g: len(v) for g, v in by.items()}, "一輪": len(ep), "共": a.docs}, ensure_ascii=False), flush=True)
    return X, order[:a.docs]


def train(a):
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    M, C, out = Net(a.init), Path(a.cache), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sd, M.emb = M.sd, None
    m = Top(M, a.freeze, a.dev, bool(a.vis), bool(a.dict))
    (out / "cfg.json").write_text(json.dumps({**M.cfg, **({"eye": {"layer": VF, "side": 1024}} if a.vis else {}), **({"hint": {"layer": VF}} if a.dict else {})}), encoding="utf-8"); (out / "args.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")
    V = torch.load(C / "val.pt", weights_only=False); XV = [x if (x := look(r, e, a.vis)) is None else x.to(B16) for r, e, _ in V["docs"]] if a.vis else None
    QV = [codes(r, e) for r, e, _ in V["docs"]] if a.dict else None

    def note(d):                                           # 訓練曲線：一行一個 json（curves33.py 畫圖）
        with open(out / "curve.jsonl", "a", encoding="utf-8") as fo:
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")

    def ev(pred=None):
        s = str(evaluate(m, V, pred, XV, QV)); note({"split": "val", "seen": seen, **V["curve"]}); s += (" ｜ 都不給 " + str(evaluate(m, V)["合計"]) if XV or QV else "")
        return s + (f" ｜ 不給影像 {evaluate(m, V, None, None, QV)['合計']} ｜ 不給字典 {evaluate(m, V, None, XV)['合計']}" if pred and XV and QV else "")
    lp = [p for n, p in m.named_parameters() if p.requires_grad and n.endswith((".A", ".B"))]
    hp = [p for n, p in m.named_parameters() if p.requires_grad and not n.endswith((".A", ".B")) and not n.startswith(("eye.", "hint."))]
    vp, gp = ([p for n, p in m.named_parameters() if n.startswith(q)] for q in ("eye.", "hint."))
    print(json.dumps({"lora_M": round(sum(p.numel() for p in lp) / 1e6, 1), "head_M": round(sum(p.numel() for p in hp) / 1e6, 1)}), flush=True)
    opt = torch.optim.AdamW([{"params": lp, "lr": a.lr, "weight_decay": 0.0}, {"params": hp, "lr": a.lr_head, "weight_decay": 0.01}, *([{"params": vp, "lr": a.lr_vis, "weight_decay": 0.01}] if vp else []), *([{"params": gp, "lr": a.lr_dict, "weight_decay": 0.0}] if gp else [])])
    total = math.ceil(a.docs / a.bs); warm = max(10, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.02, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))))
    seen, c0, i0, sec, state, halt = 0, 0, 0, 0.0, out / "state.pt", out / "STOP"
    if state.exists():
        x = torch.load(state, map_location="cpu", weights_only=False)
        m.load_state_dict(x["m"], strict=False); opt.load_state_dict(x["opt"]); sched.load_state_dict(x["sched"]); torch.set_rng_state(x["rng"])
        seen, c0, i0, sec = x["seen"], x["c"], x["i"], x["sec"]
        print(json.dumps({"resume": seen}), flush=True)
    elif a.eval0:
        print("微調前", ev(), flush=True)
    hits = defaultdict(lambda: [0, 0]); t0, acc, need = time.time() - sec, defaultdict(lambda: [0.0, 0]), {n for n, p in m.named_parameters() if p.requires_grad}
    m.train()
    B, order = plan(C, a) if a.pick else (None, None)
    for c in range(c0, 1 if a.pick else math.ceil(a.docs / a.chunk)):
        f = C / f"{c:03d}.pt"
        while not f.exists():
            time.sleep(3)
        X = None if a.pick else torch.load(f, weights_only=False)
        for i in range(i0 if c == c0 else 0, len(order) if a.pick else len(X["docs"])):
            i_ = i
            if a.pick:
                q, i_ = order[i]; X = B[q]
            r, e, lab = X["docs"][i_]
            x = look(r, e, a.vis) if a.vis and random.Random(f"{a.seed}|{i}").random() >= (max(.5, a.vdrop) if "~w" in str(r["id"]) else a.vdrop) else None; acc["看到影像"][0] += x is not None; acc["看到影像"][1] += 1
            c_ = codes(r, e, True) if a.dict and random.Random(f"{a.seed}|{i}|d").random() >= a.gdrop else None
            ac = {}; ls = K.losses(m.H, r, e, lab, m(X["T"], i_, X["keep"][i_], x, c_), ac)
            for k, v in ac.items():
                hits[k][0] += v[0]; hits[k][1] += v[1]
            for k, v in ls.items():
                acc[k][0] += float(v.detach()); acc[k][1] += 1
            if ls:
                (sum(ls.values()) / a.bs).backward()
            seen += 1
            if seen % a.bs == 0:
                torch.nn.utils.clip_grad_norm_(lp + hp + vp + gp, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                if seen % 80 == 0:
                    print(json.dumps({"seen": seen, "of": a.docs, "sec": round(time.time() - t0), **{k: round(v[0] / max(1, v[1]), 4) for k, v in acc.items()}}), flush=True)
                    note({"split": "train", "seen": seen, "sec": round(time.time() - t0), "lr": opt.param_groups[0]["lr"], "loss": {k: round(v[0] / max(1, v[1]), 4) for k, v in acc.items() if k != "看到影像"}, "acc": {k: round(v[0] / max(1, v[1]), 4) for k, v in hits.items()}}); acc.clear(); hits.clear()
                if halt.exists() or seen % a.save_every == 0:
                    torch.save({"m": {k: v for k, v in m.state_dict().items() if k in need}, "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": torch.get_rng_state(),
                                "seen": seen, "c": c, "i": i + 1, "sec": time.time() - t0}, str(state) + ".tmp"); Path(str(state) + ".tmp").replace(state)
                    if halt.exists():
                        halt.unlink(); print(json.dumps({"stopped": seen}), flush=True); return
                if seen % a.eval_every == 0:
                    print(seen, ev(), flush=True)
    torch.save(m.export(sd), out / "best.pt")
    print("最後", ev(f"D:/p33/pred/{out.name}_val.raw.pt"), json.dumps({"done": seen, "sec": round(time.time() - t0)}), flush=True)
    state.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "train"]); ap.add_argument("--init", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--out", default="")
    ap.add_argument("--freeze", type=int, default=20); ap.add_argument("--docs", type=int, default=4000); ap.add_argument("--chunk", type=int, default=400); ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--dev", default="cpu"); ap.add_argument("--data", default=""); ap.add_argument("--val", default="", help="名稱=檔案,…"); ap.add_argument("--psplit", type=float, default=0.01)
    ap.add_argument("--caps", default=""); ap.add_argument("--fatura", type=int, default=15); ap.add_argument("--cord", type=int, default=40); ap.add_argument("--wild", type=int, default=40); ap.add_argument("--sroie", type=int, default=20)
    ap.add_argument("--inline", type=float, default=0.0, help="cache：這個比例的頁面把冒號拿掉、標籤與值併成一行（kvllm33.inline）"); ap.add_argument("--skip", default="", help="train：不訓練的文件 id（json 清單）")
    ap.add_argument("--extra", type=int, default=0); ap.add_argument("--form_rep", type=int, default=1); ap.add_argument("--tw_rep", type=int, default=2)
    ap.add_argument("--pick", default="", help="從快取依組別抽樣：組=每輪份數,…（組見 group()）；空的 = 照快取的順序")
    ap.add_argument("--threads", type=int, default=12); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--lr_head", type=float, default=4e-4)
    ap.add_argument("--save_every", type=int, default=400); ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--eval0", type=int, default=1)
    ap.add_argument("--vis", default="", help="影像特徵的資料夾（vis33 --side 1024）；空的 = 純文字"); ap.add_argument("--vdrop", type=float, default=0.25); ap.add_argument("--lr_vis", type=float, default=5e-4)
    ap.add_argument("--dict", type=int, default=0); ap.add_argument("--gdrop", type=float, default=0.2); ap.add_argument("--lr_dict", type=float, default=3e-3)
    a = ap.parse_args(_a[1:])
    {"cache": cache, "train": train}[a.cmd](a)
