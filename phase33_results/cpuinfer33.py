"""Phase 33（200）：沒有顯卡時的 kvllm33 推論。模型不產生文字（每頁只算一次前向）→ 一層一層跑：
載入一層（基底 ＋ LoRA 合併，float32）→ 所有頁都算完 → 換下一層；記憶體 = 一層的權重 ＋ 各頁的隱藏狀態。
與 GPU 版的差別只有數值精度（float32 vs bfloat16），用 --check 對照 GPU 存下來的機率。
python -I cpuinfer33.py --run M1 --data D:/p33/tw/b3of.jsonl,D:/p33/tw/intl_valf.jsonl --out D:/p33/pred/M1_f.raw.pt [--tokens none,sibr] [--threads 12] [--limit 2] [--check D:/p33/pred/M1_val.raw.pt] [--dev xpu --dt bfloat16]
--dev xpu = Intel 內建顯示晶片（用 D:/p33/venv_xpu 的 python）；一樣一層一層跑，共用記憶體只放一層的權重
--run A,B = 兩個模型的機率平均；--views 4 = 原頁 ＋ 3 次小擾動平均；--vis none = 有影像分支的模型也不給影像
輸出：{標記: {"ds|id": {"segs","role","field","prev","link"}}}；只有一種標記時直接是裡面那一層（和 GPU 版的 raw 格式相同）"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
import torch                                              # noqa: E402
import torch.nn as nn                                     # noqa: E402
import kvllm33 as K                                       # noqa: E402

HEAD = ("cut", "role", "field", "sgeo", "sru", "sl", "sn", "prev", "link", "role2")                 # 段落層級的頭


VIS, VF = "D:/p33/vis1024", 20                             # 影像特徵（vis33，長邊 1024）的資料夾、加進去的位置（第 20 層之後）


class Eye(nn.Module):
    """影像分支（215）：每個 token 位置的視覺特徵（凍結的視覺塔最後一層 1024 維 ＋ 合併後 2560 維）→ 512 維 → 加到第 VF 層的輸出（a）與出口（b）。
    a、b 從 0 開始 → 微調的起點就是原本的文字模型；沒有影像的頁面不加（= 純文字）"""
    def __init__(s, D, d):
        super().__init__()
        s.n, s.l = nn.ModuleList([nn.LayerNorm(k) for k in (1024, 2560)]), nn.ModuleList([nn.Linear(k, 512) for k in (1024, 2560)])
        s.a, s.b = nn.Linear(512, D), nn.Linear(512, d)
        for m in (s.a, s.b):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(s, x):
        f = nn.functional.gelu(sum(l(n(v)) for n, l, v in zip(s.n, s.l, x.split((1024, 2560), 1))))
        return s.a(f), s.b(f)


class Hint(nn.Module):
    """字典提示（217）：gaz33 的旗標 → 加到第 VF 層的輸出（a）與出口（b）；也從 0 開始"""
    def __init__(s, D, d):
        super().__init__()
        s.a, s.b = nn.Embedding(10, D), nn.Embedding(10, d)
        nn.init.zeros_(s.a.weight); nn.init.zeros_(s.b.weight)

    def forward(s, c):
        return s.a(c), s.b(c)


def both(eye, hint, x, c):
    """影像 ＋ 字典提示要加的向量（第 VF 層、出口）；沒有給的不加，兩個都沒有 → (None, None)"""
    y = ([eye(x.float())] if x is not None else []) + ([hint(c)] if c is not None else [])
    return (sum(v[0] for v in y), sum(v[1] for v in y)) if y else (None, None)


def look(r, e, root=VIS):
    """一頁 → 每個 token 的視覺特徵 [T, 3584]；沒有特徵檔 → None。換標籤的頁面（id 有 ~w）用原頁的影像；swap、pl（照片池的弱標籤）→ 由 id 看原本是 tw 還是 intl"""
    from vis33 import path, sample
    i = str(r["id"]); q = dict(r, id=i.split("~w")[0], ds=("tw" if i.startswith(("b1_", "b2_", "cattw", "s1_", "s2_", "s3_", "s4_")) else "intl") if r["ds"] in ("swap", "pl") else r["ds"]); f = path(root, q)
    return sample(torch.load(f, weights_only=False), torch.tensor(e["fbox"], dtype=torch.float32), r) if f.exists() else None


class Net:
    """一個訓練好的 kvllm33 拆開：文字嵌入、每一層的權重（LoRA 已合併）、出口的混合、段落層級的頭（全部 float32、CPU）。"""

    def __init__(s, run):
        from transformers import AutoConfig, AutoTokenizer
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding
        s.cfg = cfg = json.loads((Path(run) / "cfg.json").read_text(encoding="utf-8"))
        assert not cfg["img"] and not cfg["pos2d"] and not cfg.get("causal"), "只支援純文字版"
        s.sd = sd = torch.load(Path(run) / "best.pt", map_location="cpu", weights_only=True)
        s.tok = AutoTokenizer.from_pretrained(cfg["model"])
        s.tc = AutoConfig.from_pretrained(cfg["model"]).text_config
        s.tc._attn_implementation = "sdpa"
        s.wmap = json.loads((Path(cfg["model"]) / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        s.pre = next(k for k in s.wmap if k.endswith("language_model.embed_tokens.weight"))[: -len("embed_tokens.weight")]
        s.emb = s.raw("embed_tokens.weight", torch.bfloat16)
        s.en = float(s.emb[1000:20000].float().norm(dim=1).median())
        s.H = K.KVLLM({**cfg, "heads_only": True}).eval()
        miss = s.H.load_state_dict({k: v.float() for k, v in sd.items() if k.split(".")[0] in HEAD}, strict=False)
        assert not miss.unexpected_keys and not miss.missing_keys, miss
        dm, n = s.tc.hidden_size, cfg["layers"]
        s.lay = nn.Sequential(nn.Linear(8 * 17, 512), nn.GELU(), nn.Linear(512, dm)); s.lay.load_state_dict({k[4:]: v.float() for k, v in sd.items() if k.startswith("lay.")})
        s.taps = sorted({n, max(1, round(n * 0.85)), max(1, round(n * 0.7)), max(1, round(n * 0.5))})
        s.tn = nn.ModuleList([nn.LayerNorm(dm) for _ in s.taps]); s.tn.load_state_dict({k[3:]: v.float() for k, v in sd.items() if k.startswith("tn.")})
        s.proj = nn.Linear(dm, cfg["d"]); s.proj.load_state_dict({k[7:]: v.float() for k, v in sd.items() if k.startswith("proj.0.")})
        s.g = sd["gate"].float().clamp(-1, 1)
        s.eye = None
        if any(k.startswith("eye.") for k in sd):
            s.eye = Eye(dm, cfg["d"]).eval(); s.eye.load_state_dict({k[4:]: v.float() for k, v in sd.items() if k.startswith("eye.")})
        s.hint = None
        if any(k.startswith("hint.") for k in sd):
            s.hint = Hint(dm, cfg["d"]).eval(); s.hint.load_state_dict({k[5:]: v.float() for k, v in sd.items() if k.startswith("hint.")})
        s.rot = Qwen3VLTextRotaryEmbedding(s.tc)

    def raw(s, n, dt=torch.float32):                       # 每次打開、讀一個張量、關掉：Windows 把整個檔案的對應都算進記憶體額度（8.9 GB）
        from safetensors import safe_open
        with safe_open(str(Path(s.cfg["model"]) / s.wmap[s.pre + n]), "pt") as f:
            return f.get_tensor(s.pre + n).to(dt, copy=True)

    def layer(s, dev="cpu", dt=torch.float32):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextDecoderLayer
        l = Qwen3VLTextDecoderLayer(s.tc, 0).to(dev, dt).eval()
        l.self_attn.is_causal = False
        return l

    def weights(s, k, names, lora=True):
        W = {}
        for n in names:
            W[n] = s.raw(f"layers.{k}.{n}")
            q = f"lm.layers.{k}.{n[:-len('.weight')]}"
            if lora and q + ".A" in s.sd:
                W[n] += (s.cfg["alpha"] / s.cfg["r"]) * (s.sd[q + ".B"].float() @ s.sd[q + ".A"].float())
        return W

    def embed(s, r, e):
        """→ [T, D]、要留下的位置"""
        it = K.item(s.H, None, r, e)
        x = s.emb[it["ids"]].float()
        u = s.lay(K.fourier(K.box_feats(it["box"])))
        return x + torch.where(it["sep"], s.g[1], 0.5 * s.g[0])[:, None] * s.en * u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6), it["keep"]

    def pe(s, T):
        return s.rot(torch.zeros(1, T, 1), torch.arange(T).float().expand(3, 1, -1))

    def run(s, hs, layers, tap, dev="cpu", dt=torch.float32, add=None):
        """hs = 每頁的隱藏狀態 [1, T, D]（就地更新）；每一層算完呼叫 tap(層數, 第幾頁, h)；add = 每頁在第 VF 層之後要加的影像向量（或 None）"""
        pes = [s.pe(h.size(1)) for h in hs]
        layer, t0 = s.layer(dev, dt), time.time()
        for k in layers:
            layer.load_state_dict(s.weights(k, layer.state_dict()))
            for i, pe in enumerate(pes):
                hs[i] = layer(hs[i].to(dev, dt), attention_mask=None, position_embeddings=tuple(x.to(dev, dt) for x in pe)).float().cpu()
                if k + 1 in s.taps:
                    tap(k + 1, i, hs[i][0])
                if add and k + 1 == VF and add[i] is not None:
                    hs[i] = hs[i] + add[i][None]
            if k in (0, 3, 13, 27):
                print(f"第 {k + 1} 層 {time.time() - t0:.0f} s", flush=True)


def jitter(r, g):
    """--views：同一頁做一次小擾動（整頁平移 / 縮放、每個框抖動；幅度比訓練時的擾動小），文字與行的順序不變 → token 相同，機率可以逐格平均"""
    W, H = r["W"], r["H"]; sx, sy, tx, ty = g.uniform(.92, 1.08), g.uniform(.92, 1.08), g.uniform(-.03, .03) * W, g.uniform(-.03, .03) * H; L = []
    for l in r["lines"]:
        x0, y0, x1, y1 = l["box"]; h = y1 - y0; j = [g.gauss(0, .05) * h for _ in range(4)]
        b = [min(max(v, 0), m) for v, m in zip((x0 * sx + tx + j[0], y0 * sy + ty + j[1], x1 * sx + tx + j[2], y1 * sy + ty + j[3]), (W, H, W, H))]
        L.append(dict(l, box=b if b[2] - b[0] >= 1 and b[3] - b[1] >= 1 else l["box"]))
    return dict(r, lines=L)


def merge(Z):
    """[(頭, 頁, 編碼, z)…]（同一頁的多個模型 / 多次擾動）→ 切分機率先平均、切成同一組段，再把每段的角色 / 前一段 / 連結機率平均"""
    if len(Z) == 1:
        return K.infer(Z[0][0], Z[0][1], Z[0][2], Z[0][3])
    pc = torch.stack([torch.sigmoid(h.cut_logits(z)) for h, _, _, z in Z]).mean(0).tolist(); O = [K.infer(h, r, e, z, pc=pc) for h, r, e, z in Z]
    return {"segs": O[0]["segs"], **{k: torch.stack([o[k] for o in O]).mean(0) for k in O[0] if k != "segs"}}


def e0(M, r, t):
    """沒有擾動的框（--views 的擾動只動版面嵌入，影像沒有跟著動 → 取樣用原本的框；token 的切法相同）"""
    return K.encode_page(M.tok, dict(r, ds=r["ds"] if t == "none" else t), style=M.cfg.get("style", 0))


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", default=""); ap.add_argument("--tokens", default="none")
    ap.add_argument("--threads", type=int, default=12); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--check", default="")
    ap.add_argument("--vis", default=VIS); ap.add_argument("--dev", default="cpu"); ap.add_argument("--dt", default="float32"); ap.add_argument("--views", type=int, default=1, help="每頁算幾次（1 = 不擾動）")
    ap.add_argument("--dict", type=int, default=1, help="0 = 有字典提示的模型也不給提示"); ap.add_argument("--z", default="", help="另外存 token 特徵（合併不同架構的模型用）")
    a = ap.parse_args(_a[1:]); from gaz33 import codes
    torch.set_num_threads(a.threads)
    R = [json.loads(l) for f in a.data.split(",") for l in open(f, encoding="utf-8")]
    R, t0, Z = R[:a.limit] if a.limit else R, time.time(), {}
    runs, S, low = a.run.split(","), {}, None              # S = 下面 VF 層的輸出（bfloat16）：同一個模型微調出來的下面幾層相同 → 第二個模型只算上面幾層
    for run in runs:                                       # 多個模型 / 多次擾動 → 機率平均（merge）
        M = Net(Path("D:/p33/runs") / run); w = torch.softmax(M.sd["mix"].float(), 0); frozen = {k: v for k, v in M.sd.items() if k.startswith(("lay.", "gate")) or k.startswith("lm.layers.") and int(k.split(".")[2]) < VF}
        if low is not None and not M.eye and not M.hint and frozen.keys() == low.keys() and all(torch.equal(v, low[k]) for k, v in frozen.items()):
            M.emb = None; J = [dict(j, o=sum(w[M.taps.index(k)] * M.tn[M.taps.index(k)](S[i][k].float()) for k in M.taps if k <= VF), a=None, b=None) for i, j in enumerate(J)]
            print(run, len(J), "份（沿用前一個模型的下面幾層）", flush=True)

            def tap(k, i, h):
                J[i]["o"] = J[i]["o"] + w[M.taps.index(k)] * M.tn[M.taps.index(k)](h)
            M.run([S[i][VF].float()[None] for i in range(len(J))], range(VF, M.cfg["layers"]), tap, a.dev, getattr(torch, a.dt))
            for j in J:
                Z[j["t"], f"{j['r']['ds']}|{j['r']['id']}"].append((M.H, j["r"], j["e"], nn.functional.gelu(M.proj(j["o"]))[j["keep"]]))
            continue
        J, hs, S, low = [], [], {}, frozen
        for t in a.tokens.split(","):
            for r0 in R:
                for v in range(a.views):
                    r = jitter(r0, random.Random(f"{r0['id']}|{v}")) if v else r0
                    e = K.encode_page(M.tok, dict(r, ds=r["ds"] if t == "none" else t), style=M.cfg.get("style", 0))
                    if e["ids"]:
                        x, keep = M.embed(r, e)
                        f = both(M.eye, M.hint, look(dict(r0), e0(M, r0, t), a.vis) if M.eye and a.vis != "none" else None, codes(r, e) if M.hint and a.dict else None)
                        J.append({"t": t, "r": r, "e": e, "keep": keep, "o": 0, "a": f[0], "b": f[1]}); hs.append(x[None])
        M.emb = None
        print(run, len(J), "份、共", sum(h.size(1) for h in hs), "個 token", flush=True)

        def tap(k, i, h):
            q = M.taps.index(k)
            J[i]["o"] = J[i]["o"] + w[q] * M.tn[q](h)
            if len(runs) > 1 and k <= VF:
                S.setdefault(i, {})[k] = h.to(torch.bfloat16)
        M.run(hs, range(M.cfg["layers"]), tap, a.dev, getattr(torch, a.dt), [j["a"] for j in J])
        for j in J:
            Z.setdefault((j["t"], f"{j['r']['ds']}|{j['r']['id']}"), []).append((M.H, j["r"], j["e"], (nn.functional.gelu(M.proj(j["o"])) + (j["b"] if j["b"] is not None else 0))[j["keep"]]))
        del M, hs
    if a.z:                                                # 每一頁、每一次擾動的 token 特徵 → 之後和別種架構的模型合併（enc33.py join）
        torch.save([{"k": k, "r": r, "e": e, "z": z.half()} for (t, k), q in Z.items() for _, r, e, z in q], a.z)
    out = {}
    for (t, k), z in Z.items():
        out.setdefault(t, {})[k] = {q: (v.half() if torch.is_tensor(v) else v) for q, v in merge(z).items()}
    print(f"完成 {time.time() - t0:.0f} s")
    if a.check:
        C, same, md, n = torch.load(a.check, weights_only=False), 0, 0.0, 0
        for k, o in out["none"].items():
            c = C[k]; n += 1
            if [tuple(s) for s in c["segs"]] == [tuple(s) for s in o["segs"]]:
                same += 1; md = max(md, *(float((o[q].float() - c[q].float()).abs().max()) for q in ("role", "link", "prev")))
            r = next(x for x in R if f"{x['ds']}|{x['id']}" == k)
            A, B = ({(p["key"], p["value"]) for p in K.decode(r, x)} for x in (o, c))
            print(k[:40], "切分相同" if [tuple(s) for s in c["segs"]] == [tuple(s) for s in o["segs"]] else "切分不同", f"配對 {len(A & B)} 相同 / GPU {len(B)} / CPU {len(A)}")
        print(f"切分相同 {same}/{n}，機率最大差 {md:.4f}")
    if a.out:
        torch.save(out["none"] if set(out) == {"none"} else out, a.out)


if __name__ == "__main__":
    main()
