"""Phase 33（199）：CPU 上的第二讀者 = PaddleOCR 官方另一代的辨識模型（PP-OCRv5_server_rec；拉丁文字的行再加 latin_PP-OCRv5_mobile_rec），重讀同一批文字行。
每個模型給一行 X 每一格的字元機率 → 任何字串 t 的 ln P_m(t | X) = 所有對齊路徑的機率和（CTC 前向，lexfix33.logp）。
裁決（polish）：現在的文字 t 跟另一個讀者讀到的 u 逐段比對；不一樣的每一段分別試換：
      增加 = [ln P_A(換) − ln P_A(t)] ＋ Σ_m λ_m · clip(ln P_m(換) − ln P_m(t), ±C)；A = PP-OCRv6（主讀者）、m = 其他讀者、λ_m = 信任度、C = 單一讀者的證據上限
      （裁切壞掉時一個模型會給出極端的分數，上限讓它蓋不過很有把握的主讀者）。增加 > τ 才換，一行裡可以只換其中一段。λ、τ、C 只在訓練頁上選。
python -I second33.py probs --data <pages.jsonl> --out <dir> --model PP-OCRv5_server_rec [--latin 1] [--shard k/n]     存機率（格式同 lexfix33 probs）；--latin 1 = 只讀沒有中日韓字的行
python -I second33.py tune --sets <工作夾>=ctc:ctc_v5[:ctc_en],… --grid 1:1:6,1:2:6                                       掃 λ、τ、C，看讀字率"""
import argparse
import json
import os
import sys
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
import numpy as np                                        # noqa: E402
from lexfix33 import cjk, compact, load_probs, logp        # noqa: E402
from metric33 import nv                                    # noqa: E402
ONNX = os.environ.get("ONNX2", "D:/p33/onnx2")
TAU, CLIP = 1.0, 6.0                                       # 只在訓練頁上選（tune）


class Rec:
    """官方 ONNX（PaddlePaddle/<名字>_onnx）＋ OpenVINO。前處理同 PaddleX：高 48、等比例、右邊補 0、寬 ≥ 320；寬度取 160 的倍數（動態形狀的快取才不會一直長大）"""
    def __init__(s, name, threads=4):
        import openvino as ov
        import yaml
        s.m = ov.Core().compile_model(f"{ONNX}/{name}/inference.onnx", "CPU", {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"})
        s.chars = ["blank"] + [str(c) for c in yaml.safe_load(open(f"{ONNX}/{name}/inference.yml", encoding="utf-8"))["PostProcess"]["character_dict"]] + [" "]

    def __call__(s, im):
        import cv2
        w = min(3200, int(np.ceil(48 * im.shape[1] / im.shape[0]))); W = max(320, -(-w // 160) * 160)
        x = np.zeros((1, 3, 48, W), np.float32); x[0, :, :, :w] = (cv2.resize(im, (w, 48)).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)
        return s.m([x])[0][0][:max(8, -(-w // 8) + 2)]


def crop(im, l):
    """裁出一行：有四角座標（ocr33）就照 PaddleX CropByPolys（quad）拉正，跟主模型看到的一樣；沒有就用外接矩形"""
    import cv2
    if not l.get("poly"):
        x0, y0, x1, y1 = [int(v) for v in l["box"]]
        return im[max(0, y0 - 2):min(im.shape[0], y1 + 2), max(0, x0 - 2):min(im.shape[1], x1 + 2)]
    p = sorted(list(cv2.boxPoints(cv2.minAreaRect(np.array(l["poly"]).astype(np.int32)))), key=lambda x: x[0])
    a, d = (0, 1) if p[1][1] > p[0][1] else (1, 0); b, c = (2, 3) if p[3][1] > p[2][1] else (3, 2)
    q = np.array([p[a], p[b], p[c], p[d]]); n = np.linalg.norm
    w, h = int(max(n(q[0] - q[1]), n(q[2] - q[3]))), int(max(n(q[0] - q[3]), n(q[1] - q[2])))
    if min(w, h) < 2:
        return im[:0]
    o = cv2.warpPerspective(im, cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]])), (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    return np.rot90(o) if h / w >= 1.5 else o


def probs(a):
    from rerec33 import page_image
    from trad import to_trad
    m = Rec(a.model, a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    k, n = map(int, a.shard.split("/"))
    for r in R[k::n]:
        f = out / (r["id"].replace("#", "_") + ".npz")
        if f.exists():
            continue
        im, d = page_image(r), {}
        for i, l in enumerate(r["lines"]):
            names, M = [], np.zeros((0, 1), np.float16)
            if not l.get("src") and not (a.latin and any(cjk(c) or "぀" <= c <= "ヿ" for c in l["text"])):
                c = crop(im, l)
                if c.size and min(c.shape[:2]) >= 4:
                    names, M = compact(m(c), m.chars, to_trad)
            d[f"c{i}"], d[f"p{i}"] = np.array(list(names), dtype="<U1") if not len(names) else np.array(list(names)), M.astype(np.float16)
        np.savez_compressed(str(f), **d)
    print("完成", len(R[k::n]), "頁")


def greedy(names, M):
    out, last = [], 0
    for j in M.argmax(1) if len(M) else []:
        if j and j != last:
            out.append(names[j - 1])
        last = j
    return "".join(out).strip()


class Reader:
    """一個讀者對一行的 ln P(t | X)（記住算過的）"""
    def __init__(s, names, M):
        from trad import to_trad
        s.tr, s.ix, s.mem = to_trad, {c: k + 1 for k, c in enumerate(names)}, {}
        s.P = np.concatenate([M.astype(np.float64), np.full((len(M), 1), 1e-9)], 1)

    def __call__(s, t):
        z = "".join(t.split())
        if z not in s.mem:
            q = [s.ix.get(s.tr(c), s.P.shape[1] - 1) for c in z]
            v = logp(s.P, q) if len(q) <= len(s.P) else -1e4
            s.mem[z] = v if np.isfinite(v) else -1e4       # 重複的字太多、格數不夠 → 沒有任何對齊路徑
        return s.mem[z]


def polish(t, A, S, tau, clip):
    """t = 現在的文字；A = 主讀者的（候選字, 機率）；S = [((候選字, 機率), λ)…] 其他讀者。
    每一段不同的地方：增加 = [ln P_A(換) − ln P_A(現在)] ＋ Σ λ_m · clip(ln P_m(換) − ln P_m(現在), ±clip)，> tau 才換；每次換增加最多的一段"""
    if not len(A[1]):
        return t
    fa, fs = Reader(*A), [(Reader(*s), w) for s, w in S if len(s[1]) and w]
    for u in dict.fromkeys(greedy(*s) for s, w in S if len(s[1]) and w):
        if not nv(u) or nv(u) == nv(t):
            continue
        for _ in range(6):
            best = None
            for op, a0, a1, b0, b1 in SequenceMatcher(None, t, u, autojunk=False).get_opcodes():
                if op == "equal" or nv(t[a0:a1]) == nv(u[b0:b1]):
                    continue
                z = t[:a0] + u[b0:b1] + t[a1:]
                g = fa(z) - fa(t) + sum(w * float(np.clip(f(z) - f(t), -clip, clip)) for f, w in fs)
                if g > tau and (best is None or g > best[0]):
                    best = (g, z)
            if best is None:
                break
            t = best[1]
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probs", "tune"]); ap.add_argument("--data", default=""); ap.add_argument("--out", default=""); ap.add_argument("--model", default="PP-OCRv5_server_rec")
    ap.add_argument("--latin", type=int, default=0); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--shard", default="0/1"); ap.add_argument("--sets", default="")
    ap.add_argument("--grid", default="", help="λ1:λ2:…:τ:clip,…（λ 的個數 = 其他讀者的個數）"); ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args(_a[1:])
    if a.cmd == "probs":
        return probs(a)
    from accept33 import doc
    from vlm33 import answers
    G = answers(); D = []
    for s in a.sets.split(","):                            # <工作夾>=<主>:<其他>:…（工作夾裡的資料夾名）
        d, c = s.split("=")
        for l in open(f"{d}/pages_f.jsonl", encoding="utf-8"):
            r = json.loads(l); D.append((Path(d).name, r, [load_probs(f"{d}/{p}", r["id"]) for p in c.split(":")]))
    rate = lambda r, L: (lambda g: {x for x, p, q in zip(g["gt"], g["k"], g["v"]) if p and q})(doc([{"key": k, "value": v} for k, v in G[r["doc"]]], L))     # noqa: E731
    base = [rate(r, r["lines"]) for _, r, _ in D]; N = {}
    for (nm, r, _), b in zip(D, base):
        N.setdefault(nm, [0, 0]); N[nm][0] += len(b); N[nm][1] += len(doc([{"key": k, "value": v} for k, v in G[r["doc"]]], r["lines"])["gt"])
    print("現在", {k: f"{100 * x / y:.1f}% of {y}" for k, (x, y) in N.items()})
    for g in a.grid.split(","):
        *lam, tau, clip = map(float, g.split(":")); T, ch, up, dn = {}, 0, 0, 0
        for (nm, r, C), b in zip(D, base):
            L = [l if l.get("src") else dict(l, text=polish(l["text"], C[0][i], [(c[i], w) for c, w in zip(C[1:], lam)], tau, clip)) for i, l in enumerate(r["lines"])]
            q = rate(r, L); up += len(q - b); dn += len(b - q); T[nm] = T.get(nm, 0) + len(q); ch += sum(x["text"] != y["text"] for x, y in zip(L, r["lines"]))
            if a.show:
                for x, y in zip(r["lines"], L):
                    if x["text"] != y["text"]:
                        print("  ", r["id"][:18], "|", x["text"][:60], "→", y["text"][:60])
                if q != b:
                    print("   ==", r["id"][:18], "變對", sorted(q - b)[:4], "變錯", sorted(b - q)[:4])
        print(f"λ {lam} τ {tau} clip {clip}：", {k: f"{100 * v / N[k][1]:.1f}" for k, v in T.items()}, f"改 {ch} 行、多對 {up} 組、變錯 {dn} 組", flush=True)


if __name__ == "__main__":
    main()
