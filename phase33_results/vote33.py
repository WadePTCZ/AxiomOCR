"""Phase 33（259）：好幾個辨識模型一起裁決一行文字。全部是「影像 → 每一格的字元機率」的 CTC 模型，不用 VLM、不生成文字。
讀者 m：A = 微調後的 PP-OCRv6（主讀者）、K = 同一個模型讀墨色影像（ink33）、O = OpenOCRv2（不同架構，open33.py）、B = 原版 PP-OCRv6、V5 = PP-OCRv5 server（second33.py）；有哪幾個就用哪幾個。
每個讀者對一行影像 X_m 給出每一格的字元機率 → 任何字串 c 都算得出 ln P_m(c | X_m)（CTC 前向：把所有對齊路徑的機率加起來）。
底稿 b = A 的文字經過標籤字典修正。把其他讀者和 b 不同的地方合併成一段一段（重疊的併在一起），每一段的候選 = 各讀者在那一段的寫法；另外加「整行換成某一個讀者」。候選 c 的總分（單位 nat）：
  S(c) = Δ_A(c) ＋ Σ_{m ≠ A} w_m · clip(Δ_m(c), ±cap) ＋ γ · Δ標籤字數(c) − z8 · (0→8 的個數)，  Δ_m(c) = ln P_m(c | X_m) − ln P_m(b | X_m)
S 最高而且 > τ 才改。為什麼：假設各讀者的錯誤互相獨立，機率相乘（對數相加）就是最佳的合併；w_m 是信任度，cap 讓單一讀者（例如裁切壞掉）不能獨自決定。w、cap、γ、z8、τ 只用開發資料選。"""
import difflib
import json
import os
import re
from pathlib import Path

import numpy as np

W = dict(K=0.5, O=1.0, B=0.0, V5=0.0, cap=10.0, gam=8.0, z8=4.0, tau=0.5); VF = Path(os.environ.get("P33", "D:/p33")) / "tw/vote.json"
if VF.exists(): W.update(json.loads(VF.read_text()))      # 信任度跟著讀字模型選：模型資料夾有寫就用它的（Phase 41）


def nz(t):
    from metric33 import nv
    return nv(t)


def scorer(names, M):
    """→ f(文字) = ln P_ctc；沒有機率 → None"""
    import lexfix33 as lf
    from trad import to_trad
    if M is None or not len(M):
        return None
    ix = {c: k + 1 for k, c in enumerate(names)}; P = np.concatenate([M.astype(np.float64), np.full((len(M), 1), 1e-9)], 1); mem = {}

    def f(x):
        z = "".join(x.split())
        if z not in mem:
            a = [ix.get(to_trad(c), P.shape[1] - 1) for c in z]
            v = lf.logp(P, a) if a and len(a) <= len(M) else -1e3
            mem[z] = v if np.isfinite(v) else -1e3
        return mem[z]
    return f


def spans(b, R):
    """→ [(a, b)…]：b（底稿）裡被任何讀者改掉的段（重疊、相鄰的併起來）, 每個讀者的位置對照"""
    S, maps = [], []
    for r in R:
        lo, hi = [None] * (len(b) + 1), [None] * (len(b) + 1)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, b, r, autojunk=False).get_opcodes():
            for k in range(i1, i2 + 1):
                j = j1 + (k - i1) if tag == "equal" else j1 if k == i1 else j2
                j_hi = j1 + (k - i1) if tag == "equal" else j2 if k == i2 else j1
                lo[k] = j if lo[k] is None else min(lo[k], j); hi[k] = j_hi if hi[k] is None else max(hi[k], j_hi)
            if tag != "equal":
                S.append((i1, i2))
        maps.append((lo, hi))
    S.sort(); out = []
    for a, z in S:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], z)
        else:
            out.append([a, z])
    return out, maps


def cases(b, R, F, lab):
    """R = 其他讀者的文字、F = {讀者: ln P(文字)} → (每一段的候選與特徵, 整行的候選與特徵)：之後換權重不用重算"""
    from reread33 import label_chars
    nb = nz(b); h0 = label_chars(b, lab); f0 = {m: f(b) for m, f in F.items()}

    def feat(c, x="", y=""):
        return dict({m: f(c) - f0[m] for m, f in F.items()}, lab=label_chars(c, lab, b) - h0, n08=sum(p == "0" and q == "8" for p, q in zip(x, y)) if len(x) == len(y) else 0)
    sp, mp = spans(b, R); out = []
    for i1, i2 in sp:
        alts = {}
        for (lo, hi), r in zip(mp, R):
            z = r[lo[i1]:hi[i2]]
            if z != b[i1:i2] and nz(b[:i1] + z + b[i2:]) != nb:
                alts.setdefault(z, None)
        if alts:
            out.append((i1, i2, [(z, feat(b[:i1] + z + b[i2:], b[i1:i2], z)) for z in alts]))
    return out, [(r, feat(r, b, r)) for r in dict.fromkeys(R) if nz(r) != nb]


def value(f, w):
    c = w["cap"]; return f["A"] + sum(w[m] * min(max(f[m], -c), c) for m in ("K", "O", "B", "V5") if m in f) + w["gam"] * f["lab"] - w["z8"] * f["n08"]


def prepare(t, c, M, D):
    """一行 → (底稿, 每一段的候選, 整行的候選)。c = A 的（字表, 機率）、M = {讀者: (文字, (字表, 機率))}、D = (words, wset, lat, lab)"""
    import lexfix33 as lf
    words, wset, lat, lab = D; n = max(4, len(t.replace(" ", "")))
    b = lf.lat_fix(lf.fix(t, *c, words, wset, 2.5), *c, *lat, 1.0); F, R = {"A": scorer(*c)}, []
    for m, (x, p) in M.items():
        f = scorer(*p) if p else None
        if f and x and x.strip():
            F[m] = f
            if len(x.replace(" ", "")) <= 2 * n + 4 and not re.search(r"(.{2,}?)\1{3,}", x):
                R.append(x)
    return (b, *cases(b, R, F, lab)) if R else (b, [], [])


def final(x, w=W):
    """→ 裁決後的文字"""
    from reread33 import phone0
    b, cs, whole = x; pick, tot = [], 0.0
    if not cs and not whole:
        return b
    for i1, i2, A in cs:
        v, z = max((value(f, w), z) for z, f in A)
        if v > w["tau"]:
            pick.append((i1, i2, z)); tot += v
    out, p = "", 0
    for i1, i2, z in pick:
        out += b[p:i1] + z; p = i2
    out += b[p:]
    if whole:
        v, z = max((value(f, w), z) for z, f in whole)
        if v > max(tot, w["tau"]):
            out = z
    return phone0(b, out)


def match(L, p, W0):
    """墨色影像的行對到原本的行（一對一，IoU ≥ 0.5）→ {原本第幾行: K 第幾行}"""
    if not p:
        return {}
    k = W0 / p["width"]; B = [[v * k for v in x["box"]] for x in p["lines"]]; out = {}
    for i, l in enumerate(L):
        a = l["box"]; best = (0.5, None)
        for j, b in enumerate(B):
            x = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
            if x:
                u = x / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - x); best = max(best, (u, j), key=lambda z: z[0])
        if best[1] is not None:
            out[i] = best[1]
    return out


class Others:
    """一頁的其他讀者 → 第 i 行的 {讀者: (文字, (字表, 機率))}。spec = {"K": 墨色影像的 ocr33 輸出夾, "O"／"B"／"V5": 機率夾}"""
    def __init__(s, spec, r):
        import lexfix33 as lf
        from second33 import greedy
        f = r["id"].replace("#", "_"); s.g, s.k, s.m = greedy, None, {}
        s.C = {m: lf.load_probs(d, r["id"]) for m, d in spec.items() if m != "K" and (Path(d) / f"{f}.npz").exists()}; j = Path(spec["K"]) / f"{f}.json" if spec.get("K") else None
        for m, c in s.C.items():
            assert len(c) == len(r["lines"]), (m, r["id"])
        if j is not None and j.exists():
            o = json.loads(j.read_text(encoding="utf-8"))["pages"]
            if len(o) == 1:
                s.k, s.z = o[0], np.load(str(Path(spec["K"]) / f"{f}.p0.npz")); s.m = match(r["lines"], s.k, r["W"])

    def __getitem__(s, i):
        o = {m: (s.g(*c[i]), c[i]) for m, c in s.C.items() if len(c[i][1])}; j = s.m.get(i)
        if j is not None and f"c{j}" in s.z.files:
            o["K"] = (s.k["lines"][j]["text"], (list(s.z[f"c{j}"]), s.z[f"p{j}"]))
        return o
