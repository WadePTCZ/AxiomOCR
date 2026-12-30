"""Phase 44（400）：挑讀法（不用 VLM、不生成字）。接在投票、修字、勾選方塊之後：每一行 = 頁上的字 ＋ 四個讀字模型（主讀者 A、第二讀者 O、再練過的 A2、O2）各自的前 5 名
→ 梯度提升樹回答「換成這個讀法會不會比較好」，機率 ≥ 0.6 才換；有勾選方塊的行不換。墨色影像 K 只當證據，不出候選。
特徵 = 候選 − 頁上的字：Δ_m = ln P_m(候選 | 影像) − ln P_m(頁上的字 | 影像)（CTC，所有對齊路徑的機率和）、是不是讀者 m 的第一名、平均／最小／最大、字元 6-gram 的 ln P、不認識的詞、同頁出現過的詞、改的是哪一種字
python -I pick44.py --work <夾> → 改 <夾>/pages_f.jsonl（讀同一個夾的 pages.jsonl、ctc、ctc_o、ocr_k、ctc2、ctc2_o）；權重 P33/nb/pick44.pkl、P33/tw/lm44.pkl（研究程式與訓練：phase44_results/rr44.py）"""
import argparse
import difflib
import json
import math
import os
import pickle
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np                                        # noqa: E402

N, NR, BIG, TH = 6, 5, 5, 0.6; WD = re.compile(r"[^\W\d_]{3,}"); CJ = re.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]"); GLY = set("□■☐☑☒▢◻◼✓✔√")


class LM:
    """字元 6-gram。Witten–Bell：P(c | 前文) = (次數 ＋ 種類數 × 短一個字的前文的機率) ÷ (前文次數 ＋ 種類數)"""
    def __init__(s, f): s.C, s.G, s.V = pickle.load(open(f, "rb")); s.m = {}

    def p(s, g):
        q = 1 / 20000
        for k in range(N): a = g[N - 1 - k:]; n, t = s.G[k].get(a[:-1], (0, 0)); q = (s.C[k].get(a, 0) + t * q) / (n + t) if n else q
        return q

    def __call__(s, t):
        if t not in s.m: x = "\2" * (N - 1) + t.strip() + "\3"; s.m[t] = sum(math.log(s.p(x[i - N + 1:i + 1])) for i in range(N - 1, len(x)))
        return s.m[t]


def beam(names, M, w=12):
    """CTC 前綴束搜尋 → [(字串, 機率)…]，由大到小；M = [時間, 1 ＋ 字數]，第 0 欄是空白"""
    B = {"": (1.0, 0.0)}
    for p in M:
        top = [j for j in np.argsort(-p[1:])[:6] + 1 if p[j] > 1e-3]; D = defaultdict(lambda: [0.0, 0.0])
        for s, (b, n) in B.items():
            D[s][0] += (b + n) * p[0]
            for j in top:
                c = names[j - 1]
                if s and s[-1] == c: D[s][1] += n * p[j]; D[s + c][1] += b * p[j]
                else: D[s + c][1] += (b + n) * p[j]
        z = sorted(D.items(), key=lambda x: -sum(x[1]))[:w]; t = sum(sum(v) for _, v in z) or 1.0; B = {k: (v[0] / t, v[1] / t) for k, v in z}
    return sorted(((k, sum(v)) for k, v in B.items()), key=lambda x: -x[1])


def logps(M, X):
    """一次算好幾個字串的 ln P（CTC 前向）；M = [T, 1 ＋ 字]，X = [[欄位…]…]"""
    P = np.log(np.maximum(np.concatenate([M.astype(np.float64), np.full((len(M), 1), 1e-9)], 1), 1e-12)); B, S = len(X), 2 * max(map(len, X)) + 1; e = np.zeros((B, S), int); ok = np.zeros((B, S), bool)
    for b, x in enumerate(X): e[b, 1:2 * len(x):2] = x; ok[b, :2 * len(x) + 1] = True
    sk = np.zeros((B, S), bool); sk[:, 3::2] = e[:, 3::2] != e[:, 1:-2:2]; a = np.full((B, S), -np.inf); a[:, 0] = P[0, 0]; a[:, 1] = P[0, e[:, 1]]; I = np.full((B, 1), -np.inf)
    for t in range(1, len(P)): b = np.logaddexp(a, np.hstack([I, a[:, :-1]])); b = np.where(sk, np.logaddexp(b, np.hstack([I, I, a[:, :-2]])), b); a = np.where(ok, b + P[t][e], -np.inf)
    n = np.array([2 * len(x) for x in X]); r = np.arange(B); v = np.logaddexp(a[r, n], a[r, n - 1]); return np.where(np.isfinite(v), v, -1e3)


def kinds(a, b):
    """a → b 改了哪一種字：數字、中日韓、字母、只有標點、只差重音、只差大小寫、長度差"""
    from lexfix33 import bare
    A, B = [], []
    for g, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if g != "equal": A.append(a[i1:i2]); B.append(b[j1:j2])
    x, y = "".join(A), "".join(B); z = x + y; return [any(c.isdigit() for c in z), any("\u3040" <= c <= "\u9fff" for c in z), any(c.isalpha() and c < "\u3040" for c in z), bool(z) and not any(c.isalnum() for c in z), bare(a) == bare(b), a.lower() == b.lower(), len(y) - len(x)]


def lines_of(l, L0):
    """修過字的一行 l → 修字前的哪幾行（框重疊超過較小那個的一半；修字會拆行、換順序，編號不能直接用）"""
    area = lambda b: max(1, (b[2] - b[0]) * (b[3] - b[1])); b = l["box"]      # noqa: E731
    return [j for j, q in enumerate(L0) for c in [q["box"]] if max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1])) > 0.5 * min(area(b), area(c))]


def page(r, L0, D, ink, only=None):
    """r = 修過字的一頁、L0 = 修字前的行（和機率檔同一個順序）、D = 四個讀者的機率夾、only = 只看哪幾行 → [(第幾行, [候選…], 讀者的特徵, 頁上的字是不是各讀者的第一名)]"""
    from lexfix33 import load_probs
    from metric33 import nv
    from trad import to_trad
    from vote33 import Others
    K = Others({"K": str(ink)}, dict(r, lines=L0)); box = [q["box"] for q in L0]; C = [load_probs(d, r["id"]) for d in D]; out = []
    area = lambda b: max(1, (b[2] - b[0]) * (b[3] - b[1]))      # noqa: E731
    for i, l in enumerate(r["lines"]):
        if only is not None and i not in only: continue
        J = lines_of(l, L0)
        if len(J) != 1 or l.get("src") or not l["text"].strip() or area(l["box"]) < 0.6 * area(box[J[0]]): continue
        j = J[0]; R = [x if x is not None and len(x[1]) and x[1].shape[1] > 1 else None for x in (*(c[j] for c in C), (K[j].get("K") or (0, None))[1])]
        if R[0] is None: continue
        cur = l["text"].strip(); top, seen = [], {nv(cur): cur}
        for m, x in enumerate(R):
            if x is None: top.append(None); continue
            B = beam(*x); top.append(nv(B[0][0])); m != 4 and seen.update({nv(t): t.strip() for t, p in B[:BIG] if nv(t) not in seen and nv(t) and p >= 0.01 * B[0][1]})
        if len(seen) < 2: continue
        T = list(seen.values()); F = np.full((len(T), 2 * NR), np.nan)
        for m, x in enumerate(R):
            if x is None: continue
            ix = {c: q + 1 for q, c in enumerate(x[0])}; Z = [[ix.get(to_trad(c), x[1].shape[1]) for c in "".join(t.split())] or [x[1].shape[1]] for t in T]; v = logps(x[1], Z); F[:, m] = v - v[0]; F[:, NR + m] = [nv(t) == top[m] for t in T]
        out.append((i, T[1:], F[1:], F[0, NR:]))
    return out


def feats(r, Q, lm):
    """→ 每個候選一列特徵（順序和 rr44.py 的訓練資料相同）"""
    bag = Counter(w for l in r["lines"] for w in set(re.findall(r"\w+", l["text"].lower()))); X = []
    for i, T, F, top in Q:
        c = r["lines"][i]["text"].strip(); w0 = set(re.findall(r"\w+", c.lower())); u0 = sum(w.lower() not in lm.V for w in WD.findall(c)); rk = np.argsort(np.argsort(-np.nansum(F[:, :NR], 1)))
        for k, t in enumerate(T): w1 = set(re.findall(r"\w+", t.lower())); d = lm(t) - lm(c); f = F[k, :NR]; X.append([*F[k], *top, np.nanmean(f), np.nanmin(f), np.nanmax(f), d, d / max(1, len(c)), sum(w.lower() not in lm.V for w in WD.findall(t)) - u0, sum(bag[w] for w in w1 - w0) - sum(bag[w] - 1 for w in w0 - w1), len(c), rk[k], len(T), *kinds(c, t)])
    return np.array(X, float)


def seponly(a, b):
    """只差在數字之間的 , . ' 或空白：一份單據的小數點寫法，修字時已經用整頁決定，不再一行一行改"""
    s = lambda t: re.sub(r"(?<=\d)[.,'](?=\d)", "", re.sub(r"\s+", "", t)); return s(a) == s(b)      # noqa: E731


class pick:
    """(一頁, page() 的結果) → {第幾行: 新的字}；機率 ≥ TH、沒有勾選方塊、不是只差小數點寫法才換"""
    def __init__(s, model, lm): s.lm, s.M = LM(lm), pickle.load(open(model, "rb"))

    def __call__(s, r, Q):
        if not Q: return {}
        p, a, T = np.mean([m.predict_proba(feats(r, Q, s.lm))[:, 1] for m in s.M], 0), 0, {}
        for i, A, *_ in Q:
            q = p[a:a + len(A)]; a += len(A); c = r["lines"][i]["text"]; j = next((j for j in np.argsort(-q) if q[j] >= TH and not seponly(c.strip(), A[j])), None)
            if j is not None and not GLY & set(c): T[i] = A[j]
        return T


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); w = Path(ap.parse_args(_a[1:]).work); P = Path(os.environ["P33"]); M = pick(P / "nb/pick44.pkl", P / "tw/lm44.pkl"); f = w / "pages_f.jsonl"; R = [json.loads(l) for l in open(f, encoding="utf-8")]; L = {q["id"]: q["lines"] for q in map(json.loads, open(w / "pages.jsonl", encoding="utf-8"))}; n = 0
    for r in R:
        T = M(r, page(r, L[r["id"]], [w / d for d in ("ctc", "ctc_o", "ctc2", "ctc2_o")], w / "ocr_k")); n += len(T)
        for i, t in T.items(): r["lines"][i]["text"] = t
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R), encoding="utf-8"); print("頁", len(R), "換了", n, "行")


if __name__ == "__main__":
    main()
