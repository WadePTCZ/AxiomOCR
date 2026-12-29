"""Phase 40（X30，PROTOCOL15）：項次欄補齊。同一欄由上到下是連續整數（從 0 或 1 開始、至少 3 個、各自成一段文字、左右位置對齊），上面有欄名 → 全部配給那個欄名。只用版面與文字，不看模型的機率。
欄名：① 這一串裡已經有輸出的 → 用它的標籤；② 都沒有 → 正上方、和其他欄名（已經輸出的、值在下面的標籤）同一列的那段文字
CELLS= A4W=0 python -I -X utf8 index40.py <系統> [show]    用 cv40 的 10 折分數（sel40.folds），比較補之前和補之後"""
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "phase33_results")); AV = sys.argv[1:]
from post33 import xs_of  # noqa: E402  （會清掉 sys.argv）

NUM = re.compile(r"[(（]?0*(\d{1,3})[)）.、]?")
num = lambda t: int(m[1]) if (m := NUM.fullmatch(t.strip())) else None                                                       # noqa: E731


def above(l, x0, x1, h):
    """欄名那一行裡，位在這一欄正上方的詞（「# Popis」「項次 品名 數量」常被讀成同一行）→ (文字, 框)"""
    t, b = l["text"], l["box"]; xs = xs_of(t, b); W = [(m.start(), m.end()) for m in re.finditer(r"\S+", t)]; J = [(a, e) for a, e in W if min(xs[e], x1 + 0.3 * h) - max(xs[a], x0 - 0.3 * h) > 0]
    if not J: return "", b
    a, e = J[0][0], J[-1][1]; return re.sub(r"[\s:：]+$", "", t[a:e]), [float(xs[a]), b[1], float(xs[e]), b[3]]


def index(P, lines, n0=3):
    """P = 最後的配對（kb、vb 是框），lines = 這一頁的行 → 補過的配對"""
    N = {tuple(map(round, l["box"])): (num(l["text"]), l["box"], l["text"].strip()) for l in lines if num(l["text"]) is not None}
    N |= {tuple(map(round, p["vb"][0])): (num(p["value"]), p["vb"][0], p["value"]) for p in P if len(p.get("vb") or ()) == 1 and num(p["value"]) is not None}
    S = sorted(N.values(), key=lambda s: s[1][1]); used, out = set(), []
    for i, s in enumerate(S):
        if s[0] not in (0, 1) or i in used: continue
        R, w = [i], s[1][3] - s[1][1]
        while True:                                        # 下一個整數：在下面、左右對齊、離得最近的
            v, b, _ = S[R[-1]]; C = [j for j in range(R[-1] + 1, len(S)) if S[j][0] == v + 1 and j not in used and S[j][1][1] > b[1] + 0.5 * w and min(abs(S[j][1][k] + S[j][1][m] - b[k] - b[m]) for k, m in ((0, 0), (2, 2), (0, 2))) < 1.0 * w]
            if not C: break
            R.append(min(C, key=lambda j: S[j][1][1]))
        if len(R) < n0: continue
        B = [S[j][1] for j in R]; at = lambda b: any(abs(b[0] - x[0]) + abs(b[1] - x[1]) < 0.6 * w for x in B); have = [p for p in P if p.get("kb") and len(p.get("vb") or ()) == 1 and at(p["vb"][0])]      # noqa: E731
        if any(p.get("kb") and at(p["kb"][0]) for p in P): continue                                                         # 這一欄的數字是標籤（1 → 內容）→ 不是項次欄
        top = B[0]; c = Counter(p["key"] for p in have if p["kb"][-1][3] < top[1] + 0.5 * w)
        if c: k = next(p for p in have if p["key"] == c.most_common(1)[0][0]); key, kb = k["key"], k["kb"]
        elif have: continue                                                                                                 # 已經配給左邊或右邊的字 → 不動
        else:
            hd = [p["kb"][0] for p in P if p.get("kb") and p.get("vb") and p["vb"][0][1] > p["kb"][-1][3] - 0.3 * w]; L = [l for l in lines if l["box"][3] < top[1] + 0.5 * w and top[1] - l["box"][3] < 4 * w and num(l["text"]) is None and min(l["box"][2], top[2]) - max(l["box"][0], top[0]) > 0]
            if not L: continue
            l = max(L, key=lambda l: l["box"][1]); key, b = above(l, min(x[0] for x in B), max(x[2] for x in B), w)
            if not 1 <= len(key) <= 14: continue
            if sum(abs(h[1] + h[3] - b[1] - b[3]) < 1.2 * w for h in {tuple(h) for h in hd}) < 2 or any(p.get("kb") and any(abs(q[1] - b[1]) < 2 and min(q[2], b[2]) - max(q[0], b[0]) > 0.3 * w for q in p["kb"] + (p.get("vb") or [])) for p in P): continue
            kb = [b]
        used |= set(R); out += [{"key": key, "value": S[j][2], "kb": kb, "vb": [S[j][1]], "page": P[0].get("page", 0) if P else 0, "p": 0.5, "q": 0.5, "add": "I"} for j in R if not any(abs(p["vb"][0][0] - S[j][1][0]) + abs(p["vb"][0][1] - S[j][1][1]) < 0.6 * w for p in have)]
    return P + out


if __name__ == "__main__":
    sy, show = AV[0], AV[1:]; H = Path(__file__).resolve().parent.parent / "phase40_results"; sys.path.insert(0, str(H)); sys.argv = ["x", sy, "1"]
    import sel40 as S  # noqa: E402
    V, Y = S.V, S.Y; tot, per = Counter(), Counter()
    for seed in range(3):
        D, Q = S.folds(sy, "1", seed)
        for d, q in zip(D, Q):
            if not len(q): continue
            P = V.stage([d["C"][i] for i in V.pick(d["C"], q)], d["r"], Y.L); O = index(P, d["r"]["lines"]); g = S.GD[S.nm(d["set"] + d["doc"])]; gt = set(g["gt"]); old = {(V.nk(p["key"]), V.nv(p["value"])) for p in P}
            for p in O[len(P):]:
                x = V.nk(p["key"]), V.nv(p["value"]); t = "重複" if x in old else "對" if x in gt else "不計分" if x[0] in g["skip"] else "錯"; tot[t] += 1; per[(d["set"] + d["doc"])[:14], t] += 1; old.add(x)
                if show and seed == 0: print("  ", (d["set"] + d["doc"])[:14], t, p["key"], "→", p["value"])
    print(sy, "三個種子合計", dict(tot)); print(dict(per))
