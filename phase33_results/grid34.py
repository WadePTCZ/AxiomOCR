"""Phase 33（324）：用影像上的框線認出表格的格子，修正輸出的配對（只看框線與文字的位置，不看模型）。
框線：自適應二值化 → 長度 ≥ 2 倍行高的橫、直筆畫（形態學開運算；先往垂直方向加粗 1 像素，容許歪 2° 以內）。
格子：每一行字的框，往上、下、左、右找最近的框線（取框內 15 個位置的中位數，至少 60% 的位置找得到、而且差不多遠）→ (上, 下, 左, 右)；四邊都有框線而且相同 → 同一格。
S 拆開：欄名在上面、值的 ≥ 3 段其實在上下不同的格子 → 一格一個值（一樣的只留一個）。
K 標籤：標籤的好幾段之間有框線隔開 → 只留離值最近的那一段。
M 接上：值所在的格子裡還有別的行，而且是折行（上一行剩下的寬度放不下下一行的第一個詞）→ 整格接成一個值。"""
import re
from collections import defaultdict

import numpy as np

from block34 import INL, let, spans
from metric33 import nk
from party34 import BUL, party


def masks(im, h):
    """灰階影像 → (橫線, 直線) 的布林遮罩；h = 行高的中位數"""
    import cv2
    n = max(30, int(2 * h)); b = cv2.adaptiveThreshold(cv2.GaussianBlur(im, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 8)
    H = cv2.morphologyEx(cv2.dilate(b, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((1, n), np.uint8)); V = cv2.morphologyEx(cv2.dilate(b, np.ones((1, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((n, 1), np.uint8))
    return H > 0, V > 0


def near(M):
    """→ (上、下) 最近的線在哪一列（沒有 = −1、10^6）；直線用轉置"""
    y = np.arange(M.shape[0], dtype=np.int32)[:, None]; up = np.maximum.accumulate(np.where(M, y, -1), 0); dn = np.minimum.accumulate(np.where(M, y, 10 ** 6)[::-1], 0)[::-1]
    return up, dn


class Grid:
    def __init__(s, r, im=None):
        from PIL import Image
        L = r["lines"]; s.L, s.cell, s.M = L, {}, None
        if not L: return
        if im is None: im = np.asarray(Image.open(r["image"]).convert("L"))
        k = im.shape[1] / r["W"]; hs = [(l["box"][3] - l["box"][1]) * k for l in L]; H, V = masks(im, float(np.median(hs))); s.H, s.W = im.shape; s.strike(H, k); s.M = V, k; (u, d), (l_, r_) = near(H), [a.T for a in near(V.T)]
        for i, l in enumerate(L):
            x0, y0, x1, y1 = (v * k for v in l["box"]); h = max(6.0, y1 - y0); cy = (y0 + y1) / 2; X = np.clip(np.linspace(x0 + 0.1 * (x1 - x0), x1 - 0.1 * (x1 - x0), 15), 0, s.W - 1).astype(int); Y = np.clip(np.linspace(cy - 0.3 * h, cy + 0.3 * h, 9), 0, s.H - 1).astype(int); c = int(np.clip(cy, 0, s.H - 1))
            T, B = s.mid(u[int(np.clip(cy - 0.25 * h, 0, s.H - 1)), X], h, -1), s.mid(d[int(np.clip(cy + 0.25 * h, 0, s.H - 1)), X], h, 10 ** 6); a, b = int(np.clip(x0 + 0.3 * h, 0, s.W - 1)), int(np.clip(x1 - 0.3 * h, 0, s.W - 1))
            s.cell[i] = tuple(None if v is None else v / k for v in (T, B, s.mid(l_[Y, a], h, -1), s.mid(r_[Y, b], h, 10 ** 6)))

    def strike(s, H, k):
        """粗體大寫字的橫劃會連成一條「線」：只在文字框裡面、沒有伸出兩側的橫線不是框線 → 擦掉"""
        for l in s.L:
            x0, y0, x1, y1 = (v * k for v in l["box"]); h = y1 - y0; a, b, c, d, e, f = (max(0, int(v)) for v in (y0 + 0.1 * h, y1 - 0.1 * h, x0 - h, x0 - 0.2 * h, x1 + 0.2 * h, x1 + h))
            if not H[a:b, c:d].any() and not H[a:b, e:f].any(): H[a:b, int(max(0, x0)):int(x1)] = False

    @staticmethod
    def mid(v, h, none):
        w = v[v != none]
        if len(w) < 0.6 * len(v): return None
        m = float(np.median(w)); return m if (np.abs(w - m) < 0.7 * h).sum() >= 0.6 * len(v) else None

    def h(s, i): return max(6.0, s.L[i]["box"][3] - s.L[i]["box"][1])

    def closed(s, i): return s.cell.get(i) is not None and None not in s.cell[i]

    def same(s, i, j):
        """第 i、j 行在同一格"""
        t = 0.7 * min(s.h(i), s.h(j)); return s.closed(i) and s.closed(j) and all(abs(a - b) <= t for a, b in zip(s.cell[i], s.cell[j]))

    def lines(s, i): return sorted((j for j in s.cell if j == i or s.same(i, j)), key=lambda j: (s.L[j]["box"][1] + s.L[j]["box"][3], s.L[j]["box"][0]))

    def split(s, i, j):
        """第 i、j 行（i 在上）在上下不同的格子：中間有框線，左右的框線相同"""
        t = 0.7 * min(s.h(i), s.h(j)); return s.closed(i) and s.closed(j) and s.cell[i][1] <= s.cell[j][0] + t and all(abs(a - b) <= 1.5 * t for a, b in zip(s.cell[i][2:], s.cell[j][2:]))

    def apart(s, i, j):
        """第 i、j 行之間有框線（上下或左右）"""
        t = 0.7 * min(s.h(i), s.h(j)); A, B, a, b = s.cell.get(i), s.cell.get(j), s.L[i]["box"], s.L[j]["box"]
        if not A or not B: return False
        if b[1] > (a[1] + a[3]) / 2: return A[1] is not None and B[0] is not None and A[1] <= b[1] + t and B[0] >= a[3] - t
        return b[0] > a[0] and A[3] is not None and B[2] is not None and A[3] <= b[0] + t and B[2] >= a[2] - t

    def inside(s, i, me):
        """第 i 行那一格的範圍裡，還有幾行別的字（看中心點；底線、筆畫會讓四邊差一點，所以不用 same）"""
        T, B, l, r = s.cell[i]; return sum(j not in me and l < (q["box"][0] + q["box"][2]) / 2 < r and T < (q["box"][1] + q["box"][3]) / 2 < B for j, q in enumerate(s.L))

    def rel(s, kb, vb):
        """標籤與值的關係（給驗證器）：[在同一格（沒有格子 −1）, 中間隔幾條直線, 標籤那一格還有幾行別的字（沒有格子 −1）]"""
        a, b = spans(kb, s.L), spans(vb, s.L)
        if s.M is None or not a or not b: return [-1, 0, -1]
        V, k = s.M; i, j = a[0][0], b[0][0]; h = max(6.0, min(kb[0][3] - kb[0][1], vb[0][3] - vb[0][1])); y = (vb[0][1] + vb[0][3]) / 2; K, B = [(min(q[0] for q in z), max(q[2] for q in z)) for z in (kb, vb)]; x0, x1 = (K[1], B[0]) if B[0] >= K[1] else (B[1], K[0])
        n = float(np.median([runs(V[int(np.clip((y + e * h) * k, 0, s.H - 1)), max(0, int(x0 * k)):max(0, int(x1 * k)) + 1]) for e in np.linspace(-0.25, 0.25, 5)])) if x1 > x0 else 0
        return [int(s.same(i, j)) if s.closed(i) and s.closed(j) else -1, n, s.inside(i, {q[0] for q in a}) if s.closed(i) else -1]

    def cross(s, p):
        """標籤後面有冒號、那一格裡還有別的字，值卻在直線的另一邊 → 是空的欄位抓到隔壁格子的字"""
        K = spans(p["kb"], s.L); q = s.rel(p["kb"], p["vb"]); return bool(K) and q[1] >= 1 and q[2] >= 1 and bool(re.search(r"[:：]", s.L[K[-1][0]]["text"][max(0, K[-1][2] - 1):K[-1][2] + 2]))

    def wrap(s, I):
        """這幾行是不是同一格裡折行的一段：行距、字高一致，左邊對齊或置中，上一行剩下的寬度放不下下一行的第一個詞"""
        for i, j in zip(I, I[1:]):
            a, b, h, t = s.L[i]["box"], s.L[j]["box"], s.h(i), s.L[j]["text"].strip(); l, r = s.cell[i][2:]
            if not (0.5 * h < b[1] - a[1] <= 2 * h and 0.7 < s.h(j) / h < 1.4 and t and (abs(a[0] - b[0]) < 0.8 * h or abs(a[0] + a[2] - b[0] - b[2]) < 1.2 * h)): return False
            w = re.match(r"[A-Za-z0-9\u00c0-\u024f\u0370-\u04ff'’.,-]+|.", t)[0]; free = (r - l) - (a[2] - a[0]) - 2 * min(max(a[0] - l, 0), 0.6 * h)
            if free > (b[2] - b[0]) * len(w) / len(t) + 0.3 * h: return False
        return True


def runs(v):
    return int((v[1:] & ~v[:-1]).sum()) + int(v[0]) if len(v) else 0


def cells(P, r, L, g=None, on="SKM"):
    """→ 修正後的配對"""
    lines = r["lines"]; g = g or Grid(r)
    if not any(map(g.closed, g.cell)): return P
    whole = lambda s: not lines[s[0]]["text"][:s[1]].strip() and not lines[s[0]]["text"][s[2]:].strip(); txt = lambda I: " ".join(lines[i]["text"].strip() for i in I); O = []      # noqa: E731
    for p in P:
        p = dict(p); O.append(p)
        if not p.get("kb") or not p.get("vb"): continue
        K, V = spans(p["kb"], lines), spans(p["vb"], lines)
        if "S" in on and len(V) >= 3 and all(map(whole, V)) and all(g.split(a[0], b[0]) for a, b in zip(V, V[1:])) and lines[K[-1][0]]["box"][3] < lines[V[0][0]]["box"][1] + 4:
            O.pop(); O += [{**p, "value": t, "vb": [b], "add": "S"} for t, b in {lines[q[0]]["text"].strip(): b for q, b in reversed(list(zip(V, p["vb"])))}.items()]; continue
        if "K" in on and len(K) >= 2 and all(map(whole, K)):
            G = [[K[0][0]]]; b = p["vb"][0]
            for k in K[1:]: G.append([k[0]]) if g.apart(G[-1][-1], k[0]) else G[-1].append(k[0])
            if len(G) > 1:
                gap = lambda J: min(max(b[1] - lines[j]["box"][3], 0) + max(b[0] - lines[j]["box"][2], lines[j]["box"][0] - b[2], 0) for j in J); J = min(G, key=gap); t = txt(J)      # noqa: E731
                if t[0] not in "(（[" and t.count("(") + t.count("（") == t.count(")") + t.count("）"): p.update(key=t.rstrip(":： "), kb=[lines[j]["box"] for j in J], add="K")
    if "M" not in on: return O
    S = [(spans(p["kb"], lines), spans(p["vb"], lines)) if p.get("kb") and p.get("vb") else ([], []) for p in O]; use, gone = defaultdict(set), set()
    for p, (K, V) in zip(O, S): [use[q[0]].add((c, nk(p["key"]))) for c, X in (("k", K), ("v", V)) for q in X]
    for n, (p, (K, V)) in enumerate(zip(O, S)):
        if n in gone or not V or not all(map(whole, V)) or not g.closed(V[0][0]): continue
        I, k = g.lines(V[0][0]), nk(p["key"])
        if not {v[0] for v in V} < set(I) or len(I) > 6 or not g.wrap(I) or any(use[i] - {("v", k)} or INL.search(lines[i]["text"]) or BUL.match(lines[i]["text"]) or nk(lines[i]["text"]) in L or party(lines[i]["text"]) for i in I): continue
        gone |= {m for m, (q, (_, W)) in enumerate(zip(O, S)) if m != n and nk(q["key"]) == k and W and {v[0] for v in W} <= set(I)}; p.update(value=txt(I), vb=[lines[i]["box"] for i in I], add="M")
    return [p for n, p in enumerate(O) if n not in gone]
