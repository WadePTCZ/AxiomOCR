"""Phase 40（X29，PROTOCOL15）：有框線的表格 → 程式直接從格子知道「哪一格在哪個欄名下面」（不用模型決定配對；老師的角色機率只拿來擋掉表單式的表格）。
tables(行, 格子) → [表格]：表格 = [(欄名的片段, [每一格的片段…]) …一欄一組]；片段 = (行, 起, 迄)
規則：① 同一列、底邊對齊、左右相鄰的格子，下面又有左右邊界相同的格子 → 欄名列的候選；兩層欄名自然用下面那一層（上層的格子比較寬），下層只有單位時用上層
      ② 每一欄的格子左右邊界都和欄名相同的列才算；合計列、合併的列不收；整欄只有直線、沒有橫線的，用行的高低分列
      ③ 至少 3 欄（2 欄的只收第二欄是金額、數量的）、至少 2 列、欄名像欄名；證據至少一項：有一欄大多是數字、第一欄的欄名是常見的欄名、老師認為欄名列是標籤
      ④ 老師認為第二欄以後的內容是標籤 → 表單，不收；某一列大多是標籤（一排標籤、一排值交錯的表單）→ 到這一列為止
python -I -X utf8 tab40.py check [show]    在 V1～V3 的單據上和答案比：程式標的配對精確度（門檻 90%）"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent.parent; [sys.path.insert(0, str(H / x)) for x in ("webapp", "phase33_results")]; AV = sys.argv[1:]
from post33 import xs_of  # noqa: E402  （會清掉 sys.argv）

TOTAL = re.compile(r"^(?:[總总合小共]\s*合?\s*[計计額额價价]|累計|稅[額金]?|营业税|營業稅|折扣|total|sub-?\s?total|sum|summe|gesamt|totaal|totale|razem|celkem|suma|összesen|ukupno|skupaj|spolu|toplam|i alt|yhteensä|totalt|ogółem|łącznie|итого|計$|计$)", re.I)
UNIT = re.compile(r"^[（(\[]?\s*(?:元|圓|千元|萬元|%|％|NT\$?|TWD|USD|EUR|€|\$|RMB|HK\$|人|天|日|時|小時|分|kg|公斤|公里|km|㎡|坪|年|月|次|個|支)\s*[)）\]]?$", re.I)
NUMERIC = re.compile(r"^[\s\d.,/%％$€£¥:：\-–—+()（）~～NTWDUSRMBHKEuro元圓千萬整x*×]+$"); numish = lambda t: bool(re.search(r"\d", t)) and let(t) <= 1      # noqa: E731
BLANK = re.compile(r"^(?:新[台臺]幣|NT\$?|\$|民國|[元整年月日時分:：_＿\s.()（）/-])+$"); YMD = re.compile(r"^[年月日時分\s]+$")
AMOUNT = re.compile(r"[價价費费額额]|款$|單位|数量|數量|元|稅|税|price|amount|qty|quantity|total|betrag|preis|menge|prix|montant|importo|prezzo|precio|importe|cena|kwota|cijena|prijs|bedrag|valor|pre[çt]", re.I)
FIRST = re.compile(r"^(?:項次|项次|序[號号]|編[號号]|编号|項目|项目|品[名項项]|名稱|名称|類[別别型]|类[别型]|種類|种类|方案|規格|规格|內容|内容|日期|時間|时间|[車车][種型种]|房型|地[點点區区]|料[號号]|型[號号]|商品|產品|产品|服務|服务|科目|摘要|no\.?|#|item|description|date|pos\.?|nr\.?|lp\.?|name|bezeichnung|artikel|d[ée]signation|descrizione|descripci[oó]n|opis|popis|nazwa|naziv)", re.I)
ALNUM = re.compile(r"[^\W_]"); BOX = re.compile(r"^\s*[□☐❑❏◻▢]")
shape = lambda t: re.sub(r"(.)\1+", r"\1", re.sub(r"\d", "9", re.sub(r"[A-Za-zÀ-ž]", "a", re.sub(r"[\u2e80-\u9fff]", "漢", re.sub(r"\s", "", t)))))      # noqa: E731  AB04636 → a9
let = lambda t: len(re.findall(r"[^\W\d_]", t))                                                                              # noqa: E731


def headlike(t):
    n = sum(2 if ord(c) > 0x2E7F else 1 for c in t); return 1 <= n <= 44 and (let(t) >= 1 or t.strip() in ("#", "№")) and not NUMERIC.match(t) and not re.search(r"[。；;？?！!]|[:：]\s*\S|\d{4}[-/.年]\d{1,2}|^\d+[.、)]\s*\S|@|www\.|https?:", t)


def keep(t, xs, own, A):
    """框比字寬（蓋到印章、格線）的時候，頭尾一個字會掉進隔壁格（金額 → 額、Preis → reis）：中間沒有空白、伸進去不到一個字寬 → 還給同一段的其他字"""
    I = [k for k in range(len(t)) if not t[k].isspace()]
    for e, m in ((I[0], I[0] + 1), (I[-1], I[-1] - 1)) if len(I) > 1 else ():
        if not t[m].isspace() and own[e] != own[m] >= 0 and (A[own[m], 0] - xs[e] if e < m else xs[e + 1] - A[own[m], 2]) < xs[e + 1] - xs[e]: own[e] = own[m]


def pieces(lines, cells):
    """每一行切給各個格子 → {格子: [(行, 起, 迄)…]}；切點跟著字的位置，靠近空白就切在空白"""
    A = np.array(cells, float); area = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]); O = defaultdict(list)
    for i, l in enumerate(lines):
        t, (x0, y0, x1, y1) = l["text"], l["box"]; h = max(4.0, y1 - y0); cy = (y0 + y1) / 2; I = np.flatnonzero((A[:, 1] - 1 <= cy) & (cy <= A[:, 3] + 1) & (np.minimum(A[:, 2], x1) - np.maximum(A[:, 0], x0) > 0.25 * h))
        if not len(I) or not t.strip(): continue
        xs = np.array(xs_of(t, l["box"]), float); mid = (xs[:-1] + xs[1:]) / 2; own = np.full(len(t), -1)
        for j in sorted(I, key=lambda j: -area[j]): own[(mid >= A[j, 0]) & (mid <= A[j, 2])] = j                              # 小格子蓋過大格子
        keep(t, xs, own, A); a = 0
        while a < len(t):
            b = a
            while b < len(t) and own[b] == own[a]: b += 1
            if b < len(t) and not t[b - 1].isspace() and not t[b].isspace():                                                  # 切在字中間 → 附近兩個字內有空白就移過去
                s = [k for k in (b - 1, b - 2, b + 1, b + 2) if 0 < k < len(t) and t[k].isspace()]
                if s: own[a:s[0]] = own[a]; own[s[0]:max(b, s[0])] = own[min(b, len(t) - 1)]; b = s[0]
            p, q = a, b
            while p < q and t[p].isspace(): p += 1
            while q > p and t[q - 1].isspace(): q -= 1
            if own[a] >= 0 and q > p: O[int(own[a])].append((i, p, q))
            a = max(b, a + 1)
    for j, v in O.items():                                 # 同一格裡：由上到下、同一排由左到右
        mid = lambda s: (lines[s[0]]["box"][1] + lines[s[0]]["box"][3]) / 2; v.sort(key=mid); G = []                             # noqa: E731
        for s in v:
            if G and mid(s) - mid(G[-1][0]) < 0.5 * (lines[s[0]]["box"][3] - lines[s[0]]["box"][1]): G[-1].append(s)
            else: G.append([s])
        O[j] = [s for g in G for s in sorted(g, key=lambda s: (lines[s[0]]["box"][0], s[1]))]
    return O


def tables(lines, cells, role=None):
    """role(行, 起, 迄) → 老師的角色機率 [其他, 標題, 標籤, 值]（沒有就不擋）"""
    if len(cells) < 6 or not lines: return []
    h = float(np.median([l["box"][3] - l["box"][1] for l in lines])); t = max(4.0, 0.4 * h); C = [tuple(map(float, c[:4])) for c in cells]; P = pieces(lines, C); txt = lambda S: " ".join(lines[i]["text"][a:b] for i, a, b in S).strip()      # noqa: E731
    X = np.array(C); same = lambda i: np.flatnonzero((np.abs(X[:, 0] - X[i, 0]) <= t) & (np.abs(X[:, 2] - X[i, 2]) <= t) & (X[:, 1] >= X[i, 3] - t))      # noqa: E731  這一格下面、左右邊界相同的格子
    below = {i: sorted(same(i), key=lambda j: X[j, 1]) for i in range(len(C))}; has = [i for i in range(len(C)) if below[i] and abs(X[below[i][0], 1] - X[i, 3]) <= 2 * t]; T, used = [], set()
    for y in sorted({round(X[i, 3]) for i in has}):
        row = sorted((i for i in has if abs(X[i, 3] - y) <= t and i not in used), key=lambda i: X[i, 0]); G = []
        for i in row:                                      # 左右相鄰的接成一列
            if G and abs(X[i, 0] - X[G[-1][-1], 2]) <= 2 * t: G[-1].append(i)
            else: G.append([i])
        for g in G:
            hd = [txt(P.get(i, [])) for i in g]
            if len(g) < 2 or sum(map(bool, hd)) < max(2, len(g) - 1) or not all(headlike(x) for x in hd if x): continue
            if sum(len(re.sub(r"\s", "", x)) == 1 and x.strip() not in "#№" for x in hd) > len(g) / 2: continue                     # 直排的字
            col, bad, Y = [[] for _ in g], 0, []; last = X[g[0], 3]
            for r in sorted({X[j, 1] for i in g for j in below[i]}):
                if not Y or r - Y[-1] > t: Y.append(r)     # 差不多高的算同一列
            got = set()
            for r in Y:                                    # 一列一列往下：每一欄都要有邊界相同的格子（可以是跨好幾列的）
                c = [next((j for j in below[i] if abs(X[j, 1] - r) <= t), None) for i in g]; cov = np.mean([any(X[j, 1] <= r + t and X[j, 3] >= r + t for j in below[i]) for i in g])
                if r > last + 3.5 * h + t: break
                bad = 0 if cov >= 0.75 else bad + 1
                if bad > 2: break
                last = max([last] + [X[j, 3] for i in g for j in below[i] if abs(X[j, 1] - r) <= t]); c = [j if j not in got and j not in used else None for j in c]
                if cov >= 0.75 and any(j is not None for j in c): [col[k].append((r, j)) for k, j in enumerate(c) if j is not None]; got |= set(c)
            R = defaultdict(dict)
            for k, q in enumerate(col):
                for r, j in q: R[r][k] = P.get(j, [])
            B = []                                         # [(欄 → 片段)…]
            for r, c in sorted(R.items()):
                e = min((X[j, 3] for q in col for a, j in q if a == r), default=r)      # 這一列的高度裡有「合計、小計」→ 整列留給老師
                if any(TOTAL.match(re.sub(r"\s", "", l["text"])) for l in lines if r - 1 <= (l["box"][1] + l["box"][3]) / 2 <= e + 1 and l["box"][2] > X[g[0], 0] - t and l["box"][0] < X[g[-1], 2] + t): B.append(None); continue
                m = {k: sorted({round((lines[i]["box"][1] + lines[i]["box"][3]) / 2) for i, *_ in v}) for k, v in c.items() if v}
                if sum(len(v) > 1 for v in m.values()) >= 2:                                                                    # 好幾欄都有好幾行 → 沒有橫線的列：用高低分
                    ys = []
                    for z in sorted(z for v in m.values() for z in v):
                        if not ys or z - ys[-1][-1] > 0.6 * h: ys.append([z])
                        else: ys[-1].append(z)
                    sub = [{k: [s for s in v if ys_[0] - 1 <= (lines[s[0]]["box"][1] + lines[s[0]]["box"][3]) / 2 <= ys_[-1] + 1] for k, v in c.items()} for ys_ in ys]
                    full = max(2, 0.7 * sum(map(bool, c.values())))
                    if np.mean([sum(map(bool, s.values())) >= full for s in sub]) >= 0.8: B += sub
                    elif any(sum(numish(txt(s[k])) for s in sub if s[k]) >= 2 for k in c): B.append(None)              # 數字欄有好幾行、又對不齊 → 不收
                    else: B.append(c)                      # 折行 → 一格一個值
                else: B.append(c)
            if role:                                       # 一排標籤、一排值交錯的表單 → 到下一排標籤為止
                key = lambda S: float(np.mean([role(*s)[1] + role(*s)[2] for s in S]))                                          # noqa: E731
                for n, b in enumerate(B):
                    q = [key(b[k]) for k in b if k and b[k]] if b else []
                    if q and np.mean(np.array(q) >= 0.5) > 0.5:      # 後面的格子還給下一張表
                        r = min((a for k in b for a, j in col[k] if set(b[k]) & set(P.get(j, []))), default=last); col = [[(a, j) for a, j in x if a < r] for x in col]; B = B[:n]; break
            B = [{k: v if ALNUM.search(txt(v)) and not BOX.match(txt(v)) and not BLANK.match(txt(v)) else [] for k, v in b.items()} if b else b for b in B]      # 只有符號、沒有勾選的方框 → 當成空的
            B = [b if b and not TOTAL.match(next((re.sub(r"\s", "", txt(b[k])) for k in sorted(b) if b[k]), "")) else None for b in B]; ok = [b for b in B if b and any(b.values())]
            if sum(sum(map(bool, b.values())) >= 2 for b in ok) < 2: continue
            if any(re.search(r"\d", x) and np.mean([shape(txt(b[k])) == shape(x) for b in ok if b.get(k)] or [0]) >= 0.4 for k, x in enumerate(hd)): continue      # 欄名和內容長得一樣 → 是一列資料
            num = [np.mean([bool(NUMERIC.match(txt(b[k]))) for b in ok if b.get(k)] or [0]) for k in range(len(g))]
            if len(g) == 2 and (num[1] < 0.6 or not AMOUNT.search(re.sub(r"\s", "", hd[1])) or role and key(P[g[1]]) < 0.5): continue
            if sum(bool(YMD.match(x)) for x in hd if x) > sum(map(bool, hd)) / 2: continue                                       # 年｜月｜日
            for b in ok:                                   # 數字欄裡混著中文和數字的格子（文字層裡被蓋住的字）→ 不收
                for k in b:
                    if num[k] >= 0.8 and b[k] and re.search(r"\d", txt(b[k])) and not NUMERIC.match(txt(b[k])): b[k] = []
            if not (max(num[1:]) >= 0.6 or FIRST.match(hd[0].strip()) or role and np.mean([key(P[i]) for i in g if P.get(i)]) >= 0.5): continue
            if role and any(np.mean([key(x[k]) for x in ok if x.get(k)] or [0]) >= 0.4 for k in range(1, len(g))): continue
            q = []
            for k, i in enumerate(g):
                S = [] if YMD.match(hd[k]) else P.get(i, [])
                if S and UNIT.match(txt(S)):               # 下層只有單位 → 用上層
                    up = [j for j in range(len(C)) if abs(X[j, 3] - X[i, 1]) <= 2 * t and X[j, 0] <= X[i, 0] + t and X[j, 2] >= X[i, 2] - t and P.get(j) and headlike(txt(P[j]))]; S = P[up[0]] if up else S
                q.append((S, [b[k] for b in ok if b.get(k)]))
            T.append(q); used |= set(g) | {j for c in col for _, j in c}
    return T


def pairs(lines, T):
    s = lambda S: " ".join(lines[i]["text"][a:b] for i, a, b in S)                                                             # noqa: E731
    return [(s(k), s(v)) for q in T for k, V in q if k for v in V]


def put(P, lines, T):
    """X31：P = 系統最後的配對（kb、vb 是框）→ 表格裡的格子改用程式的配對"""
    from block34 import spans
    cell, G = defaultdict(list), []
    for q in T:
        for K, V in q:
            for B in V if K else ():
                for i, a, b in B: cell[i].append((a, b, len(G)))
                G.append((K, B))
    hit = lambda S: {n for i, a, b in S for x, y, n in cell.get(i, ()) if min(b, y) - max(a, x) > 0.3 * min(b - a, y - x)}      # noqa: E731
    O, keep = [], set()
    for p in P:
        k, v = (hit(spans(p[z], lines)) if p.get(z) else set() for z in ("kb", "vb"))
        if v and k & v: keep |= k & v; O.append(p)         # 標籤和值在同一格裡 → 這一格留給系統
        elif not v: O.append(p)
    box = lambda S: [[float(xs_of(lines[i]["text"], lines[i]["box"])[a]), lines[i]["box"][1], float(xs_of(lines[i]["text"], lines[i]["box"])[b]), lines[i]["box"][3]] for i, a, b in S]; s = lambda S: " ".join(lines[i]["text"][a:b] for i, a, b in S)      # noqa: E731
    return O + [{"key": re.sub(r"[\s:：]+$", "", s(K)), "value": s(B), "kb": box(K), "vb": box(B), "page": P[0].get("page", 0) if P else 0, "p": 0.5, "q": 0.5, "add": "T"} for n, (K, B) in enumerate(G) if n not in keep]


def sure(T, conf, t=0.9):
    """conf = 每一行讀字的把握（1 − rely33.unsure；文字層的頁沒有 → 1）。表格裡的字讀得不準 → 不用程式的配對，留給驗證器"""
    return [q for q in T if np.median([conf[i] for _, V in q for S in V for i, *_ in S] or [0]) >= t]


def cells_of(im):
    from layout import detect_cells_all
    return detect_cells_all(im)


def roles(o):
    """老師的預測（enc34 的 raw：segs、role）→ role(行, 起, 迄)：依重疊的字數平均"""
    by = defaultdict(list); rp = o["role"].float().numpy()
    for i, (l, a, b) in enumerate(o["segs"]): by[l].append((a, b, rp[i]))
    def f(l, a, b):
        w = [(min(b, y) - max(a, x), p) for x, y, p in by.get(l, ()) if min(b, y) > max(a, x)]; return sum(m * p for m, p in w) / sum(m for m, _ in w) if w else np.array([1.0, 0, 0, 0])
    return f


def check(show=""):
    import cv2
    import torch
    [sys.path.insert(0, str(H / f"phase{p}_results")) for p in (38, 39, 40)]
    for n in ("dev", "v3"): RAW.update({k.split("|", 1)[1]: o for k, o in torch.load(H / f"phase38_results/w/p/MB0/{n}.pt", weights_only=False).items()})
    import own40 as O
    from metric33 import nk, nv
    from pair40 import GD
    N, per = Counter(), []; ov = lambda A, B: sum(max(0, min(b, y) - max(a, x)) for i, a, b in A for j, x, y in B if i == j) / max(1, max(sum(b - a for _, a, b in A), sum(b - a for _, a, b in B)))      # noqa: E731  兩組片段重疊的比例
    for n in ("v1tw", "v1intl", "v2tw", "v2intl", "v3tw", "v3intl"):
        for r in map(json.loads, open(O.O / f"{n}.jsonl", encoding="utf-8")):
            f = r.get("image"); d = O.key(r["doc"]); g = GD.get(d)
            if not f or not Path(f).exists() or not g: continue
            im = cv2.imdecode(np.fromfile(f, np.uint8), 1); k = r["W"] / im.shape[1]; c = [[v * k for v in x[:4]] for x in cells_of(im)]; T = tables(r["lines"], c, roles(RAW[r["id"]]) if r["id"] in RAW else None); N["沒有老師的頁"] += r["id"] not in RAW
            S = defaultdict(list); s = lambda Q: " ".join(r["lines"][i]["text"][a:b] for i, a, b in Q)                          # noqa: E731
            for i, a, b, _, _, e in r["spans"]: S[e].append((i, a, b))
            for K, B in ((K, B) for q in T for K, V in q if K for B in V):      # 和已經對齊到行上的答案比位置（不受讀錯字影響）
                G = [(S[p], S[v]) for p, v in r["links"] if p in S and v in S]; v = [p for p, v in G if ov(B, v) >= 0.7]; part = any(ov(B, z) > 0.05 for _, z in G)
                t = "對" if any(ov(K, p) >= 0.7 for p in v) or (nk(s(K)), nv(s(B))) in set(g["gt"]) else "標籤錯" if v else "值長短不同" if part else "不計分" if nk(s(K)) in g["skip"] else "答案沒列"; N[t] += 1; per.append((d, t, s(K), s(B)))
    D = defaultdict(Counter); [D[d].update([t]) for d, t, *_ in per]; ok = N["對"]; al = ok + N["標籤錯"] + N["值長短不同"] + N["答案沒列"]; print("程式標的配對", dict(N), f"精確度 {100 * ok / max(1, al):.1f}%", len(D), "份")
    for d, c in sorted(D.items(), key=lambda x: -(sum(x[1].values()) - x[1]["對"]))[:18]: print("  ", d[:16], dict(c))
    if show: [print("   ", d[:14], t, a, "→", b[:40]) for d, t, a, b in per if d.startswith(tuple(show.split(","))) and t != "對"]


RAW = {}
if __name__ == "__main__" and AV[:1] == ["check"]: check(*AV[1:])
