"""Phase 33（294）：驗證器。每個小型編碼器各自解碼、再加上平均的模型用不同切分門檻的解碼 → 候選配對；學「這一組對不對」→ 挑出互不衝突的一組輸出。
特徵（每個候選一列）：哪些來源也這樣說、連結機率、辨識把握與長度（rely33）、標籤／值的邊界有沒有切在字的中間、和同一位置其他候選的競爭、標籤與值的相對位置、空白表格的印刷字。
不用「數量」類的特徵（頁面幾行、同一個標籤幾個值、國內／國外…）：換到沒看過的單據種類時會失準（A4 長表格的對的配對被刪掉）；拿掉後一般交叉驗證不變、只用國內練測國外 70.6 → 71.5。
模型：梯度提升樹（小、強正則）。門檻：F1 最大的理論門檻約等於 F1／2（0.39）；換領域時分數會偏低 → 固定 0.3（留一種類、國內外互換都接近最好）。只用開發資料的答案（V1＋V2，兩輪驗收用過的照片），依文件交叉驗證。
python -I verify34.py cand --out <快取.pkl> --src 名稱=<raw.pt> …            候選與特徵（第一個來源 = 目前的主系統）
      --a4 <工作夾> --a4pc <切分機率> --a4src 名稱=<raw.pt> …              加上 A4 頁（a4set34.py；標準 = 老師的完整輸出 <工作夾的上一層>/ref.json）：只給 fit 練，不進交叉驗證的分數
python -I verify34.py cv --data <快取.pkl> [--seeds 3]                       交叉驗證：主系統、驗證器
python -I verify34.py fit --data <快取.pkl> --out <模型.pkl>                  用全部開發資料練最後的驗證器
python -I verify34.py apply --model <模型.pkl> --work <工作夾> --ds tw|intl --pc <nb34 的切分機率.pt> --src 名稱=<raw.pt> … --out <配對.json>
    工作夾 = sys34.sh 的輸出（pages.jsonl、pages_f.jsonl、ctc/）；來源的名稱與順序要和練的時候相同。輸出：{頁 id: [{key, value, kb, vb, page, p, q}]}（q = 正確的機率，只留 q ≥ 0.3）
    --more <檔.json>：另外輸出沒選上的候選（q ≥ 0.15，太低或和選上的衝突），給確認頁列成「可能漏掉的」。第三輪量過：每頁多 5.4 列、補得回漏掉的 12%
    <模型.pkl> 裡有 "out" = "TI"（Phase 40 練的）→ 候選多了「多接一段、少接一段」的變體；輸出端不用 cells，改成有框線的表格（tab40）與項次欄（index40）直接用程式的配對"""
import argparse
import json
import os
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]
import numpy as np                                        # noqa: E402
from accept33 import doc, score                           # noqa: E402
from block34 import repair, spans                         # noqa: E402
from box34 import tidy                                    # noqa: E402
from grid34 import Grid, cells                            # noqa: E402
from party34 import join, joincells                       # noqa: E402
from lexfix33 import load_probs                           # noqa: E402
from metric33 import nk, nv                               # noqa: E402
from post33 import decode, labels, wide, xs_of            # noqa: E402
from rely33 import feats, lg                              # noqa: E402

SETS = (("V1", "tw", "D:/p33/r2/v1tw", "pages_f3f.jsonl"), ("V1", "intl", "D:/p33/r2/v1intl", "pages_f3g.jsonl"), ("V2", "tw", "D:/p33/V2/tw", "pages_f.jsonl"), ("V2", "intl", "D:/p33/V2/intl", "pages_f.jsonl"))
CELLS = os.environ.get("CELLS", "SKM")                    # grid34.cells 開哪幾部分；空字串 = 不用（Phase 40 的實驗）
FORM = re.compile(r"縣市|鄉鎮|市區|路街|段巷|巷弄|弄號|號樓|樓室|[億仟千佰百拾十萬元]{4,}|年月日|註記|用途區分")      # 空白表格先印好的字


def hull(B):
    return [min(b[0] for b in B), min(b[1] for b in B), max(b[2] for b in B), max(b[3] for b in B)]


def cover(A, B):
    """兩組框的重疊面積 ÷ 較小的一組、÷ 聯集"""
    area = lambda b: max(0, b[2] - b[0]) * max(0, b[3] - b[1])                                    # noqa: E731
    x = sum(area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])]) for a in A for b in B); p, q = sum(map(area, A)), sum(map(area, B))
    return x / max(1e-6, min(p, q)), x / max(1e-6, p + q - x)


def kind(c):
    return 1 if c.isdigit() else 2 if wide(c) else 3 if c.isalpha() else 0


def split_word(t, B, lines):
    """文字 t（框 B）的前、後有沒有緊接著同一類的字（切在字的中間）"""
    t, res = re.sub(r"\s", "", t), []
    for b, pre in ((B[0], True), (B[-1], False)):
        l = max(lines, key=lambda q: cover([b], [q["box"]])[0] * (q["box"][3] > b[1]), default=None); s = l["text"] if l else ""
        xs = np.linspace(l["box"][0], l["box"][2], len(s) + 1) if s else [0]
        if pre: i = int(np.argmin(np.abs(np.array(xs[:-1]) - b[0]))) if s else 0; J = [j for j in range(max(0, i - 2), min(len(s), i + 3)) if t and s[j] == t[0]]; j = min(J, key=lambda j: abs(j - i)) if J else 0; res.append(bool(J and j > 0 and kind(s[j - 1]) == kind(s[j]) != 0))
        else: i = int(np.argmin(np.abs(np.array(xs[1:]) - b[2]))) if s else 0; J = [j for j in range(max(0, i - 2), min(len(s), i + 3)) if t and s[j] == t[-1]]; j = min(J, key=lambda j: abs(j - i)) if J else len(s) - 1; res.append(bool(J and j < len(s) - 1 and kind(s[j + 1]) == kind(s[j]) != 0))
    return res


def inner(c, r, o, pc):
    """一個候選在模型 o 的機率表裡長什麼樣：段的角色、連結與第二名的差距、有沒有別的值更想要這個標籤、上下行合併、欄位類型一致、邊界與內部的切分機率"""
    segs, N, L = o["segs"], len(o["segs"]), r["lines"]; SK, SV = spans(c["kb"], L), spans(c["vb"], L)
    seg = lambda S: sorted({i for l, a, b in S for i, (m, p, q) in enumerate(segs) if m == l and min(b, q) - max(a, p) > 0.5 * (q - p)})                      # noqa: E731
    K, V = seg(SK), seg(SV); ro, lk, pv, fi = (np.asarray(o[x], np.float32) for x in ("role", "link", "prev", "field")); X = []
    X += [min(ro[i, 2] for i in K) if K else -1, min(ro[i, 3] for i in V) if V else -1, len(K), len(V)]
    if K and V:
        s = lk[V].mean(0); a = float(s[K].sum()); z = s[:N].copy(); z[K] = 0; q = lk[:, K].sum(1); q[V] = 0; q[K] = 0
        X += [a, a - float(z.max()), float(s[N]), float(q.max()), float(fi[K].mean(0) @ fi[V].mean(0)), float(fi[K].mean(0).max()), float(fi[V].mean(0).max()), int(fi[K].mean(0).argmax() == fi[V].mean(0).argmax())]
        for G in (K, V):
            w = pv[:, G].copy(); w[G] = 0; X += [float(w.max()), float(pv[G[0], :N].max()), min([float(pv[j, G].max()) for j in G[1:]], default=1.0)]
    else: X += [0.0] * 14
    for S in (SK, SV):
        e = [pc.get((l, a), 1.0) for l, a, _ in S if L[l]["text"][:a].strip()] + [pc.get((l, b), 1.0) for l, _, b in S if L[l]["text"][b:].strip()]; m = [p for l, a, b in S for (x, y), p in pc.items() if x == l and a < y < b]
        X += [min(e, default=1.0), max(m, default=0.0)]
    return X


def script(t):
    """1 = 有中日韓文字、2 = 有三個以上的拉丁字母、3 = 兩種都有"""
    return any(map(wide, t)) + 2 * (sum(c.isalpha() and not wide(c) for c in t) >= 3)


def rest(a, b):
    """b 比 a 多出來的部分（a 在 b 的開頭、結尾或中間）；不包含 → None"""
    return b.replace(a, "", 1) if a and a != b and a in b else None


def rivals(k, v, same, riv, C, L):
    """同一個位置的其他候選長什麼樣：標籤多了另一種文字的翻譯、多了別的字、是字典標籤；值多了日期或時間"""
    kj, vj = [nk(C[j]["key"]) for j in riv], [nv(C[j]["value"]) for j in same]; tr = lambda a, b: (x := rest(a, b)) is not None and script(x) in (1, 2) and script(a) in (1, 2) and script(x) != script(a)      # noqa: E731
    dt = lambda a, b: (x := rest(a, b)) is not None and bool(re.fullmatch(r"[\d:：/.\-年月日時分秒~～]+", x)) and any(c in x for c in ":：/.-年月時") and any(c.isdigit() for c in a)                                       # noqa: E731
    return [script(k), any(tr(k, x) for x in kj), any(tr(x, k) for x in kj), any(rest(k, x) is not None for x in kj), any(rest(x, k) is not None for x in kj), any(x != k and x in L for x in kj), any(dt(v, x) for x in vj), any(dt(x, v) for x in vj)]


def stage(P, r, L, c=None):
    """輸出端：同一個值被拆開的接起來、有框線的格子、買賣方區塊、品項表的續行、整理（party34.py、grid34.py、block34.py、box34.py）→ 最後的配對"""
    g = r["grid"]; O = joincells(repair(cells(join(P), r, L, g, CELLS if c is None else c), r["lines"], L, g=g), r["lines"]); return [{**p, "key": k, "value": v} for p in O for k, v in [tidy(p["key"], p["value"])] if v]


def truth(C, gt, r, L):
    """候選對不對：和標準答案一樣；或它是答案的一部分（整行），而且輸出端會把它接成完整的答案"""
    key = [(nk(c["key"]), nv(c["value"])) for c in C]; y = np.array([k in gt for k in key], bool); full = [all(not r["lines"][l]["text"][b:].strip() for l, _, b in spans(c["vb"], r["lines"])) for c in C]; hit = {k for k, t in zip(key, y) if t}; ok = [i for i in range(len(C)) if y[i]]
    for k, v in gt - hit:
        S = [i for i, (a, b) in enumerate(key) if a == k and b and b != v and b in v and full[i] and not y[i]]
        if S and (k, v) in {(nk(p["key"]), nv(p["value"])) for p in stage([C[i] for i in sorted(ok + S)], r, L)}: y[S] = True
    return y


def variants(C, r, o, tau=0.05):
    """每個候選的值、標籤各做四種變體：拿掉最後一段、拿掉第一段、後面接上最可能的下一段、前面接上最可能的上一段（o = 平均後的機率；接行機率 ≥ tau）。文字、框照段落重組，p = 原本的 p × 接行的機率"""
    L, segs, N = r["lines"], o["segs"], len(o["segs"]); pv = np.asarray(o["prev"], np.float32); R, have = [], {(nk(c["key"]), nv(c["value"])) for c in C}
    seg = lambda S: sorted({i for l, a, b in S for i, (m, p, q) in enumerate(segs) if m == l and min(b, q) - max(a, p) > 0.5 * (q - p)})      # noqa: E731
    txt = lambda G: " ".join(L[segs[i][0]]["text"][segs[i][1]:segs[i][2]].strip() for i in G)                                                  # noqa: E731

    def box(i):
        l, a, b = segs[i]; x0, y0, x1, y1 = L[l]["box"]; n = max(1, len(L[l]["text"])); return [x0 + (x1 - x0) * a / n, y0, x0 + (x1 - x0) * b / n, y1]
    for c in C:
        K, B = seg(spans(c["kb"], L)), seg(spans(c["vb"], L))
        if not K or not B or nk(txt(K)) != nk(c["key"]) or nv(txt(B)) != nv(c["value"]): continue           # 規則改過文字的候選不做變體
        for G, isv in ((B, True), (K, False)):
            W = []; used = set(K) | set(B)
            if len(G) >= 2: W += [(G[:-1], 1 - float(pv[G[-1], G].max())), (G[1:], 1 - float(pv[G[1], G].max()))]
            q = pv[:, G[-1]].copy(); q[list(used)] = 0; j = int(q.argmax()); p = pv[G[0], :N].copy(); p[list(used)] = 0; i = int(p.argmax())
            if q[j] >= tau: W.append((G + [j], float(q[j])))
            if p[i] >= tau: W.append(([i] + G, float(p[i])))
            for S, w in W:
                k, v = (c["key"], txt(S)) if isv else (txt(S), c["value"]); t = (nk(k), nv(v))
                if not t[0] or not t[1] or t in have: continue
                have.add(t); b = [box(x) for x in S]; R.append({"key": k, "value": v, "kb": c["kb"] if isv else b, "vb": b if isv else c["vb"], "page": c["page"], "p": round(c["p"] * w, 4)})
    return R


def page(r, orig, probs, raws, L, tw, pc, var=False):
    """raws = [(名稱, raw)]；→ (候選, 特徵)；順便把這一頁的框線放進 r["grid"]。var：變體也當候選，算成另一個來源"""
    g = r["grid"] = Grid(r)
    G = list(dict.fromkeys(n.split("#")[0] for n, _ in raws)); C, m = {}, [sum(x.split("#")[0] == g for x, _ in raws) for g in G]           # 名稱#k = 同一個來源的第 k 個視角 → 平均成一欄
    for n, o in raws:
        s, w = G.index(n.split("#")[0]), {}
        for p in decode(r, o, L=L):
            c = C.setdefault((nk(p["key"]), nv(p["value"])), {**p, "src": [0.0] * len(G)}); w[id(c)] = (c, max(w.get(id(c), (c, 0.0))[1], p["p"]))
        for c, x in w.values():
            c["src"][s] += x / m[s]
    if var:
        X = variants([c for c in C.values() if not g.cross(c)], r, raws[0][1]); G.append("var"); [c["src"].append(0.0) for c in C.values()]
        for p in X:
            C.setdefault((nk(p["key"]), nv(p["value"])), {**p, "src": [0.0] * len(G)})["src"][-1] = p["p"]
    C = [c for c in C.values() if not g.cross(c)]
    if not C:
        return [], np.zeros((0, 1))
    base = feats(orig, probs, C, L, tw); X = []; V = [cover(a["vb"], b["vb"]) for a in C for b in C]; Kc = [cover(a["kb"], b["kb"]) for a in C for b in C]; m = len(C); vote = [sum(x > 0 for x in c["src"]) for c in C]
    for i, c in enumerate(C):
        s, k, v = c["src"], nk(c["key"]), nv(c["value"]); K, B = hull(c["kb"]), hull(c["vb"]); h = max(1.0, min(c["kb"][0][3] - c["kb"][0][1], c["vb"][0][3] - c["vb"][0][1]))
        riv = [j for j in range(m) if j != i and V[i * m + j][0] >= 0.5]; same = [j for j in riv if Kc[i * m + j][0] >= 0.5]; other = [j for j in riv if Kc[i * m + j][0] < 0.5]
        X.append([*[x > 0 for x in s], *s, vote[i], max(s), *np.delete(base[i], [9, 12, 13]), *split_word(c["key"], c["kb"], r["lines"]), *split_word(c["value"], c["vb"], r["lines"]),
                  max([vote[j] for j in same], default=0), max([vote[j] for j in other], default=0), len(same), len(other), any(k in nk(C[j]["key"]) and k != nk(C[j]["key"]) for j in same), any(nk(C[j]["key"]) in k and k != nk(C[j]["key"]) for j in same),
                  any(v in nv(C[j]["value"]) and v != nv(C[j]["value"]) for j in riv), any(nv(C[j]["value"]) in v and v != nv(C[j]["value"]) for j in riv),
                  np.clip((B[0] - K[2]) / h, -30, 30), np.clip((B[1] - K[3]) / h, -30, 30), np.clip((B[0] - K[0]) / h, -30, 30), min(B[3], K[3]) - max(B[1], K[1]) > 0.4 * h, (min(B[2], K[2]) - max(B[0], K[0])) / max(1.0, min(B[2] - B[0], K[2] - K[0])),
                  len(FORM.findall(v)), len(k) == 1, sum(map(str.isdigit, k)) / max(1, len(k)), sum(map(str.isdigit, v)) / max(1, len(v)), not re.match(r"[\w(（$€£¥#\-+*]", v), not re.match(r"\w", k),
                  *inner(c, r, raws[0][1], pc), *rivals(k, v, same, riv, C, L), *g.rel(c["kb"], c["vb"])])
    g.M = None; return C, np.array(X, float)


def rules(P, r, o, probs):
    """Phase 40 的輸出規則：T 有框線的表格（影像 → 格子；o = 平均後的機率，角色機率擋掉表單；讀字把握太低的表格不用）、I 項次欄 → 都用程式的配對，可靠度 0.9（開發資料上 94.7%、100% 對）"""
    import cv2
    import index40
    import tab40 as T
    from rely33 import unsure
    L, im = r["lines"], cv2.imdecode(np.fromfile(r["image"], np.uint8), 1); s = r["W"] / im.shape[1]; conf = [1 - unsure(p) if len(p) else 0.5 for _, p in probs]
    t = T.sure(T.tables(L, [[v * s for v in c[:4]] for c in T.cells_of(im)], T.roles(o)), conf + [0.5] * len(L)); N = T.put(P, L, t) if t else P
    P = index40.index([{**p, "key": k, "value": v} for p in N for k, v in [tidy(p["key"], p["value"])] if v], L); return [{**p, "p": 0.9, "q": 0.9} if p.get("add") in ("T", "I") else p for p in P]


def pick(C, q, t=0.3):
    """分數由高到低；值的位置和已經選的幾乎相同（或同一個標籤、值重疊）→ 不選"""
    S = []
    for i in np.argsort(-q):
        if q[i] < t:
            break
        if not any((x := cover(C[i]["vb"], C[j]["vb"]))[1] >= 0.7 or x[0] >= 0.5 and cover(C[i]["kb"], C[j]["kb"])[0] >= 0.5 for j in S):
            S.append(i)
    return S


def a4(a, L, names):
    """A4 頁的候選與特徵；標準答案 = 老師在 PDF 原文字上的完整輸出（不是人工答案）"""
    import torch
    w = Path(a.a4); G = json.loads((w.parent / "ref.json").read_text(encoding="utf-8")); PC, D = torch.load(a.a4pc, weights_only=False), []; R = [(n, torch.load(f, weights_only=False)) for n, f in (s.split("=", 1) for s in a.a4src)]; assert [n for n, _ in R] == names
    O = {(r := json.loads(l))["id"]: r for l in open(w / "pages.jsonl", encoding="utf-8")}
    for r in map(json.loads, open(w / "pages_f.jsonl", encoding="utf-8")):
        i = next((x for x in G if r["id"].startswith(x)), None); k = f"{r['ds']}|{r['id']}"
        if i is None or not G[i]:
            continue
        g = doc([{"key": x, "value": y} for x, y in G[i]], r["lines"])
        if len(g["miss"]) > 0.5 * len(g["gt"]):
            continue                                        # 讀不到的標籤、值加起來超過組數的一半（字型把小寫畫成大寫、文字層和圖不同、整頁糊掉）→ 參考答案不可靠
        C, X = page(r, O[r["id"]], load_probs(w / "ctc", r["id"]), [(n, x[k]) for n, x in R], L, False, PC[k]); gt = set(g["gt"])
        D.append({"set": "A4", "s": "intl", "doc": i, "g": g, "C": C, "X": X, "r": {k: r[k] for k in ("lines", "grid")}, "y": truth(C, gt, r, L), "skip": np.array([nk(c["key"]) in g["skip"] and (nk(c["key"]), nv(c["value"])) not in gt for c in C], bool)})
    print(f"A4 {len(D)} 頁、參考答案 {sum(len(d['g']['gt']) for d in D)}；候選 {sum(len(d['C']) for d in D)} 組、其中對的 {sum(int(d['y'].sum()) for d in D)}"); return D


def cand(a):
    import torch
    PC = defaultdict(dict) if a.pc == "none" else torch.load(a.pc, weights_only=False); L, D, src = labels(), [], [s.split("=", 1) for s in a.src]; R = [(n, torch.load(f, weights_only=False)) for n, f in src]
    for v, s, w, pg in SETS:
        G = json.loads(Path(f"D:/p33/{'V' if v == 'V1' else v}/{s}.gt.json").read_text(encoding="utf-8"))["docs"]; O = {json.loads(l)["id"]: json.loads(l) for l in open(f"{w}/pages.jsonl", encoding="utf-8")}
        for l in open(f"{w}/{pg}", encoding="utf-8"):
            r = json.loads(l); d = re.sub(r"#p\d+$", "", r["doc"]); d = next((x for x in (d, d.split("_", 1)[-1]) if x in G), None); k = f"{r['ds']}|{r['id']}"
            if d is None or k not in R[0][1]:
                continue
            g = doc(G[d]["pairs"], r["lines"]); C, X = page(r, O[r["id"]], load_probs(f"{w}/ctc", r["id"]), [(n, x[k]) for n, x in R], L, s == "tw", PC[k]); gt = set(g["gt"])
            D.append({"set": v, "s": s, "doc": d, "g": g, "C": C, "X": X, "r": {k: r[k] for k in ("lines", "grid")}, "y": truth(C, gt, r, L), "skip": np.array([nk(c["key"]) in g["skip"] and (nk(c["key"]), nv(c["value"])) not in gt for c in C], bool)})
    A = a4(a, L, [n for n, _ in src]) if a.a4 else []; Path(a.out).write_bytes(pickle.dumps({"src": [n for n, _ in src], "D": D, "A4": A})); n = sum(len(d["g"]["gt"]) for d in D); h = sum(d["y"].sum() for d in D)
    print(f"{len(D)} 份、答案 {n}；候選 {sum(len(d['C']) for d in D)} 組、其中對的 {h}（召回上限 {100 * h / n:.1f}）")


def train(D, n=3):
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    D = [d for d in D if len(d["C"])]; X, y = np.concatenate([d["X"][~d["skip"]] for d in D]), np.concatenate([d["y"][~d["skip"]] for d in D])
    return [HGB(max_iter=120, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=5.0, max_features=0.5, random_state=z).fit(X, y) for z in range(n)]


def prob(M, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in M], 0) if len(X) else np.zeros(0)


def fit(a):
    P = pickle.loads(Path(a.data).read_bytes()); P["A4"] = [] if a.photo else P.get("A4", []); M = train(P["D"] + P["A4"], 10); Path(a.out).write_bytes(pickle.dumps({"src": P["src"], "M": M})); print("來源", P["src"], "特徵", M[0].n_features_in_, "文件", len(P["D"]), "A4 頁", len(P.get("A4", [])))


def finish(C, q, r, o, pb, L, new, more):
    """候選 ＋ 可靠度 q → (配對, 沒選上的候選)；o = 平均後的機率、pb = 每一行的讀字機率"""
    E = [{**{x: c[x] for x in ("kb", "vb", "page", "p", "key", "value")}, "q": round(float(y), 4)} for c, y in zip(C, q)]; S = pick(C, q); out = rules(stage([E[i] for i in S], r, L, ""), r, o, pb) if new else stage([E[i] for i in S], r, L)
    if not more:
        return out, []
    same = {(nk(p["key"]), nv(p["value"])) for p in out}; rest = [i for i in range(len(C)) if i not in S and (nk(C[i]["key"]), nv(C[i]["value"])) not in same]; return out, [E[rest[j]] for j in pick([C[i] for i in rest], q[rest], 0.15)]


def judged(a):
    """Phase 44（E5）：apply --judge 存下來的候選 ＋ 決策模型的答案（judge34.py）→ 第二個驗證器 → 配對。其他步驟和 apply 相同"""
    import torch
    import judge34 as J
    P = pickle.loads(Path(a.model).read_bytes()); assert P["out"] == "TI" and P["judge"]; D, A = pickle.loads((Path(a.judge) / "state.pkl").read_bytes()), J.answers(a.judge); L, w, out, more = labels(), Path(a.work), {}, {}; R = torch.load(a.src[0].split("=", 1)[1], weights_only=False)
    for i in (json.loads(l)["id"] for l in open(w / "pages_f.jsonl", encoding="utf-8")):
        out[i], more[i] = [], []
        if i in D:                                          # 空白頁沒有候選
            r, C, X = D[i]; q = prob(P["M"], np.concatenate([X, J.feats(C, [A.get((i, j), np.nan) for j in range(len(C))], cover)], 1)) if C else np.zeros(0); out[i], more[i] = finish(C, q, r, R[f"{r['ds']}|{i}"], load_probs(w / "ctc", i), L, True, a.more)
    if a.more:
        Path(a.more).write_text(json.dumps(more, ensure_ascii=False), encoding="utf-8")
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8"); print(len(out), "頁", sum(map(len, out.values())), "組")


def apply(a):
    import torch
    P = pickle.loads(Path(a.model).read_bytes()); src = [s.split("=", 1) for s in a.src]; assert [n for n, _ in src] == P["src"], P["src"]; new = P.get("out") == "TI"
    L, w, out, more, ask = labels(), Path(a.work), {}, {}, []; R = [(n, torch.load(f, weights_only=False)) for n, f in src]; PC = defaultdict(dict) if a.pc == "none" else torch.load(a.pc, weights_only=False); O = {(r := json.loads(l))["id"]: r for l in open(w / "pages.jsonl", encoding="utf-8")}
    for l in open(w / "pages_f.jsonl", encoding="utf-8"):
        r = json.loads(l); k = f"{r['ds']}|{r['id']}"
        if not r["lines"]:                                  # 空白頁：編碼器沒有輸出
            out[r["id"]], more[r["id"]] = [], []; continue
        pb = load_probs(w / "ctc", r["id"]); C, X = page(r, O[r["id"]], pb, [(n, x[k]) for n, x in R], L, a.ds == "tw", PC[k], new); q = prob(P["M"], X); out[r["id"]], more[r["id"]] = finish(C, q, r, R[0][1][k], pb, L, new, a.more); ask.append((r, C, X, q))
    if a.judge:
        import judge34
        print("決策模型的題目", judge34.put(a.judge, ask))
    if a.more:
        Path(a.more).write_text(json.dumps(more, ensure_ascii=False), encoding="utf-8")
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8"); print(len(out), "頁", sum(map(len, out.values())), "組")


def prf(T):
    h, o, n = map(sum, zip(*T)); return f"召回 {100 * h / n:.1f} 精確 {100 * h / max(1, o):.1f} F1 {200 * h / (o + n):.2f}"


def cv(a):
    P = pickle.loads(Path(a.data).read_bytes()); D = P["D"]; main_ = [[i for i in range(len(d["C"])) if d["C"][i]["src"][0] > 0] for d in D]
    L = labels(); ev = lambda S: [score(d["g"], stage([d["C"][i] for i in s], d["r"], L))[:3] for d, s in zip(D, S)]                                                                            # noqa: E731
    print("主系統                 ", prf(ev(main_)))
    for seed in range(a.seeds):
        f = np.random.default_rng(seed).permutation(len(D)) % 10; Q = [None] * len(D)
        for k in range(10):
            M = train([d for d, x in zip(D, f) if x != k] + (P["A4"] if a.plus else []))
            for i in np.flatnonzero(f == k):
                Q[i] = prob(M, D[i]["X"])
        E = ev([pick(d["C"], q, a.t) for d, q in zip(D, Q)]); drop = ev([[i for i in s if q[i] >= a.t] for s, q in zip(main_, Q)])
        print(f"種子 {seed}：驗證器 {prf(E)}｜只刪主系統的 {prf(drop)}｜" + " ".join(f"{v}{s}:{prf([e for e, d in zip(E, D) if d['set'] == v and d['s'] == s])[-5:]}" for v, s, *_ in SETS) + f" V2:{prf([e for e, d in zip(E, D) if d['set'] == 'V2'])[-5:]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--src", action="append", default=[]); ap.add_argument("--out"); ap.add_argument("--pc", help="nb34.py 的平均切分機率"); ap.add_argument("--data"); ap.add_argument("--seeds", type=int, default=3); [ap.add_argument(f"--{x}") for x in ("model", "work", "ds", "a4", "a4pc", "more", "judge")]; ap.add_argument("--a4src", action="append", default=[]); ap.add_argument("--t", type=float, default=0.3); ap.add_argument("--plus", action="store_true", help="cv：每一折都另外加 A4 頁練"); ap.add_argument("--photo", action="store_true", help="fit：不加 A4 頁")
    a = ap.parse_args(_a[1:]); sys.stdout.reconfigure(encoding="utf-8"); {"cand": cand, "cv": cv, "fit": fit, "apply": apply, "judged": judged}[a.cmd](a)
