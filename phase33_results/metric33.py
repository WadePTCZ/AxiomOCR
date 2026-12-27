"""Phase 33：key → value 配對的計分（PROTOCOL8 的三個指標，全部系統共用；訓練前寫定）。
系統的輸出：每份文件一個清單 [{"key": 文字, "value": 文字, "kb": [[x0,y0,x1,y1]…], "vb": […], "page": k}]（框 = 頁面座標，一個實體可以有好幾行）。
GT：gt32.load 的實體與連結（每份文件；相同的〔key 文字, 值文字〕只算一次，同 Phase 32）。

① strict  ：NFKC ＋ 繁體 ＋ 去空白後 key（再去冒號）與值都逐字相同；一對一。= Phase 32 的嚴格 F1。
② content ：只比內容 —— 再去掉標點 / 符號 / 勾選框（□☑…）、重音、大小寫；key 與值的編輯相似度都 ≥ 0.8（容許少數 OCR 錯字）；一對一（最大匹配）。
   GT 的值去掉符號後沒有內容（單獨一個 □ 之類）→ 這個 GT 配對不計；系統輸出的值沒有內容的也不計（兩邊對稱）。
③ pairing ：配對對不對，與 OCR 讀字無關 —— 系統的 key / 值依位置對到 GT 實體（見 locate），兩端對到的 GT 實體之間有連結 → 對。
   分母 = 兩端都有內容、而且 OCR 在兩端都有讀到字的 GT 配對（讀不到的算在 ② 的損失裡，不算配對的錯）；去重同 ②。
相似度 sim(a, b) = 1 − Levenshtein(a, b) / max(|a|, |b|)。"""
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
for p in (PROJ / "phase32_results", PROJ / "webapp"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from rapidfuzz.distance import Levenshtein                # noqa: E402
from trad import to_trad                                  # noqa: E402

TAU = 0.8


def nv(t):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", to_trad(str(t))))


def nk(t):
    return re.sub(r"[:：]", "", nv(t))


def content(t):
    t = unicodedata.normalize("NFD", nv(t))
    return "".join(c for c in t if unicodedata.category(c)[0] in "LN").lower()


def sim(a, b):
    m = max(len(a), len(b))
    return 1.0 if m == 0 else 1.0 - Levenshtein.distance(a, b) / m


def bipartite(edges, n_left):
    """最大一對一匹配（增廣路徑）；edges[i] = 可以配的右邊索引。"""
    match_r = {}

    def aug(i, seen):
        for j in edges.get(i, ()):
            if j in seen:
                continue
            seen.add(j)
            if j not in match_r or aug(match_r[j], seen):
                match_r[j] = i
                return True
        return False
    n = 0
    for i in range(n_left):
        n += aug(i, set())
    return n, match_r


# ------------------------------------------------------------------ GT
def gt_doc(g):
    """gt32.load 的輸出 → {"ents": {id: {text, role, box}}, "pairs": [(kid, vid)] 依文字去重}。"""
    ents = {e["id"]: e for e in g["entities"]}
    seen, pairs = set(), []
    for k, v in g["links"]:
        t = (ents[k]["text"].strip(), ents[v]["text"].strip())
        if t not in seen:
            seen.add(t)
            pairs.append((k, v))
    return {"ents": ents, "pairs": pairs, "links": set(map(tuple, g["links"]))}


# ------------------------------------------------------------------ ①
def score_strict(gt, sysp):
    G = [(nk(gt["ents"][k]["text"]), nv(gt["ents"][v]["text"])) for k, v in gt["pairs"]]
    seen, P = set(), []
    for s in sysp:                                        # 系統的重複配對也只算一次（同 Phase 32 的作法：GT 去重、系統不去重 → 這裡兩邊對稱）
        t = (nk(s["key"]), nv(s["value"]))
        if t not in seen:
            seen.add(t); P.append(t)
    Gs = {}
    for t in G:
        Gs[t] = Gs.get(t, 0) + 1
    tp = 0
    for t in P:
        if Gs.get(t, 0) > 0:
            Gs[t] -= 1; tp += 1
    return tp, len(P), len(G)


# ------------------------------------------------------------------ ②
def score_content(gt, sysp, tau=TAU, detail=False):
    G, seen = [], set()
    for k, v in gt["pairs"]:
        t = (content(gt["ents"][k]["text"]), content(gt["ents"][v]["text"]))
        if t[1] and t not in seen:
            seen.add(t); G.append(t + (k, v))
    P, seen = [], set()
    for s in sysp:
        t = (content(s["key"]), content(s["value"]))
        if t[1] and t not in seen:
            seen.add(t); P.append(t)
    edges = {}
    for i, (gk, gv, *_ ) in enumerate(G):
        for j, (k, v) in enumerate(P):
            if abs(len(gv) - len(v)) <= (1 - tau) * max(len(gv), len(v)) and sim(gv, v) >= tau and sim(gk, k) >= tau:
                edges.setdefault(i, []).append(j)
        if i in edges:                                    # 先試最像的
            edges[i].sort(key=lambda j: -(sim(gk, P[j][0]) + sim(gv, P[j][1])))
    tp, mr = bipartite(edges, len(G))
    if detail:
        return tp, len(P), len(G), [(G[i][2], G[i][3]) for i in range(len(G)) if i not in mr.values()], [P[j] for j in range(len(P)) if j not in mr]
    return tp, len(P), len(G)


# ------------------------------------------------------------------ ③
def inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def area(b):
    return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


def locate(boxes, ents, roles=None):
    """系統的一個實體（可能好幾行的框）→ 對到的 GT 實體：
    精確 = 系統框的面積有 ≥ 50% 落在 GT 實體框裡；召回 = GT 實體裡的 OCR 字元（呼叫端先算好的 ent["_occ"] 框）有 ≥ 50% 的寬度被系統的框蓋到。
    兩個都要；有好幾個就取「精確 ＋ 召回」最大的。roles 給了就只看那個角色的實體。"""
    tot = sum(area(b) for b in boxes)
    best, bs = None, 0.0
    for eid, e in ents.items():
        if roles and e["role"] not in roles:
            continue
        fb = e.get("fbox")
        if fb is None:
            continue
        p = sum(inter(b, fb) for b in boxes) / tot
        if p < 0.5:
            continue
        occ = e.get("_occ") or [fb]
        ot = sum(area(o) for o in occ)
        r = sum(max(inter(b, o) for b in boxes) for o in occ) / ot
        if r < 0.5:
            continue
        if p + r > bs:
            best, bs = eid, p + r
    return best


def score_pairing(gt, sysp, readable, detail=False):
    """gt["ents"][id] 要先有 fbox（頁面座標）與 page；readable = OCR 有讀到字的實體 id。回傳 (tp, 系統的配對數, GT 配對數)。
    去重同 ②：文字相同的 GT 配對算一個（有的表單同一組字重複幾百次），系統對到同一組的也算一個；錯的配對依系統的文字去重。
    系統的配對只有在「值有內容」時才算；值對到沒有內容的 GT 值 → 兩邊都不計。"""
    ct = {i: content(e["text"]) for i, e in gt["ents"].items()}
    G = {(k, v): (ct[k], ct[v]) for k, v in gt["links"] if k in readable and v in readable and ct[v]}
    hit, wrong = set(), set()
    for s in sysp:
        if not content(s["value"]):
            continue
        pe = {i: e for i, e in gt["ents"].items() if e.get("page") == s["page"]}
        k, v = locate(s["kb"], pe), locate(s["vb"], pe)
        if (k, v) in G:
            hit.add(G[(k, v)])
        elif v is not None and not ct[v]:
            continue
        else:
            wrong.add((content(s["key"]), content(s["value"])))
    g = set(G.values())
    if detail:
        return len(hit), len(hit) + len(wrong), len(g), g - hit, wrong
    return len(hit), len(hit) + len(wrong), len(g)


def prf(tp, p, g):
    P, R = tp / max(1, p), tp / max(1, g)
    return P, R, (2 * P * R / (P + R) if P + R else 0.0)
