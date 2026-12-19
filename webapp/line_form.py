"""[Phase 23] E1 整頁偵測之後的「行重組」（line re-formation）：用頁面脈絡修正偵測器的分行錯誤，後面所有階段（版面、欄位、配對）都用修正後的行。

問題（環境檢驗報告）：「電　　話：(03)…」「傳　　真：(03)…」兩列的第一個字上下緊貼、與右邊的字距很大 → DB 偵測把「電」「傳」
黏成一個直框，PaddleX 只看長寬比（高 / 寬 ≥ 1.5）就轉 90° 讀成直書「電傳」，「話：…」「真：…」變成另外兩行。
DB 機率圖在兩字之間沒有谷（0.97–1.0），調 thresh / box_thresh / unclip 都拆不開 → 不能在機率圖上修，只能用頁面脈絡判斷。
真的直書（邊註、「第二聯」、窄格裡的「佰萬」、章裡的地址）也是高框，所以只看長寬比會拆錯：開發集 25 頁有 4 個這樣的直書、0 個跨列黏連。

規則（GCN 行分組的「行距小、字距大」2-hop 邊的規則版；直 / 橫判斷參考 Tesseract 的鄰域證據）：
 1. 跨列直框：2–6 個漢字、字高與頁面行高相近的直框，**每一個字**右邊都有同一列（y 重疊 ≥ 60%）、同字高（0.7–1.4 倍）、
    間距 ≤ 6 行高的橫行，而且「這個字 ＋ 那一行開頭的漢字」是詞庫的 key（電＋話：→ 電話、傳＋真：→ 傳真）
    → 拆成每字一框，各自與自己那一列合成一行（「電話：(03)5545022~7」）。任何一個字不符合 → 整個框不動（當直書）。
 2. 字距拆開的標籤：1–3 個漢字的橫框（沒有冒號），同一列右邊最近的框（間距 ≤ 6 字高）開頭的漢字與它合起來是詞庫的 key
    （地＋址：→ 地址：）→ 併成一行。只靠幾何會併錯（「第」＋「買受人：」是邊註、「市」＋「負責人：」是章裡的字），所以要詞庫驗證。
LINE_FORM=0 關閉。
"""
import os
import re
from statistics import median
from typing import Any, Dict, List, Tuple

from kv_link import _KRX, norm

CJK = "[一-鿿]"


def enabled() -> bool:
    return os.environ.get("LINE_FORM", "1") != "0"


def _box(poly) -> List[float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


def _poly(b) -> List[List[float]]:
    x0, y0, x1, y1 = b
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _yov(a, b) -> float:
    return max(0.0, min(a[3], b[3]) - max(a[1], b[1])) / max(1.0, min(a[3] - a[1], b[3] - b[1]))


def _union(a, b) -> List[float]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def completes_key(left: str, right: str) -> bool:
    """left（1–3 個漢字）＋ right 開頭的漢字是詞庫的 key，而且 key 跨進 right（left 自己就是 key 不算）。"""
    r = norm(right).replace(" ", "")
    m = re.match(CJK + "{1,4}", r)
    if not m:
        return False
    joined = left + r[:m.end()]
    for _, rx in _KRX:
        k = rx.match(joined)
        if k and k.end() > len(left):
            return True
    return False


def _line_height(items) -> float:
    hs = [it["box"][3] - it["box"][1] for it in items if it["box"][2] - it["box"][0] >= it["box"][3] - it["box"][1]]
    return float(median(hs)) if hs else 0.0


def _split_cross_row(items, h_line, log):
    """規則 1：跨列直框 → 每字一框、各自併到自己那一列。"""
    for i, v in enumerate(items):
        if v.get("gone"):
            continue
        x0, y0, x1, y1 = v["box"]
        w, h = x1 - x0, y1 - y0
        t = norm(v["text"]).replace(" ", "")
        if not (h >= 1.5 * w and re.fullmatch(CJK + "{2,6}", t)):
            continue
        n = len(t)
        step = h / n
        if not (0.6 * h_line <= step <= 1.6 * h_line):
            continue
        partners = []
        for k in range(n):
            band = [x0, y0 + k * step, x1, y0 + (k + 1) * step]
            best = None
            for j, p in enumerate(items):
                if j == i or p.get("gone"):
                    continue
                pb = p["box"]
                ph = pb[3] - pb[1]
                if pb[2] - pb[0] < ph:                       # 夥伴必須是橫行
                    continue
                gap = pb[0] - x1
                if _yov(band, pb) >= 0.6 and 0.7 <= ph / step <= 1.4 and -0.3 * step <= gap <= 6 * h_line:
                    if best is None or gap < best[0]:
                        best = (gap, j)
            if best is None:
                break
            partners.append(best[1])
        if len(partners) != n or len(set(partners)) != n:
            continue
        if not all(completes_key(t[k], items[j]["text"]) for k, j in enumerate(partners)):
            continue
        new = []
        for k, j in enumerate(partners):
            p = items[j]
            cb = [x0, y0 + k * step, x1, y0 + (k + 1) * step]
            new.append({"box": _union(cb, p["box"]), "text": t[k] + p["text"].strip(), "score": min(v["score"], p["score"]),
                        "pos": p["pos"]})
            p["gone"] = True
        v["gone"] = True
        items.extend(new)
        log.append({"rule": "跨列直框拆開", "from": [v["text"]] + [items[j]["text"] for j in partners], "to": [x["text"] for x in new],
                    "box": [round(c) for c in v["box"]]})


def _merge_spaced(items, log):
    """規則 2：字距拆開的標籤 → 併成一行（合起來是詞庫的 key 才併）。"""
    changed = True
    while changed:
        changed = False
        live = sorted((it for it in items if not it.get("gone")), key=lambda it: (it["box"][1], it["box"][0]))
        for a in live:
            ta = norm(a["text"]).replace(" ", "")
            if not re.fullmatch(CJK + "{1,3}", ta):
                continue
            ab = a["box"]
            ha, wa = ab[3] - ab[1], ab[2] - ab[0]
            if len(ta) >= 2 and ha >= 1.5 * wa:              # 直框另外處理（規則 1）
                continue
            cands = [b for b in live if b is not a and _yov(ab, b["box"]) >= 0.6
                     and 0.7 <= (b["box"][3] - b["box"][1]) / max(1.0, ha) <= 1.4 and 0 <= b["box"][0] - ab[2] <= 6 * ha]
            if not cands:
                continue
            b = min(cands, key=lambda c: c["box"][0])
            if not completes_key(ta, b["text"]):
                continue
            a["gone"] = b["gone"] = True
            items.append({"box": _union(ab, b["box"]), "text": ta + b["text"].strip(), "score": min(a["score"], b["score"]),
                          "pos": min(a["pos"], b["pos"])})
            log.append({"rule": "字距標籤合併", "from": [a["text"], b["text"]], "to": [ta + b["text"].strip()],
                        "box": [round(c) for c in _union(ab, b["box"])]})
            changed = True
            break


def reform_lines(lines: List[Tuple[Any, str, float]]) -> Tuple[List[Tuple[Any, str, float]], List[Dict[str, Any]]]:
    """lines：E1 的 (poly, text, score)。回傳 (重組後的行, 改動紀錄)；沒有改動時行的順序與內容完全不變。"""
    if not enabled() or not lines:
        return lines, []
    items = [{"box": _box(poly), "text": text, "score": sc, "poly": poly, "pos": i} for i, (poly, text, sc) in enumerate(lines)]
    h_line = _line_height(items)
    log: List[Dict[str, Any]] = []
    if h_line > 0:
        _split_cross_row(items, h_line, log)
        _merge_spaced(items, log)
    if not log:
        return lines, []
    keep = sorted((it for it in items if not it.get("gone")), key=lambda it: (it["pos"], it["box"][1], it["box"][0]))
    out = [(it["poly"] if "poly" in it else _poly([round(c) for c in it["box"]]), it["text"], it["score"]) for it in keep]
    return out, log
