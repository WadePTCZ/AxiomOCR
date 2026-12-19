"""[Phase 23] 一張影像裡有好幾張「同類」的單據（4 張高鐵票、2 張台鐵票、4 張乘車證明、2 張郵局收據）→ 依 E1 文字行切開，每張各自跑版面 / 配對 / 固定欄位。
layout.split_documents 只會在兩張「有格線的表格」之間切（發票的第二聯 / 第三聯）；車票、收據沒有表格 → 整張當一份，
四張票的起訖站、票價、日期擠在同一組固定欄位裡（開發集 24 份中有 5 份是這種多張影像，佔配對錯誤 194 個中的 132 個）。

做法（XY-cut 遞迴切割 ＋ 「重複結構」驗證，文獻：一圖多張的切分用空白溝 ＋ 錨點；這裡的錨點是兩邊都出現的相同文字）：
 1. 所有文字行的框投影到 y 軸（或 x 軸）；投影之間沒有任何框覆蓋、寬度 ≥ 0.3 個行高的空白帶 = 候選切線
    （疊在一起的乘車證明之間只有 0.34 個行高、郵局收據 0.5 個行高；真正的保護是第 2 步）。
 2. 只有兩邊「像同一種單據的兩份」才切：兩邊各 ≥ 4 行，而且至少 2 種非數字的文字（≥ 2 個漢字或 ≥ 4 個英文字母、數字 ≤ 30%）
    在兩邊都出現（rapidfuzz ratio ≥ 85，例如「單程票」「臺灣鐵路局」「限購票當日有效」），
    而且這些文字從一邊到另一邊的位移一致（同一種單據的兩份 = 平移：標題到標題、合計到合計的位移相同，x、y 都在 1.5 個行高內；
    一邊有好幾份時也成立，例如 1 張 vs 2 張乘車證明、上排 2 張 vs 下排 2 張高鐵票），
    而且沿切割方向的位移 = 兩段起點的距離（± 1 個行高）：每一份都從自己那一段的起點開始。只看平移會錯：長收據頁首的店名
    平移到頁尾的店名也一致（s2_007：位移 1201 px，但兩段起點相距 1125 px）、單據的上半段對到下一張的上半段（s1_001 在 QR Code 上方切）。
    同一份單據的兩欄（key 欄、值欄）幾乎不會出現相同的文字 → 不切；只靠空白溝會把雙欄的單據切壞；
    只看「相同文字」也不夠：長報告上下半頁都有表格的「ppm8小時值」、頁尾的「備註」（環境檢驗報告），位置不同 → 不切。
    共同文字只有 2 種時，兩邊還要各自有日期（每一張都是有日期的單據）：長收據的頁首和頁尾都印店名（中、英各一行，
    Commons 第一批 s2_005、s2_007）→ 頁尾那一段沒有日期 → 不切；兩張台鐵票的共同文字只有「臺灣鐵路局」「全票」，但兩邊都有日期 → 切
    （不要求金額：左邊那張的票價被藍色章蓋住，OCR 讀成「客確認票39」）。
 3. 有好幾條候選時取兩邊共同文字最多的（同分取空白帶最寬的）；切開後兩邊各自遞迴（最多 4 層）。
DOC_SPLIT=0 關閉。
"""
import os
import re
import unicodedata
from statistics import median
from typing import Any, List, Tuple

from rapidfuzz import fuzz

MIN_LINES = 4
MIN_SHARED = 2          # 2 種 ＋ 兩邊都有日期與金額；或 ≥ STRONG_SHARED 種
STRONG_SHARED = 3
R_DATE = re.compile(r"(?:19|20)\d{2}\s*[/.\-年]\s*\d{1,2}\s*[/.\-月]\s*\d{1,2}|(?<!\d)\d{2,3}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日|"
                    r"(?<!\d)\d{1,2}/\d{1,2}/(?:19|20)\d{2}")
R_MONEY = re.compile(r"(?:NT\s*\$|NT\s*[:：]|NTD|[$＄¥￥€£])\s*\d|\d[\d,]*(?:\.\d+)?\s*[元圓]|"
                     r"(?:合\s*計|總\s*計|金\s*額|小\s*計|總\s*額|total|amount)\D{0,6}\d", re.I)


def _complete(items) -> bool:
    """這一段像一張完整的單據：有日期。"""
    return any(R_DATE.search(unicodedata.normalize("NFKC", t)) for _, t in items)


def enabled() -> bool:
    return os.environ.get("DOC_SPLIT", "1") != "0"


def _box(poly) -> List[float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return [min(xs), min(ys), max(xs), max(ys)]


def _key(t: str) -> str:
    """比對用的文字：NFKC、去空白與標點；太短、以數字為主的不算（日期、金額、號碼每張都不同或太常見）。"""
    t = re.sub(r"[\s\W_]+", "", unicodedata.normalize("NFKC", t or ""))
    if not t:
        return ""
    n_cjk = len(re.findall(r"[一-鿿぀-ヿ]", t))
    n_lat = len(re.findall(r"[A-Za-z]", t))
    n_dig = len(re.findall(r"\d", t))
    if n_dig > 0.3 * len(t) or (n_cjk < 2 and n_lat < 4):
        return ""
    return t.lower()


def _shared(a, b, h: float, axis: int) -> int:
    """兩邊都出現的非數字文字裡，從 a 到 b 的位移一致的最多有幾種（位移 = 框左上角的差；x、y 都在 1.5 個行高內算一致），
    只算沿切割方向的位移 ≈ 兩段起點距離（± 1 個行高）的配對（每一份都從自己那一段的起點開始）。"""
    ka = [(k, bx) for bx, t in a for k in [_key(t)] if k]
    kb = [(k, bx) for bx, t in b for k in [_key(t)] if k]
    step = min(bx[axis] for bx, _ in b) - min(bx[axis] for bx, _ in a)
    pairs = [(x, (bb[0] - ba[0], bb[1] - ba[1])) for x, ba in ka for y, bb in kb
             if (x == y or fuzz.ratio(x, y) >= 85) and abs((bb[axis] - ba[axis]) - step) <= h]
    best = 0
    for _, d in pairs:
        keys = {x for x, e in pairs if abs(e[0] - d[0]) <= 1.5 * h and abs(e[1] - d[1]) <= 1.5 * h}
        best = max(best, len(keys))
    return best


def _gaps(items, axis: int, min_gap: float):
    iv = sorted((it[0][axis], it[0][axis + 2]) for it in items)
    merged = [list(iv[0])]
    for lo, hi in iv[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [((a[1] + b[0]) / 2, b[0] - a[1]) for a, b in zip(merged, merged[1:]) if b[0] - a[1] >= min_gap]


def _cut(items, h: float, depth: int) -> List[list]:
    if depth >= 4 or len(items) < 2 * MIN_LINES:
        return [items]
    best = None
    for axis in (1, 0):                                   # 先試上下，再試左右
        for cut, gap in _gaps(items, axis, 0.3 * h):
            a = [it for it in items if it[0][axis + 2] <= cut]
            b = [it for it in items if it[0][axis] >= cut]
            if len(a) < MIN_LINES or len(b) < MIN_LINES:
                continue
            sh = _shared(a, b, h, axis)
            if sh < MIN_SHARED or (sh < STRONG_SHARED and not (_complete(a) and _complete(b))):
                continue
            if best is None or (sh, gap) > (best[0], best[1]):
                best = (sh, gap, a, b)
    if best is None:
        return [items]
    return _cut(best[2], h, depth + 1) + _cut(best[3], h, depth + 1)


def split_regions(lines: List[Tuple[Any, str, float]], shape) -> List[List[int]]:
    """E1 的 (poly, text, score) → 每份單據的範圍 [x0, y0, x1, y1]（外擴 2 個行高、不越過空白帶中線、不超出影像）；只有一份時回傳 [整張]。"""
    H, W = shape[:2]
    if not enabled() or not lines:
        return [[0, 0, W, H]]
    items = [(_box(poly), text) for poly, text, _ in lines if (text or "").strip()]
    hs = [b[3] - b[1] for b, _ in items if b[2] - b[0] >= b[3] - b[1]]
    if len(items) < 2 * MIN_LINES or not hs:
        return [[0, 0, W, H]]
    h = float(median(hs))
    parts = _cut(items, h, 0)
    if len(parts) < 2:
        return [[0, 0, W, H]]
    ext = [[min(b[0] for b, _ in p), min(b[1] for b, _ in p), max(b[2] for b, _ in p), max(b[3] for b, _ in p)] for p in parts]
    # 外擴 2 個行高（偵測在裁切邊緣要有一點上下文：只留 1 個行高時，第二批 s4_055 左邊那張的「台灣高鐵」重新偵測被切成「台灣高」→ 類別變「其他」）
    out = [[e[0] - 2 * h, e[1] - 2 * h, e[2] + 2 * h, e[3] + 2 * h] for e in ext]
    for i, a in enumerate(ext):                           # 外擴不越過與鄰居之間空白帶的中線（不把隔壁那張的字切一小條進來）
        for j, b in enumerate(ext):
            if i == j:
                continue
            if a[3] <= b[1] and min(a[2], b[2]) > max(a[0], b[0]):       # b 在 a 的下方（x 有重疊）
                out[i][3] = min(out[i][3], (a[3] + b[1]) / 2)
            if a[2] <= b[0] and min(a[3], b[3]) > max(a[1], b[1]):       # b 在 a 的右方（y 有重疊）
                out[i][2] = min(out[i][2], (a[2] + b[0]) / 2)
            if b[3] <= a[1] and min(a[2], b[2]) > max(a[0], b[0]):       # b 在 a 的上方
                out[i][1] = max(out[i][1], (b[3] + a[1]) / 2)
            if b[2] <= a[0] and min(a[3], b[3]) > max(a[1], b[1]):       # b 在 a 的左方
                out[i][0] = max(out[i][0], (b[2] + a[0]) / 2)
    out = [[int(max(0, r[0])), int(max(0, r[1])), int(min(W, r[2])), int(min(H, r[3]))] for r in out]
    out.sort(key=lambda r: (r[1] // max(1, int(2 * h)), r[0]))   # 由上而下、由左而右
    return out
