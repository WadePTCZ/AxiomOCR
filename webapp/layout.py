"""自動版面分析（webapp 新增；Phase 5 用的是版面模板給的 ROI）。
1. 格線偵測：形態學開運算抓水平 / 垂直長線 → 被格線圍起來的連通區域 = 儲存格；一排數字小格（統編）合併成一格
2. 單行儲存格的文字 = rec-only 讀整格；多行儲存格拆成各文字行
3. 表頭列（含 ≥ 2 個欄名關鍵字）→ 欄位對應；其下對齊的列 = 明細列
4. 標籤儲存格（採購單號、日期、統編、小計、稅、總計…）→ 右側相鄰儲存格是值
5. 沒有格線的文字行：「標籤：值」拆開；「標籤：」的值在同一橫帶右側；其餘當一般文字欄位
6. 依閱讀順序（橫帶 → x）排序
"""
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ocr_core import destamp, taxid_valid

# 依序比對（前面的優先）：「廠商統編」要先配到統編，「營業稅」不能配到統編…
LABELS: List[Tuple[str, str, str, List[str]]] = [         # 含簡體寫法：PaddleOCR 偶爾輸出簡體字
    ("tax_id", "統一編號", "taxid", ["統一編號", "统一编号", "統編", "统编", "taxid", "vatno", "營利事業編號"]),
    ("invoice_no", "發票號碼", "code", ["發票號碼", "发票号码", "發票字軌"]),
    ("po_no", "採購單號", "code", ["採購單號", "采购单号", "訂單號碼", "訂單編號", "采购编号", "採購編號", "單號", "单号",
                                    "pono", "ponumber", "purchaseorderno", "orderno", "invoiceno"]),
    ("date", "日期", "date", ["交貨日期", "訂購日期", "採購日期", "日期", "date", "delivery"]),
    ("subtotal", "小計", "money", ["小計", "小计", "未稅金額", "未稅", "銷售額合計", "銷售額", "subtotal"]),
    ("total_words", "大寫金額", "text", ["新臺幣", "新台幣", "中文大寫"]),     # 「總計新臺幣（中文大寫）」要先於「總計」
    ("tax", "營業稅", "money", ["營業稅", "营业税", "稅額", "税额", "稅金", "salestax", "tax"]),
    ("total", "總計", "money", ["總計", "总计", "合計", "合计", "總金額", "总金额", "含稅總額", "grandtotal", "totalamount",
                                 "totalpayable", "total", "amountdue"]),
    ("vendor", "廠商", "text", ["廠商名稱", "供應商", "供应商", "廠商", "厂商", "vendor", "supplier"]),
    ("buyer", "買方", "text", ["買受人", "買方", "买方", "客戶", "客户", "customer", "buyer"]),
    ("qty", "數量", "int", ["訂購數量", "數量", "数量", "orderqty", "qty", "quantity"]),
    ("price", "單價", "money", ["單價", "单价", "unitprice"]),
    ("part_no", "料號", "code", ["料號", "料号", "品號", "partno", "itemcode", "itemno"]),
]
HEADERS: List[Tuple[str, List[str]]] = [
    ("price", ["單價", "单价", "unitprice", "price"]),
    ("amount", ["金額", "金额", "總價", "amount"]),
    ("qty", ["數量", "数量", "qty", "quantity"]),
    ("part", ["料號", "料号", "品號", "品号", "partno", "itemcode", "part", "產品編號"]),
    ("desc", ["品名", "description", "品項", "品项", "規格", "规格", "名稱", "名称", "摘要"]),
    ("no", ["項次", "项次", "序號", "序号", "no"]),
]
COL_TYPE = {"qty": "int", "price": "money", "amount": "money", "part": "code", "desc": "text"}
COL_LABEL = {"qty": "數量", "price": "單價", "amount": "金額", "part": "料號", "desc": "品名"}
# 標籤 / 表頭用字（含常見英文組合）：E6 補漏時，這些已經是欄位名稱，不算「漏抓的內容」
LABEL_VOCAB = [kw for _, _, _, kws in LABELS for kw in kws] + [kw for _, kws in HEADERS for kw in kws] + \
              ["Subtotal Amount", "Total Payable", "Unit Price", "Order Qty", "Total Amount", "Customer", "Delivery",
               "INVOICE NO", "Part No.", "項次", "廠商統編"]


# OCR 常輸出簡體 / 異體字（例如「營業税」的 税 U+7A0E ≠ 稅 U+7A05）→ 比對前統一成繁體
_VARIANT = str.maketrans("税额计总统编号单价数销营业买项规称购订货采厂应户务",
                         "稅額計總統編號單價數銷營業買項規稱購訂貨採廠應戶務")
RED_ONLY = 0.75          # 墨水中紅色比例超過此值 → 章 / 紅字（不當標籤以外的角色，歸到「章 / 紅字」組）
INK_MIN = 0.003          # 儲存格內部深色像素比例低於此值 → 空白格，不讀
ROC_DATE = re.compile(r"民國\s*\d{2,3}\s*年\s*\d{1,2}\s*月")
INVOICE_NO = re.compile(r"[A-Z]{2}-?\d{8}")            # 統一發票字軌：2 個英文字母 + 8 位數字
CN_DIGITS, CN_UNITS = "零壹貳參叁肆伍陸柒捌玖", "億萬仟佰拾元角"


def content_role(text: str) -> Optional[Tuple[str, str, str]]:
    """沒有標籤時，依內容判斷角色（都是台灣發票 / 收據的固定格式）。"""
    t = re.sub(r"\s", "", text or "")
    if not t:
        return None
    if ROC_DATE.search(t):
        return "date", "日期", "text"
    if INVOICE_NO.fullmatch(t.upper()):
        return "invoice_no", "發票號碼", "code"
    digits = re.sub(r"\D", "", t)
    if (len(digits) == 8 and not re.sub(r"(?i)^(no|統一編號|統編)|[\d:：\-.]", "", t) and taxid_valid(digits)):
        # 只有數字（＋「統一編號：」或收銀機發票的「NO.」）才算；「300m=45114」這種規格、電話不算
        return "tax_id", "統一編號", "taxid"                # 例如店章裡的統編（通過檢核碼；電話號碼排除）
    if sum(c in CN_UNITS for c in t) >= 3 and any(c in CN_DIGITS for c in t):
        return "total_words", "大寫金額", "text"
    if sum(c in "億萬仟佰拾千百" for c in t) >= 3 and "元" in t:
        return "total_words", "大寫金額", "text"    # 制式「億 千 百 拾 萬 千 百 拾 元」：手寫的大寫數字沒讀到也是大寫金額欄
    return None


def norm(s: str) -> str:
    return re.sub(r"[\s:：.．#＃()（）\[\]_\-/]", "", s.lower().translate(_VARIANT)) if s else ""


def match_label(text: str) -> Optional[Tuple[str, str, str]]:
    """「標籤」或「標籤：值」→ 角色。只比對冒號前的部分，而且長度要接近關鍵字（最多多 6 個字）：
    說明文字「買受人註記欄之註記方法：…」開頭雖然是「買受人」，但不是標籤。"""
    text = re.sub(r"[（(][^）)]*[）)]", "", text or "")          # 括號內是說明：「Tax Rate (8.5%)」「(中文大寫)」
    has_colon = re.search(r"[:：]", text) is not None
    n = norm(re.split(r"[:：]", text, maxsplit=1)[0])
    if not n:
        return None
    looks_like_value = re.search(r"\d{4,}", n) is not None and not has_colon
    for key, zh, ftype, kws in LABELS:
        for kw in kws:
            k = norm(kw)
            if looks_like_value and len(k) <= 4:            # 「PO-2026-31184」這種值不能被當成標籤
                continue
            if k in n and len(n) <= len(k) + 6:
                return key, zh, ftype
    return None


def match_header(text: str) -> Optional[str]:
    n = norm(text)
    if not n or re.search(r"[:：]\s*\S", text) or len(re.findall(r"\d", text)) >= 3:
        return None                                       # 「Order Qty: 1,500」是標籤＋值，不是欄名
    for key, kws in HEADERS:
        for kw in kws:
            k = norm(kw)
            if key == "amount" and "總" in n and "總價" not in n:      # 總金額是合計標籤，不是欄名；收據的「總價」是欄名
                continue
            if key == "no" and n not in ("no", "項次", "序號"):
                continue
            if k in n:
                return key
    return None


def _bbox(poly) -> List[int]:
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return [int(min(xs)), int(min(ys)), int(np.ceil(max(xs))), int(np.ceil(max(ys)))]


def detect_cells(bgr: np.ndarray) -> Tuple[List[List[int]], np.ndarray]:
    """回傳 (儲存格 bbox 清單, 格線遮罩)。垂直線核長度依水平線間距自動決定，避免把數字 1 當成格線。"""
    # 用 R 通道找格線：紅章在 R 通道接近白色而消失（章的圓弧不會被誤認成格線），黑色格線仍是暗的；
    # 不直接抹掉紅色像素，因為章壓在格線上的地方也是紅色，抹掉會讓格線斷開、儲存格合併
    gray = bgr[..., 2].copy()
    H, W = gray.shape
    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    hl = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, W // 25), 1)))
    rows = np.where(hl.sum(1) > 255 * max(40, W // 25))[0]
    gaps = np.diff(rows)
    gaps = gaps[gaps > 8]
    row_h = int(np.median(gaps)) if len(gaps) else max(30, H // 30)
    vk = max(18, int(0.7 * row_h))
    vl = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, vk)))
    grid = cv2.dilate(hl, np.ones((3, 5), np.uint8)) | cv2.dilate(vl, np.ones((5, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(255 - grid, connectivity=4)
    cells = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1:
            continue                                   # 碰到頁面邊界 = 表格外的背景
        if w < 24 or h < 16 or w * h > 0.2 * W * H or area < 0.6 * w * h:
            continue
        cells.append([int(x), int(y), int(x + w), int(y + h)])
    return cells, grid


def _area(c):
    return (c[2] - c[0]) * (c[3] - c[1])


def _inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def detect_cells_all(bgr: np.ndarray) -> List[List[int]]:
    """R 通道的格子（紅章不會變成格線）＋ 紅色印刷表格的格子。
    鮮紅色印刷的表格（發票第三聯、收據）在 R 通道看不到格線 → 用最暗通道 min(B, G, R) 再找一次。
    多出來的格子：
      - 被尺寸相近的 R 格子蓋住 → 同一格，不加；
      - 只有「排成表格」才採用（同一列 ≥ 3 格、這樣的列 ≥ 2 列）→ 單獨的紅章方框不算；
    紅色格線消失後，R 通道會把整張紅色表格當成一個大「格子」→ 包住 ≥ 2 個新格子的 R 格子移除。"""
    cells, _ = detect_cells(bgr)
    mn = bgr.min(axis=2)
    more, _ = detect_cells(np.dstack([mn, mn, mn]))
    extra = [c for c in more if not any(_inter(c, r) > 0.5 * _area(c) and _area(r) <= 3 * _area(c) for r in cells)]
    if not extra:
        return cells
    tol = 0.4 * float(np.median([c[3] - c[1] for c in extra]))
    rows: List[List[List[int]]] = []
    for c in sorted(extra, key=lambda c: (c[1] + c[3]) / 2):
        cy = (c[1] + c[3]) / 2
        if rows and abs(cy - np.mean([(r[1] + r[3]) / 2 for r in rows[-1]])) <= tol:
            rows[-1].append(c)
        else:
            rows.append([c])
    table_rows = [r for r in rows if len(r) >= 3]
    if len(table_rows) < 2:
        return cells
    added = [c for r in table_rows for c in r]
    cells = [r for r in cells if sum(_inter(c, r) >= 0.9 * _area(c) for c in added) < 2]
    return cells + added



def _inset(b, d=3):
    return [b[0] + d, b[1] + d, b[2] - d, b[3] - d]


def _fill_thin(blank: np.ndarray, max_len: int = 2) -> np.ndarray:
    """夾在空白之間、≤ max_len 列寬的非空白（嵌入圖片的 1–2 px 邊框）也當成空白。"""
    out, n, p = blank.copy(), len(blank), 0
    while p < n:
        if blank[p]:
            p += 1; continue
        q = p
        while q < n and not blank[q]:
            q += 1
        if q - p <= max_len and p > 0 and q < n:
            out[p:q] = True
        p = q
    return out


def split_documents(img: np.ndarray) -> List[List[int]]:
    """一頁裡有好幾張單據（同一張發票的第二聯 / 第三聯、兩張收據）→ 每張的範圍 [x0, y0, x1, y1]。
    約束（Σ金額 = 小計…）一頁只能套一張單據，所以要先切開。
    表格 = 互相緊鄰（間隙 ≤ 15 px）的儲存格連成的一群，面積 ≥ 3% 頁面、≥ 4 列（表頭資訊區只有 2 列，不算）；
    有 ≥ 2 張表格、而且上下（或左右）不重疊時，在兩張表格之間最寬的空白帶中間切開
    （空白 = 墨水 < 1% 線長，容許旁邊說明框的虛線穿過；空白帶 ≥ 1% 頁高 / 頁寬）。"""
    H, W = img.shape[:2]
    cells, _ = detect_cells(img)
    parent = list(range(len(cells)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for i, a in enumerate(cells):
        for j in range(i + 1, len(cells)):
            b = cells[j]
            if a[0] - 15 <= b[2] and b[0] - 15 <= a[2] and a[1] - 15 <= b[3] and b[1] - 15 <= a[3]:
                parent[find(i)] = find(j)
    groups: Dict[int, List[int]] = {}
    for i in range(len(cells)):
        groups.setdefault(find(i), []).append(i)
    tables = []
    for g in groups.values():
        bx = [min(cells[i][0] for i in g), min(cells[i][1] for i in g), max(cells[i][2] for i in g), max(cells[i][3] for i in g)]
        n_rows = len({round((cells[i][1] + cells[i][3]) / 20) for i in g})
        if (bx[2] - bx[0]) * (bx[3] - bx[1]) >= 0.03 * W * H and n_rows >= 4:
            tables.append(bx)
    if len(tables) < 2:
        return [[0, 0, W, H]]
    ink = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 200
    for axis, lo, hi, size in ((1, 1, 3, H), (0, 0, 2, W)):          # 先試上下排列，再試左右排列
        ts = sorted(tables, key=lambda b: b[lo])
        if any(ts[k][hi] > ts[k + 1][lo] for k in range(len(ts) - 1)):
            continue                                                   # 這個方向有重疊 → 不是這樣排列
        profile = _fill_thin(ink.sum(axis=axis) < 0.01 * ink.shape[axis])   # 每一列（或行）是否空白
        cuts = []
        for k in range(len(ts) - 1):
            a, b = ts[k][hi], ts[k + 1][lo]
            best, run, start = (0, None), 0, a
            for p in range(a, b):
                run, start = (run + 1, start) if profile[p] else (0, p + 1)
                if run > best[0]:
                    best = (run, start + run // 2)
            if best[0] < 0.01 * size:
                return [[0, 0, W, H]]                                  # 表格之間沒有明顯的空白 → 同一張單據
            cuts.append(best[1])
        edges = [0] + cuts + [size]
        if axis == 1:
            return [[0, edges[k], W, edges[k + 1]] for k in range(len(edges) - 1)]
        return [[edges[k], 0, edges[k + 1], H] for k in range(len(edges) - 1)]
    return [[0, 0, W, H]]


def merge_combs(cells: List[List[int]]) -> Tuple[List[List[int]], Dict[int, List[List[int]]]]:
    """一排 ≥ 4 個緊鄰、大小相近的近正方形小格（例如統編的 8 個數字格）→ 合併成一格。
    回傳 (新的儲存格清單, {合併格索引: 各小格 bbox})；辨識時把各小格內部裁下來拼接（不含格線）。"""
    sq = sorted((i for i, c in enumerate(cells) if c[2] - c[0] <= 1.6 * (c[3] - c[1])), key=lambda i: cells[i][0])
    chains: List[List[int]] = []
    for i in sq:
        c = cells[i]; h, w = c[3] - c[1], c[2] - c[0]
        for ch in chains:
            p = cells[ch[-1]]; ph, pw = p[3] - p[1], p[2] - p[0]
            if (abs((p[1] + p[3]) - (c[1] + c[3])) / 2 <= 0.2 * h and abs(ph - h) <= 0.2 * h
                    and -2 <= c[0] - p[2] <= max(8, 0.3 * h) and abs(pw - w) <= 0.3 * max(pw, w)):
                ch.append(i); break
        else:
            chains.append([i])
    combs = [ch for ch in chains if len(ch) >= 4]
    drop = {i for ch in combs for i in ch}
    out = [c for i, c in enumerate(cells) if i not in drop]
    parts: Dict[int, List[List[int]]] = {}
    for ch in combs:
        bs = [cells[i] for i in ch]
        parts[len(out)] = bs
        out.append([min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)])
    return out, parts


def region_crop(img: np.ndarray, roi, parts=None, d: int = 4, vertical: bool = False) -> np.ndarray:
    """欄位的裁切圖。沒有 parts = 直接裁 roi（與 ocr_core.crop_roi 相同）；有 parts = 各小格內部水平拼接。
    vertical = 直書文字行：逆時針轉 90°（與 PaddleOCR 整頁流程對高 / 寬 ≥ 1.5 的文字行的處理相同），rec 才讀得到。"""
    H, W = img.shape[:2]
    if not parts:
        x0, y0, x1, y1 = roi
        c = img[max(0, y0):min(H, y1), max(0, x0):min(W, x1)].copy()
        return np.ascontiguousarray(np.rot90(c)) if vertical else c
    # 內縮量依小格大小（42 px 的格子 4 px；20 px 的小格只內縮 2 px，否則會切到數字）
    pieces = [img[p[1] + k:p[3] - k, p[0] + k:p[2] - k]
              for p in parts for k in [max(2, min(d, round(0.1 * min(p[2] - p[0], p[3] - p[1]))))]]
    h = max(p.shape[0] for p in pieces)
    out = []
    for p in pieces:
        if p.shape[0] < h:
            p = np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 255, np.uint8)])
        out += [p, np.full((h, d, 3), 255, np.uint8)]
    return np.hstack(out[:-1]).copy()


def _ink(img: np.ndarray, b, d: int = 0) -> Tuple[float, float]:
    """(深色像素比例, 深色像素中紅色的比例)；d = 內縮像素（避開格線）。"""
    c = img[max(0, b[1] + d):b[3] - d, max(0, b[0] + d):b[2] - d]
    if c.size == 0:
        return 0.0, 0.0
    ink = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) < 160
    n = int(ink.sum())
    if n == 0:
        return 0.0, 0.0
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    red = (cv2.inRange(hsv, (0, 45, 40), (12, 255, 255)) | cv2.inRange(hsv, (165, 45, 40), (180, 255, 255))) > 0
    return n / ink.size, float((red & ink).sum()) / n


TAX_OPTS = ("應稅", "零稅率", "免稅")
TAX_RX = {"應稅": re.compile(r"[應愿][稅税]"), "零稅率": re.compile(r"零[稅税]率"), "免稅": re.compile(r"免[稅税]")}
CHECK_SYM = re.compile(r"^[VvＶｖ✓✔√ˇXx×☑■]$")


def detect_tax_mark(img: np.ndarray, lines, boxes, cells) -> Optional[Tuple[str, List[int], float]]:
    """統一發票「課稅別」勾選（應稅 / 零稅率 / 免稅）→ (選項, 勾選區 roi, 信心度) 或 None。
    1) E1 讀到單獨的勾選符號（電子發票印的 V）→ 指給左邊最近的選項（左邊沒有、右邊是零稅率 → 應稅）。
    2) 否則量墨水：每個選項的勾選區 = 選項文字所在的格（沒有格線時用文字框往下延伸一個字高）＋ 右邊緊鄰、沒有文字的格；
       只數「深色且不飽和」的像素（手寫 ✓ 是黑 / 深灰；發票的印刷字與格線是紅或藍）並扣掉選項文字框；
       最多的那個要 ≥ 3 個字高的像素量、而且 ≥ 第二名的 2 倍才算勾選。"""
    opts = {}
    for li, (_, t, _) in enumerate(lines):
        # E1 常把選項和旁邊的字併成一行（「課稅別應稅」「應稅零稅率」，n03 還把「應」讀成「愿」）→ 在行內找選項，
        # 依字的位置比例估計它的框；長句（「※應稅、零稅率、免稅之銷售額…」說明）不算
        n = re.sub(r"[\s:：]", "", t)
        if not n or len(n) > 12:
            continue
        b = boxes[li]
        for o, rx in TAX_RX.items():
            m = rx.search(n)
            if m and o not in opts:
                w = (b[2] - b[0]) / len(n)
                opts[o] = [int(b[0] + w * m.start()), b[1], int(b[0] + w * m.end()), b[3]]
    if len(opts) < 2:
        return None
    h = float(np.median([b[3] - b[1] for b in opts.values()]))
    yc = float(np.median([(b[1] + b[3]) / 2 for b in opts.values()]))
    for li, (_, t, _) in enumerate(lines):                               # 1) 印刷 / 讀得到的勾選符號
        b = boxes[li]
        if CHECK_SYM.match(t.strip()) and abs((b[1] + b[3]) / 2 - yc) <= h:
            left = [(b[0] - ob[2], o) for o, ob in opts.items() if ob[2] <= b[0] + 3]
            if left:
                o = min(left)[1]
            elif "零稅率" in opts and opts["零稅率"][0] >= b[2] - 3:
                o = "應稅"
            else:
                continue
            return o, [min(b[0], opts.get(o, b)[0]), min(b[1], opts.get(o, b)[1]), b[2], max(b[3], opts.get(o, b)[3])], 0.95

    # 2) 墨水：每個選項的勾選區 = 從它的文字左緣到下一個選項的左緣（最後一個選項往右延伸一個平均間距），
    #    上下從文字上緣略上方到下緣下方 1.2 個字高——涵蓋「勾在右邊的格子」（二聯式）與「勾在文字下方」（三聯式）兩種版面
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mark = ((hsv[..., 2] < 120) & (hsv[..., 1] < 90)).astype(np.uint8)
    H, W = mark.shape
    order = sorted(opts.items(), key=lambda kv: kv[1][0])
    gaps = [order[i + 1][1][0] - order[i][1][0] for i in range(len(order) - 1)]
    step = float(np.mean(gaps)) if gaps else 3.0 * h
    def cell_top(b):                        # 上緣夾在選項所在格的上格線：上一列的手寫（大寫金額）不算進來
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hits = [c for c in cells if c[0] <= cx <= c[2] and c[1] <= cy <= c[3] and c[3] - c[1] <= 4 * h]
        return min(hits, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))[1] + 3 if hits else None
    score = {}
    for k, (o, b) in enumerate(order):
        x_end = order[k + 1][1][0] - 3 if k + 1 < len(order) else int(b[0] + step)
        top = cell_top(b)
        row_top = max(b[1] - int(0.3 * h), top if top is not None else 0)
        x0, y0, x1, y1 = max(0, b[0] - int(0.3 * h)), max(0, int(row_top - 1.5 * h)), min(W, x_end), min(H, int(b[3] + 1.2 * h))
        # 連通元件：重心在這一列（≥ 上格線）的才算——勾的長筆畫常穿出上格線，上一列手寫字（大寫「捌」）的長筆畫會伸進來，
        # 兩者都碰到格線，但前者的墨水大多在列內、後者大多在列外。
        # 不扣 E1 文字框：E1 常把手寫 ✓ 併進旁邊的文字行；印刷字是紅 / 藍色，已經不在「深色不飽和」遮罩裡
        n, lab, st, cen = cv2.connectedComponentsWithStats(mark[y0:y1, x0:x1], connectivity=8)
        ink = sum(int(st[i, cv2.CC_STAT_AREA]) for i in range(1, n) if cen[i][1] + y0 >= row_top)
        score[o] = (ink, [x0, max(y0, int(row_top)), x1, y1])
    ranked = sorted(score.items(), key=lambda kv: -kv[1][0])
    best, second = ranked[0][1][0], (ranked[1][1][0] if len(ranked) > 1 else 0)
    if best >= 3 * h and best >= 2 * max(1, second):
        return ranked[0][0], ranked[0][1][1], float(min(0.99, max(0.5, 1 - second / best)))   # 信心：第二名墨水比例越低越確定
    return None


def _band_ids(ys: List[float], tol: float) -> List[int]:
    """依 y 中心分橫帶：與該帶第一個的距離 ≤ tol 屬同一帶。"""
    ids = [0] * len(ys); b, start = -1, None
    for i in sorted(range(len(ys)), key=lambda i: ys[i]):
        if start is None or ys[i] - start > tol:
            b, start = b + 1, ys[i]
        ids[i] = b
    return ids


def analyze(img: np.ndarray, lines: List[Tuple[Any, str, float]],
            reader: Callable[[List[np.ndarray]], List[Dict[str, Any]]]) -> Dict[str, Any]:
    """reader：裁切圖清單 → rec-only 結果（{"text", "score"}）。runner 傳入有快取的 rec，之後 T0 軌道直接重用。"""
    H, W = img.shape[:2]
    cells, comb_parts = merge_combs(detect_cells_all(img))
    boxes = [_bbox(p) for p, _, _ in lines]
    lh = float(np.median([b[3] - b[1] for b in boxes])) if boxes else 30.0
    lband = _band_ids([(b[1] + b[3]) / 2 for b in boxes], 0.5 * lh)
    # 文字行 → 儲存格（取包含中心點的最小儲存格）
    cell_lines: Dict[int, List[int]] = {i: [] for i in range(len(cells))}
    free_lines = []
    # 直書文字行（高 ≥ 1.5 寬、≥ 2 字；電子發票左緣的「第二聯：扣抵聯」）：不歸入儲存格（整格橫向重讀會讀壞），
    # 當格外文字行、裁切時旋轉
    vert = {li for li, b in enumerate(boxes)
            if (b[3] - b[1]) >= 1.5 * (b[2] - b[0]) and len(re.sub(r"\s", "", lines[li][1])) >= 2}
    for li, b in enumerate(boxes):
        if li in vert:
            free_lines.append(li)
            continue
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        hits = [i for i, c in enumerate(cells) if c[0] <= cx <= c[2] and c[1] <= cy <= c[3]]
        if hits:
            ci = min(hits, key=lambda i: (cells[i][2] - cells[i][0]) * (cells[i][3] - cells[i][1]))
            cell_lines[ci].append(li)
        else:
            free_lines.append(li)
    # 幾乎全紅的文字行 = 章上文字 / 紅字（註記或紅色印刷）：歸到「章 / 紅字」組，不當表頭以外的值
    lred = [_ink(img, b)[1] for b in boxes]
    red = {li for li in range(len(lines)) if lred[li] > RED_ONLY}
    ink = [_ink(img, c, 5) for c in cells]
    # 多行儲存格（E1 文字行分屬 ≥ 2 個橫帶）：rec 一次只能讀一行 → 拆成各行，和格外文字行一起處理。
    # 偏紅的行（> 0.5，例如章字「VERIFIED」壓在黑色金額上 = 0.57）不算一行，避免「標籤：值」格被章拆開；
    # 但格內全部都是紅字行時（3INVOICE 的 K 欄：K. / 勿忘我 / 請蓋發票章），紅字行照算。
    # 被章蓋住的數字格（po_047：黑色 2743 ＋ 紅色章字）不適用，否則整格被拆開、ROI 被章字撐大
    def n_bands(v):
        if v and all(li in red for li in v):
            return len({lband[li] for li in v})
        return len({lband[li] for li in v if lred[li] <= 0.5})
    multi = {i for i, v in cell_lines.items() if n_bands(v) >= 2}
    loose = sorted(free_lines + [li for i in multi for li in cell_lines[i]], key=lambda li: (lband[li], boxes[li][0]))
    # 單行儲存格的文字 = rec-only 讀整格，不只用 E1 文字行的中心點指派：E1 可能把相鄰幾格偵測成同一行
    # （「名 數量 單價」→ 一行，中心點只落在其中一格），也可能漏字（「金額」只偵測到「額」）
    def croi(i, expand=False):
        """儲存格的 ROI：內縮 3 px 的格子。expand = 值的格子（明細的數量 / 單價 / 金額、標籤右邊的值）時，
        再擴大到包住指派給它、寬度 ≥ 60% 在格內、而且是黑 / 藍墨水（紅色比例 ≤ 0.45；數字行 0.31–0.39，
        框內含紅色格線；章字行 0.50–0.58）的文字行：
        手寫常常比印刷格子高（二聯式發票的單價 678 下半部超出格線，只裁格子會讀成 b08）。
        不擴大：表頭 / 標籤格（po_047 的「數量」表頭會被章字撐大而讀錯）、多行格、數字小格、章字。"""
        b = _inset(cells[i])
        if not expand or i in comb_parts or i in multi:
            return b
        c = cells[i]
        for li in cell_lines[i]:
            lb = boxes[li]
            if lred[li] <= 0.45 and min(lb[2], c[2]) - max(lb[0], c[0]) >= 0.6 * (lb[2] - lb[0]):
                b = [min(b[0], lb[0]), min(b[1], lb[1]), max(b[2], lb[2]), max(b[3], lb[3])]
        return [max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])]

    to_read = [i for i in range(len(cells)) if i not in multi and (cell_lines[i] or ink[i][0] >= INK_MIN)]
    # 格外文字行：只有可能是「標籤：值」的行（E1 有冒號）才在這裡重讀，其餘行的 rec-only 留給 TTA 的 T0 軌道（快取共用）
    lread = [li for li in loose if re.search(r"[:：]", lines[li][1])]
    crops = [region_crop(img, croi(i), comb_parts.get(i)) for i in to_read]
    recs = reader(crops + [region_crop(img, boxes[li], vertical=li in vert) for li in lread])
    # 被章蓋住（墨水 > 30% 紅色）又讀得不確定的格 → 再讀去章後的圖（= T1 軌道的裁切圖，快取共用），取分數高的
    redo = [k for k, i in enumerate(to_read) if ink[i][1] > 0.3 and recs[k]["score"] < 0.9]
    for k, r2 in zip(redo, reader([destamp(crops[k])[0] for k in redo])):
        if r2["text"].strip() and r2["score"] > recs[k]["score"]:
            recs[k] = r2
    # E1 文字：只取完整落在格內（寬度 ≥ 80% 在格內）、非紅色的行 → 跨格合併的行（「名數量單價」）不會造成誤判
    def inside(li, c):
        b = boxes[li]
        return min(b[2], c[2]) - max(b[0], c[0]) >= 0.8 * (b[2] - b[0])
    etext = {i: "" if i in multi else                    # 多行格已拆成各行處理，不再整格比對標籤
             " ".join(lines[li][1] for li in sorted(v, key=lambda li: boxes[li][0]) if li not in red and inside(li, cells[i]))
             for i, v in cell_lines.items()}
    ctext = {i: "" for i in range(len(cells))}
    cscore = {i: 0.0 for i in range(len(cells))}
    for i, r in zip(to_read, recs):
        ctext[i], cscore[i] = (r["text"].strip(), r["score"]) if r["text"].strip() else (etext[i], 0.0)
    ltext = {li: lines[li][1] for li in loose}
    ltext.update({li: (r["text"].strip() or lines[li][1]) for li, r in zip(lread, recs[len(to_read):])})
    red_line = {li for li in loose if li in red}
    # 標籤 / 表頭比對：rec-only 與 E1 兩種讀法都試（章壓在字上時 rec-only 可能讀成「Order t:」，E1 讀得到「Order Qty:」）
    def cell_label(i):
        for t in (ctext[i], etext[i]):
            m = match_label(t)
            if m:
                return m, t
        return None, ctext[i]

    # 儲存格分列（依 y 中心）
    hs = [c[3] - c[1] for c in cells]
    tol = 0.4 * (np.median(hs) if hs else 40)
    order = sorted(range(len(cells)), key=lambda i: (cells[i][1] + cells[i][3]) / 2)
    rows: List[List[int]] = []
    for i in order:
        cy = (cells[i][1] + cells[i][3]) / 2
        if rows and abs(cy - np.mean([(cells[j][1] + cells[j][3]) / 2 for j in rows[-1]])) <= tol:
            rows[-1].append(i)
        else:
            rows.append([i])
    rows = [sorted(r, key=lambda i: cells[i][0]) for r in rows]

    fields: List[Dict[str, Any]] = []
    used = set()

    def add(key, label, ftype, roi, group, row=None, disp_row=None, e1_text=None, cell=None, prefix=None, vertical=False,
            fixed=None):
        fields.append({"key": key, "label": label, "type": ftype, "roi": roi, "group": group, "row": row,
                       "disp_row": disp_row, "e1_override": e1_text, "cell": cell, "label_prefix": prefix,
                       "parts": comb_parts.get(cell) if cell is not None else None, "vertical": vertical,
                       "fixed": fixed})

    # 1) 表頭列與明細列
    n_rows = 0
    header_idx = None
    for ri, r in enumerate(rows):
        hk = {i: match_header(ctext[i]) or match_header(etext[i]) for i in r}
        if sum(1 for v in hk.values() if v in ("qty", "price", "amount", "part", "desc")) >= 2:
            header_idx, header = ri, {i: k for i, k in hk.items() if k}
            break
    table_box = None                                   # 明細表範圍：裡面的文字不套用內容規則（品名裡的數字不是統編）
    if header_idx is not None:
        used.update(header)
        cols = [(k, cells[i][0], cells[i][2]) for i, k in header.items()]
        table_box = [min(cells[i][0] for i in header), min(cells[i][1] for i in header),
                     max(cells[i][2] for i in header), max(cells[i][3] for i in header)]
        miss = 0
        for r in rows[header_idx + 1:]:
            if any(cell_label(i)[0] and cell_label(i)[0][0] in ("subtotal", "tax", "total") for i in r):
                break
            mapped, best_ov = {}, {}
            for i in r:
                c = cells[i]; w = c[2] - c[0]
                for k, x0, x1 in cols:
                    ov = min(c[2], x1) - max(c[0], x0)
                    if ov >= 0.6 * w and ov > best_ov.get(k, 0):     # 同一欄有多格時取重疊最多的
                        mapped[k], best_ov[k] = i, ov
            if sum(1 for k in mapped if k in ("qty", "price", "amount", "part", "desc")) < 2:
                # 對不上的列先跳過（收據的手寫「1140-」壓斷格線，總價表頭和第一列黏成一個高格子、自成一列）；
                # 連續 2 列對不上才算表格結束
                miss += 1
                if miss >= 2:
                    break
                continue
            miss = 0
            table_box[3] = max(table_box[3], max(cells[i][3] for i in mapped.values()))
            for k, i in mapped.items():
                used.add(i)
                if k in ("qty", "price", "amount", "part"):
                    add(f"r{n_rows}.{k}", f"第 {n_rows + 1} 列 {COL_LABEL[k]}", COL_TYPE[k], croi(i, True), "table",
                        row=n_rows, disp_row=n_rows, cell=i)
                elif k == "desc":
                    add(f"r{n_rows}.desc", f"第 {n_rows + 1} 列 品名", "text", croi(i, True), "table",
                        row=None, disp_row=n_rows, cell=i)
            n_rows += 1

    # 2) 標籤儲存格 → 右側的值
    seen_keys: Dict[str, int] = {}
    def uniq(key):
        seen_keys[key] = seen_keys.get(key, 0) + 1
        return key if seen_keys[key] == 1 else f"{key}_{seen_keys[key]}"
    for r in rows:
        for pos, i in enumerate(r):
            if i in used:
                continue
            m, txt = cell_label(i)
            if not m:
                continue
            if (content_role(ctext[i]) or ("",))[0] == "total_words":
                continue                             # 「合計新台幣 壹仟壹百肆拾元」：大寫金額和標籤同格，留給步驟 4
            key, zh, ftype = m
            used.add(i)
            group = "totals" if key in ("subtotal", "tax", "total", "total_words") else "header"
            val = re.split(r"[:：]", txt, maxsplit=1)
            if len(val) == 2 and val[1].strip():
                # 「標籤：值」寫在同一格 → 讀整格，辨識後再去掉標籤前綴（用字數比例切位置會切到字）
                e1v = re.split(r"[:：]", etext[i], maxsplit=1)[-1].strip()
                add(uniq(key), zh, ftype, croi(i), group, e1_text=e1v, cell=i, prefix=val[0])
                continue
            right = [j for j in r[pos + 1:] if j not in used and not cell_label(j)[0]]
            if ftype != "text":                      # 數值欄位：優先取有數字的格（營業稅右邊先是勾選框，再來才是金額）
                right = [j for j in right if re.search(r"\d", ctext[j])] or right
            if key == "total_words" and right:       # 大寫金額寫在右邊一整排「億 千 百 拾 萬 …元」的格子裡 → 整排當一個欄位
                used.update(right)
                add(uniq(key), zh, ftype, [min(cells[j][0] for j in right) + 3, min(cells[j][1] for j in right) + 3,
                                           max(cells[j][2] for j in right) - 3, max(cells[j][3] for j in right) - 3],
                    group)
                continue
            if right:
                j = right[0]; used.add(j)
                add(uniq(key), zh, ftype, croi(j, True), group, cell=j)

    # 3) 格外文字行 / 多行儲存格拆出的行：「標籤：值」；「標籤：」的值在同一橫帶右側（例如統編寫在 8 個小格裡）
    #    E1 和 rec-only 兩種讀法都試（E1 漏掉「買受人」的「買」時，rec-only 讀得到）
    used_lines = set()
    def v_overlap(a, c):
        return min(a[3], c[3]) - max(a[1], c[1]) >= 0.5 * min(a[3] - a[1], c[3] - c[1])
    for li in loose:                                 # 紅色印刷的標籤（收據）也要比對，所以不略過紅字行
        b, e1t = boxes[li], lines[li][1]
        hit = None
        for t in (ltext[li], e1t):
            ps = re.split(r"[:：]", t, maxsplit=1)
            if len(ps) == 2 and match_label(ps[0]):
                hit = (match_label(ps[0]), ps[0], ps[1].strip()); break
        if not hit:
            continue
        (key, zh, ftype), lab, val = hit
        group = "totals" if key in ("subtotal", "tax", "total", "total_words") else "header"
        if val:
            add(uniq(key), zh, ftype, list(b), group, e1_text=re.split(r"[:：]", e1t, maxsplit=1)[-1].strip(), prefix=lab)
            used_lines.add(li)
            continue
        cands = [(cells[j][0] - b[2], 0, j) for j in range(len(cells))
                 if j not in used and j not in multi and ctext[j] and cells[j][0] >= b[2] - 5 and v_overlap(b, cells[j])]
        cands += [(boxes[lj][0] - b[2], 1, lj) for lj in loose
                  if lj != li and lj not in used_lines and lj not in red_line and boxes[lj][0] >= b[2] - 5
                  and v_overlap(b, boxes[lj])]
        if cands:
            _, kind, j = min(cands)
            used_lines.add(li)
            if kind == 0:
                used.add(j); add(uniq(key), zh, ftype, croi(j, True), group, cell=j)
            else:
                used_lines.add(j); add(uniq(key), zh, ftype, list(boxes[j]), group, e1_text=lines[j][1])

    # 4) 其他有文字的儲存格、5) 其餘文字行：先依內容判斷角色（民國日期、發票號碼、統編、大寫金額），
    #    否則是一般文字；幾乎全紅的（章、紅字註記、紅色印刷）歸到「章 / 紅字」組——不丟掉，使用者也要看得到
    def add_text(roi, text, red=False, **kw):
        cx, cy = (roi[0] + roi[2]) / 2, (roi[1] + roi[3]) / 2
        in_table = table_box is not None and table_box[0] <= cx <= table_box[2] and table_box[1] <= cy <= table_box[3]
        cr = None if in_table else content_role(text)
        if cr:
            key, zh, ftype = cr
            add(uniq(key), zh, ftype, roi, "totals" if key == "total_words" else "header", **kw)
        elif red:
            add("text", "章 / 紅字", "text", roi, "stamp", **kw)
        else:
            add("text", "文字", "text", roi, "text", **kw)
    for i, c in enumerate(cells):
        if i in used or i in multi or not ctext[i]:
            continue
        if not cell_lines[i] and cscore[i] < 0.8:            # E1 沒偵測到、又讀得不確定的格（多半是格線殘影）
            continue
        add_text(croi(i), ctext[i], red=ink[i][1] > RED_ONLY, cell=i)
    for li in loose:
        if li in used_lines:
            continue
        add_text(list(boxes[li]), ltext[li], red=li in red_line, e1_text=lines[li][1], vertical=li in vert)

    tm = detect_tax_mark(img, lines, boxes, cells)          # 6) 課稅別勾選（值由幾何判斷，不經 rec）
    if tm:
        add("tax_type", "課稅別", "text", tm[1], "header", fixed=f"{tm[0]} ✓")
        fields[-1]["geo_conf"] = tm[2]

    for f in fields:                                         # 夾在頁面範圍內
        x0, y0, x1, y1 = f["roi"]
        f["roi"] = [max(0, x0), max(0, y0), min(W, max(x1, x0 + 4)), min(H, max(y1, y0 + 4))]
    # 閱讀順序：橫帶（y 中心）→ x；一般文字欄位依此順序編號
    bid = _band_ids([(f["roi"][1] + f["roi"][3]) / 2 for f in fields], 0.5 * lh)
    fields = [fields[i] for i in sorted(range(len(fields)), key=lambda i: (bid[i], fields[i]["roi"][0]))]
    n_text = 0
    for f in fields:
        if f["key"] == "text":
            f["key"] = f"text_{n_text}"; n_text += 1
    return {"fields": fields, "n_rows": n_rows, "cells": cells, "mode": "grid" if cells else "lines",
            "header_found": header_idx is not None}
