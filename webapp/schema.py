"""核銷 / 審核用固定欄位（Phase 14）。

只從管線已經讀到的內容「挑選」與「檢查」，不產生新字（零 VLM / 零 LLM）：
  候選 = 管線的欄位值（E4 / E5 / E6）＋ 整頁 OCR 的文字行 ＋ 知識層的推導（財政部登記名稱、已知買受人）
  每個固定欄位依「標籤、欄位角色、位置、格式、算術 / 查表一致性」打分，取最高分；找不到就留空並列入「待確認」。
唯一的「補全」：讀到的買受人是本公司名稱的開頭（例如手寫只讀到「國立」）→ 依本公司名稱補全並標「請確認」（查表，不是生成）。
欄位依據：統一發票使用辦法第 9 條（交易日期、品名、數量、單價、金額、銷售額、課稅別、稅額、總計；三聯式 / 電子計算機
發票須載明買受人名稱與統一編號）、發票字軌號碼、營業人統一發票專用章（賣方名稱、統編、地址）；收據與採購單依核銷 / 三方比對實務。
輸出：res["schema"] = {category, doc_type, slots: [...], items: [...], checks: [...], missing: [...], text}"""
import os
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

from fusion import key_text
from knowledge import (resources, find_taxids, tid_role, near, nfkc, lcs, DATE_RX, ROC_PREFIX, INV_FULL, COPY, COPY_NAME,
                       BUYER_LABEL, date_digits)
from ocr_core import taxid_valid, parse_cn_amount, round_half_up

# ------------------------------------------------------------------ 欄位定義
LABEL = {
    "doc_type": "文件類型", "invoice_no": "發票號碼", "doc_no": "單據號碼", "po_no": "採購單號", "date": "開立日期",
    "delivery_date": "交貨日期", "due_date": "付款期限", "period": "期別", "time": "時間",
    "seller": "賣方名稱", "seller_tax_id": "賣方統一編號", "seller_addr": "賣方地址", "seller_phone": "賣方電話",
    "buyer": "買受人名稱", "buyer_tax_id": "買受人統一編號", "items": "品項",
    "subtotal": "銷售額（未稅）", "tax": "營業稅", "total": "總計", "total_words": "總計（中文大寫）",
    "tax_type": "課稅別", "doc_copy": "聯別", "currency": "幣別", "random": "隨機碼",
    "from": "起站", "to": "到站", "vehicle_no": "車次 / 車號", "seat": "座位 / 車廂",      # [Phase 20] 交通票證
}
SLOTS = {
    "統一發票": ["doc_type", "invoice_no", "random", "date", "time", "period", "seller", "seller_tax_id", "seller_addr", "seller_phone",
              "buyer", "buyer_tax_id", "items", "subtotal", "tax", "total", "total_words", "tax_type", "doc_copy"],
    "收據": ["doc_type", "doc_no", "date", "seller", "seller_tax_id", "seller_addr", "seller_phone", "buyer", "items",
           "total", "total_words"],
    "採購單": ["doc_type", "po_no", "date", "delivery_date", "seller", "seller_tax_id", "buyer", "buyer_tax_id", "items",
            "subtotal", "tax", "total", "currency"],
    "國外發票": ["doc_type", "doc_no", "date", "due_date", "time", "seller", "seller_addr", "seller_phone", "seller_tax_id", "buyer",
             "items", "subtotal", "tax", "total", "currency"],      # [Phase 19] 加 time（收據常被分成「發票」；選填，沒有也不算缺）
    "國外收據": ["doc_type", "doc_no", "date", "time", "seller", "seller_addr", "seller_phone", "seller_tax_id", "items",
             "subtotal", "tax", "total", "currency"],
}
SLOTS["其他"] = SLOTS["收據"]
# [Phase 20] 車票、乘車證明（高鐵 / 台鐵 / 捷運 / 客運 / 計程車）：核銷要日期、金額、起訖站、車次 / 車號
SLOTS["交通票證"] = ["doc_type", "doc_no", "date", "time", "seller", "seller_tax_id", "from", "to", "vehicle_no", "seat",
                 "subtotal", "tax", "total", "buyer", "buyer_tax_id"]     # 高鐵電子票證證明有銷售額 / 營業稅額
# 核銷必要欄位：缺了就列入待確認
REQUIRED = {
    "統一發票": ["invoice_no", "date", "seller_tax_id", "total"],
    "收據": ["date", "seller", "total"],
    "採購單": ["po_no", "date", "seller", "total"],
    "國外發票": ["date", "seller", "total"],
    "國外收據": ["date", "seller", "total"],
    "其他": ["date", "total"],
    "交通票證": ["date", "total"],
}
OPTIONAL = {"time", "period", "due_date", "delivery_date", "currency", "random", "from", "to", "vehicle_no", "seat"}   # 沒找到也不顯示「未找到」

# ------------------------------------------------------------------ 樣式
# 英文標籤容許 OCR 常見錯字（TOTAL 的 O → 0 / 8 / Q：「SUB_T8TAL」）；印尼的餐飲稅 PB1 / PAJAK（Phase 15）
_TOTAL = r"T[O0Q8]T[A4]L"
R_SUB = re.compile(r"銷\s*售\s*額|小\s*計|未\s*稅|SUB[\s_\-]*" + _TOTAL + r"|NET\s*AMOUNT|" + _TOTAL + r"\s*EXCL", re.I)
R_TAX = re.compile(r"營\s*業\s*稅|稅\s*額|稅\s*金|(?<![A-Z])(?:TAX|GST|VAT|SST|PPN|PB1|PAJAK)(?![A-Z])", re.I)
R_TOT = re.compile(r"總\s*計|合\s*計|總\s*金\s*額|應\s*收|應\s*付|實\s*收|(?<!SUB)(?<!SUB )(?<!SUB_)" + _TOTAL + r"|AMOUNT\s*DUE|"
                   r"BALANCE\s*DUE|GRAND\s*" + _TOTAL + r"|NETT\s*" + _TOTAL, re.I)
# 國外稅號（Phase 15，下一步 #6）：標籤後面的英數字號碼（印度 GSTIN、馬來西亞 GST / SST、印尼 NPWP、歐盟 VAT、美國 EIN、新加坡 UEN…）
R_FOREIGN_TAXID = re.compile(r"(?:GSTIN|GST\s*(?:ID|REG(?:ISTRATION)?)?\s*(?:NO|NUMBER|#)?|SST\s*(?:ID|REG)?\s*(?:NO)?|VAT\s*(?:REG(?:ISTRATION)?\s*)?"
                             r"(?:NO|ID|NUMBER|#)|TAX\s*(?:ID|NO|REG(?:ISTRATION)?\s*NO)|NPWP|EIN|TIN|ABN|UEN)\s*[.:：#]?\s*"
                             r"([A-Z0-9][A-Z0-9.\-/ ]{6,24}[A-Z0-9])", re.I)
R_PAYMENT = re.compile(r"TOTAL\s*(?:QTY|QUANTITY|ITEMS?|DISCOUNT|SAVING)|CHANGE|CASH|TENDER|ROUNDING|PAID|"
                       r"找\s*零|找\s*錢|找\s*\$|^\s*找|收\s*錢|收\s*現|現\s*金|折\s*扣|數\s*量|信\s*用\s*卡", re.I)
R_DATE_LABEL = re.compile(r"開\s*立\s*日\s*期|發\s*票\s*日\s*期|日\s*期|(?<![A-Z])DATE(?![A-Z])", re.I)
R_NOT_ISSUE_DATE = re.compile(r"交\s*貨|到\s*期|截\s*止|DUE|DELIVERY|EXPIR|有效|起|止", re.I)
# 期別：「100年5-6月份」「115年11-12月」（電子發票沒有「份」）「一〇〇年五、六月份」「一〇〇年五六月份」
# 阿拉伯數字的兩個月份之間一定要有分隔（否則「100年12月」會被當成 1–2 月）
R_PERIOD = re.compile(r"([〇○零一二三四五六七八九十\d]{2,3})\s*年\s*(?:(\d{1,2})\s*[、,，\-~]\s*(\d{1,2})|"
                      r"([一二三四五六七八九十]{1,2})\s*[、,，\-~]?\s*([一二三四五六七八九十]{1,2}))\s*月\s*份?")
# [Phase 23] 電話後面的號碼範圍 / 分機（「(03)5545022~7」「#123」「轉 123」）是電話的一部分（環境檢驗報告的 GT 照印）
_PH_EXT = r"(?:\s*[~～]\s*\d{1,2}(?!\d)|\s*(?:#|轉|分機|ext\.?)\s*\d{1,5})?"
R_PHONE_LAB = re.compile(r"(?:TEL|電\s*話|☎|PHONE|手\s*機|行\s*動)\s*[:：.]?\s*(\(?\d{2,4}\)?[\s\-]?\d{3,4}[\s\-]?\d{3,4}" + _PH_EXT + ")", re.I)
# 沒有標籤的電話要有分隔（「02-2740-7000」「(02)2740-7000」）或是手機 09xx：連續 8 碼「03735202」是統編，不是電話
R_PHONE_BARE = re.compile(r"(?<!\d)((?:\(0\d{1,2}\)\s?\d{3,4}[\-\s]?\d{3,4}|0\d{1,2}[\-\s]\d{3,4}[\-\s]?\d{3,4}|"
                          r"09\d{2}[\-\s]?\d{3}[\-\s]?\d{3})(?!\d)" + _PH_EXT + ")")
R_PHONE = re.compile(R_PHONE_LAB.pattern + "|" + R_PHONE_BARE.pattern, re.I)
R_SERVICE = re.compile(r"0800|免付費|申訴|專線|客服|檢舉|服務|FAX|傳\s*真", re.I)
R_ADDR = re.compile(r"[縣市].{0,8}[區鄉鎮市]?.{0,12}[路街道].{0,10}號|[路街].{0,6}[段巷弄]?.{0,8}號", re.S)
R_CITY = re.compile(r"[縣市]")
R_ADDR_LABEL = re.compile(r"^\s*(?:地\s*址|住\s*址|ADDRESS|ADDR)\s*[:：]?\s*", re.I)
R_COMPANY = re.compile(r"(?:股份有限公司|有限公司|公司|企業社|實業社|商行|商號|工作室|事務所|營業所|中心|行|社|店|坊|館|郵局)$|"
                       r"(?:SDN\.?\s*BHD|BHD|LTD|LIMITED|INC|CORP|CO\.|ENTERPRISE|TRADING|STORE|MART|RESTAURANT|CAFE)",
                       re.I)
R_NOT_NAME = re.compile(r"統一發票|營業人|專用章|財政部|國稅局|收據專用章|發票專用章|說明|本單|郵戳")
R_LABEL_PREFIX = re.compile(r"^\s*(?:買\s*受\s*人|賣\s*方|營\s*業\s*人|名\s*稱|負\s*責\s*人|電\s*話|TEL|地\s*址|統\s*一\s*編\s*號|"
                            r"統\s*編|日\s*期|DATE|INVOICE\s*NO\.?|NO\.?|茲\s*證\s*明|台\s*照|抬\s*頭)\s*[:：.#]?\s*", re.I)
R_TWO_PART = re.compile(r"二\s*聯\s*式")
R_THREE_PART = re.compile(r"三\s*聯\s*式")
R_CURRENCY = [("TWD", re.compile(r"NT\$|新\s*[臺台]\s*幣|元")), ("MYR", re.compile(r"(?<![A-Z])RM\s?\d|MYR")),
              ("IDR", re.compile(r"(?<![A-Z])RP\.?\s?\d|IDR", re.I)), ("EUR", re.compile(r"€|EUR")),
              ("GBP", re.compile(r"£|GBP")), ("CNY", re.compile(r"¥|RMB|CNY|人民幣")), ("USD", re.compile(r"US\$|USD|\$"))]
MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}
R_EN_DATE = re.compile(r"(?<!\d)(\d{1,2})[\s\-/.]*([A-Za-z]{3,9})[\s\-/.,]*(\d{2,4})(?!\d)|"
                       r"(?<![A-Za-z])([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+(\d{4})(?!\d)")
R_TIME = re.compile(r"(?<!\d)([01]?\d|2[0-3])\s*[:：]\s*([0-5]\d)(?:\s*[:：]\s*([0-5]\d))?(?!\d)")
R_QP = re.compile(r"\(\s*\$?\s*(\d+(?:\.\d+)?)\s*\)\s*[*xX×]\s*(\d+)")          # 收銀機明細「($單價)*數量」
R_DOCNO = [re.compile(r"(?:NO|單\s*號|編\s*號|號\s*碼|INVOICE\s*#|RECEIPT\s*#|BILL\s*#|收\s*據\s*號)\s*[.:：#]?\s*([A-Z0-9][A-Z0-9\-/]{3,20})", re.I),
           re.compile(r"第?\s*([A-Z]{0,3}\d{4,12})\s*號")]


# ------------------------------------------------------------------ 候選
def _box(f):
    r = f.get("roi") or f.get("box")
    return [int(v) for v in r] if r else None


def collect(res, s) -> List[Dict[str, Any]]:
    """所有候選文字：欄位值（目前系統 s）＋ 整頁 OCR 文字行（欄位沒涵蓋的行才加，避免重複）。"""
    out, covered = [], []
    for f in res["fields"]:
        v = f["values"].get(s)
        if v is None or str(v).strip() == "":
            continue
        ki = (f.get("kb_info") or {}).get(s)
        if ki is None and s == "E6":                     # E6 沿用讀者 A 的值時，知識層的規則也沿用（kb_info 只記在 E4 / E5）
            base = (f.get("vlm") or {}).get("base") or "E4"
            if f["values"].get(base) == v:
                ki = (f.get("kb_info") or {}).get(base)
        out.append({"text": str(v), "n": nfkc(str(v)), "key": f["key"], "label": f.get("label") or "", "group": f["group"],
                    "type": f["type"], "box": _box(f), "src": f"field:{f['id']}", "fid": f["id"],
                    "kb": (ki or {}).get("rule"), "kb_derived": bool(f.get("kb_derived")),
                    "red": float(f.get("red_ratio") or 0.0), "e1": f.get("e1") or ""})
        if f.get("roi"):
            covered.append(_box(f))
    for i, ln in enumerate(res.get("lines") or []):
        b = ln["box"]
        if any(_overlap(b, c) > 0.6 for c in covered):
            continue
        out.append({"text": ln["text"], "n": nfkc(ln["text"]), "key": f"line_{i}", "label": "", "group": "line",
                    "type": "text", "box": b, "src": f"line:{i}", "fid": None, "kb": None, "kb_derived": False,
                    "red": 0.0, "e1": ln["text"]})
    return out


def _overlap(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def _yov(a, b) -> float:
    """兩個框在垂直方向的重疊（相對於較矮的框）。"""
    return max(0, min(a[3], b[3]) - max(a[1], b[1])) / max(1, min(a[3] - a[1], b[3] - b[1]))


def rows_of(cands) -> List[List[Dict[str, Any]]]:
    """同一橫帶的候選分成一列（垂直重疊 ≥ 0.5），列內依 x 排序。"""
    rows: List[List[Dict[str, Any]]] = []
    for c in sorted([c for c in cands if c["box"] and not c["kb_derived"]], key=lambda c: (c["box"][1], c["box"][0])):
        for r in rows:
            if _yov(r[0]["box"], c["box"]) >= 0.5:
                r.append(c); break
        else:
            rows.append([c])
    return [sorted(r, key=lambda c: c["box"][0]) for r in rows]


def row_label(res, c) -> Tuple[str, str, bool]:
    """(同列左邊的標籤文字, 正上方最近一行的文字, 這個數字是不是同列最右邊的數字)。
    收據常見「TOTAL (Qty 2.00) 60,000」：標籤屬於最右邊的金額，中間的數量 / 單價不拿標籤。"""
    lines = res.get("lines") or []
    box = c["box"]
    if not box:
        return "", "", True
    h = max(1, box[3] - box[1])
    row = [ln for ln in lines if _yov(ln["box"], box) >= 0.5]
    left = [ln for ln in row if ln["box"][2] <= box[0] + 0.3 * h]
    right_num = [ln for ln in row if ln["box"][0] >= box[2] - 0.3 * h and re.search(r"\d", ln["text"] or "")]
    above = [ln for ln in lines if ln["box"][3] <= box[1] + 0.3 * h and box[1] - ln["box"][3] <= 1.5 * h
             and min(ln["box"][2], box[2]) - max(ln["box"][0], box[0]) > 0.3 * min(box[2] - box[0], ln["box"][2] - ln["box"][0])]
    lab = " ".join(ln["text"] or "" for ln in sorted(left, key=lambda ln: ln["box"][0]))
    ab = (max(above, key=lambda ln: ln["box"][3])["text"] or "") if above else ""
    return lab, ab, not right_num


def context(res, c) -> str:
    """候選的標籤脈絡：欄位名稱 ＋ 自身文字 ＋ 左邊同列最近的一段 ＋ 正上方最近的一段（x 有重疊、距離 ≤ 1.5 字高）。"""
    lines = res.get("lines") or []
    box = c["box"]
    parts = [c["label"] if c["group"] not in ("text", "stamp", "line") else "", c["n"]]
    if box:
        h = max(1, box[3] - box[1])
        left = [ln for ln in lines if _yov(ln["box"], box) >= 0.5 and ln["box"][2] <= box[0] + 0.3 * h and box[0] - ln["box"][2] <= 8 * h]
        if left:
            parts.append(max(left, key=lambda ln: ln["box"][2])["text"] or "")
        above = [ln for ln in lines if ln["box"][3] <= box[1] + 0.3 * h and box[1] - ln["box"][3] <= 1.5 * h
                 and min(ln["box"][2], box[2]) - max(ln["box"][0], box[0]) > 0.3 * min(box[2] - box[0], ln["box"][2] - ln["box"][0])]
        if above:
            parts.append(max(above, key=lambda ln: ln["box"][3])["text"] or "")
    return " ".join(p for p in parts if p)


# ------------------------------------------------------------------ 數值 / 日期解析
def amount_of(s: Optional[str]) -> Optional[Decimal]:
    """金額字串 → Decimal：1,234 / 1.234,56（歐式）/ 36.000（印尼千分位）/ $8.000（新台幣沒有 3 位小數）/ RM 12.50。"""
    t = nfkc(s or "").upper()
    t = re.sub(r"\(?\s*\d+(?:\.\d+)?\s*%\s*\)?", " ", t)          # 稅率「GST(7%) : 45.21」的 7% 不是金額
    t = re.sub(r"(?<![\d.,])\.(\d{2})(?!\d)", r"0.\1", t)         # 「TAX .70」→ 0.70
    t = re.sub(r"(NT\$|US\$|RM|RP\.?|MYR|IDR|USD|EUR|TWD|元整?|整|\$|€|£|¥)", " ", t)
    t = re.sub(r"[^\d,.\-\s]", " ", t).strip()
    m = re.findall(r"-?\d[\d,.]*", t)
    if len(m) != 1:
        return None
    x = m[0].strip(".,").lstrip("-")
    if not x:
        return None
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d{1,2}", x):                  # 1.234,56
        x = x.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?", x):            # 1,234.56
        x = x.replace(",", "")
    elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", x):                         # 36.000 / 8.000（千分位點）
        x = x.replace(".", "")
    elif re.fullmatch(r"\d+,\d{1,2}", x):                                 # 12,50（歐式小數逗號）
        x = x.replace(",", ".")
    elif not re.fullmatch(r"\d+(?:\.\d{1,2})?", x):
        return None
    try:
        return Decimal(x)
    except InvalidOperation:
        return None


R_YMD = re.compile(r"(?<!\d)(\d{3,4})\s*(?:年|[-./])\s*(\d{1,2})\s*(?:月|[-./])\s*(\d{1,2})(?!\d)")     # 2011/06/21、100-06-02、100年5月20日
R_ROC2 = re.compile(r"(?<!\d)(\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})")                                  # 99年12月31日
R_DMY4 = re.compile(r"(?<!\d)(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*((?:19|20)\d{2})")                  # 25/12/2018（後面可接時間）
R_DMY2 = re.compile(r"(?<!\d)(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{2})(?!\d)")                     # 12-01-19、11/30/16


def parse_date(s: str, order: str = "DMY") -> Optional[Tuple[str, str]]:
    """日期字串 → (ISO yyyy-mm-dd, 原文片段)。民國年（≤ 200）+ 1911；日 / 月 / 年（order = DMY，馬來西亞、印尼）或 月 / 日 / 年
    （order = MDY，美國收據）；第一個數字 > 12 時自動判斷；英文月份；不合理（月 > 12、日 > 31）→ None。"""
    t = nfkc(s or "")
    t = ROC_PREFIX.sub("", t)
    ok = lambda y, mo, d: 1950 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31
    for m in R_YMD.finditer(t):
        y, mo, d = (int(g) for g in m.groups())
        y = y + 1911 if 31 < y <= 200 else y
        if ok(y, mo, d):
            return f"{y:04d}-{mo:02d}-{d:02d}", m.group(0)
    for m in R_ROC2.finditer(t):
        y, mo, d = (int(g) for g in m.groups())
        if ok(y + 1911, mo, d):
            return f"{y + 1911:04d}-{mo:02d}-{d:02d}", m.group(0)
    for rx, y2 in ((R_DMY4, False), (R_DMY2, True)):
        for m in rx.finditer(t):
            a, b, y = (int(g) for g in m.groups())
            y = y + 2000 if y2 else y
            d, mo = (a, b) if order == "DMY" else (b, a)
            if mo > 12 and d <= 12:
                d, mo = mo, d
            if ok(y, mo, d):
                return f"{y:04d}-{mo:02d}-{d:02d}", m.group(0)
    for m in R_EN_DATE.finditer(t):
        if m.group(1):
            d, mon, y = int(m.group(1)), m.group(2)[:3].upper(), int(m.group(3))
        else:
            mon, d, y = m.group(4)[:3].upper(), int(m.group(5)), int(m.group(6))
        if mon in MONTHS and 1 <= d <= 31:
            y = y + 2000 if y < 100 else y
            return f"{y:04d}-{MONTHS[mon]:02d}-{d:02d}", m.group(0)
    return None


def clean_text(s: str) -> str:
    t = nfkc(s or "")
    for _ in range(2):
        t = R_LABEL_PREFIX.sub("", t)
    t = t.strip(" :：;；,，.()（）")
    return re.sub(r"\s+", " ", t)


def _digits(s):
    return re.sub(r"\D", "", nfkc(s or ""))


# ------------------------------------------------------------------ 文件類型
def _classify_text(T: str) -> Optional[Tuple[str, str]]:
    if "電子發票證明聯" in T:
        return "統一發票", "電子發票證明聯"
    if "收銀機" in T and "發票" in T:
        part = "三聯式" if R_THREE_PART.search(T) or "扣抵聯" in T else "二聯式"
        return "統一發票", f"收銀機統一發票（{part}）"
    if "電子計算機" in T and "發票" in T:
        return "統一發票", "電子計算機統一發票（三聯式）" if R_THREE_PART.search(T) or "扣抵聯" in T else "電子計算機統一發票"
    if "免用統一發票" in T:
        return "收據", "免用統一發票收據"
    if R_THREE_PART.search(T) and "發票" in T:
        return "統一發票", "統一發票（三聯式）"
    if R_TWO_PART.search(T) and "發票" in T:
        return "統一發票", "統一發票（二聯式）"
    # [Phase 20] 交通票證（在「證明單」之前：「高鐵購(退)票/搭乘證明單」是車票類，「郵局購買票品證明單」仍是收據類）
    if re.search(r"高鐵|台灣高速鐵路|臺灣高速鐵路|THSR", T):
        return "交通票證", "高鐵電子車票證明" if "電子" in T else ("高鐵乘車證明" if "證明" in T else "高鐵車票")
    if re.search(r"[台臺]鐵|[台臺]灣鐵路|(?<![A-Z])TRA(?![A-Z])", T):
        return "交通票證", "台鐵車票"
    if re.search(r"捷運|(?<![A-Z])(?:METRO|MRT)(?![A-Z])", T):
        return "交通票證", "捷運乘車證明"
    if re.search(r"計程車|(?<![A-Z])TAXI(?![A-Z])", T):
        return "交通票證", "計程車乘車證明"
    if re.search(r"客運|巴士|(?<![A-Z])BUS(?![A-Z])", T) and re.search(r"票|乘車", T):
        return "交通票證", "客運車票 / 購票證明"
    if re.search(r"乘車證明|乗車駅?証明|搭乘證明|乘車券|車票", T):
        return "交通票證", "乘車證明"
    if re.search(r"單程票|來回票|標準廂|商務廂|自由座|對號座|Non-reserved|車次\s*Train", T, re.I):
        return "交通票證", "車票"                       # 高鐵票面沒有印「高鐵」：用票面固定的字（單程票、標準廂、自由座）
    m = re.search(r"[一-鿿]{0,8}證明單", T)
    if m:
        return "收據", m.group(0)
    if re.search(r"採購單|訂購單|PURCHASEORDER|採購訂單", T):
        return "採購單", "採購單"
    return None


def classify(res, cands) -> Tuple[str, str]:
    """先看標題（頁面上方 30%、短的文字），再看整頁關鍵字；「不須另開立統一發票」這類說明文字不能讓證明單變成發票。"""
    H = res.get("height") or 1
    titles = [c for c in cands if c["box"] and c["box"][1] < 0.3 * H and len(key_text(c["text"])) <= 20]
    for group in (titles, cands):
        r = _classify_text(key_text(" ".join(c["n"] for c in group)))
        if r:
            return r
    T = key_text(" ".join(c["n"] for c in cands if len(key_text(c["text"])) <= 30))
    n_cjk = len(re.findall(r"[一-鿿]", " ".join(c["n"] for c in cands)))
    # 「2 碼英文 ＋ 8 碼數字」也會是國外收據的單號（SROIE：CS00031663、SO00022185）→ 要有中文內容才當統一發票
    if "統一發票" in T or (n_cjk >= 15 and any(INV_FULL.search(c["n"].upper()) for c in cands if c["key"] == "invoice_no")):
        W = res.get("width") or 1
        if W / H < 0.45:                                # 窄長的熱感紙 / 收銀機紙卷（標題常只讀到一兩個字）
            return "統一發票", "收銀機統一發票（二聯式）"
        return "統一發票", "統一發票"
    if "收據" in T or "收款" in T:
        return "收據", "收據"
    if re.search(r"TAXINVOICE|INVOICE", T):
        return "國外發票", "Invoice"
    if re.search(r"RECEIPT|CASHBILL|(?<![A-Z])BILL", T):
        return "國外收據", "Receipt"
    if re.search(r"[A-Z]{4,}", T) and len(re.findall(r"[一-鿿]", T)) < 5:
        return "國外收據", "Receipt"
    return "其他", "其他單據"


# ------------------------------------------------------------------ 各欄位
def _slot(value, cand=None, rule="", conf=0.0, disp=None, **kw):
    d = {"value": value, "display": disp if disp is not None else value, "rule": rule, "conf": round(float(conf), 3),
         "src": cand["src"] if cand else None, "fid": cand["fid"] if cand else None, "box": cand["box"] if cand else None}
    d.update(kw)
    return d


def find_invoice_no(cands, rows):
    best = None
    for c in cands:
        m = INV_FULL.search(c["n"].upper())
        if m:
            sc = 1.0 if c["key"] == "invoice_no" else 0.85
            if best is None or sc > best[0]:
                best = (sc, m.group(1) + m.group(2), c, "字軌 2 碼英文 ＋ 8 碼數字")
    if best is None:                                   # 字軌與號碼被拆成兩段（「UK」「28307695」在同一列相鄰）
        for r in rows:
            for a, b in zip(r, r[1:]):
                if re.fullmatch(r"[A-Z]{2}", a["n"].strip().upper()) and re.fullmatch(r"\d{8}", re.sub(r"\s", "", b["n"])):
                    best = (0.8, a["n"].strip().upper() + re.sub(r"\s", "", b["n"]), b, "同一列相鄰的字軌 ＋ 8 碼號碼")
                    break
    return _slot(best[1], best[2], best[3], best[0]) if best else None


def find_doc_no(res, cands, key="doc_no"):
    if key == "po_no":
        for c in cands:
            if c["key"] == "po_no":
                return _slot(clean_text(c["text"]), c, "版面角色：採購單號", 0.95)
    H = res.get("height") or 1
    best = None
    for c in cands:
        if R_PHONE.search(c["n"]) or len(c["n"]) > 40:
            continue
        for i, rx in enumerate(R_DOCNO):
            m = rx.search(c["n"])
            if m and re.search(r"\d{3}", m.group(1)):
                sc = (0.8 if i == 0 else 0.7) + (0.1 if c["box"] and c["box"][1] < 0.25 * H else 0)
                if best is None or sc > best[0]:
                    best = (sc, m.group(1), c)
        # 標籤在左邊另一格或正上方（「Invoice No」／「INV17967327」）
        tok = re.fullmatch(r"\s*#?\s*([A-Z0-9][A-Za-z0-9\-/]{4,20})\s*", c["n"])
        if tok and re.search(r"\d{3}", tok.group(1)) and not parse_date(c["n"]):
            lab, ab, _ = row_label(res, c)
            if re.search(r"(?:INVOICE|RECEIPT|BILL|DOC(?:UMENT)?|ORDER)\s*(?:NO|NUMBER|#)|單\s*號|號\s*碼|^\s*NO\.?\s*:?\s*$", lab + " | " + ab, re.I):
                sc = 0.75 + (0.1 if c["box"] and c["box"][1] < 0.3 * H else 0)
                if best is None or sc > best[0]:
                    best = (sc, tok.group(1), c)
    return _slot(best[1], best[2], "「No / 第…號」編號", best[0]) if best else None


def find_dates(res, cands, want="issue", order="DMY"):
    """回傳依分數排序的日期候選：(score, iso, raw, cand)。"""
    out = []
    H = res.get("height") or 1
    for c in cands:
        if c["key"] in ("tax_id", "invoice_no") or c["type"] in ("money", "int", "taxid") or c["kb_derived"]:
            continue
        if R_PERIOD.search(c["n"]) and not re.search(r"\d+\s*日", c["n"]):
            continue
        if len(c["n"]) > 40:                           # 說明文字裡的日期（「自5月1日起」）
            continue
        p = parse_date(c["n"], order)
        if not p:
            continue
        iso, raw = p
        lab, ab, _ = row_label(res, c)
        ctx = c["n"] + " " + lab + " " + (ab if not re.search(r"\d", ab) else "")
        sc = 0.5
        if c["type"] == "date" or c["key"] == "date":
            sc += 0.3
        if R_DATE_LABEL.search(ctx) or ROC_PREFIX.search(c["n"]):
            sc += 0.2
        nid = bool(R_NOT_ISSUE_DATE.search(ctx))
        if want == "issue" and nid:
            sc -= 0.5
        if want != "issue" and not nid:
            sc -= 0.5
        if c["box"] and c["box"][1] < 0.5 * H:
            sc += 0.05
        if R_PHONE.search(c["n"]) and not re.search(r"[年月日]", c["n"]):
            sc -= 0.3
        out.append((sc, iso, raw, c))
    out.sort(key=lambda x: -x[0])
    return out


def find_period(cands):
    for c in cands:
        m = R_PERIOD.search(c["n"])
        if m:
            return _slot(m.group(0).replace(" ", ""), c, "統一發票期別（兩個月一期）", 0.9)
    return None


R_TIME_DOT = re.compile(r"(?<![\d.])([01]?\d|2[0-3])\s*\.\s*([0-5]\d)\s*(?:AM|PM)", re.I)   # [Phase 19]「11.39AM」：點也可以，但要有 AM / PM（否則是金額）


def find_time(cands):
    best = None
    for c in cands:
        m = R_TIME.search(c["n"]) or R_TIME_DOT.search(c["n"])
        if not m or R_PHONE_BARE.search(c["n"]):
            continue
        sc = 0.8 if (parse_date(c["n"]) or re.search(r"TIME|時間", c["n"], re.I)) else 0.6
        if best is None or sc > best[0]:
            best = (sc, f"{int(m.group(1)):02d}:{m.group(2)}", c)
    return _slot(best[1], best[2], "時間樣式", best[0]) if best else None


def find_taxid_roles(res, s, cands, category, doc_type):
    """所有統編候選與角色：[tid, role, conf, cand, info, valid]。
    角色：已知買受人（本公司）→ 買方；旁邊有「買受人」→ 買方；在章裡 / 紅字 / 旁邊有「營業人、專用章、負責人」→ 賣方；
    二聯式、收銀機、收據、國外單據 → 賣方（只印賣方的統編）；三聯式表頭（不在章裡）→ 買方；其餘 → 賣方。"""
    reg, known = resources()
    hits, seen = [], set()
    for tid, info, src, run in find_taxids(res, s, reg, known):
        c = next((x for x in cands if x["fid"] == src["id"]), None)
        hits.append([tid, "buyer" if (info or {}).get("known") else tid_role(res, src), 0.95, c, info, True])
        seen.add(tid)
    for c in cands:                                    # 登記資料查不到（歇業、舊單據）但有標籤 / 在章裡的 8 碼
        if c["kb_derived"]:
            continue
        t = R_PHONE.sub(" ", c["n"]) if not c["kb"] == "taxid_label" else c["n"]
        for m in re.finditer(r"(?<!\d)(\d{8})(?!\d)", re.sub(r"(?<=\d)[\s\-](?=\d)", "", t)):
            tid = m.group(1)
            if tid in seen:
                continue
            f = next((f for f in res["fields"] if f["id"] == c["fid"]), None)
            if f and tid in date_digits(f["values"].get(s), f.get("e1")):
                continue                                # [Phase 20] 統編欄型別把「2019.12.03」正規化成 20191203 → 是日期，不是統編
            ok = taxid_valid(tid) or taxid_valid(tid, 10)
            ctx = context(res, c)
            if c["box"]:                                # 整頁 OCR 把標籤與號碼讀成同一行（「統一編載0(434553」）
                ctx += " " + " ".join(ln["text"] or "" for ln in res.get("lines") or [] if _overlap(c["box"], ln["box"]) > 0.5)
            labeled = bool(re.search(r"統\s*一?\s*編|統\s*編|TAX\s*ID|GST|VAT", ctx, re.I)) or c["type"] == "taxid" \
                or c["kb"] == "taxid_label"
            mine = tid in (known or {})                 # 本公司統編：不需要標籤（「買受人：03735202」）
            if not mine and not labeled and not (ok and (c["group"] == "stamp" or c["red"] > 0.3)):
                continue
            if not ok and not labeled and not mine:
                continue
            src = next((f for f in res["fields"] if f["id"] == c["fid"]), {"roi": c["box"], "group": c["group"]})
            role = "buyer" if tid in known else (tid_role(res, src) if c["fid"] is not None else None)
            hits.append([tid, role, (0.75 if ok else 0.5) if labeled else 0.6, c, reg.get(tid) if reg else None, ok])
            seen.add(tid)
    two_part = category in ("收據", "國外收據", "國外發票") or "二聯" in doc_type or "收銀機" in doc_type
    has_known = any(h[0] in (known or {}) for h in hits)
    for h in hits:
        if has_known and h[0] not in known and h[1] == "buyer":
            h[1] = None                                 # 頁面上有本公司統編（= 買方）→ 其他統編不會是買方（「買受人為非營業人者本聯作廢」不算）
        if h[1]:
            continue
        c = h[3]
        if c and (c["group"] == "stamp" or c["red"] > 0.3):
            h[1] = "seller"
        elif two_part:
            h[1] = "seller"
        elif c and c["key"] == "tax_id" and "三聯" in doc_type:
            h[1] = "buyer"
        else:
            h[1] = "seller"
    hits.sort(key=lambda h: (h[0] not in (known or {}), -h[2]))   # 本公司統編優先、其次信心高的
    return hits


def registry_name_for(res, s, tid):
    for f in res["fields"]:
        if f.get("kb_derived") and f["key"] == f"registry_{tid}":
            return f["values"].get(s), f
    return None, None


def _name_cands(cands, known):
    for c in cands:
        if c["kb_derived"] or c["group"] == "vlm":
            continue
        t = clean_text(c["text"])
        kt = key_text(t)
        if len(kt) < 2 or len(t) > 40 or R_NOT_NAME.search(t) or BUYER_LABEL.match(c["n"]):
            continue
        if known and any(lcs(kt, key_text(n)) >= 0.8 * len(key_text(n)) for n in known.values()):
            continue                                       # 已知買受人（本公司）不是賣方
        yield c, t


def find_seller(res, s, cands, tids, category):
    reg, known = resources()
    H = res.get("height") or 1
    st = next((h for h in tids if h[1] == "seller"), None)
    reg_name = None
    if st:
        info = (st[4] or (reg.get(st[0]) if reg else None)) or {}
        reg_name = info.get("name") if not info.get("known") else None
    if reg_name:                                        # 頁面上印的名稱與登記名稱相近 → 用印的（核銷看單據上的名稱）
        kn = key_text(reg_name)
        best = None
        for c, t in _name_cands(cands, known):
            kt = key_text(t)
            L = lcs(kt, kn)
            if L >= 0.6 * max(len(kt), 1) and L >= 0.5 * len(kn) and (best is None or L > best[0]):
                best = (L, t, c)
        if best:
            same = key_text(best[1]) == kn
            return _slot(best[1], best[2], f"頁面上的名稱（與賣方統編 {st[0]} 的財政部登記名稱" + ("一致）" if same else "相近）"),
                         0.95 if same else 0.85, registry_name=reg_name)
        v, f = registry_name_for(res, s, st[0])
        c = next((x for x in cands if f and x["fid"] == f["id"]), None)
        return _slot(reg_name, c, f"依賣方統編 {st[0]} 查財政部營業登記（頁面上沒讀到名稱）", 0.85, registry_name=reg_name)
    best = None                                         # 章 / 頁首的商號名稱（公司、行、社、店…結尾）
    for c, t in _name_cands(cands, known):
        if not R_COMPANY.search(t):
            continue
        sc = 0.6 + (0.2 if (c["group"] == "stamp" or c["red"] > 0.3) else 0) + \
            (0.1 if c["box"] and c["box"][1] < 0.25 * H else 0) + min(0.1, 0.01 * len(t))
        if category.startswith("國外") and c["box"]:
            sc += 0.2 * (1 - min(1, c["box"][1] / (0.3 * H)))
        if best is None or sc > best[0]:
            best = (sc, t, c)
    if best:
        # 名稱被拆成兩段（「金旺」「旺興實業社」）→ 前一段結尾與後一段開頭重疊、或緊鄰在左 → 合併
        bb = best[2]["box"]
        for c in cands:
            t = clean_text(c["text"])
            if c is best[2] or c["kb_derived"] or not c["box"] or not bb or not t or len(t) > 6 or re.search(r"[\d:：]", t):
                continue
            h = max(1, bb[3] - bb[1])
            left_adj = _yov(c["box"], bb) >= 0.5 and -0.5 * h <= bb[0] - c["box"][2] <= 1.5 * h and \
                c["box"][0] < bb[0] and len(t) <= 3
            if (t[-1:] == best[1][:1] and near(c["box"], bb, 3)) or left_adj:
                merged = t + best[1][1:] if t[-1:] == best[1][:1] else t + best[1]
                return _slot(merged, best[2], "章 / 頁首的商號名稱（合併相鄰的兩段）", best[0] - 0.1)
        return _slot(best[1], best[2], "章 / 頁首的商號名稱", best[0])
    return None


R_TITLE_EN = re.compile(r"\b(INVOICE|RECEIPT|TAX|BILL|CASH|WELCOME|THANK|TABLE|ORDER|CHECK|CASHIER|SALES|COPY|ORIGINAL|DATE|"
                        r"TIME|TEL|PHONE|FAX|GST|REG|PAGE|TOTAL|STATEMENT|QUOTATION|DELIVERY|COMMERCIAL|PROFORMA|SIMPLIFIED|"
                        r"MEMBER|SERVER|GUEST|STORE\s*#|TERMINAL)\b", re.I)
R_ADDR_EN = re.compile(r"\b(JALAN|JLN|TAMAN|LOT|ROAD|RD|STREET|ST|AVE|AVENUE|BLVD|BOULEVARD|LANE|LN|DRIVE|DR|HWY|HIGHWAY|SUITE|"
                       r"STE|FLOOR|FLR|BLDG|BUILDING|PLAZA|KAWASAN|PERSIARAN|LORONG|SEKSYEN|BANDAR|KAMPUNG|KG|JOHOR|SELANGOR|"
                       r"KUALA|LUMPUR|PENANG|MELAKA|PERAK|PAHANG|KEDAH|SABAH|SARAWAK|DARUL|EHSAN|PUCHONG|PETALING|JAYA|KLANG|"
                       r"CHERAS|KEPONG|AMPANG|SUBANG|JAKARTA|BANDUNG|SURABAYA|PARKWAY|PKWY|WAY|COURT|CT|SQUARE|SQ)\b\.?|"
                       r"\bNO\.?\s*\d|\b\d{5}\b|\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b", re.I)
R_ADDR_STOP = re.compile(r"TEL|PHONE|FAX|GST|\bREG\b|SST|INVOICE|RECEIPT|DATE|CASHIER|TABLE|DOC|BILL|ORDER|EMAIL|WWW|HTTP|@", re.I)
R_PHONE_US = re.compile(r"(?<!\d)(\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]\d{4})(?!\d)")


def find_foreign_taxid(cands):
    """國外單據的賣方稅號：GSTIN / GST / SST / VAT / NPWP / EIN… 標籤後面、至少含 6 個數字的號碼（去掉空白）。"""
    best = None
    for c in cands:
        m = R_FOREIGN_TAXID.search(c["n"])
        if not m:
            continue
        v = re.sub(r"\s+", "", m.group(1)).strip(".-/")
        if len(re.findall(r"\d", v)) < 6:
            continue
        sc = 0.8 + (0.1 if re.search(r"GSTIN|GST|VAT|NPWP", c["n"], re.I) else 0)
        if best is None or sc > best[0]:
            best = (sc, v, c)
    return _slot(best[1], best[2], "國外稅號標籤（GSTIN / GST / SST / VAT / NPWP / EIN…）", best[0]) if best else None


def find_seller_foreign(res, cands):
    """國外收據 / 發票的店名：頁面上方 35%、字最大、大寫、像公司名稱（SDN BHD、LTD…）的那一行；標題字（INVOICE、RECEIPT…）與
    小寫的人名扣分。"""
    H = res.get("height") or 1
    hs = sorted(c["box"][3] - c["box"][1] for c in cands if c["box"])
    med = hs[len(hs) // 2] if hs else 1
    best = None
    for c in cands:
        if not c["box"] or c["kb_derived"] or c["box"][1] > 0.35 * H:
            continue
        t = clean_text(c["text"])
        kt = key_text(t)
        if len(kt) < 3 or len(t) > 60 or re.search(r"\d{4,}", t) or R_PHONE.search(t) or parse_date(t):
            continue
        comp = bool(R_COMPANY.search(t))
        if R_ADDR_EN.search(t) and not comp:
            continue
        letters = re.findall(r"[A-Za-z]", t)
        upper = sum(ch.isupper() for ch in letters) / max(1, len(letters))
        sc = 0.4 + 0.125 * min(2.0, (c["box"][3] - c["box"][1]) / max(1, med)) + 0.15 * upper + 0.25 * comp + \
            0.15 * (1 - c["box"][1] / (0.35 * H))
        if R_TITLE_EN.search(t) and not comp:
            sc -= 0.4
        if letters and upper < 0.3:
            sc -= 0.2
        if best is None or sc > best[0]:
            best = (sc, t, c)
    return _slot(best[1], best[2], "頁首的店名（字最大 / 大寫 / 公司字尾）", min(0.85, best[0])) if best else None


def find_addr_en(res, cands, seller_slot):
    """英文地址：店名下面連續幾行含街道 / 州名 / 郵遞區號的文字（跳過公司登記號碼行），遇到電話、GST、日期、單號就停。"""
    H = res.get("height") or 1
    sb = (seller_slot or {}).get("box")
    start = sb[3] - 2 if sb else 0
    block, first, started = [], None, False
    for r in rows_of([c for c in cands if c["box"]]):
        y0 = r[0]["box"][1]
        if y0 < start:
            continue
        if y0 > 0.45 * H:
            break
        t = " ".join(c["n"] for c in r).strip()
        stop = R_ADDR_STOP.search(t) or R_PHONE.search(t) or R_PHONE_US.search(t)
        if stop:
            if started:
                break
            continue
        if re.fullmatch(r"[\s(]*[A-Z0-9 .]*\d{4,8}\s*-\s*[A-Z][\s)]*", t, re.I):      # 公司登記號碼「789417-W」
            continue
        if R_ADDR_EN.search(t) or (started and len(t.split()) <= 4 and not re.search(r"\d{6,}", t)):
            block.append(t.strip(" ,")); started = True; first = first or r[0]
        elif started:
            break
    return _slot(", ".join(block), first, "英文地址區塊（街道 / 州 / 郵遞區號）", 0.75) if block else None


def find_buyer(res, s, cands, tids):
    reg, known = resources()
    for c in cands:
        if c["key"] == "buyer_known" or c["kb"] == "known_buyer":
            return _slot(clean_text(c["text"]), c, "已知買受人（本公司名稱 / 統編）", 0.95)
    for c in cands:                                     # 讀值裡含本公司名稱（「茲證明 國立臺灣師範大學」）
        for tid, name in (known or {}).items():
            if key_text(name) and key_text(name) in key_text(c["text"]):
                return _slot(name, c, "讀值含本公司名稱", 0.9)
    bt = next((h for h in tids if h[1] == "buyer"), None)
    if bt:
        if bt[0] in (known or {}):
            return _slot(known[bt[0]], bt[3], f"買受人統編 {bt[0]} 是本公司", 0.9)
        v, f = registry_name_for(res, s, bt[0])
        if v:
            c = next((x for x in cands if x["fid"] == f["id"]), None)
            return _slot(v, c, f"依買受人統編 {bt[0]} 查財政部營業登記", 0.85)
    for c in cands:
        if re.search(r"作\s*廢|非\s*營\s*業\s*人|註\s*記|扣\s*抵", c["n"]):
            continue                                    # 「買受人為非營業人者本聯作廢」「買受人註記欄」是說明文字
        if c["key"] == "buyer" or BUYER_LABEL.match(c["n"]) or re.match(r"\s*(?:BILL|SOLD)\s*TO|CUSTOMER", c["n"], re.I):
            t = clean_text(BUYER_LABEL.sub("", c["n"]))
            if re.fullmatch(r"[\d\s\-]+", t):
                continue                                # 只有數字（統編）不是名稱
            t = re.sub(r"^\s*(?:BILL|SOLD)\s*TO\s*[:：]?\s*|^\s*CUSTOMER\s*[:：]?\s*", "", t, flags=re.I)
            kt = key_text(t)
            if len(kt) < 2:
                continue
            for name in (known or {}).values():         # 手寫只讀到開頭（「國立」）→ 本公司名稱補全（查表），請確認
                kn = key_text(name)
                if kn.startswith(kt) and len(kt) < len(kn):
                    return _slot(name, c, f"讀到「{t}」，是本公司名稱的開頭 → 依本公司名稱補全（請確認）", 0.6, partial=t)
            return _slot(t, c, "「買受人」標籤", 0.8)
    return None


def _buyer_block(res, c) -> bool:
    """[Phase 23] 統一發票表頭的買受人區塊（「買受人：」「統一編號：」「地址：」直排，或「營利事業統一編號」「買受人名稱」同一列）：
    印了「地址」標籤、而且上方 4.5 個字高內、水平距離 3 個字高內有「買受人」標籤 → 這是買受人的地址，不是賣方的
    （行重組把「地」「址」併成一行之後，這一行才像有標籤的地址；Commons 第二批 s2_016 的賣方地址因此被換成買受人地址）。"""
    box = c.get("box")
    if not box or not R_ADDR_LABEL.match(c["n"]):
        return False
    h = max(1, box[3] - box[1])
    return any(re.match(r"\s*買\s*受\s*人", nfkc(ln.get("text") or "")) and ln["box"][0] <= box[2] + 3 * h and ln["box"][2] >= box[0] - 3 * h
               and -0.5 * h <= box[1] - ln["box"][3] <= 4.5 * h for ln in res.get("lines") or [] if ln.get("box"))


def find_addr(res, s, cands, seller_slot, tids):
    for c in cands:
        if c["kb"] == "registry_addr":
            return _slot(clean_text(R_ADDR_LABEL.sub("", c["text"])), c, "候選中與登記地址最一致的讀值", 0.9)
    best = None
    sbox = (seller_slot or {}).get("box")
    for c in cands:
        if c["kb_derived"] or len(c["n"]) > 45:
            continue
        t = R_ADDR_LABEL.sub("", c["n"])
        if not R_ADDR.search(t) and not (R_ADDR_LABEL.match(c["n"]) and len(key_text(t)) >= 6):
            continue
        if R_PHONE.search(t) and not re.search(r"[路街號]", t):
            continue
        sc = 0.6 + (0.15 if c["group"] == "stamp" or c["red"] > 0.3 else 0) + (0.1 if sbox and near(c["box"], sbox, 4) else 0) + \
            (0.15 if R_CITY.search(t) else 0) + min(0.1, 0.005 * len(key_text(t)))
        if BUYER_LABEL.match(c["n"]) or re.search(r"買\s*受\s*人", context(res, c)) or _buyer_block(res, c):
            sc -= 0.4
        if best is None or sc > best[0]:
            best = (sc, clean_text(t), c)
    return _slot(best[1], best[2], "地址樣式（縣市 / 路街 / 號）", best[0]) if best else None


def find_phone(res, cands, seller_slot, foreign=False):
    best = None
    sbox = (seller_slot or {}).get("box")
    pats = ((R_PHONE_LAB, True), (R_PHONE_BARE, False)) + (((R_PHONE_US, False),) if foreign else ())
    for c in cands:
        if R_SERVICE.search(c["n"]) or len(c["n"]) > 40:
            continue
        for rx, lab in pats:
            m = rx.search(c["n"])
            if not m:
                continue
            v = m.group(1).strip()
            if len(_digits(v)) < 7 or (not lab and len(_digits(v)) == 8 and taxid_valid(_digits(v))):
                continue
            sc = 0.6 + (0.2 if lab else 0) + (0.1 if c["group"] == "stamp" or c["red"] > 0.3 else 0) + \
                (0.1 if sbox and near(c["box"], sbox, 4) else 0) - (0.1 if re.search(r"行\s*動|手\s*機", c["n"]) else 0)
            if best is None or sc > best[0]:
                best = (sc, v, c)
            break
    return _slot(best[1], best[2], "電話樣式（TEL / 電話）", best[0]) if best else None


def numbers(res, cands):
    """金額候選：(Decimal, cand, labels)；labels ⊂ {sub, tax, tot, words, item, pay}。"""
    out = []
    for c in cands:
        if c["kb_derived"] or c["type"] in ("taxid", "date", "code") or c["key"] in ("tax_id", "invoice_no", "po_no"):
            continue
        if c["key"].startswith("r") and "." in c["key"] and c["key"].split(".")[-1] in ("qty", "part", "desc", "no", "price"):
            continue
        if c["key"] == "total_words":
            v = parse_cn_amount(c["text"])
            if v:
                out.append((Decimal(v), c, {"words"}))
            continue
        if R_PHONE.search(c["n"]) or parse_date(c["n"]) or R_TIME.search(c["n"]) or R_QP.search(c["n"]) or len(c["n"]) > 30:
            continue
        v = amount_of(c["n"])
        if v is None or v <= 0 or v >= Decimal(10) ** 10 or re.match(r"^\s*-\s*\d", c["n"]):
            continue                                       # 負數（折扣「-60,000」）不是金額欄位
        lab, ab, rightmost = row_label(res, c)
        own = (c["label"] if c["group"] not in ("text", "stamp", "line") else "") + " " + c["n"]
        ctx = own + " " + (lab if rightmost else "")
        if not re.search(f"{R_SUB.pattern}|{R_TAX.pattern}|{R_TOT.pattern}", ctx, re.I) and rightmost and not re.search(r"\d", ab):
            ctx += " " + ab                                # 同列沒有標籤 → 用正上方只有字的標籤列
        labs = set()
        if R_PAYMENT.search(c["n"]) or (R_PAYMENT.search(ctx) and not (R_TOT.search(c["n"]) or R_SUB.search(c["n"]))):
            labs.add("pay")
        if c["key"] == "subtotal" or R_SUB.search(ctx):
            labs.add("sub")
        if c["key"] == "tax" or (R_TAX.search(ctx) and "sub" not in labs):
            labs.add("tax")
        if (c["key"] == "total" or R_TOT.search(ctx)) and "sub" not in labs:
            labs.add("tot")
        if "pay" in labs and c["key"] not in ("subtotal", "tax", "total"):
            labs -= {"sub", "tax", "tot"}
        if c["key"].startswith("r") and c["key"].endswith(".amount"):
            labs.add("item")
        out.append((v, c, labs))
    return out


def find_amounts(res, cands, category, doc_type, items):
    """銷售額 / 稅額 / 總計：先找算術三元組（a + b = c，台灣應稅 b = round(5% × a)）；找不到再用標籤。"""
    nums = numbers(res, cands)
    words = next((v for v, c, l in nums if "words" in l), None)
    vals = [(v, c, l) for v, c, l in nums if "words" not in l and "pay" not in l]
    item_sum = sum((Decimal(str(it["amount_v"])) for it in items if it.get("amount_v") is not None), Decimal(0)) or None
    taiwan = category in ("統一發票", "收據", "採購單")
    best = None
    for va, ca, la in vals:
        for vb, cb, lb in vals:
            if cb is ca or vb >= va:
                continue
            if taiwan:
                if abs(vb - Decimal(round_half_up(va * Decimal("0.05")))) > 1:
                    continue
            elif not (Decimal("0.01") * va <= vb <= Decimal("0.3") * va):
                continue
            for vc, cc, lc in vals:
                if cc is ca or cc is cb or abs(vc - (va + vb)) > Decimal("0.011"):
                    continue
                sc = 1.0 + 0.5 * ("sub" in la) + 0.5 * ("tax" in lb) + 0.8 * ("tot" in lc) + \
                    (1.0 if words is not None and words == vc else 0) + (0.5 if item_sum is not None and item_sum == va else 0)
                sc -= 0.6 * ("tot" in la) + 0.6 * ("sub" in lc) + 0.4 * ("item" in lc)
                if best is None or sc > best[0]:
                    best = (sc, (va, ca), (vb, cb), (vc, cc))
    out = {}
    if best and best[0] >= 1.5:
        sc, a, b, c = best
        conf = min(0.98, 0.6 + 0.12 * sc)
        out["subtotal"] = _slot(a[0], a[1], "算術：銷售額 ＋ 稅額 ＝ 總計" + ("（稅額 = 5%）" if taiwan else ""), conf)
        out["tax"] = _slot(b[0], b[1], "算術：銷售額 ＋ 稅額 ＝ 總計", conf)
        out["total"] = _slot(c[0], c[1], "算術：銷售額 ＋ 稅額 ＝ 總計" + ("，與中文大寫相符" if words == c[0] else ""), conf)
    else:
        def pick(lab, avoid=()):
            cs = [(v, c) for v, c, l in vals if lab in l and not (set(avoid) & l)]
            if not cs:
                return None
            if lab == "tot":                           # 多個「總計」：取與大寫相符者，否則取最大、最下面的
                m = [x for x in cs if words is not None and x[0] == words]
                if m:
                    return m[0]
                return max(cs, key=lambda x: (x[0], (x[1]["box"] or [0, 0, 0, 0])[1]))
            return max(cs, key=lambda x: ((x[1]["box"] or [0, 0, 0, 0])[1], x[0]))
        t = pick("tot", ("sub",))
        sb = pick("sub")
        if t:
            out["total"] = _slot(t[0], t[1], "「總計 / TOTAL」標籤" + ("，與中文大寫相符" if words == t[0] else ""),
                                 0.9 if words == t[0] else 0.75)
        elif words is not None:
            wc = next(c for v, c, l in nums if "words" in l)
            m = next(((v, c) for v, c, l in vals if v == words), None)
            out["total"] = _slot(words, m[1] if m else wc, "中文大寫金額", 0.85)
        elif sb and (category != "統一發票" or "二聯" in doc_type or "收銀機" in doc_type or doc_type == "統一發票"):
            out["total"] = _slot(sb[0], sb[1], "收銀機 / 收據的「小計」（含稅，沒有另印總計）", 0.7)
            sb = None
        elif item_sum is not None:
            out["total"] = _slot(item_sum, None, "品項金額加總（頁面上沒有讀到總計）", 0.6)
        if sb and (not t or sb[0] <= t[0]):              # 含稅價（印尼 PB1、多數收據）：小計 = 總計
            out["subtotal"] = _slot(sb[0], sb[1], "「銷售額 / 小計」標籤", 0.75)
        tx = pick("tax", ("sub", "tot"))
        if tx and (not sb or tx[0] < sb[0]):
            out["tax"] = _slot(tx[0], tx[1], "「營業稅 / 稅額」標籤", 0.7)
    if words is not None:
        wc = next(c for v, c, l in nums if "words" in l)
        out["total_words"] = _slot(wc["text"], wc, "中文大寫", 0.9, words_value=words)
    return out


def find_items(res, s, cands, rows):
    """明細列：版面分析的 r{n}.* 欄位；缺的格子從同一列的候選補（品名 = 數字格左邊的文字、單價 = 數量 × 單價 = 金額）；
    收銀機的「($單價)*數量」。"""
    by = {}
    for f in res["fields"]:
        m = re.match(r"^r(\d+)\.(desc|qty|price|amount|part|spec)$", f["key"])
        if m and f["values"].get(s):
            by.setdefault(int(m.group(1)), {})[m.group(2)] = (f["values"].get(s), _box(f))
    items = []
    for n in sorted(by):
        r = {k: v[0] for k, v in by[n].items()}
        boxes = [v[1] for v in by[n].values() if v[1]]
        row = next((rw for rw in rows if boxes and any(_yov(c["box"], boxes[0]) >= 0.5 for c in rw)), [])
        used = {c["text"] for c in row if any(c["box"] == b for b in boxes)}
        q, a, pr = amount_of(r.get("qty")), amount_of(r.get("amount")), amount_of(r.get("price"))
        if r.get("price") is None and q and a:            # 單價：同一列裡讓 數量 × 單價 = 金額 的數字
            for c in row:
                v = amount_of(c["n"])
                if c["text"] not in used and v and abs(q * v - a) <= 1:
                    r["price"] = c["text"]; break
        if r.get("amount") is None and q and pr:          # 金額：同一列裡等於 數量 × 單價 的數字
            for c in row:
                v = amount_of(c["n"])
                if c["text"] not in used and v and abs(q * pr - v) <= 1:
                    r["amount"] = c["text"]; break
        if r.get("desc") is None and boxes:              # 品名：同一列、數字格左邊的文字
            x0 = min(b[0] for b in boxes)
            left = [c for c in row if c["box"][2] <= x0 and len(key_text(c["text"])) >= 2 and not re.fullmatch(r"[\d,.\s$]+", c["n"])]
            if left:
                r["desc"] = clean_text(max(left, key=lambda c: c["box"][2])["text"])
        items.append(r)
    if not items:                                       # 收銀機明細：「($20)*2」＋ 上一行 / 下一行的品名與金額
        for i, c in enumerate(cands):
            m = R_QP.search(c["n"])
            if not m:
                continue
            p, q = Decimal(m.group(1)), Decimal(m.group(2))
            near_c = [d for d in cands if d is not c and d["box"] and c["box"] and abs(d["box"][1] - c["box"][1]) < 3 * (c["box"][3] - c["box"][1])]
            amt = next((d["text"] for d in near_c if amount_of(d["n"]) == p * q), None)
            desc = next((clean_text(d["text"]) for d in sorted(near_c, key=lambda d: abs(d["box"][1] - c["box"][1]))
                         if len(re.findall(r"[一-鿿A-Za-z]", d["n"])) >= 2 and not R_SUB.search(d["n"])), None)
            items.append({"desc": desc, "qty": str(q), "price": str(p), "amount": amt or str(p * q)})
    if not items:                                       # 沒有表格：同一列（或品名列 ＋ 下一列）裡「數量 × 單價 = 金額」＋ 左邊的品名
        items = _items_from_rows(rows)
    out = []
    for r in items:
        it = {k: r.get(k) for k in ("part", "desc", "spec", "qty", "price", "amount")}
        if it.get("desc"):                              # 品名格常帶到表頭字與括號備註（「10 SUNDRY CHARGE (場地網路租金) 品 名」）
            d = re.sub(r"\(.*?\)|（.*?）|品\s*名|數\s*量|單\s*價|金\s*額|DESCRIPTION", " ", it["desc"], flags=re.I)
            it["desc"] = re.sub(r"\s+", " ", d).strip() or it["desc"]
        it["qty_v"], it["price_v"], it["amount_v"] = amount_of(r.get("qty")), amount_of(r.get("price")), amount_of(r.get("amount"))
        if it["qty_v"] is not None and it["price_v"] is not None and it["amount_v"] is not None:
            it["row_ok"] = abs(it["qty_v"] * it["price_v"] - it["amount_v"]) <= Decimal("1")
        out.append(it)
    return out


R_NUMTOK = re.compile(r"(?<![\dA-Za-z.,])\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?(?![\d,])|(?<![\dA-Za-z.,])\d+(?:\.\d{1,2})?(?![\d.,A-Za-z])")
R_ITEM_STOP = re.compile(r"小\s*計|合\s*計|總\s*計|稅|TOTAL|TAX|找|收\s*錢|現\s*金|CASH|CHANGE|日\s*期|DATE|電\s*話|TEL|統\s*編|號\s*碼", re.I)


def _items_from_rows(rows):
    """一列（或「品名列 ＋ 緊接的下一列」，收銀機常把單價 / 金額印在第二行）裡的數字有 q × p = a（q 是 1–9999 的整數）
    → 一個品項；品名 = 第一列數字左邊、至少 2 個中英文字的文字（去掉表頭字）。用過的列不再用。"""
    items, used = [], set()
    desc_ok = lambda c: re.search(r"[一-鿿A-Za-z]{2,}", c["n"]) and not R_ITEM_STOP.search(c["n"])
    for i, r in enumerate(rows):
        if i in used or not any(desc_ok(c) for c in r):
            continue
        text = " ".join(c["n"] for c in r)
        if R_ITEM_STOP.search(text) or parse_date(text) or len(r) > 12:
            continue
        win = [r]
        h = max(1, max(c["box"][3] - c["box"][1] for c in r))
        if i + 1 < len(rows) and rows[i + 1][0]["box"][1] - max(c["box"][3] for c in r) <= 1.5 * h and \
                not R_ITEM_STOP.search(" ".join(c["n"] for c in rows[i + 1])):
            win.append(rows[i + 1])
        toks = []                                       # (x, 值, 原字串)
        for row in win:
            for c in row:
                if re.search(r"[#@]|\d[A-Za-z]|[A-Za-z]\d", c["n"]):
                    continue                             # 單號、時間碼（#061103、CL022）
                for m in R_NUMTOK.finditer(c["n"]):
                    v = amount_of(m.group(0))
                    if v is not None:
                        toks.append((c["box"][0] + m.start(), v, m.group(0)))
        found = None
        for i in range(len(toks)):
            for j in range(i + 1, len(toks)):
                for k in range(j + 1, len(toks)):
                    q, p, a = toks[i][1], toks[j][1], toks[k][1]
                    for qq, pp in ((q, p), (p, q)):
                        if qq == qq.to_integral_value() and 1 <= qq <= 9999 and a > 0 and abs(qq * pp - a) <= Decimal("0.5"):
                            found = (str(qq), toks[j][2] if pp == p else toks[i][2], toks[k][2], min(toks[i][0], toks[j][0]))
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break
        if not found:
            continue
        q, p, a, x0 = found
        desc = " ".join(c["n"] for c in r if desc_ok(c) and (c["box"][2] <= x0 + 5 or len(win) > 1))
        desc = re.sub(r"品\s*名|數\s*量|單\s*價|金\s*額|摘\s*要|DESCRIPTION|QTY|PRICE|AMOUNT|\(.*?\)|（.*?）", "", desc, flags=re.I)
        desc = re.sub(r"\s+", " ", desc).strip()
        if not desc:
            continue
        items.append({"desc": desc, "qty": q, "price": p, "amount": a})
        used.update(range(i, i + len(win)))
    return items


def find_tax_type(cands):
    for c in cands:
        if c["key"] == "tax_type":
            v = re.sub(r"[✓✔√\s]", "", c["text"])
            return _slot(v, c, "課稅別勾選（幾何判斷）", 0.9)
    return None


def find_copy(cands, doc_type):
    part = "三" if "三聯" in doc_type else "二"
    for c in cands:
        m = re.search(r"(存根聯|扣抵聯|收執聯)", c["n"])
        if m and len(c["n"]) <= 24:
            return _slot(m.group(1), c, "聯別字樣", 0.9)
    for c in cands:
        m = COPY.match(c["n"])
        if m:
            name = COPY_NAME.get(part, {}).get(m.group(1))
            if name:
                return _slot(name, c, f"「第{m.group(1)}聯」→ {part}聯式的{name}", 0.8)
    return None


def find_currency(cands, category):
    if category in ("統一發票", "收據", "採購單"):
        return _slot("TWD", None, "台灣單據（新臺幣）", 0.9)
    T = " ".join(c["n"].upper() for c in cands)
    for code, rx in R_CURRENCY:
        if rx.search(T):
            return _slot(code, None, f"幣別符號 / 代碼（{code}）", 0.7)
    return None


# ------------------------------------------------------------------ 主程式
def fmt_money(v, cur="TWD"):
    if v is None:
        return None
    v = Decimal(str(v))
    s = f"{v:,.2f}" if v != v.to_integral_value() else f"{int(v):,}"
    return f"{s} 元" if cur == "TWD" else f"{s} {cur}"


def extract_schema(res: Dict[str, Any], s: str) -> Dict[str, Any]:
    cands = collect(res, s)
    rows = rows_of(cands)
    category, doc_type = classify(res, cands)
    qr = res.get("einvoice_qr")
    if qr:                                              # 讀得到電子發票 QR Code → 一定是電子發票證明聯
        category, doc_type = "統一發票", "電子發票證明聯"
    title = next((c for c in cands if c["kb"] == "lexicon" and "發票" in c["text"]), None)
    slots: Dict[str, Dict[str, Any]] = {"doc_type": _slot(doc_type, title, "標題 / 關鍵字", 0.9)}
    tids = find_taxid_roles(res, s, cands, category, doc_type)
    items = find_items(res, s, cands, rows)
    want = SLOTS[category]
    if "invoice_no" in want:
        slots["invoice_no"] = find_invoice_no(cands, rows)
    if "doc_no" in want:
        slots["doc_no"] = find_doc_no(res, cands)
    if "po_no" in want:
        slots["po_no"] = find_doc_no(res, cands, "po_no")
    alltxt = " ".join(c["n"] for c in cands)
    foreign = category.startswith("國外")
    # 日期順序：美國收據（有 $、沒有 RM / SGD / Rp）是 月/日/年，其他（馬來西亞、印尼、歐洲）日/月/年
    order = "MDY" if foreign and "$" in alltxt and not re.search(r"(?<![A-Z])RM\s?\d|MYR|SGD|S\$|(?<![A-Z])RP\b|IDR", alltxt, re.I) else "DMY"
    ds = find_dates(res, cands, "issue", order)
    if ds and ds[0][0] > 0.3:
        sc, iso, raw, c = ds[0]
        roc = re.search(r"(?<!\d)\d{2,3}\s*[年./-]", raw) and not re.search(r"(?<!\d)(19|20)\d{2}", raw)
        slots["date"] = _slot(iso, c, "日期樣式" + ("（民國年 + 1911）" if roc else ""), min(0.95, sc),
                              disp=f"{iso}（{raw.strip()}）", raw=raw)
    for k, w in (("delivery_date", "delivery"), ("due_date", "due")):
        if k in want:
            d2 = [x for x in find_dates(res, cands, w, order) if x[0] > 0.3]
            if d2:
                slots[k] = _slot(d2[0][1], d2[0][3], "日期樣式（交貨 / 到期標籤）", min(0.9, d2[0][0]))
    if "period" in want:
        slots["period"] = find_period(cands)
    if "time" in want:
        slots["time"] = find_time(cands)
    st = next((h for h in tids if h[1] == "seller"), None)
    if foreign:                                          # 國外單據：台灣的 8 碼統編規則不適用 → 用國外稅號標籤
        slots["seller_tax_id"] = find_foreign_taxid(cands)
        st = None
    if st:
        slots["seller_tax_id"] = _slot(st[0], st[3], "統編" + ("檢查碼 ＋ " if st[5] else "（檢查碼不符）＋ ") + "位置（章 / 營業人）" +
                                       ("＋ 財政部登記" if st[4] and not st[4].get("known") else ""), st[2])
    bt = next((h for h in tids if h[1] == "buyer"), None)
    if bt and "buyer_tax_id" in want:
        slots["buyer_tax_id"] = _slot(bt[0], bt[3], "統編檢查碼 ＋ 位置（買受人）" + ("＋ 本公司" if (bt[4] or {}).get("known") else ""),
                                      bt[2])
    slots["seller"] = find_seller(res, s, cands, tids, category) if not foreign else \
        (find_seller_foreign(res, cands) or find_seller(res, s, cands, tids, category))
    if "buyer" in want:
        slots["buyer"] = find_buyer(res, s, cands, tids)
    if "seller_addr" in want:
        slots["seller_addr"] = (find_addr_en(res, cands, slots.get("seller")) if foreign else None) or \
            find_addr(res, s, cands, slots.get("seller"), tids)
    if "seller_phone" in want:
        slots["seller_phone"] = find_phone(res, cands, slots.get("seller"), foreign)
    slots.update(find_amounts(res, cands, category, doc_type, items))
    if "tax_type" in want:
        slots["tax_type"] = find_tax_type(cands)
    if "doc_copy" in want:
        slots["doc_copy"] = find_copy(cands, doc_type)
    if foreign:                                          # [Phase 15] 學到的欄位角色排序器（kie_ranker.py；非生成式）
        _apply_ranker(res, cands, slots, want)
    kvp = kv_pairs(res, learned=(category == "其他"))    # [Phase 19] 通用 key → value 配對 → 補 / 換固定欄位（KV_MODE）
    #   [Phase 22] 學習的連結器只用在「其他」（表單、報告）：它是用表單（XFUND）訓練的；開發集的發票 / 收據 / 車票上它多出很多錯配對
    if os.environ.get("CHECKBOX", "1") == "1":
        _tax_type_pair(kvp, slots.get("tax_type"))
    # 「台灣單據」：統一發票 / 收據 / 採購單，但大陸的增值税发票不算（格式不同，台灣的規則對它無效）
    # 標題可能讀錯 → 大陸發票特有的欄位名稱（納稅人識別號、價稅合計）也算
    mainland = re.search(r"增\s*值|[納纳]\s*[稅税]\s*人\s*[識识]\s*[別别]\s*[號号]|[價价]\s*[稅税]\s*合\s*[計计]", alltxt)
    _apply_kv(res, slots, want, order, kvp, domestic=category in ("統一發票", "收據", "採購單") and not mainland, cands=cands,
              category=category)
    if category == "交通票證":                           # [Phase 20] 車票：業者名稱、無 key 的站名 / 票價 / 座位 / 票號
        _apply_transport(res, slots, kvp, want)
        _apply_transit_kb(res, slots, kvp, want, doc_type)   # [Phase 23] 沒有 key 的值依內容判型 → 補配對；高鐵票的業者
    if foreign:                                          # [Phase 19] 國外單據的店名：行排序器
        _apply_seller_ranker(res, slots, kvp)
        _apply_addr_ranker(res, slots, kvp, want)        # [Phase 20] 地址：規則沒找到時用地址行排序器
    if foreign or category == "其他":
        # [Phase 20] 沒有格線的明細：以金額為錨點；錨點組出的項數比表格多就用錨點（原本只在表格 < 2 項時）
        # → CORD 品名找到 65.7 → 74.1%；WildReceipt test（錨點規則沒看過）51.5 → 62.1%（+268 / −15）
        anc = _anchor_items(res)
        if len(anc) > len(items):
            items = anc
    if category == "其他" and not foreign:                # [Phase 22] 不是交易單據（檢驗報告、表單）而且沒有品名 / 數量 / 單價 / 金額的表頭
        page_txt = " ".join(c["text"] for c in cands)     # → 只留 數量 × 單價 = 金額 驗證過的列（環境檢驗報告的備註「林○綉(GNI-09)」被當成金額 9 的品項）
        if not re.search(r"品\s*名|項\s*目\s*名\s*稱|數\s*量|單\s*價|金\s*額|qty|price|amount", page_txt, re.I):
            items = [it for it in items if it.get("row_ok")]
    tmpl = _apply_template_memory(res, cands, slots, want)   # [Phase 15] 版型記憶（使用者確認過的同版型單據）
    _apply_vendor_master(cands, slots, want)            # [Phase 15] 供應商主檔（店章沒有統編、名稱讀不清楚時）
    if "currency" in want:
        slots["currency"] = find_currency(cands, category)
    cur = (slots.get("currency") or {}).get("value") or ("TWD" if category in ("統一發票", "收據", "採購單") else None)

    # ---------------- 檢查（審核）
    checks = []
    def chk(name, ok, note):
        checks.append({"check": name, "ok": ok, "note": note})
    if qr:                                              # QR Code 的值是確定性的真值：覆蓋 OCR 的值，不一致的列出來
        chk("電子發票 QR Code", True, "已解碼（財政部規格 1.9）；加密驗證資訊需賣方金鑰，未驗證")
        qv = {"invoice_no": qr["invoice_no"], "random": qr.get("random"), "date": qr["date"], "seller_tax_id": qr["seller_tax_id"],
              "buyer_tax_id": qr.get("buyer_tax_id"), "total": qr.get("total"), "subtotal": qr.get("sales"), "tax": qr.get("tax")}
        for k, v in qv.items():
            if v is None:
                continue
            old = (slots.get(k) or {}).get("value")
            if old is not None:
                same = (Decimal(str(old)) == Decimal(str(v))) if k in ("total", "subtotal", "tax") else str(old) == str(v)
                if not same:
                    chk(f"QR 與 OCR 一致：{LABEL[k]}", False, f"QR {v}／OCR {old}（採 QR）")
            disp = f"{v}（民國 {qr['date_roc']}）" if k == "date" else None
            slots[k] = _slot(v if k not in ("total", "subtotal", "tax") else Decimal(str(v)), None,
                             "電子發票 QR Code（財政部規格 1.9，不經 OCR）", 0.99, disp=disp)
        if not items and qr.get("items"):
            for it in qr["items"]:
                q, p = amount_of(it["qty"]), amount_of(it["price"])
                items.append({"desc": it["desc"], "qty": it["qty"], "price": it["price"], "amount": str(q * p) if q and p else None,
                              "qty_v": q, "price_v": p, "amount_v": q * p if q and p else None})
    inv = (slots.get("invoice_no") or {}).get("value")
    if inv:
        chk("發票號碼格式", bool(re.fullmatch(r"[A-Z]{2}\d{8}", inv)), "2 碼英文字軌 ＋ 8 碼數字")
    reg, known = resources()
    for k, who in (("seller_tax_id", "賣方"), ("buyer_tax_id", "買受人")):
        v = (slots.get(k) or {}).get("value")
        if v:
            ok = taxid_valid(v) or taxid_valid(v, 10)
            info = reg.get(v) if reg else None
            chk(f"{who}統編檢查碼", ok, "財政部統一編號檢查碼（新制可被 5 整除、舊制 10）")
            if k == "seller_tax_id":
                chk("賣方在財政部營業登記", bool(info), (info or {}).get("name") or "登記資料查無（可能已歇業或為舊單據）")
                dd = reg.data_date() if reg else None          # [Phase 15] 登記資料過期（> 30 天）→ 提醒更新
                if dd is not None:
                    import datetime
                    age = (datetime.date.today() - dd).days
                    if age > 30:
                        chk("營業登記資料更新", None, f"資料日期 {dd}，已 {age} 天；執行 webapp/update_registry.py")
            if k == "buyer_tax_id" and known:
                chk("買受人是本公司", v in known, known.get(v, "不在 known_parties.json 的買受人清單"))
    if (slots.get("buyer") or {}).get("partial"):
        chk("買受人名稱（依本公司名稱補全）", None, f"只讀到「{slots['buyer']['partial']}」")
    a, b, c = ((slots.get(k) or {}).get("value") for k in ("subtotal", "tax", "total"))
    if a is not None and b is not None and c is not None:
        chk("銷售額 ＋ 稅額 ＝ 總計", abs(Decimal(str(a)) + Decimal(str(b)) - Decimal(str(c))) <= Decimal("0.01"), f"{a} + {b} = {c}")
        if category in ("統一發票", "採購單") and (slots.get("tax_type") or {}).get("value", "應稅") == "應稅":
            exp = round_half_up(Decimal(str(a)) * Decimal("0.05"))
            chk("稅額 ＝ 5% × 銷售額", abs(Decimal(str(b)) - Decimal(exp)) <= 1, f"5% × {a} = {exp}")
    wv = (slots.get("total_words") or {}).get("words_value")
    if wv is not None and c is not None:
        chk("中文大寫 ＝ 總計", Decimal(str(wv)) == Decimal(str(c)), f"大寫 {wv:,} / 總計 {c}")
    isum = sum((it["amount_v"] for it in items if it.get("amount_v") is not None), Decimal(0))
    if items and isum and (a is not None or c is not None):
        ref = a if a is not None else c
        chk("品項金額加總 ＝ " + ("銷售額" if a is not None else "總計"), abs(isum - Decimal(str(ref))) <= 1, f"Σ = {isum}")
    for i, it in enumerate(items):
        if it.get("row_ok") is False:
            chk(f"第 {i + 1} 列 數量 × 單價 ＝ 金額", False, f"{it['qty']} × {it['price']} ≠ {it['amount']}")
    d = (slots.get("date") or {}).get("value")
    per = (slots.get("period") or {}).get("value")
    if d and per:
        m = R_PERIOD.search(per)
        try:
            mm = [_cn_int(m.group(2) or m.group(4)), _cn_int(m.group(3) or m.group(5))]
            chk("開立日期在期別內", int(d[5:7]) in mm, f"{per} / {d}")
        except Exception:
            pass

    # ---------------- 輸出
    two_part = "二聯" in doc_type or ("收銀機" in doc_type and "三聯" not in doc_type)
    out_slots = []
    for k in want:
        if k == "items":
            continue
        v = slots.get(k)
        na = (k in OPTIONAL) or (two_part and k in ("subtotal", "tax", "buyer", "buyer_tax_id"))
        if v is None:
            out_slots.append({"key": k, "label": LABEL[k], "value": None, "display": None, "na": na})
            continue
        disp = v["display"]
        if k in ("subtotal", "tax", "total") and v["value"] is not None:
            disp = fmt_money(v["value"], cur or "TWD")
            v["value"] = str(v["value"])
        out_slots.append({"key": k, "label": LABEL[k], **v, "display": disp})
    missing = [sl["label"] for sl in out_slots if sl["value"] is None and not sl.get("na") and sl["key"] in REQUIRED[category]]
    issues = [ck for ck in checks if ck["ok"] is False]
    items_out = [{k: it.get(k) for k in ("part", "desc", "spec", "qty", "price", "amount", "row_ok")} for it in items]
    text = render_text(doc_type, out_slots, items_out, checks, missing)
    # [Phase 20] 配對的值與知識層修正過的統編是同一個框（檢查碼 ＋ 登記資料：99442096 → 99442696）→ 配對也用修正後的值
    for p in kvp:
        pv = _digits(str(p.get("value") or ""))
        for k in ("seller_tax_id", "buyer_tax_id"):
            sl = slots.get(k) or {}
            v, b = str(sl.get("value") or ""), sl.get("box")
            if p.get("value_box") and b and len(pv) == len(v) == 8 and pv != v and sum(x != y for x, y in zip(pv, v)) <= 2 \
                    and min(_overlap(p["value_box"], b), _overlap(b, p["value_box"])) >= 0.3:
                p["value"] = v
    # [Phase 19] 文件上所有的 key → value（不只固定欄位；value = None 表示「有 key 但找不到值」）
    kv_out = [{"key": p["key"], "value": p["value"], "slot": p["slot"], "how": p["how"], "score": p["score"],
               "key_box": [int(v) for v in p["key_box"]], "value_box": [int(v) for v in p["value_box"]] if p["value_box"] else None}
              for p in kvp]
    if isinstance(res.get("kv_neural"), dict):            # [Phase 32] rules+X：梯度提升樹的配對換成學習的連結器補的配對（kv_neural.fill；
        from kv_neural import fill                        #   固定欄位不變——補的配對 slot = other，在這之前的欄位邏輯都沒有改）
        kv_out = fill(kv_out, res["kv_neural"])
    if res.get("kv33") is not None:                      # [Phase 35] 新系統（kv33.py）的配對取代這份清單；固定欄位與品項不變
        from kv33 import merge
        kv_out = merge(kv_out, res["kv33_e5"] if s in ("E5", "E6") and res.get("kv33_e5") is not None else res["kv33"], res.get("upscale") or 1.0)      # [Phase 44] E5、E6：決策模型確認過的配對
    return _jsonable({"category": category, "doc_type": doc_type, "system": s, "slots": out_slots, "items": items_out,
                      "checks": checks, "missing": missing, "issues": len(issues), "text": text, "template": tmpl, "pairs": kv_out})


def _apply_template_memory(res, cands, slots, want):
    """版型記憶（template_memory.py）：與記憶中確認過的單據版型相似度 ≥ 0.72 → 各欄位取「同位置、同類型」的候選。
    FATURA 10 個未見版型（每版型記 1 張、測 4 張）：規則 69.8% → 97.4%。記憶是空的時候不做任何事。"""
    try:
        import template_memory as TM
        st = TM.store()
        if not st.items:
            return None
        entry, simv = TM.match(res, st.items)
    except Exception:                                    # noqa: BLE001
        return None
    if not entry:
        return None
    items = {sl: TM.slot_items(res, cands, TM.KIND.get(sl, "text"), numbers, parse_date) for sl in entry["slots"] if sl in want}
    n = 0
    for slot, (v, c, d) in TM.transfer(res, entry, items).items():
        if slot in TM.FILL_ONLY and (slots.get(slot) or {}).get("value") is not None:
            continue                                     # [Phase 17] 金額 / 地址：位置會變（真實收據）→ 只補空的
        val = TM.slot_value(slot, v, c, clean_text)
        if TM.KIND.get(slot) == "amount":
            val = Decimal(str(val))
        slots[slot] = _slot(val, c, f"版型記憶（相似度 {simv:.2f}；{entry.get('name') or ''}）", 0.9)
        n += 1
    return {"name": entry.get("name"), "sim": round(float(simv), 3), "slots": n}


def _apply_vendor_master(cands, slots, want):
    """供應商主檔比對（查表，不是生成）：頁面上出現主檔的 統編（最強）、電話（≥ 8 碼數字結尾相同）或名稱（LCS ≥ 70%）
    → 賣方名稱 / 統編 / 地址 / 電話用主檔的值；比對依據寫在 rule。主檔空白時不做任何事。"""
    from knowledge import load_sellers
    sellers = load_sellers()
    if not sellers:
        return
    texts = [c["n"] for c in cands if not c["kb_derived"]]
    digits = [re.sub(r"\D", "", t) for t in texts]
    best = None
    for tid, v in sellers.items():
        how, conf, src = None, 0.0, None
        if any(tid in d for d in digits):
            how, conf = f"統編 {tid}", 0.97
        else:
            for ph in v.get("phones") or []:
                pd = re.sub(r"\D", "", ph)
                if len(pd) >= 8 and any(len(d) >= 8 and (d.endswith(pd) or pd.endswith(d[-8:])) for d in digits):
                    how, conf = f"電話 {ph}", 0.92
                    break
        if not how:
            kn = key_text(v.get("name") or "")
            for t in texts:
                kt = key_text(t)
                if len(kn) >= 3 and len(kt) >= 2 and lcs(kt, kn) >= 0.7 * len(kn):
                    how, conf = f"名稱（讀到「{t}」）", 0.85
                    break
        if how and (best is None or conf > best[2]):
            best = (tid, v, conf, how)
    if not best:
        return
    tid, v, conf, how = best
    rule = f"供應商主檔（依{how}比對）"
    slots["seller"] = _slot(v.get("name"), None, rule, conf)
    if "seller_tax_id" in want and (slots.get("seller_tax_id") or {}).get("value") in (None, tid) or \
            not (taxid_valid((slots.get("seller_tax_id") or {}).get("value") or "") or taxid_valid((slots.get("seller_tax_id") or {}).get("value") or "", 10)):
        slots["seller_tax_id"] = _slot(tid, None, rule, conf)
    if "seller_addr" in want and v.get("addr") and not (slots.get("seller_addr") or {}).get("value"):
        slots["seller_addr"] = _slot(v["addr"], None, rule, conf)
    if "seller_phone" in want and v.get("phones") and not (slots.get("seller_phone") or {}).get("value"):
        slots["seller_phone"] = _slot(v["phones"][0], None, rule, conf)


def _apply_ranker(res, cands, slots, want):
    """KIE_MODE：ranker（預設：排序器有輸出就用；規則的選擇已是排序器的特徵 = stacking）、hybrid（規則沒有結果或信心 < 0.85 時才用）、
    rules（只用規則）。國外 4 資料集合計：rules 72.3%、hybrid 79.1%、ranker 81.7%（phase15_results/foreign_*.json）。"""
    mode = os.environ.get("KIE_MODE", "ranker")
    if ((res.get("summary") or {}).get("plan") or {}).get("kie") is False:      # [Phase 16] 網頁上關掉「國外欄位角色排序器」
        mode = "rules"
    if mode == "rules":
        return
    try:
        from kie_ranker import get_ranker
        rk = get_ranker()
        rules = {k: {"value": (v or {}).get("value"), "src": (v or {}).get("src"), "conf": (v or {}).get("conf")}
                 for k, v in slots.items() if v}
        pred = rk.predict(res, cands, numbers, parse_date, rules) if rk else {}
    except Exception:                                    # noqa: BLE001
        return
    for slot, (v, c, p) in pred.items():
        if slot not in want:
            continue
        cur = slots.get(slot)
        if mode == "hybrid" and cur is not None and cur.get("conf", 0) >= 0.85:
            continue
        disp = None
        if slot in ("total", "subtotal", "tax"):
            val = Decimal(str(v))
        elif slot == "date":
            val, disp = v, f"{v}（{c['n'].strip()[:24]}）"
        elif slot == "seller":
            val = clean_text(c["text"])
        else:                                            # doc_no：候選裡含 ≥ 3 個數字的號碼
            m = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/]*\d{3,}[A-Za-z0-9\-/]*", c["n"])
            if not m:
                continue
            val = max(m, key=len)
        slots[slot] = _slot(val, c, f"學習排序器（{p:.2f}；SROIE / CORD / WildReceipt / FATURA 訓練）", p, disp=disp)


def _apply_seller_ranker(res, slots, kvp):
    """[Phase 19] 國外單據的店名（沒有 key 的欄位）：行排序器（seller_rank.py）選的行。
    SELLER_MODE=ranker（預設）/ off。台灣單據不用（那裡有營業登記、店章、統編的規則）。
    [Phase 20] SELLER_MODEL=lilt（預設）：LiLT 行分類器（seller_rank.LiltSellerRanker）；模型資料夾不在或載入失敗 → 梯度提升樹。
    SELLER_MODEL=gbdt：只用梯度提升樹（Phase 19）。固定欄位（E4）：SROIE +15 / −7、WildReceipt +29 / −8、FATURA +26 / −0（店名）。"""
    if os.environ.get("SELLER_MODE", "ranker") != "ranker":
        return
    try:
        from seller_rank import get_seller_ranker, lilt_pick
        r = lilt_pick(res) if os.environ.get("SELLER_MODEL", "lilt") == "lilt" else False
        lilt = r is not False
        if not lilt:
            rk = get_seller_ranker()
            r = rk.pick(res, kvp) if rk else None
    except Exception:                                    # noqa: BLE001
        return
    if not r:
        return
    ln, p = r
    t = clean_text(ln["text"])
    if len(re.findall(r"[A-Za-z一-鿿]", t)) < 2:
        return
    slots["seller"] = _slot(t, {"box": [int(v) for v in ln["box"]], "src": "line", "fid": None},
                            f"店名行排序器{' LiLT' if lilt else ''}（{p:.2f}）", p)


def _apply_addr_ranker(res, slots, kvp, want):
    """[Phase 20] 國外單據的賣方地址：規則沒找到時，用地址行排序器（seller_rank.AddrRanker：最像地址的一行 ＋ 上下延伸）。
    規則找到的地址格式比較準（SROIE 完全相同 47.6% vs 排序器 43.3%），所以只補空的；WildReceipt 地址 22.9% 的主因是空白（49.7%）。
    ADDR_MODE=ranker（預設）/ off。"""
    if os.environ.get("ADDR_MODE", "ranker") != "ranker" or "seller_addr" not in want or (slots.get("seller_addr") or {}).get("value"):
        return
    try:
        from seller_rank import get_addr_ranker, get_seller_ranker
        ar, sr = get_addr_ranker(), get_seller_ranker()
        s = sr.pick(res, kvp) if sr else None
        r = ar.pick(res, kvp, s[0] if s else None) if ar else None
    except Exception:                                    # noqa: BLE001
        return
    if r:
        text, box, p = r
        slots["seller_addr"] = _slot(clean_text(text), {"box": [int(v) for v in box], "src": "line", "fid": None}, f"地址行排序器（{p:.2f}）", p)


def _apply_transport(res, slots, kvp, want):
    """[Phase 20] 交通票證：賣方 = 運輸業者；沒有 key 的值靠格式 / 單位推欄位（參考論文的「單位退避」）：
    「X站-Y站」或閱讀順序的前兩個站名 → 起訖站；「NT$700」→ 票價；「10車37號」→ 座位；票號格式 → 單號；
    發車時間（班次 / 上車 / 開）、乘車日期優先於列印 / 購票的時間日期。閱讀順序用論文的動態行聚類（kv_link.rows_dynamic）。"""
    from kv_link import rows_dynamic
    if os.environ.get("TRANSPORT_ORDER") == "naive":     # [Phase 20 消融] 不用行聚類：直接依框的 (y0, x0) 排序
        lines = sorted((ln for ln in res.get("lines") or [] if ln.get("text") and ln.get("box")), key=lambda l: (l["box"][1], l["box"][0]))
    else:
        lines = [ln for r in rows_dynamic(res.get("lines") or [], float(os.environ.get("TRANSPORT_ALPHA", "0.4"))) for ln in r if ln.get("text")]
    texts = [nfkc(ln["text"]) for ln in lines]

    def has(k):
        return (slots.get(k) or {}).get("value") is not None

    def put(k, v, box, rule, conf=0.8):
        if k in want:
            slots[k] = _slot(v, {"box": [int(x) for x in box] if box else None, "src": "transport", "fid": None}, rule, conf)
    for ln, t in zip(lines, texts):                      # 1. 賣方：第一個業者名稱（標題 / 頁首）
        m = _OPERATOR.search(t)
        if m:
            if not _OPERATOR.search(nfkc(str((slots.get("seller") or {}).get("value") or ""))):
                put("seller", re.sub(r"\s+", "", m.group(0)), ln["box"], "運輸業者名稱（交通票證）", 0.9)
            break
    if not has("from"):                                  # 2. 起訖站
        hit = next(((ln, m) for ln, t in zip(lines, texts) for m in [re.search(r"([一-鿿]{1,6}站)\s*[-－~～→]\s*([一-鿿]{1,6}站)", t)] if m), None)
        if hit:
            put("from", hit[1].group(1), hit[0]["box"], "「X站-Y站」", 0.85)
            if not has("to"):
                put("to", hit[1].group(2), hit[0]["box"], "「X站-Y站」", 0.85)
        else:
            st = [(ln, core, t) for ln, t in zip(lines, texts)
                  for core in [re.sub(r"^(?:高鐵|台鐵|臺鐵)|(?:車站|站)$", "", re.sub(r"[→\-\s\d:]+", "", t))] if core in _STATIONS]
            if 2 <= len({s[1] for s in st}) <= 4:        # 不同站名很多 = 勾選式的站名清單（高鐵乘車證明），不猜
                put("from", st[0][1], st[0][0]["box"], "站名（閱讀順序第 1 個）", 0.7)
                if not has("to"):
                    put("to", st[1][1], st[1][0]["box"], "站名（閱讀順序第 2 個）", 0.7)
                tm = re.search(r"\d{1,2}:\d{2}", st[0][2])
                if tm and not has("time"):
                    put("time", tm.group(0), st[0][0]["box"], "起站旁的發車時間", 0.7)
    for ln, t in zip(lines, texts):                      # 3. 票價：NT$ 金額（車票上的金額都印 NT$，沒有 key）
        m = re.search(r"NT\s*\$\s*([\d,]+)", t)
        if m:
            cur = (slots.get("total") or {})
            if not has("total") or not str(cur.get("rule") or "").startswith("key → value"):
                put("total", Decimal(m.group(1).replace(",", "")), ln["box"], "NT$ 金額（票價）", 0.85)
            break
    for ln, t in zip(lines, texts):                      # 4. 座位：「10車37號」比「CAR.10」完整
        m = _SEAT.search(t)
        if m and (not has("seat") or re.fullmatch(r"\d+", str(slots["seat"]["value"]))):
            put("seat", re.sub(r"\s+", "", m.group(0)), ln["box"], "「X車Y號」", 0.85)
            break
    if not has("doc_no"):                                # 5. 票號：高鐵 07-1-11-0-342-0311、台鐵 N3007442255-9733
        for ln, t in zip(lines, texts):
            m = _TICKET_NO.search(t)
            if m:
                put("doc_no", m.group(0), ln["box"], "票號格式", 0.8)
                break
    for p in kvp or []:                                  # 6. 發車時間、乘車日期優先
        if p.get("value") and p["slot"] == "time" and re.search(r"班\s*次|上\s*車|開\s*車|發\s*車|進\s*站|開", p["key"]):
            m = R_TIME.search(p["value"])
            if m:
                put("time", f"{int(m.group(1)):02d}:{m.group(2)}", p.get("value_box"), f"發車時間（「{p['key']}」）", 0.9)
                break
    for p in kvp or []:
        if p.get("value") and p["slot"] == "date" and re.search(r"乘\s*車|搭\s*乘", p["key"]):
            d = parse_date(p["value"], "DMY")
            if d:
                put("date", d[0], p.get("value_box"), f"乘車日期（「{p['key']}」）", 0.9)
                break


def _apply_transit_kb(res, slots, kvp, want, doc_type):
    """[Phase 23] transit_kb.py：英文站名、到站時間、票種、付款方式、車廂、有效期限、發行日期、訂位代號 → 配對（how = "type"，
    值已經是某一組配對的值就不重複補）；高鐵票面沒有業者名稱、賣方又不是業者 → 賣方 = 台灣高鐵。TRANSIT_KB=0 關閉。"""
    from transit_kb import typed_pairs, thsr_operator
    have = {nfkc(str(p.get("value") or "")).replace(" ", "") for p in kvp}
    for p in typed_pairs(res, slots, doc_type):
        if p["value"].replace(" ", "") not in have:
            kvp.append(p)
            have.add(p["value"].replace(" ", ""))
    if "seller" in want and thsr_operator(res, doc_type) and not _OPERATOR.search(nfkc(str((slots.get("seller") or {}).get("value") or ""))):
        slots["seller"] = _slot("台灣高鐵", None, "高鐵票面固定的字（車次 Train、標準廂、自由座車廂…）→ 業者", 0.8)


def _anchor_items(res):
    """[Phase 20] 沒有格線的明細表：以金額為錨點組品項（items_anchor.py；CORD 品名找到 8.8% → 73.3%）。ITEMS_ANCHOR=0 關閉。"""
    if os.environ.get("ITEMS_ANCHOR", "1") != "1":
        return []
    try:
        from items_anchor import extract
        return [{"part": None, "desc": it["desc"], "spec": None, "qty": it["qty"], "price": it["price"], "amount": it["amount"],
                 "row_ok": None} for it in extract(res)]
    except Exception:                                    # noqa: BLE001
        return []


# [Phase 19] key → value 配對（kv_link.py）對到固定欄位
_KV_SLOT = {"total": "total", "subtotal": "subtotal", "tax": "tax", "date": "date", "due_date": "due_date",
            "delivery_date": "delivery_date", "time": "time", "buyer": "buyer", "seller": "seller",
            "buyer_tax_id": "buyer_tax_id", "seller_tax_id": "seller_tax_id", "seller_addr": "seller_addr", "address": "seller_addr",
            "seller_phone": "seller_phone", "phone": "seller_phone",
            # [Phase 20] 交通票證：票價 → 總計、「XX 發行」→ 賣方（開立者）、「XX 台照」→ 買受人、「10:30 開 DEPARTURE」→ 時間
            "from": "from", "to": "to", "vehicle_no": "vehicle_no", "seat": "seat", "fare": "total", "issuer": "seller",
            "buyer_left": "buyer", "dep_after": "time", "vehicle_left": "vehicle_no"}
_KV_CONF = {"inline": 0.9, "right": 0.85, "column": 0.8, "below": 0.7, "checkbox": 0.85}


def kv_pairs(res, learned: bool = False) -> List[Dict[str, Any]]:
    """整頁 OCR 行（E1，含 key 的原文）→ 通用的 key → value 配對。失敗時回傳空清單（不影響其他欄位）。"""
    try:
        from kv_link import pairs
        lines = [{"box": ln["box"], "text": ln["text"], **({"alts": ln["alts"]} if ln.get("alts") else {})}   # [Phase 21] key 候選字
                 for ln in (res.get("lines") or []) if ln.get("box") and ln.get("text")]
        out = pairs(lines, res.get("width"), res.get("height"))
    except Exception:                                    # noqa: BLE001
        return []
    if learned:                                          # [Phase 22] 學習的連結器（XFUND-zh train）：規則沒用到的 key / 值才補（KV_LEARNED=0 關閉）
        try:
            from kv_learned import learned_pairs
            out += learned_pairs(lines, out)
        except Exception:                                # noqa: BLE001
            pass
    if res.get("checkboxes") and os.environ.get("CHECKBOX", "1") == "1":   # [Phase 21] 勾選框：群組標籤的 key → 有勾的選項
        try:
            from checkbox import assign
            for a in assign(res["checkboxes"], out):
                for p in out:
                    if p["key_box"] == a["key_box"]:
                        p.update(value=a["value"], value_box=a["value_box"], how="checkbox", score=0.9)
        except Exception:                                # noqa: BLE001
            pass
    return out


_TAX_OPTION = re.compile(r"應稅|零稅率|免稅")


def _tax_type_pair(kvp, tt) -> None:
    """[Phase 21] 統一發票的課稅別：印好的選項列（應稅 / 零稅率 / 免稅）被讀成「稅率 → 免稅」這種配對 → 拿掉（選項名稱不是值）；
    幾何判斷到的勾選（layout.detect_tax_mark → tax_type 欄位）→ 「課稅別 → 應稅」（how = checkbox）。"""
    kvp[:] = [p for p in kvp if not (p.get("value") and _TAX_OPTION.fullmatch(re.sub(r"\s", "", str(p["value"])))
                                      and re.sub(r"\s", "", p["key"]) in ("稅率", "應稅", "零稅率", "免稅"))]
    if not (tt and tt.get("value") and tt.get("box")):
        return
    p = next((p for p in kvp if re.search(r"課\s*稅\s*別", p["key"])), None)
    if p is None:
        kvp.append({"key": "課稅別", "slot": "tax_type", "value": None, "key_box": tt["box"], "value_box": None, "score": 0.0, "how": None})
        p = kvp[-1]
    p.update(value=tt["value"], value_box=tt["box"], how="checkbox", score=0.9)


def _kv_value(slot, text, order):
    """配對到的值 → 欄位的值（金額 / 日期 / 時間 / 號碼 / 文字）；格式不合 → None。"""
    if slot in ("total", "subtotal", "tax"):
        v = amount_of(text)
        return (v, None) if v is not None and v > 0 else (None, None)
    if slot in ("date", "due_date", "delivery_date"):
        p = parse_date(text, order)
        return (p[0], f"{p[0]}（{text.strip()[:24]}）") if p else (None, None)
    if slot == "time":
        m = R_TIME.search(text)
        return (f"{int(m.group(1)):02d}:{m.group(2)}", None) if m else (None, None)
    if slot in ("doc_no", "invoice_no", "po_no"):
        m = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/]*\d{3,}[A-Za-z0-9\-/]*", text)
        return (max(m, key=len), None) if m else (None, None)
    if slot in ("buyer_tax_id", "seller_tax_id"):
        t = re.sub(r"[^0-9A-Za-z]", "", text)
        return (t, None) if len(t) >= 8 and sum(ch.isdigit() for ch in t) >= 6 else (None, None)
    if slot == "seller_phone":
        return (text.strip(), None) if len(_digits(text)) >= 7 else (None, None)
    if slot in ("vehicle_no", "seat"):                   # 車次 / 車號 / 座位可以只有數字（「123」「8車12A」）
        t = text.strip(" :：")
        return (t, None) if t and len(t) <= 20 else (None, None)
    if slot in ("from", "to"):                           # [Phase 20] 站名：去掉黏在後面的日期時間；要像站名（中文、不長）
        t = re.sub(r"\d{2,4}\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,2}\s*日?|\d{1,2}\s*:\s*\d{2}(?:\s*:\s*\d{2})?", " ", text)
        t = clean_text(t).strip(" :：-→")
        t = re.sub(r"(?<=[一-鿿])\s+[A-Za-z][A-Za-z .'()-]*$", "", t)   # [Phase 21] 雙語站名（勾選框「板橋 BAQ」）→ 中文站名
        return (t, None) if _station_like(t) else (None, None)
    t = clean_text(text)
    return (t, None) if len(re.findall(r"[A-Za-z一-鿿]", t)) >= 2 else (None, None)


# [Phase 20] 交通票證的知識層：站名（高鐵全部、台鐵主要站）、運輸業者名稱、票號格式（沒有 key 的值靠格式 / 單位推欄位）
_STATIONS = ("南港", "台北", "臺北", "板橋", "桃園", "新竹", "苗栗", "台中", "臺中", "彰化", "雲林", "嘉義", "台南", "臺南", "左營",
             "基隆", "松山", "萬華", "樹林", "鶯歌", "中壢", "竹南", "豐原", "沙鹿", "員林", "斗六", "新營", "新左營", "高雄", "屏東",
             "潮州", "台東", "臺東", "花蓮", "宜蘭", "羅東", "蘇澳", "瑞芳", "七堵", "汐止", "壯圍", "礁溪", "頭城", "南投", "埔里")
_OPERATOR = re.compile(r"(?:台灣|臺灣)\s*高\s*鐵|(?:台灣|臺灣)\s*高速鐵路|(?:台灣|臺灣)\s*鐵路(?:管理)?局|"
                       r"(?:台北|臺北|新北|桃園|台中|臺中|高雄)\s*(?:大眾)?捷運|[一-鿿]{2,6}汽車客運(?:股份有限公司|\s*[(（]\s*股\s*[)）]\s*公司)?|"
                       r"[一-鿿]{2,6}客運(?:股份有限公司|\s*[(（]\s*股\s*[)）]\s*公司)")
_TICKET_NO = re.compile(r"(?<![\d-])\d{2}-\d-\d{2}-\d-\d{3}-\d{4}(?![\d-])|(?<![A-Z0-9])[A-Z]\d{10}-\d{4}(?!\d)")   # 高鐵 / 台鐵票號
_SEAT = re.compile(r"(?<!\d)(\d{1,2})\s*車\s*(\d{1,3}\s*[A-Z]?)\s*號?")                                            # 「10車37號」


def _station_like(t: str) -> bool:
    """站名：中文 2–8 字（可帶「站 / 車站 / 駅 / 高鐵」）；不是說明文字（「主供搭乘證明填寫」）。"""
    core = re.sub(r"^(?:高鐵|台鐵|臺鐵|捷運)|(?:車站|站|駅)$", "", t.strip())
    return bool(core) and len(core) <= 4 and bool(re.fullmatch(r"[一-鿿ぁ-んァ-ヶ]+", core)) or any(s in t for s in _STATIONS) and len(t) <= 8


def _kv_corrected(p, cands):
    """配對到的值的框 → 重疊的欄位（E2–E4 修正過的讀值，例如 E1 把 $40 讀成 $48、欄位已修回 40）→ 優先用欄位的字。"""
    vb = p.get("value_box")
    if not vb:
        return p["value"]
    best = None
    for c in cands:
        if c["fid"] is None or not c["box"]:
            continue
        # 兩個框要差不多是同一段字（互相蓋住一半以上）：欄位若把 key 一起框進去（「NO12271524」）或是整列合併，就不用它
        ov = min(_overlap(vb, c["box"]), _overlap(c["box"], vb))
        if ov >= 0.5 and (best is None or ov > best[0]):
            best = (ov, c)
    return best[1]["text"] if best else p["value"]


def _apply_kv(res, slots, want, order, kvp, domestic=False, cands=None, category=None):
    """KV_MODE：fill（只補空的欄位）、conf（配對的信心高於現有的值才換）、override（配對到就換）、off。
    預設 conf；台灣單據（統一發票 / 收據 / 採購單）只補空的：那裡的規則與知識層（統編檢查碼、登記資料、已知買受人）比配對可靠
    （師大 10 張用 conf 會被表單印好的字蓋掉：買受人 → 註記欄）。例外：現有的值沒通過格式檢查時，配對仍可以換。"""
    mode = os.environ.get("KV_MODE", "conf")
    if mode == "off" or not kvp:
        return
    if domestic and mode != "override":
        mode = "fill"
    _apply_kv_slots(slots, want, order, kvp, domestic, cands, mode, category)
    _kv_arithmetic(slots)


def _kv_arithmetic(slots):
    """[Phase 19] 金額的算術一致性（小計 ＋ 稅 ＝ 總計，容許 0.01）：
    少了小數點（OCR 把「.74」讀成「74」）：稅 ÷ 100 讓等式成立 → 修正（WildReceipt 稅 +2）。
    （試過「配對改的金額破壞等式、原本成立 → 還原」：FATURA 有折扣，小計 ＋ 稅 本來就不等於總計，還原反而 10 錯 0 對 → 拿掉。）"""
    def dec(sl):
        v = (sl or {}).get("value")
        try:
            return Decimal(str(v)) if v is not None else None
        except Exception:                                # noqa: BLE001
            return None
    sub, tax, tot = (dec(slots.get(s)) for s in ("subtotal", "tax", "total"))
    if None in (sub, tax, tot) or abs(sub + tax - tot) <= Decimal("0.011"):
        return
    if tax == tax.to_integral_value() and abs(sub + tax / 100 - tot) <= Decimal("0.011"):
        t = dict(slots["tax"])
        t["value"] = tax / 100
        t["display"] = t["value"]
        t["rule"] = (t.get("rule") or "") + "＋算術補小數點（小計 ＋ 稅 ＝ 總計）"
        slots["tax"] = t


def _apply_kv_slots(slots, want, order, kvp, domestic, cands, mode, category=None):
    docslot = "invoice_no" if "invoice_no" in want else "po_no" if "po_no" in want else "doc_no"
    group: Dict[str, List[Tuple[float, Dict[str, Any]]]] = {}
    for p in kvp:
        if p["value"] is None:
            continue
        s = docslot if p["slot"] == "doc_no" else _KV_SLOT.get(p["slot"])
        if p["slot"] == "tax_id" and not domestic:       # 國外單據沒有標買方 / 賣方的稅號（GSTIN、VAT No）通常是賣方的
            s = "seller_tax_id"
        if category == "交通票證" and p["slot"] in ("tax_id", "name"):
            # [Phase 20] 車票證明上印的「統一編號 / 營利事業名稱」是買票的公司（賣方是運輸業者，名稱在標題）
            s = "buyer_tax_id" if p["slot"] == "tax_id" else "buyer"
        if s is None or s not in want:
            continue
        group.setdefault(s, []).append((_KV_CONF.get(p["how"], 0.6), p))
    best: Dict[str, Tuple[float, Dict[str, Any]]] = {}
    for s, cs in group.items():
        if s == "total":
            # 好幾個「總計」：先看 key 有多明確（Grand Total / Amount Due / 含稅 / 四捨五入 > Total > Due / Total Sales），
            # 同一級取金額最大的（SROIE 收據底下的 GST 摘要表也有「Total」，但那是未稅額或稅額，比較小）
            def tier(p):
                k = re.sub(r"\s+", "", p["key"]).lower()
                if re.search(r"grand|payable|amountdue|amtdue|totaldue|balancedue|nett|rounded|incl|價稅合計|价税合计|總計|总计|應付|应付|總金額|"
                             r"zuzahlen|gesamt|brutto|ttc", k):
                    return 0
                return 2 if re.fullmatch(r"due|tl|ttl|totalsales|sales", k) else 1
            amt = lambda p: amount_of(p["value"]) or Decimal(0)
            conf, p = min(cs, key=lambda cp: (tier(cp[1]), -amt(cp[1]), -cp[0]))
        else:
            conf, p = max(cs, key=lambda cp: (cp[0], -cp[1]["key_box"][1]))
        # 同一欄位的配對互相矛盾（值不一樣）→ 信心打折，讓排序器 / 規則決定（兩條路徑一致才放心）
        vals = {str(_kv_value(s, q["value"], order)[0]) for _, q in cs}
        if len(vals) > 1:
            conf *= 0.8
        best[s] = (conf, p)
    for s, (conf, p) in best.items():
        cur = slots.get(s)
        empty = cur is None or cur.get("value") is None
        if domestic and s in ("subtotal", "tax", "total") and not (
                s == "total" and empty and os.environ.get("KV_TW_TOTAL", "1") == "1"
                and re.search(r"新\s*[臺台]\s*幣|[總总]\s*[計计]|合\s*[計计]", p["key"])):
            continue                                     # 台灣單據的金額有算術 / 收銀機規則（「小計」常是含稅總計），配對不補
            #   [Phase 20] 例外：規則沒找到總計，而 key 是「合計新臺幣 / 總計 / 合計」→ 可以補（國字大寫金額也可以）
        val, disp = (None, None)
        if s in ("subtotal", "tax", "total"):                # 金額：優先用 E2–E4 修正過的欄位讀值（號碼 / 文字的欄位常把 key 一起框進去）
            val, disp = _kv_value(s, _kv_corrected(p, cands or []), order)
        if val is None:
            val, disp = _kv_value(s, p["value"], order)
        if val is None and s == "total" and re.search(r"[元圓]\s*整|[壹貳參叁肆伍陸柒捌玖].*[拾佰仟百千]", p["value"]):
            n = parse_cn_amount(p["value"])              # [Phase 20] 國字大寫金額（「肆拾肆元整」）
            val = Decimal(n) if n else None
        if val is None:
            continue
        if cur is not None and cur.get("value") is not None:
            cur_conf = cur.get("conf") or 0
            invalid = False                              # 現有的值沒通過這個欄位的格式檢查 → 規則其實沒有把握
            # [Phase 20] 不合理的總計：8 位以上的整數（電話、代碼）、等於單據日期的年份（「2023」）
            if s == "total":
                try:
                    cv = Decimal(str(cur["value"]))
                    yr = str((slots.get("date") or {}).get("value") or "")[:4]
                    if cv >= Decimal(10) ** 7 or (cv == cv.to_integral_value() and yr and str(int(cv)) == yr):
                        invalid = True
                except Exception:                        # noqa: BLE001
                    pass
            # 統一發票號碼的規則只認台灣格式（2 碼英文 ＋ 8 碼數字）
            if s == "invoice_no" and not re.fullmatch(r"[A-Z]{2}-?\d{8}", str(cur["value"])):
                invalid = True
            # 現有的值 =「key 的字」＋「配對到的值」黏在一起（「No 12271524」被讀成 NO12271524，剛好像統一發票的字軌）
            glued = re.sub(r"[^0-9A-Za-z]", "", str(cur["value"])).upper()
            if re.search(r"\d", glued) and glued == re.sub(r"[^0-9A-Za-z]", "", p["key"] + str(val)).upper():   # 只比有數字的英數字串
                invalid = True
            # 稅號：配對到的是 15 / 18 碼（大陸統一社會信用代碼 / 納稅人識別號），現有的卻是 8 碼 → 現有的是誤認
            if s in ("buyer_tax_id", "seller_tax_id") and len(str(val)) in (15, 18) and len(_digits(str(cur["value"]))) == 8:
                invalid = True
            if not invalid and (mode == "fill" or (mode == "conf" and conf <= cur_conf)):
                continue
        cand = {"box": [int(v) for v in p["value_box"]] if p["value_box"] else None, "src": f"kv:{p['key']}", "fid": None}
        slots[s] = _slot(val, cand, f"key → value 配對（「{p['key']}」→ {p['how']}）", conf, disp=disp)


def _jsonable(x):
    """Decimal → 字串（整數值 → int），其餘遞迴處理：結果要能 json.dumps。"""
    if isinstance(x, Decimal):
        return int(x) if x == x.to_integral_value() else str(x)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def _cn_int(x):
    if x.isdigit():
        return int(x)
    d = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    if x.startswith("十"):
        return 10 + (d.get(x[1:], 0) if len(x) > 1 else 0)
    return d[x[0]] * (10 if len(x) > 1 and x[1] == "十" else 1) + (d.get(x[-1], 0) if len(x) > 2 else 0)


def render_text(doc_type, slots, items, checks, missing) -> str:
    """「欄位: 值」純文字（使用者要的格式）；值後面附檢查符號：✓ 通過、✗ 不符、（未找到）。"""
    ok_of = {}
    for ck in checks:
        for k in ("發票號碼", "賣方統編", "買受人統編", "總計", "稅額", "中文大寫"):
            if k in ck["check"] and ck["ok"] is not None:
                ok_of.setdefault(k, []).append(ck["ok"])
    mark = lambda k: "" if k not in ok_of else (" ✓" if all(ok_of[k]) else " ✗")
    lines = []
    for sl in slots:
        v = sl.get("display")
        if v is None and sl.get("na"):
            continue
        tag = {"invoice_no": mark("發票號碼"), "seller_tax_id": mark("賣方統編"), "buyer_tax_id": mark("買受人統編"),
               "total": mark("總計"), "tax": mark("稅額"), "total_words": mark("中文大寫")}.get(sl["key"], "")
        if sl["key"] == "buyer" and sl.get("partial"):
            tag = "（請確認）"
        lines.append(f"{sl['label']}: {v if v is not None else '（未找到）'}{tag if v is not None else ''}")
    if items:
        lines.append("品項:")
        for i, it in enumerate(items, 1):
            parts = [x for x in (it.get("part"), it.get("desc"), it.get("spec")) if x]
            q = f" × {it['qty']}" if it.get("qty") else ""
            p = f" @ {it['price']}" if it.get("price") else ""
            a = f" = {it['amount']}" if it.get("amount") else ""
            lines.append(f"  {i}. {' '.join(parts) or '（品名未讀到）'}{q}{p}{a}" + (" ✗" if it.get("row_ok") is False else ""))
    bad = [ck for ck in checks if ck["ok"] is False]
    if missing or bad:
        lines.append("待確認: " + "；".join([f"缺 {m}" for m in missing] + [f"{ck['check']}（{ck['note']}）" for ck in bad]))
    return "\n".join(lines)
