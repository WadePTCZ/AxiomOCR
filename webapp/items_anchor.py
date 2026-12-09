"""[Phase 20] 沒有格線的明細表（收據 / 國外發票）：以「金額」為錨點組出品項（零 VLM，只用 OCR 行 ＋ 框）。
問題：台灣表單的明細靠格線切儲存格（layout.py）；沒有格線的收據幾乎抽不到（CORD 251 項只抽到 31 項，品名找到 8.8%）。
做法：
 1. OCR 行依高度分成列（同一列：垂直重疊 ≥ 0.5 或中心差 ≤ 0.6 行高）。
 2. 錨點列 = 右邊是金額、而且不是小計 / 稅 / 總計 / 付款 / 折扣 / 服務費 / 件數那種 key 的列；第一個「總計類」的列之後就停。
 3. 品名 = 錨點列裡金額左邊的文字；如果那一列只剩「2 x 15.000」→ 品名在上一列（還沒被用過、沒有金額的列）。
 4. 數量：「2 x」「x2」或列首的小整數；一列有兩個金額 → 單價、金額，並檢查 數量 × 單價 ＝ 金額。
輸出：[{"desc", "qty", "price", "amount", "box"}]。"""
import os
import re
from typing import Any, Dict, List, Optional

import kv_link

_MONEY = re.compile(r"(?<![\w.])-?(?:rp\.?|rm|\$|€|£|¥|￥)?\s*\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?(?![\w])|"
                    r"(?<![\w.])-?(?:rp\.?|rm|\$|€|£|¥|￥)?\s*\d+[.,]\d{2}(?![\d])|(?<![\w.,])\d{2,}(?![\w.,])", re.I)
_QTY = re.compile(r"^\s*(\d{1,3})\s*(?:x|X|×|pcs|PCS)?\s+(?=\D)|(?:^|\s)(?:x|X|×)\s*(\d{1,3})(?:\s|$)|(?:^|\s)(\d{1,3})\s*(?:x|X|×)(?:\s|$)")
STOP = {"subtotal", "tax", "total", "payment", "discount", "service", "rounding", "count", "tips"}


def num(t: str) -> Optional[float]:
    t = re.sub(r"[^\d.,\-]", "", t or "")
    if not re.search(r"\d", t):
        return None
    if re.fullmatch(r"-?\d{1,3}(?:[.,]\d{3})+", t):
        return float(re.sub(r"[.,]", "", t))
    m = re.fullmatch(r"(-?\d{1,3}(?:[.,]\d{3})*)[.,](\d{1,2})", t)
    if m:
        return float(re.sub(r"[.,]", "", m.group(1)) + "." + m.group(2))
    try:
        return float(t.replace(",", ""))
    except ValueError:
        return None


def rows_of(lines: List[Dict[str, Any]], h: float) -> List[List[Dict[str, Any]]]:
    if os.environ.get("ITEMS_ROWS") == "paper":          # [Phase 20 實驗] 論文的動態行聚類（α × 平均字高、只跟目前這一列比）
        return kv_link.rows_dynamic(lines, float(os.environ.get("ITEMS_ALPHA", "0.4")))
    rows: List[List[Dict[str, Any]]] = []
    for ln in sorted(lines, key=lambda l: ((l["box"][1] + l["box"][3]) / 2, l["box"][0])):
        cy = (ln["box"][1] + ln["box"][3]) / 2
        for r in rows:
            ry = sum((x["box"][1] + x["box"][3]) / 2 for x in r) / len(r)
            if abs(ry - cy) <= 0.6 * h:
                r.append(ln); break
        else:
            rows.append([ln])
    return [sorted(r, key=lambda l: l["box"][0]) for r in sorted(rows, key=lambda r: min(x["box"][1] for x in r))]


def extract(page: Dict[str, Any]) -> List[Dict[str, Any]]:
    lines = [{"box": l["box"], "text": kv_link.norm(l["text"])} for l in page.get("lines") or [] if l.get("box") and l.get("text")]
    if not lines:
        return []
    hs = sorted(max(1, l["box"][3] - l["box"][1]) for l in lines)
    h = hs[len(hs) // 2]
    W = max(1, page.get("width") or max(l["box"][2] for l in lines))
    keys, _ = kv_link.segment(lines)
    keyrows = [(k["box"], k["slot"]) for k in keys]
    items, used = [], set()
    rows = rows_of(lines, h)
    started = False
    for ri, r in enumerate(rows):
        text = " ".join(l["text"] for l in r)
        rbox = [min(l["box"][0] for l in r), min(l["box"][1] for l in r), max(l["box"][2] for l in r), max(l["box"][3] for l in r)]
        slots = {s for b, s in keyrows if abs((b[1] + b[3]) / 2 - (rbox[1] + rbox[3]) / 2) <= 0.6 * h}
        if started and slots & {"subtotal", "total"}:
            break                                         # 總計區開始 → 明細結束
        if slots & STOP or slots & {"date", "time", "phone", "doc_no", "cashier", "tax_id", "address"}:
            continue
        ms = [m for m in _MONEY.finditer(text)]
        if not ms or ms[-1].end() < len(text.rstrip()) - 2 or r[-1]["box"][2] < 0.55 * W:
            continue                                      # 錨點：金額要在列的最右邊、而且在頁面右半邊
        amt = num(ms[-1].group(0))
        if amt is None or amt <= 0:
            continue
        price = num(ms[-2].group(0)) if len(ms) >= 2 else None
        name = text[:ms[0].start()] if len(ms) >= 2 else text[:ms[-1].start()]
        qm = _QTY.search(name)
        qty = next((int(g) for g in (qm.groups() if qm else ()) if g), None)
        name = _QTY.sub(" ", name).strip(" -:@.,")
        if len(re.findall(r"[A-Za-z一-鿿]", name)) < 2:           # 這一列只有數量 / 單價 → 品名在上一列
            k = ri - 1
            while k >= 0 and k in used:
                k -= 1
            prev = " ".join(l["text"] for l in rows[k]) if k >= 0 else ""
            if k >= 0 and not _MONEY.search(prev) and len(re.findall(r"[A-Za-z一-鿿]", prev)) >= 2:
                name = prev.strip(); used.add(k)
            else:
                continue
        if qty and price and abs(qty * price - amt) > 0.011 * max(1, amt):
            price = None                                  # 數量 × 單價 ≠ 金額 → 單價不可信
        used.add(ri); started = True
        items.append({"desc": name, "qty": qty, "price": price, "amount": amt, "box": rbox})
    return items
