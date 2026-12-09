"""版型記憶（Phase 15；參考 Sampaio & Maxcici 2025「Unsupervised Document and Template Clustering using Multimodal Embeddings」）。

同一個供應商的單據版型會重複出現。做法：
  1. 版型簽名 = 文字框的版面佔用格（16 × 12，視覺 / 版面）＋ 標籤字詞的雜湊詞袋（文字）→ 各自正規化後串接（論文結論：版面與文字並用最穩）；
  2. 新單據 → 與記憶中的單據比 cosine 相似度，≥ 門檻就當作同一版型；
  3. 欄位轉移：記憶單據上每個固定欄位的位置（正規化框）→ 新單據上「同類型、位置最接近」的候選。
只在讀到的候選中選，不產生新字；記憶來自使用者確認過的一張單據（或標註）。"""
import json
import math
import re
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

GRID = (16, 12)
HASH = 256
STOP = {"THE", "AND", "FOR", "YOU", "WITH", "THIS", "THAT", "FROM", "ARE", "OUR", "NOT"}


def signature(res: Dict[str, Any]) -> np.ndarray:
    W, H = max(1, res.get("width") or 1), max(1, res.get("height") or 1)
    g = np.zeros(GRID, np.float32)
    words = np.zeros(HASH, np.float32)
    for ln in res.get("lines") or []:
        x0, y0, x1, y1 = ln["box"]
        r0, r1 = int(GRID[0] * y0 / H), int(GRID[0] * min(H - 1, y1) / H)
        c0, c1 = int(GRID[1] * x0 / W), int(GRID[1] * min(W - 1, x1) / W)
        g[max(0, r0):min(GRID[0], r1 + 1), max(0, c0):min(GRID[1], c1 + 1)] += 1.0
        for t in re.findall(r"[A-Za-z]{3,}|[一-鿿]{2,}", ln["text"] or ""):
            t = t.upper()
            if t not in STOP and not re.search(r"\d", t):
                words[zlib.crc32(t.encode("utf-8")) % HASH] += 1.0
    g = g.ravel()
    g = g / (np.linalg.norm(g) + 1e-9)
    words = np.sqrt(words)
    words = words / (np.linalg.norm(words) + 1e-9)
    return np.concatenate([g, words]) / math.sqrt(2)


def cosine(a, b) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) + 1e-9) * (np.linalg.norm(b) + 1e-9)))


def _nbox(c, W, H):
    b = c["box"]
    return [b[0] / W, b[1] / H, b[2] / W, b[3] / H]


def learn(res: Dict[str, Any], slot_cands: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """記一張單據：版型簽名 ＋ 每個固定欄位所在候選的正規化框（slot → 候選）。"""
    W, H = max(1, res.get("width") or 1), max(1, res.get("height") or 1)
    return {"sig": signature(res).tolist(), "slots": {k: _nbox(c, W, H) for k, c in slot_cands.items() if c and c.get("box")}}


def match(res: Dict[str, Any], memory: List[Dict[str, Any]], min_sim: float = 0.70) -> Tuple[Optional[Dict[str, Any]], float]:
    # 門檻 0.70：FATURA 40 個「訓練版型」的同版型 1 百分位 0.724 與不同版型 99.9 百分位 0.679 的中點（phase15_results/template_threshold.py）
    sig = signature(res)
    best, bs = None, -1.0
    for m in memory:
        s = cosine(sig, np.asarray(m["sig"], np.float32))
        if s > bs:
            best, bs = m, s
    return (best, bs) if best is not None and bs >= min_sim else (None, bs)


def transfer(res: Dict[str, Any], entry: Dict[str, Any], slot_items: Dict[str, List[Tuple[Any, Dict[str, Any]]]],
             max_dist: float = 0.06) -> Dict[str, Tuple[Any, Dict[str, Any], float]]:
    """slot_items：每個欄位的候選 [(值, 候選)]（與 kie_ranker.candidates 相同）。回傳 slot → (值, 候選, 距離)。"""
    W, H = max(1, res.get("width") or 1), max(1, res.get("height") or 1)
    out = {}
    for slot, mb in entry["slots"].items():
        items = slot_items.get(slot) or []
        mc = ((mb[0] + mb[2]) / 2, (mb[1] + mb[3]) / 2)
        best = None
        for v, c in items:
            if not c.get("box"):
                continue
            nb = _nbox(c, W, H)
            # 中心距離 ＋ 左上角距離（值的長度不同時中心會移動，左上角比較穩）
            d = min(math.dist(mc, ((nb[0] + nb[2]) / 2, (nb[1] + nb[3]) / 2)), math.dist((mb[0], mb[1]), (nb[0], nb[1])),
                    math.dist((mb[2], mb[1]), (nb[2], nb[1])))
            if best is None or d < best[2]:
                best = (v, c, d)
        if best and best[2] <= max_dist:
            out[slot] = best
    return out


# [Phase 17] 真實收據（SROIE 同一家店 321 張）上，金額會隨品項數移動、地址跨好幾行 → 位置轉移覆蓋後 65.3% → 52.1%
# （地址 −106、總計 −62）；FATURA 的進步幾乎全在表頭欄位（日期、到期日、賣方、統編）→ 這些欄位只補空的、不覆蓋
FILL_ONLY = {"total", "subtotal", "tax", "seller_addr", "seller_phone", "items"}
KIND = {"total": "amount", "subtotal": "amount", "tax": "amount", "date": "date", "due_date": "date", "delivery_date": "date",
        "seller": "text", "buyer": "text", "seller_addr": "text", "seller_phone": "text", "doc_no": "code", "invoice_no": "code",
        "po_no": "code", "seller_tax_id": "code", "buyer_tax_id": "code", "period": "text", "time": "text"}


def slot_items(res, cands, kind, numbers_fn, parse_date_fn):
    """欄位類型 → 候選 [(值, 候選)]：金額 / 日期用解析後的值，文字 / 號碼用整段讀值。"""
    if kind == "amount":
        return [(v, c) for v, c, l in numbers_fn(res, cands) if "words" not in l]
    if kind == "date":
        out = []
        for c in cands:
            if len(c["n"]) <= 40 and not c["kb_derived"]:
                p = parse_date_fn(c["n"], "DMY") or parse_date_fn(c["n"], "MDY")
                if p:
                    out.append((p[0], c))
        return out
    return [(c["text"], c) for c in cands if c.get("box") and not c["kb_derived"] and len(c["n"]) <= 80]


def slot_value(slot, v, c, clean):
    """候選 → 欄位值（號碼取含 ≥ 3 個數字的那一段；名稱去掉「Bill to」之類的標籤）。"""
    kind = KIND.get(slot, "text")
    if kind in ("amount", "date"):
        return v
    if kind == "code":
        m = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/]*\d{3,}[A-Za-z0-9\-/]*", c["n"])
        return max(m, key=len) if m else c["n"]
    return clean(re.sub(r"^\s*(bill\s*to|buyer|sold\s*to|ship\s*to)\s*:?\s*", "", c["text"], flags=re.I))


class MemoryStore:
    """data/template_memory.json：使用者確認過的單據（每個版型一筆以上）。"""
    def __init__(self, path: Path):
        self.path = path
        self.items: List[Dict[str, Any]] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def add(self, entry: Dict[str, Any]):
        self.items.append(entry)
        self.path.write_text(json.dumps(self.items, ensure_ascii=False), encoding="utf-8")


def store() -> MemoryStore:
    import os
    p = Path(os.environ["TEMPLATE_MEMORY"]) if os.environ.get("TEMPLATE_MEMORY") else Path(__file__).parent / "data" / "template_memory.json"
    return MemoryStore(p)
