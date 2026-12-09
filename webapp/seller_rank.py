"""[Phase 19] 店名 / 賣方名稱的行排序器（沒有 key 的欄位；零 VLM，CPU，梯度提升樹）。
問題：店名通常沒有標籤（key），Phase 17 的排序器會選到「CASH」「USER」「Qty」這種字（SROIE 店名 41%）。
GT 店名的位置（各 300 份）：SROIE 第 1 / 2 / 3 行 45% / 28% / 11%；WildReceipt 第 1 行 74%；FATURA 在第 6–7 行（上面有標題、logo）。
→ 每一行算位置、字的大小、公司字尾、通用字（INVOICE、CASH…）、地址 / 登記號碼線索、上下文（下一行是不是地址）、
  key → value 配對的角色（是不是 key、是不是別的欄位的值）→ 梯度提升樹打分，取最高分的行。
訓練：phase19_results/train_seller.py（SROIE / WildReceipt / FATURA 的訓練切分，與評測文件不重疊）。"""
import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

GENERIC = re.compile(r"(?<![A-Za-z])(?:tax\s*invoice|invoice|receipt|cash\s*(?:bill|sales?|receipt)|bill|welcome|thank|copy|original|duplicate|"
                     r"customer|member|table|cashier|server|user|qty|quantity|total|subtotal|date|time|tel|fax|phone|gst|vat|amount|price|"
                     r"change|payment|order|page|official|statement|quotation|delivery|simplified|item|description|terminal|pos|trans|"
                     r"sales|counter|slip|salesperson|operator|staff|guest)(?![A-Za-z])|發票|收據|統一|電話|日期|時間|合計|總計", re.I)
COMP = re.compile(r"(?:sdn\.?\s*bhd|bhd|berhad|enterprise|trading|ltd|limited|(?<![A-Za-z])inc(?![A-Za-z])|corp|(?<![A-Za-z])co\.|company|llc|"
                  r"gmbh|(?<![A-Za-z])pte|(?<![A-Za-z])plc|(?<![A-Za-z])pt\.?(?![A-Za-z])|restaurant|restoran|cafe|café|bakery|mart|"
                  r"store|shop|market|pharmacy|hotel|kedai|perniagaan|marketing|industries|holdings|services|hardware|"
                  r"公司|商行|企業社|實業社|店|行$)", re.I)
ADDR = re.compile(r"(?:jalan|jln|road|(?<![A-Za-z])rd(?![A-Za-z])|street|(?<![A-Za-z])st\.?(?![A-Za-z])|avenue|(?<![A-Za-z])ave|blvd|"
                  r"boulevard|lane|drive|taman|(?<![A-Za-z])lot(?![A-Za-z])|no\.?\s*\d|floor|level|suite|unit|block|blk|bandar|kawasan|"
                  r"industri|park|plaza|(?<![A-Za-z])[A-Z]{2}\s*\d{5}|(?<!\d)\d{5}(?!\d)|selangor|johor|kuala|lumpur|singapore|"
                  r"[路街號号市區区]|[縣县])", re.I)
REGNO = re.compile(r"(?:co\.?\s*reg|company\s*no|reg\.?\s*no|gst\s*(?:id|reg|no)|\(\s*\d{5,7}\s*-\s*[A-Z]\s*\)|(?<!\d)\d{6,7}\s*-\s*[A-Z](?![A-Za-z])|"
                   r"ssm|roc\s*no|統一編號|統編)", re.I)
DATE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4}|\d{1,2}\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", re.I)
TIME = re.compile(r"\d{1,2}\s*:\s*\d{2}")
PHONE = re.compile(r"(?:\+?\d[\d\s\-()]{7,}\d)")


def _letters(t):
    return re.findall(r"[A-Za-z一-鿿]", t)


def candidates(page: Dict[str, Any]) -> List[Dict[str, Any]]:
    """上半頁、至少 2 個字母 / 中文的 OCR 行（閱讀順序）。"""
    H = max(1, page.get("height") or 1)
    lines = [ln for ln in (page.get("lines") or []) if ln.get("box") and ln.get("text") and ln["box"][1] < 0.5 * H
             and len(_letters(ln["text"])) >= 2]
    return sorted(lines, key=lambda l: (l["box"][1], l["box"][0]))


def features(page: Dict[str, Any], cands: List[Dict[str, Any]], pairs: Optional[List[Dict[str, Any]]] = None) -> np.ndarray:
    W, H = max(1, page.get("width") or 1), max(1, page.get("height") or 1)
    hs = sorted(max(1, l["box"][3] - l["box"][1]) for l in (page.get("lines") or []) if l.get("box")) or [1]
    med = hs[len(hs) // 2]
    top_h = max((l["box"][3] - l["box"][1] for l in cands[:8]), default=1)
    kv_keys = [p["key_box"] for p in pairs or []]
    kv_vals = [p["value_box"] for p in pairs or [] if p.get("value_box") and p["slot"] not in ("seller", "name")]

    def inside(b, boxes):
        return any(max(0, min(b[2], x[2]) - max(b[0], x[0])) * max(0, min(b[3], x[3]) - max(b[1], x[1]))
                   >= 0.5 * max(1, (b[2] - b[0]) * (b[3] - b[1])) for x in boxes)
    rows = []
    first_comp = next((i for i, l in enumerate(cands) if COMP.search(l["text"])), -1)
    for i, l in enumerate(cands):
        t, b = l["text"], l["box"]
        n = max(1, len(t))
        lt = _letters(t)
        nxt = cands[i + 1]["text"] if i + 1 < len(cands) else ""
        prv = cands[i - 1]["text"] if i > 0 else ""
        h = b[3] - b[1]
        rows.append([
            i, float(i == 0), float(i == 1), float(i == 2), b[1] / H, (b[0] + b[2]) / 2 / W, abs((b[0] + b[2]) / 2 / W - 0.5),
            (b[2] - b[0]) / W, h / med, h / max(1, top_h), len(t), len(t.split()),
            sum(ch.isdigit() for ch in t) / n, sum(ch.isupper() for ch in lt) / max(1, len(lt)), len(lt) / n,
            float(bool(COMP.search(t))), float(i == first_comp), float(bool(GENERIC.search(t))), float(bool(ADDR.search(t))),
            float(bool(REGNO.search(t))), float(bool(DATE.search(t))), float(bool(TIME.search(t))), float(bool(PHONE.search(t))),
            float(inside(b, kv_keys)), float(inside(b, kv_vals)),
            float(bool(ADDR.search(nxt))), float(bool(REGNO.search(nxt))), float(bool(COMP.search(nxt))),
            float(bool(GENERIC.search(prv))), float(bool(re.search(r"[一-鿿]", t))), len(cands)])
    return np.asarray(rows, dtype=np.float32)


ZIP = re.compile(r"(?<![A-Za-z])[A-Z]{2}\s*,?\s*\d{5}(?:-\d{4})?(?!\d)|(?<!\d)\d{5}(?!\d)|(?<!\d)\d{3}(?!\d)\s*[縣市]")


def addr_candidates(page: Dict[str, Any]) -> List[Dict[str, Any]]:
    """[Phase 20] 地址的候選：上面 60% 的 OCR 行（至少 3 個字元）。"""
    H = max(1, page.get("height") or 1)
    lines = [ln for ln in (page.get("lines") or []) if ln.get("box") and ln.get("text") and ln["box"][1] < 0.6 * H
             and len(re.sub(r"\s", "", ln["text"])) >= 3]
    return sorted(lines, key=lambda l: (l["box"][1], l["box"][0]))


def addr_features(page, cands, pairs=None, seller_idx: int = -1) -> np.ndarray:
    """店名的特徵 ＋ 地址專用：地址線索的個數、逗號數、郵遞區號 / 州、是否在店名行之後（幾行）。"""
    base = features(page, cands, pairs)
    extra = []
    for i, l in enumerate(cands):
        t = l["text"]
        extra.append([len(ADDR.findall(t)), t.count(","), float(bool(ZIP.search(t))),
                      float(seller_idx >= 0 and i > seller_idx), (i - seller_idx) if seller_idx >= 0 else -1.0])
    return np.hstack([base, np.asarray(extra, dtype=np.float32)]) if len(cands) else base


class AddrRanker:
    """[Phase 20] 地址：先找最像地址的一行，再往上下延伸相鄰、分數也夠高（≥ 最高分的一半）、間距 < 1.5 行高的行，合併成一段。"""
    def __init__(self, path: Path):
        with open(path, "rb") as fh:
            blob = pickle.load(fh)
        self.model, self.thr = blob["model"], blob.get("thr", 0.3)

    def pick(self, page, pairs=None, seller_line=None) -> Optional[Tuple[str, List[int], float]]:
        cands = addr_candidates(page)
        if not cands:
            return None
        si = next((i for i, l in enumerate(cands) if seller_line is not None and l["box"] == seller_line["box"]), -1)
        p = self.model.predict_proba(addr_features(page, cands, pairs, si))[:, 1]
        i = int(np.argmax(p))
        if p[i] < self.thr:
            return None
        hs = sorted(max(1, l["box"][3] - l["box"][1]) for l in cands)
        h = hs[len(hs) // 2]
        lo = hi = i
        while lo > 0 and p[lo - 1] >= 0.5 * p[i] and cands[lo]["box"][1] - cands[lo - 1]["box"][3] < 1.5 * h and lo - 1 != si:
            lo -= 1
        while hi + 1 < len(cands) and p[hi + 1] >= 0.5 * p[i] and cands[hi + 1]["box"][1] - cands[hi]["box"][3] < 1.5 * h:
            hi += 1
        text = " ".join(cands[k]["text"].strip() for k in range(lo, hi + 1))
        box = [min(cands[k]["box"][0] for k in range(lo, hi + 1)), cands[lo]["box"][1],
               max(cands[k]["box"][2] for k in range(lo, hi + 1)), cands[hi]["box"][3]]
        return text, box, float(p[i])


_A: Optional[AddrRanker] = None


def get_addr_ranker() -> Optional[AddrRanker]:
    global _A
    if _A is None:
        p = Path(__file__).parent / "data" / "addr_ranker.pkl"
        if p.exists():
            _A = AddrRanker(p)
    return _A


class SellerRanker:
    def __init__(self, path: Path):
        with open(path, "rb") as fh:
            blob = pickle.load(fh)
        self.model, self.thr = blob["model"], blob.get("thr", 0.3)

    def pick(self, page, pairs=None) -> Optional[Tuple[Dict[str, Any], float]]:
        cands = candidates(page)
        if not cands:
            return None
        p = self.model.predict_proba(features(page, cands, pairs))[:, 1]
        i = int(np.argmax(p))
        return (cands[i], float(p[i])) if p[i] >= self.thr else None


_R: Optional[SellerRanker] = None


def get_seller_ranker() -> Optional[SellerRanker]:
    global _R
    if _R is None:
        p = Path(__file__).parent / "data" / "seller_ranker.pkl"
        if p.exists():
            _R = SellerRanker(p)
    return _R


class LiltSellerRanker:
    """[Phase 20] LiLT ＋ XLM-R（MIT，nielsr/lilt-xlm-roberta-base）的 token 分類：候選行（同 candidates）的字 ＋ 行框 → 每個 token 是店名的機率
    → 每行取平均 → 最高的一行（沒有門檻，跟評估時相同）。訓練：phase20_results/lilt/lilt_seller.py（與 SellerRanker 相同的候選行、標註、訓練文件）。
    店名行：SROIE 56.1 → 57.5%、WildReceipt 72.0 → 76.5%、FATURA 98.6 → 100%（成對 +71 / −17，p = 5e-9）。
    需要 torch ＋ transformers（網頁的執行環境本來就有）與模型資料夾（權重存 fp16 約 0.57 GB，載入後轉 fp32 計算；在評測的 2,789 份上
    與 fp32 的選擇完全相同）。預設用 CPU（約 0.1–0.2 s / 頁，不和決策模型 / OCRia-1 搶 GPU 記憶體）；LILT_DEVICE=auto 有 GPU 就用 GPU。"""
    def __init__(self, path: Path):
        import torch
        from transformers import AutoTokenizer, LiltForTokenClassification
        self.T = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() and os.environ.get("LILT_DEVICE", "cpu") != "cpu" else "cpu")
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = LiltForTokenClassification.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                                                use_safetensors=True, dtype=torch.float32).to(self.dev).eval()

    def pick(self, page, pairs=None) -> Optional[Tuple[Dict[str, Any], float]]:
        cands = candidates(page)
        if not cands:
            return None
        W, H = max(1, page.get("width") or 1), max(1, page.get("height") or 1)
        words, wline, wbox = [], [], []
        for li, l in enumerate(cands):                   # 每個字用它所在行的框（0–1000）
            x0, y0, x1, y1 = (min(1000, max(0, int(round(v)))) for v in
                              (l["box"][0] * 1000 / W, l["box"][1] * 1000 / H, l["box"][2] * 1000 / W, l["box"][3] * 1000 / H))
            for w in l["text"].split():
                words.append(w); wline.append(li); wbox.append([x0, y0, max(x0, x1), max(y0, y1)])
        enc = self.tok(words, is_split_into_words=True, truncation=True, max_length=512)
        ids, wid = enc["input_ids"], enc.word_ids()
        line = np.array([wline[w] if w is not None else -1 for w in wid])
        bbox = [wbox[w] if w is not None else ([1000] * 4 if t == self.tok.sep_token_id else [0] * 4) for t, w in zip(ids, wid)]
        T = self.T
        with T.inference_mode():
            logits = self.model(input_ids=T.tensor([ids], device=self.dev), bbox=T.tensor([bbox], device=self.dev),
                                attention_mask=T.ones((1, len(ids)), dtype=T.long, device=self.dev)).logits
        p1 = T.softmax(logits.float(), -1)[0, :, 1].cpu().numpy()
        m = line >= 0                                    # 被截斷（> 512 token）的行沒有分數
        cnt = np.bincount(line[m], minlength=len(cands))
        tot = np.bincount(line[m], weights=p1[m], minlength=len(cands))
        s = np.full(len(cands), -np.inf)
        s[cnt > 0] = tot[cnt > 0] / cnt[cnt > 0]
        i = int(np.argmax(s))
        return (cands[i], float(s[i])) if np.isfinite(s[i]) else None


_L: Any = None


def lilt_dir() -> Path:
    """LiLT 模型資料夾：LILT_DIR 或 data/lilt_seller/。"""
    return Path(os.environ.get("LILT_DIR") or Path(__file__).parent / "data" / "lilt_seller")


def get_lilt_seller() -> Optional[LiltSellerRanker]:
    """模型資料夾：lilt_dir()；沒有資料夾或載入失敗 → None（呼叫端退回梯度提升樹）。只試一次。"""
    global _L
    if _L is None:
        p = lilt_dir()
        try:
            _L = LiltSellerRanker(p) if (p / "model.safetensors").exists() else False
        except Exception:                                # noqa: BLE001
            _L = False
    return _L or None


_LPICK: Dict[Any, Any] = {}


def lilt_pick(page) -> Any:
    """LiLT 的選行；同樣的候選行只算一次（E4 / E5 / E6 的固定欄位都用同一頁的 OCR 行 → LOW_MEM 放掉模型後，後面的階段不必重新載入）。
    沒有 LiLT（模型資料夾不在 / 載入失敗）→ False（呼叫端改用梯度提升樹）。"""
    key = (page.get("width"), page.get("height"), tuple((l["text"], tuple(l["box"])) for l in candidates(page)))
    if key not in _LPICK:
        rk = get_lilt_seller()
        if rk is None:
            return False
        if len(_LPICK) >= 256:
            _LPICK.clear()
        _LPICK[key] = rk.pick(page)
    return _LPICK[key]


def release_lilt():
    """[Phase 18 的 LOW_MEM] 載入決策模型之前放掉 LiLT（約 1.5 GB）；選過的行留在快取，下一份文件用到時再載入。"""
    global _L
    if _L:
        _L = None
        import gc
        gc.collect()
