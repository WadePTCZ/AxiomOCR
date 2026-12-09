"""國外單據的欄位角色排序器（Phase 15；非生成式 KIE）。

參考：ExTTNet（Akdoğan & Kurt 2024：OCR 文字 ＋ 工程特徵 ＋ 小型神經網路判斷每段文字的角色）、
Mifsud et al. 2025（學到的分類器 F1 0.956 → 加規則 0.98；單靠規則 0.55）。
做法：對每個欄位（總計、小計、稅、日期、店名、單號）的候選（管線已讀到的值）算特徵，用梯度提升樹打分，取最高分。
只在讀到的候選中「選擇」，不產生新字；模型在 CPU 上跑（GPU 版 PaddleOCR 的程序沒有 torch）。
訓練：phase15_results/train_ranker.py（SROIE / CORD / WildReceipt / FATURA 的訓練切分，與評測的樣本不重疊）。"""
import math
import pickle
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

KW = {
    "tot": re.compile(r"T[O0Q8]T[A4]L|AMOUNT\s*DUE|BALANCE\s*DUE|GRAND|NETT|PAYABLE|總\s*計|合\s*計|應\s*付", re.I),
    "sub": re.compile(r"SUB[\s_\-]*T[O0Q8]T[A4]L|NET\s*AMOUNT|EXCL|小\s*計|銷\s*售\s*額", re.I),
    "tax": re.compile(r"(?<![A-Z])(?:TAX|GST|VAT|SST|PPN|PB1|PAJAK)(?![A-Z])|稅", re.I),
    "pay": re.compile(r"CASH|CHANGE|TENDER|PAID|KEMBALI|TUNAI|CARD|VISA|MASTER|DEBIT|CREDIT|EDC|找|收\s*錢|現\s*金", re.I),
    "disc": re.compile(r"DISC|DISCOUNT|SAVING|PROMO|VOUCHER|POTONGAN|折", re.I),
    "qty": re.compile(r"QTY|QUANTITY|ITEMS?|PCS|數\s*量", re.I),
    "round": re.compile(r"ROUND", re.I),
    "svc": re.compile(r"SERVICE|SVC|CHARGE", re.I),
    "date": re.compile(r"DATE|TANGGAL|TGL|日\s*期", re.I),
    "due": re.compile(r"DUE|EXPIR|到\s*期", re.I),
    "no": re.compile(r"(?:INVOICE|RECEIPT|BILL|DOC(?:UMENT)?|ORDER|INV|REF)\s*(?:NO|NUMBER|#)|^\s*NO\b|#|號\s*碼|單\s*號", re.I),
    "phone": re.compile(r"TEL|PHONE|FAX|HP|電\s*話", re.I),
    "title": re.compile(r"INVOICE|RECEIPT|TAX|BILL|WELCOME|THANK|TABLE|CASHIER|SALES|COPY|ORIGINAL|MEMBER|SERVER|GUEST", re.I),
    "comp": re.compile(r"SDN\.?\s*BHD|BHD|LTD|LIMITED|INC|CORP|CO\.|LLC|ENTERPRISE|TRADING|STORE|MART|RESTAURANT|CAFE|"
                       r"公司|行|社|店", re.I),
}
KW_KEYS = list(KW)
SLOT_KINDS = {"total": "amount", "subtotal": "amount", "tax": "amount", "date": "date", "seller": "text", "doc_no": "code"}


def _yov(a, b):
    return max(0, min(a[3], b[3]) - max(a[1], b[1])) / max(1, min(a[3] - a[1], b[3] - b[1]))


def _ctx(res, box) -> Tuple[str, str, bool]:
    """(同列左邊的文字, 正上方最近一行, 是否為同列最右邊含數字的一段)。"""
    lines = res.get("lines") or []
    if not box:
        return "", "", True
    h = max(1, box[3] - box[1])
    row = [ln for ln in lines if _yov(ln["box"], box) >= 0.5]
    left = " ".join(ln["text"] or "" for ln in sorted((ln for ln in row if ln["box"][2] <= box[0] + 0.3 * h), key=lambda ln: ln["box"][0]))
    right_num = any(ln["box"][0] >= box[2] - 0.3 * h and re.search(r"\d", ln["text"] or "") for ln in row)
    above = [ln for ln in lines if ln["box"][3] <= box[1] + 0.3 * h and box[1] - ln["box"][3] <= 1.5 * h
             and min(ln["box"][2], box[2]) - max(ln["box"][0], box[0]) > 0.3 * min(box[2] - box[0], ln["box"][2] - ln["box"][0])]
    ab = (max(above, key=lambda ln: ln["box"][3])["text"] or "") if above else ""
    return left, ab, not right_num


def _txt_feats(t: str) -> List[float]:
    n = max(1, len(t))
    letters = re.findall(r"[A-Za-z]", t)
    return [len(t), sum(ch.isdigit() for ch in t) / n, len(letters) / n,
            sum(ch.isupper() for ch in letters) / max(1, len(letters)),
            float(bool(re.search(r"\d[.,]\d{2}(?!\d)", t))), float(bool(re.search(r"\d,\d{3}", t))),
            float(bool(re.search(r"\$|RM|RP|€|£|¥|USD|IDR|MYR", t, re.I))), float("%" in t), float(":" in t),
            float(bool(re.search(r"[一-鿿]", t)))]


def features(res: Dict[str, Any], cands: List[Dict[str, Any]], kind: str, items: List[Tuple[Any, Dict[str, Any]]],
             page: Dict[str, Any], rule: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """items = [(值, 候選)]；回傳每個候選的特徵向量（同一頁內的相對特徵也算進去）。
    rule = 規則對這個欄位的結果（{value, src, conf}）：把「規則選了這個候選」與規則信心當特徵（stacking：讓模型學什麼時候相信規則）。"""
    W, H = max(1, res.get("width") or 1), max(1, res.get("height") or 1)
    hs = sorted(c["box"][3] - c["box"][1] for c in cands if c["box"]) or [1]
    med = hs[len(hs) // 2]
    ys = sorted(c["box"][1] for _, c in items if c["box"])
    vals = [float(v) for v, _ in items] if kind == "amount" else []
    vmax = max(vals) if vals else 1.0
    rows = []
    for v, c in items:
        b = c["box"] or [0, 0, 0, 0]
        left, above, rightmost = _ctx(res, c["box"])
        f = [b[0] / W, b[1] / H, b[2] / W, b[3] / H, (b[0] + b[2]) / 2 / W, (b[1] + b[3]) / 2 / H,
             (b[3] - b[1]) / max(1, med), (b[2] - b[0]) / W, float(rightmost),
             (sum(1 for y in ys if y > b[1]) / max(1, len(ys))) if ys else 0.0,           # 下面還有幾個同類候選（相對）
             float(c["group"] == "line"), float(c["group"] in ("totals",)), float(c["group"] in ("header",)),
             float(c["group"] in ("table",)), float(c["group"] in ("stamp",))]
        f += _txt_feats(c["n"])
        for src in (c["n"], left, above):
            f += [float(bool(KW[k].search(src or ""))) for k in KW_KEYS]
        if kind == "amount":
            x = float(v)
            f += [math.log10(x + 1), x / max(vmax, 1e-9), float(x == vmax),
                  sum(1 for y in vals if y > x) / max(1, len(vals)), sum(1 for y in vals if abs(y - x) < 1e-9),
                  float(x != int(x))]
            f += list(page["triple"].get(id(c), (0.0, 0.0, 0.0)))
        elif kind == "date":
            f += [float(bool(re.search(r"[A-Za-z]{3}", c["n"]))), float(bool(re.search(r"\d{4}", c["n"]))),
                  float(bool(re.search(r"\d{1,2}:\d{2}", c["n"])))]
        elif kind == "text":
            f += [float(bool(KW["comp"].search(c["n"]))), float(bool(KW["title"].search(c["n"]))),
                  sum(1 for y in ys if y < b[1]) / max(1, len(ys)) if ys else 0.0, float(bool(re.search(r"\d{3,}", c["n"])))]
        elif kind == "code":
            tok = re.findall(r"[A-Za-z0-9\-/]{4,}", c["n"])
            f += [float(bool(tok)), max((len(t) for t in tok), default=0), float(bool(re.search(r"[A-Za-z]", c["n"]))),
                  float(bool(re.search(r"\d{3,}", c["n"])))]
        is_rule = 0.0
        if rule and rule.get("value") is not None:
            if rule.get("src") and rule["src"] == c.get("src"):
                is_rule = 1.0
            elif kind in ("amount", "date") and str(rule["value"]) == str(v):
                is_rule = 1.0
        f += [float(bool(rule and rule.get("value") is not None)), is_rule, is_rule * float((rule or {}).get("conf") or 0.0)]
        rows.append(f)
    return np.asarray(rows, dtype=np.float32)


def triples(amts: List[Tuple[Any, Dict[str, Any]]]) -> Dict[int, Tuple[float, float, float]]:
    """每個金額候選是否能當 a + b = c 的 a / b / c（b / a ∈ [1%, 30%]，含稅價 b ≈ c·r/(1+r) 也算 c）。"""
    out: Dict[int, List[float]] = {}
    vals = [(Decimal(str(v)), c) for v, c in amts]
    for va, ca in vals:
        for vb, cb in vals:
            if cb is ca or not (Decimal("0.01") * va <= vb <= Decimal("0.3") * va):
                continue
            for vc, cc in vals:
                if cc is ca or cc is cb or abs(vc - (va + vb)) > Decimal("0.011"):
                    continue
                for c, k in ((ca, 0), (cb, 1), (cc, 2)):
                    out.setdefault(id(c), [0.0, 0.0, 0.0])[k] = 1.0
        for r in (Decimal("0.06"), Decimal("0.1"), Decimal("0.11"), Decimal("0.12"), Decimal("0.07"), Decimal("0.05")):
            for vb, cb in vals:                                   # 含稅價：b ≈ a × r / (1 + r)
                if cb is not ca and abs(vb - va * r / (1 + r)) <= Decimal("1.01"):
                    out.setdefault(id(ca), [0.0, 0.0, 0.0])[2] = 1.0
                    out.setdefault(id(cb), [0.0, 0.0, 0.0])[1] = 1.0
    return {k: tuple(v) for k, v in out.items()}


def candidates(res, cands, kind, numbers_fn, parse_date_fn):
    """各類欄位的候選：[(值, 候選)]。"""
    H = max(1, res.get("height") or 1)
    if kind == "amount":
        return [(v, c) for v, c, l in numbers_fn(res, cands) if "words" not in l]
    if kind == "date":
        out = []
        for c in cands:
            if len(c["n"]) > 40 or c["kb_derived"]:
                continue
            p = parse_date_fn(c["n"], "DMY") or parse_date_fn(c["n"], "MDY")
            if p:
                out.append((p[0], c))
        return out
    if kind == "text":
        return [(c["text"], c) for c in cands if c["box"] and c["box"][1] < 0.45 * H and not c["kb_derived"]
                and len(re.findall(r"[A-Za-z一-鿿]", c["n"])) >= 3 and len(c["n"]) <= 60]
    if kind == "code":
        return [(c["text"], c) for c in cands if not c["kb_derived"] and len(c["n"]) <= 40
                and re.search(r"[A-Za-z0-9]*\d{3,}[A-Za-z0-9\-/]*", c["n"]) and not parse_date_fn(c["n"], "DMY")]
    return []


class Ranker:
    def __init__(self, path: Path):
        with open(path, "rb") as fh:
            blob = pickle.load(fh)
        self.models, self.thr = blob["models"], blob.get("thr", {})

    def predict(self, res, cands, numbers_fn, parse_date_fn, rules=None) -> Dict[str, Tuple[Any, Dict[str, Any], float]]:
        out = {}
        amts = candidates(res, cands, "amount", numbers_fn, parse_date_fn)
        page = {"triple": triples(amts)}
        for slot, model in self.models.items():
            kind = SLOT_KINDS[slot]
            items = amts if kind == "amount" else candidates(res, cands, kind, numbers_fn, parse_date_fn)
            if not items:
                continue
            X = features(res, cands, kind, items, page, (rules or {}).get(slot))
            p = model.predict_proba(X)[:, 1]
            i = int(np.argmax(p))
            if p[i] >= self.thr.get(slot, 0.5):
                out[slot] = (items[i][0], items[i][1], float(p[i]))
        return out


_R: Optional[Ranker] = None


def get_ranker() -> Optional[Ranker]:
    global _R
    if _R is None:
        p = Path(__file__).parent / "data" / "kie_ranker.pkl"
        if p.exists():
            _R = Ranker(p)
    return _R
