"""[Phase 17] 知識層優先的決策模型（E5，Phase 17 版）：E4 → 知識層（E4K）→ 決策模型只處理剩下的歧義。
與 Phase 11 版 E5（E4 → 決策模型 → 知識層，ocr_core.decider_stage）的差別：
  1. 有獨立證據的值不問決策模型：知識層定的值（K1–K9）、算術成立（數量 × 單價 = 金額、Σ、稅 5%、總計、收據算術）、算術推導值；
  2. 決策模型選了別的候選，要「有把握」才換：機率 ≥ 0.5，而且比目前的值高 ≥ 0.2，或與整頁 OCR（E1，另一個讀者）的讀值相同；
  3. 換了不能破壞已驗證的內容：目前的值裡檢查碼正確的 8 碼統編、合理的日期要保留；≥ 4 位數字串（電話、單號）裡的數字不能換成英文字母。
設計依據（只看師大 10 張，定案後才跑其他資料集）：Phase 11 版 E5 在師大改了 30 個欄位（phase17_results/diff_e4_e5.py）——
  與 E1 一致的改動多半是對的（須清楚、繳納、國稅局、柏林）；錯的兩種：把檢查碼正確的統編 53125182 選成 S3125182、
  把算術推導（總計對得上）的稅額 450 以 p_yes = 0.44 推翻成 7；機率 0.4–0.5 的改動（82 → 02、得 → 博）像擲硬幣。
v2（看過 SROIE 後的唯一修正）：「整個值的數字變少、英文字母變多就不換」改成「只擋 ≥ 4 位數字串裡的數字換成英文字母」
  （對齊兩個字串逐段比）——v1 擋掉了對的 BAKER1ES → BAKERIES；
  師大 / 增值税发票 / CORD / SROIE 當開發集，修正後才跑 WildReceipt / FATURA（沒看過的測試集）。
決策模型只在既有候選中選（E3 的前 3 名 ＋ E1），不產生候選以外的字（與 Phase 11 版相同）。"""
import difflib
import re
from typing import Any, Callable, Dict, List, Optional

from ocr_core import fmt_ok, taxid_valid, decider_crop
from fusion import key_text, date_plausible, DATE_PAT

TAU, MARGIN = 0.5, 0.2
TID8 = re.compile(r"(?<!\d)\d{8}(?!\d)")
DIGITS4 = re.compile(r"\d{4,}")


def _protected(f, base) -> Optional[str]:
    """有獨立證據 → 不問決策模型（回傳理由）。"""
    fl = (f.get("flags") or {}).get(base) or {}
    if fl.get("kb"):
        return "知識層"
    if fl.get("row_ok") or fl.get("doc_ok") or fl.get("receipt"):
        return "算術成立"
    if fl.get("derived"):
        return "算術推導"
    return None


def _close(f) -> bool:
    """與 Phase 11 版相同的「有接近的第二名」：格式合格的候選 ≥ 2 個，第二名證據 ≥ 第一名的一半。"""
    ok = [e for c, e, _ in f.get("ev") or [] if fmt_ok(f["key"], f["type"], c)]
    return len(ok) >= 2 and ok[1] >= 0.5 * ok[0]


def _disp(f, c, shown):
    if f["type"] in ("int", "money") and re.fullmatch(r"\d+", c or ""):
        return f"{int(c):,}"
    return shown or c


def _breaks(cur: str, alt: str) -> Optional[str]:
    """換成 alt 會不會破壞 cur 裡已驗證的內容（回傳理由）。"""
    cur, alt = cur or "", alt or ""
    sq = lambda s: re.sub(r"\s", "", s)
    for t in TID8.findall(sq(cur)):
        if taxid_valid(t) and t not in sq(alt):
            return f"統編 {t} 檢查碼正確"
    if DATE_PAT.search(cur) and date_plausible(cur) and not (DATE_PAT.search(alt) and date_plausible(alt)):
        return "日期合理"
    # v2（看過 SROIE 後修正）：只擋「≥ 4 位數字串裡的數字換成英文字母」（統編 53125182 → S3125182）；
    # 字中間單獨的數字（BAKER1ES → BAKERIES）與數字之間的修正（53125187 → 53125182）都可以換
    a, b = sq(cur), sq(alt)
    runs = [m.span() for m in DIGITS4.finditer(a)]
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "replace" and any(s <= i1 and i2 <= e for s, e in runs) and any(ch.isascii() and ch.isalpha() for ch in b[j1:j2]):
            return f"數字串 {a[i1:i2]} → {b[j1:j2]}（數字換成英文字母）"
    return None


def decide_after_kb(res: Dict[str, Any], img, decider, base: str = "E4", out: str = "E5",
                    progress: Optional[Callable[[str], None]] = None) -> List[Dict[str, Any]]:
    """把 out 系統設成 base（E4K）的值 ＋ 決策模型有把握的改動（就地寫入 res）。回傳每個問過決策模型的欄位紀錄。"""
    fields = res["fields"]
    for f in fields:                                     # 先全部沿用 E4K（值、旗標、知識層紀錄）
        f["values"][out], f["canon"][out] = f["values"].get(base), f["canon"].get(base)
        fl = (f.get("flags") or {}).get(base)
        f.setdefault("flags", {})[out] = dict(fl) if fl else fl
        for k in ("kb_info", "kb_conf"):
            if (f.get(k) or {}).get(base) is not None:
                f[k][out] = f[k][base]
        f["decider"] = None
    todo = [f for f in fields if not (f.get("geometric") or f.get("kb_derived") or f.get("group") == "vlm" or not f.get("roi"))
            and f["values"].get(base) is not None and ((f.get("flags") or {}).get(base) or {}).get("ambiguous")
            and _close(f) and _protected(f, base) is None]
    log = []
    for n, f in enumerate(todo):
        if progress:
            progress(f"E5 決策模型（知識層之後）：選擇題 {n + 1}/{len(todo)}")
        v = f["canon"].get(base)
        ev = [(c, s) for c, _, s in f.get("ev") or [] if fmt_ok(f["key"], f["type"], c)]
        opts = [(v, f["values"][base])] + [(c, s) for c, s in ev if c != v][:2]
        e1 = f.get("e1") or ""
        if f["type"] == "text" and e1 and all(key_text(e1) != key_text(c) for c, _ in opts):
            opts = opts[:2] + [(e1, e1)]                 # 整頁 OCR（另一個讀者）的讀值也當選項
        shown = [_disp(f, c, s) for c, s in opts]
        probs, first, mass = decider.choose(decider_crop(img, f["roi"]), f["key"], f["type"], shown)
        probs = [float(p) for p in probs]
        j = max(range(len(opts)), key=lambda i: probs[i])
        rec = {"kind": "choice", "mode": "after_kb", "options": shown, "values": [c for c, _ in opts], "probs": probs,
               "first": [float(x) for x in first], "mass": float(mass), "accepted": False}
        if j != 0:
            agree_e1 = bool(e1) and key_text(shown[j]) == key_text(e1)
            why = None
            if probs[j] < TAU:
                why = f"機率 {probs[j]:.2f} < {TAU}"
            elif probs[j] - probs[0] < MARGIN and not agree_e1:
                why = f"只比目前的值高 {probs[j] - probs[0]:.2f}（< {MARGIN}），也不是整頁 OCR 的讀值"
            else:
                why = _breaks(shown[0], shown[j])
            if why is None:
                c = opts[j][0]
                f["values"][out], f["canon"][out] = shown[j], c
                f["flags"][out] = {"fmt_ok": fmt_ok(f["key"], f["type"], c), "decider": True}
                for k in ("kb_info", "kb_conf"):
                    (f.get(k) or {}).pop(out, None)
                rec.update(accepted=True, why="與整頁 OCR 一致" if agree_e1 else "機率高")
            else:
                rec["why"] = "不換：" + why
        f["decider"] = rec
        log.append({"id": f["id"], "key": f["key"], **rec})
    return log
