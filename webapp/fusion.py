"""E6 雙讀者融合：PaddleOCR 管線（E1–E5，有框、有約束）＋ 文件解析 VLM（OCRia-1）的逐欄位重讀與整頁轉錄。
借鏡 OCRia-nano-1 的「多讀者一致性」：讀者 A = PaddleOCR（E4 / E5）、讀者 B = OCRia-1 裁切重讀、
裁判 C = OCRia-1 整頁轉錄（有上下文、與 B 不同視角）。
  1) 一致（含 B 把字序讀反、或簡繁 / 日文字形不同）→ 採用，高信心；
  2) A 的值有約束支持（收銀機算術、大寫 = 總計推導、合計檢查成立）→ 保留 A；
  3) 數值 / 代碼 / 統編 / 日期碼 → 保留 A（E4 已用算術與檢查碼求解），只有 B 格式 / 樣式合格而 A 不合格時才換；
  4) 文字 → 看 C 支持哪一個（相似度差 ≥ 0.15）；C 分不出來 → 信心高的那個。
整頁轉錄補漏：融合結果裡找不到、或只缺字（我們的字是它的子序列，例如字距很大的標題「統 一 發 票」漏了「一」）的段落
→ 補成「VLM 補抓」欄位，不漏抓。"""
import re
import time
import unicodedata
from typing import List, Optional, Tuple

import numpy as np

from trad import to_trad

NUMERIC = ("int", "money", "taxid", "date", "code")
DESC = re.compile(r"\b(?:[a-z]{3,})\b")                       # 小寫英文字 = 模型在描述圖片，不是轉錄
IMG_REF = re.compile(r"!\[(\w+):\s*([^\]]*)\]")
PUNCT = re.compile(r"[\s()\[\]{}「」『』【】、，,。．.:：;；!！?？※*＊\"'`·•_|（）\\]")
JP2TW = str.maketrans("産収営総売経検広図価単発証鉄銭駅関戸",       # OCRia 偶爾輸出日文字形
                      "產收營總賣經檢廣圖價單發證鐵錢驛關戶")
MONEY_DOT = re.compile(r"^(\$?\s*)([1-9]\d{0,2}(?:\.\d{3})+)$")
ROC_NOW = time.localtime().tm_year - 1911                 # 民國年（今年）
DATE_PAT = re.compile(r"(?<!\d)(\d{2,4})\s*[-./年]\s*(\d{1,2})\s*[-./月]\s*(\d{1,2})(?!\d)")


def date_plausible(s: Optional[str]) -> bool:
    """文字裡的日期（民國 YYY-MM-DD / YYY年MM月DD日、西元 YYYY/MM/DD）是否合理：月 1–12、日 1–31、
    民國年 ≤ 今年、西元 1990 至今年 + 1。沒有日期樣式 → True（不處理）。"""
    m = DATE_PAT.search(s or "")
    if not m:
        return True
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    ok_y = (1990 <= y <= ROC_NOW + 1912) if y >= 1000 else (1 <= y <= ROC_NOW)
    return ok_y and 1 <= mo <= 12 and 1 <= d <= 31


def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "")


def to_tw(s: str) -> str:
    """VLM 讀值 → 繁體：OpenCC 簡→繁（trad.py）＋ 日文字形。"""
    return to_trad(s or "").translate(JP2TW)


def key_text(s: str) -> str:
    """比對用：全形→半形、臺→台、去空白與標點、大寫。"""
    return PUNCT.sub("", nfkc(s).replace("臺", "台").replace("○", "〇").upper())


def fix_text_money(s: Optional[str]) -> Optional[str]:
    """文字欄位裡的金額「$8.000」：新台幣沒有 3 位小數 → 點是千分位（逗號被讀成點）→「$8,000」。"""
    if not s:
        return s
    m = MONEY_DOT.match(s.strip())
    return m.group(1) + m.group(2).replace(".", ",") if m else s


def clean_vlm(md: str) -> str:
    """OCRia 的 markdown → 單行純文字（繁體）。表格儲存格以空白相連；![seal: 文字] 保留文字；描述圖片的英文句子丟掉。"""
    m = re.search(r"```markdown\n(.*?)(?:\n```|$)", md or "", re.S)
    md = m.group(1) if m else (md or "")
    md = re.sub(r"<t[dh][^>]*>", " ", md)
    md = re.sub(r"<[^>]+>", " ", md)                          # 其餘 HTML 標籤（table / tr / mark / u / page_header…）
    out = []
    for line in md.splitlines():
        def img(mm):
            body = mm.group(2)
            return "" if DESC.search(body) else body          # 「red Chinese seal stamp」→ 丟；「一鳳行有限公司 統一發票專用章」→ 留
        line = IMG_REF.sub(img, line)
        line = re.sub(r"~~\s*(.*?)\s*~~|\*\*(.*?)\*\*", lambda mm: mm.group(1) or mm.group(2) or "", line)
        line = re.sub(r"^\s*(#+|>|\\\*|\*|-)\s+", "", line).replace("[___]", "").replace("\\*", "*")
        line = re.sub(r"\[(illegible|unclear|\?+)\]", "", line, flags=re.I)        # 模型標註「看不清楚」
        if len(DESC.findall(line)) >= 2:                      # 整行是英文描述
            continue
        if line.strip():
            out.append(line.strip())
    return to_tw(re.sub(r"\s+", " ", " ".join(out)).strip())


def md_units(md: str) -> List[str]:
    """整頁轉錄的 markdown → 段落單元：HTML 表格拆成儲存格，其餘逐行（與 clean_vlm 同一套清理）。"""
    m = re.search(r"```markdown\n(.*?)(?:\n```|$)", md or "", re.S)
    md = m.group(1) if m else (md or "")
    units = []
    for tb in re.findall(r"<table\b.*?</table>", md, flags=re.S | re.I):
        for cell in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tb, flags=re.S | re.I):
            t = clean_vlm(cell)
            if t:
                units.append(t)
    for line in re.sub(r"<table\b.*?</table>", "\n", md, flags=re.S | re.I).splitlines():
        t = clean_vlm(line)
        if t:
            units.append(t)
    return units


def sellers_dist(p: str, t: str) -> int:
    """p 對 t 的任一子字串的最小編輯距離（Sellers，numpy 向量化）。"""
    m, n = len(p), len(t)
    if n == 0:
        return m
    tt = np.frombuffer(t.encode("utf-32-le"), dtype=np.uint32)
    prev = np.zeros(n + 1, dtype=np.int32)
    ar = np.arange(n + 1, dtype=np.int32)
    for ch in p:
        cost = (tt != ord(ch)).astype(np.int32)
        x = np.empty(n + 1, dtype=np.int32)
        x[0] = prev[0] + 1
        x[1:] = np.minimum(prev[1:] + 1, prev[:-1] + cost)
        prev = np.minimum.accumulate(x - ar) + ar
    return int(prev.min())


CJK = re.compile(r"[㐀-鿿]")


def page_agrees(ours: Optional[str], p_ours: float, units: List[str]) -> bool:
    """效率：我們的讀值很有把握（≥ 0.9）而且一字不差出現在 OCRia-1 的整頁轉錄裡（≥ 3 字）→ 兩個獨立讀者已經一致，
    這個欄位不必再裁切重讀（印刷的標籤、說明、清楚的數字多半如此）。
    但出現的位置前後緊貼著別的中文字時不算（「大路39巷6號」在「台北市內大路39巷6號」裡 = 我們的框切掉了字）。"""
    k = key_text(ours or "")
    if p_ours < 0.9 or len(k) < 3:
        return False
    return any(_occurs_whole(k, u) for u in units)


def _occurs_whole(k: str, u: str) -> bool:
    """k（正規化後）出現在 u 裡、而且在原文中前後不是緊貼的中文字（空白、標點、英數字都算邊界）。"""
    idx = [i for i, ch in enumerate(u) if key_text(ch)]      # 正規化後每個字對應的原字位置
    norm = "".join(key_text(u[i]) for i in idx)
    if len(norm) != len(idx):
        return k in norm
    p = norm.find(k)
    while p >= 0:
        a, b = idx[p], idx[p + len(k) - 1]
        left, right = (u[a - 1] if a > 0 else ""), (u[b + 1] if b + 1 < len(u) else "")
        if not (CJK.match(left or "a") and CJK.match(k[0])) and not (CJK.match(right or "a") and CJK.match(k[-1])):
            return True
        p = norm.find(k, p + 1)
    return False


def support(x: Optional[str], ref: str) -> float:
    """x 在參考文字（整頁轉錄）裡的近似出現程度：1 − 編輯距離 / 長度。"""
    k = key_text(x or "")
    if len(k) < 2 or not ref:
        return 0.0
    return max(0.0, 1 - sellers_dist(k, ref) / len(k))


def strip_neighbors(c: str, own: str, others: List[str]) -> str:
    """VLM 的裁切讀值多帶到鄰近欄位（裁切邊界）→ 去掉完整出現在讀值裡、又不屬於本欄位的其他欄位文字（≥ 3 字；
    以正規化後的字比對，冒號全半形、空白不同也算）。"""
    ko = key_text(own)
    for o in sorted(others, key=lambda s: len(key_text(s)), reverse=True):
        k = key_text(o)
        if len(k) < 3 or k in ko:
            continue
        idx = [i for i, ch in enumerate(c) if key_text(ch)]  # 正規化後每個字對應的原字位置
        norm = "".join(key_text(c[i]) for i in idx)
        p = norm.find(k)
        if p >= 0 and len(norm) == len(idx):
            c = c[:idx[p]] + " " + c[idx[p + len(k) - 1] + 1:]
    return re.sub(r"\s+", " ", c).strip()


def shape_ok(key: str, ftype: str, c: Optional[str]) -> bool:
    """只看長度 / 樣式（不看檢查碼）：統編 8 碼、發票號碼 2 英文字 + 8 碼、日期 8 碼、金額 / 數量是數字。"""
    if not c:
        return False
    if ftype == "taxid":
        return re.fullmatch(r"\d{8}", c) is not None
    if key.startswith("invoice_no"):
        return re.fullmatch(r"[A-Z]{2}-?\d{8}", c) is not None
    if ftype == "date":
        return re.fullmatch(r"\d{8}", c) is not None
    if ftype in ("int", "money"):
        return re.fullmatch(r"\d+(\.\d+)?", c) is not None
    return bool(c)


def _reversed_match(o: str, c: str) -> bool:
    """VLM 把字序讀反（「銀貨兩訖」→「乾兩貨銀」、「總計新臺幣」→「幣臺新計總」）：反過來比原本像得多。"""
    ko, kc = key_text(o), key_text(c)
    if len(ko) < 2 or len(kc) < 2:
        return False
    fwd = 1 - sellers_dist(ko, kc) / len(ko) if len(kc) >= len(ko) else 1 - sellers_dist(kc, ko) / len(kc)
    rev = 1 - sellers_dist(ko, kc[::-1]) / len(ko) if len(kc) >= len(ko) else 1 - sellers_dist(kc[::-1], ko) / len(kc)
    return rev >= 0.6 and rev >= fwd + 0.3


CONFUSE = {"S": "5", "O": "0", "D": "0", "I": "1", "L": "1", "B": "8", "Z": "2", "G": "6", "Q": "0", "T": "7"}


def _digit_context(o: str, c: str) -> Optional[str]:
    """數字為主的文字（電話＋統編、金額）：兩個讀值長度相同、只差在一邊是數字、另一邊是長得像的英文字（5↔S、0↔O…）
    → 數字那邊比較可信，回傳它；否則 None。"""
    ko, kc = key_text(o), key_text(c)
    if len(ko) != len(kc) or sum(ch.isdigit() for ch in ko) < 0.5 * len(ko):
        return None
    diff = [(a, b) for a, b in zip(ko, kc) if a != b]
    if not diff:
        return None
    if all(a.isdigit() and CONFUSE.get(b) == a for a, b in diff):
        return o
    if all(b.isdigit() and CONFUSE.get(a) == b for a, b in diff):
        return c
    return None


def decide(ftype: str, key: str, ours: Optional[str], vlm: str, p_ours: float, p_vlm: float, flags: dict,
           page_ref: str, canon, fmt_ok) -> Tuple[Optional[str], str]:
    """回傳 (融合值, 依據)。依據代碼見網頁 WHY 對照表。"""
    if not vlm:
        return ours, "ours_only"
    if ours and key_text(ours) == key_text(vlm):
        return ours, "agree"
    if ours and _reversed_match(ours, vlm):
        return ours, "agree_rev"
    if flags.get("receipt") or flags.get("derived") or flags.get("doc_ok") is True or flags.get("date_fix"):
        return ours, "ours_constraint"                       # 有約束支持（算術 / 合計 / 大寫 = 總計 / 日期合理性）
    if ours and date_plausible(ours) and not date_plausible(vlm):
        return ours, "ours_constraint"                       # VLM 讀出不合理的日期（民國 188 年）
    if ours:
        dc = _digit_context(ours, vlm)
        if dc is not None:
            return dc, "ours_digit" if dc == ours else "vlm_digit"
        ko, kc = key_text(ours), key_text(vlm)
        if ftype == "text" and len(ko) >= 2 and ko in kc and len(kc) - len(ko) <= 2:
            return vlm, "vlm_complete"                      # 我們的框切掉了字（「大路39巷6號」→「師大路39巷6號」）
    if ftype in NUMERIC:
        co, cv = canon(ftype, ours), canon(ftype, vlm)
        if co is not None and co == cv:
            return ours, "agree"
        oko, okv = fmt_ok(key, ftype, co), fmt_ok(key, ftype, cv)
        if okv and not oko:
            return vlm, "vlm_fmt"
        if not oko and not okv and shape_ok(key, ftype, cv) and not shape_ok(key, ftype, co):
            return vlm, "vlm_shape"                           # 都不過檢查碼（單據本身寫錯）時，至少長度 / 樣式對的那個
        return ours, "ours"
    s_o, s_v = support(ours, page_ref), support(vlm, page_ref)
    if s_v - s_o >= 0.15:
        return vlm, "vlm_page"
    if s_o - s_v >= 0.15:
        return ours, "ours_page"
    if ours and len(key_text(vlm)) > 2 * len(key_text(ours)) + 4:
        return ours, "ours_len"                               # 讀值比欄位框裡的內容多很多 → 多半讀到框外
    return (vlm, "vlm_conf") if p_vlm > p_ours else (ours, "ours_conf")


def two_reader_conf(why: str, p_a: Optional[float], p_b: Optional[float]) -> Optional[float]:
    """兩個獨立讀者的信心合成（假設兩者不一致時恰有一個是對的）：
    一致：1 − (1 − pA)(1 − pB)；採 A：pA(1 − pB) / [pA(1 − pB) + pB(1 − pA)]（採 B 對稱）；只有一方：該方的信心。
    有約束支持（ours_constraint）：A 的信心（約束已在 A 裡算過）。"""
    if p_a is None and p_b is None:
        return None
    if why in ("agree", "agree_rev", "agree_page") and p_a is not None and p_b is not None:
        return 1 - (1 - p_a) * (1 - p_b)
    if why in ("ours_only", "ours_constraint", "ours_digit") or p_b is None:
        return p_a
    if p_a is None:
        return p_b
    a, b = (p_a, p_b) if why.startswith("ours") else (p_b, p_a)
    den = a * (1 - b) + b * (1 - a)
    return a * (1 - b) / den if den > 0 else 0.5


def gap_units(page_units: List[str], final_values: List[str], thr: float = 0.6,
              label_vocab: Optional[List[str]] = None) -> List[str]:
    """整頁轉錄中要補的段落：
    (a) 融合結果裡找不到（近似子字串相似度 < thr）；
    (b) 找得到但缺字——融合結果裡最像的那段是它的子序列（字距很大的標題漏了「一」；只用於含中文的段落）；
    (c) 出現次數比融合結果多（並排兩聯的第二聯：同一個發票號碼頁面上有 2 次、我們只讀到 1 次）；
    (d) 長段落整體算找得到、但裡面有一段（以空白分開、≥ 3 字）找不到（印章環狀店名夾在一長串印章文字裡）。
    label_vocab：版面分析認得的標籤 / 表頭關鍵字（「日期」「料號 Part No.」「Subtotal Amount」）——它們已經是欄位名稱，
    比對前先從段落裡拿掉，否則每個標籤都會被當成漏抓。"""
    joined = "".join(key_text(v) for v in final_values if v)
    joined_sep = "|" + "|".join(key_text(v) for v in final_values if v) + "|"
    vocab = sorted({key_text(w) for w in (label_vocab or []) if len(key_text(w)) >= 2}, key=len, reverse=True)
    out, seen, num_seen = [], {}, {}
    for u in page_units:
        ku = key_text(u)
        for w in vocab:                                       # 拿掉標籤文字，只比對內容
            ku = ku.replace(w, "")
        if len(ku) < 2:
            continue
        seen[ku] = seen.get(ku, 0) + 1
        if re.fullmatch(r"\$?\d{3,}", ku):                    # 純數字（金額「6780」「6780.0」「$8,000」）：次數要對得上
            v = re.sub(r"\.0+$", "", re.sub(r"[^\d.]", "", nfkc(u).replace(",", "")))   # 「6780.0」→「6780」
            v = v.replace(".", "")                            # 與 key_text 相同的正規化（「243.81」→「24381」）
            num_seen[v] = num_seen.get(v, 0) + 1
            if v and len(re.findall(rf"(?<!\d){re.escape(v)}(?!\d)", joined_sep)) < num_seen[v]:
                out.append(u)                                 # (c) 數字：頁面上出現的次數比我們多
            continue
        runs = re.findall(r"\d{6,}", ku)
        if ku not in joined and runs and sum(map(len, runs)) >= 0.6 * len(ku):
            if any(not re.search(rf"(?<!\d){r}(?!\d)", joined_sep) for r in runs):
                out.append(u)                                 # 長數字（統編、電話）要一字不差才算有
            continue
        if ku in joined:
            if len(ku) >= 6 and joined.count(ku) < seen[ku]:
                out.append(u)                                 # (c)
            continue
        probe = ku[:60]
        sim = 1 - sellers_dist(probe, joined) / len(probe)
        if sim < thr:
            out.append(u)                                     # (a)
        elif len(probe) <= 20 and CJK.search(probe) and _missing_only(probe, joined):
            out.append(u)                                     # (b)
        elif len(ku) > 12:
            for chunk in u.split():                           # (d)
                kc = key_text(chunk)
                if len(kc) >= 3 and kc not in joined and 1 - sellers_dist(kc, joined) / len(kc) < thr:
                    out.append(chunk)
    return out


def _missing_only(k: str, joined: str) -> bool:
    """joined 裡有一段是 k 的真子序列、只缺 1–2 字（沒有錯字）→ k 是「補完」版本。"""
    for span in range(len(k) - 2, len(k)):
        if span < 2:
            continue
        for i in range(0, len(joined) - span + 1):
            seg = joined[i:i + span]
            if seg[0] == k[0] or seg[-1] == k[-1]:            # 至少一端對齊（缺的字可能在頭或尾）
                it = iter(k)
                if all(ch in it for ch in seg):
                    return True
    return False
