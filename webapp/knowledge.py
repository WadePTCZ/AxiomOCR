"""E4 的領域知識層（Phase 12；零 VLM、零 LLM）。在組好的結果（_assemble 的輸出）上執行，只做兩種事：
  (1) 在既有的 OCR 候選中「選擇」：整頁 OCR（E1）、各 TTA 軌的原始讀值、CTC N-best —— 由文法、算術或登記資料決定；
  (2) 由約束或查表「推導」：大寫 = 總計、統編 → 財政部營業登記名稱、已知買受人；推導值一律標記來源。
不會出現「候選以外、又不是由規則推導」的字 → 沒有生成式模型自由產生字的問題。

規則（依序執行，每一條都對應台灣發票的制度或格式，不針對特定單據）：
  K7 「統一編號」標籤後面的數字：手寫的 ( l | O 依字形換成 1 1 1 0（標籤決定型別，不靠檢查碼）
  K4 統編 → 財政部「全國營業（稅籍）登記資料」（data/registry.sqlite）：
       8 碼窗口通過檢查碼、登記資料裡有、附近有「統一編號」字樣（或欄位本身是統編）才採用
       → 賣方名稱：候選與登記名稱只差 ≤ 20% 字 → 改成登記名稱；沒有相近的欄位 → 加一個「登記名稱」欄
       → 賣方地址：在地址欄的候選中選與登記地址最一致的（只選擇，不改寫：登記地址是現況，可能已搬遷）
  K5 已知買受人（data/known_parties.json）：讀值與已知名稱相近（涵蓋 ≥ 50%、精確 ≥ 75%）→ 校正；
       頁面上有已知統編、卻沒有買受人名稱 → 推導
  K1 固定字詞：發票標題（發票(二聯式) → 統一發票(二聯式)）、聯別（統一發票使用辦法：三聯式第二聯 = 扣抵聯）
  K2 日期 / 期別文法：候選中挑完整（年月日）且合理的民國 / 西元日期；兩位數年份少了開頭的 1（00 年 → 100 年）；
       國字期別「〇〇年」→「一〇〇年」；「中民 / 中華民間」→「中華民國」
  K3 標籤無關的算術：銷售額 a、稅額 b = round(0.05 a)、總計 c = a + b（三個不同欄位）；明細金額合計 / 含稅合計 /
       標籤總計（總價、合計…）→ 數字欄位的候選中有符合的就選它
  K6 大寫 = 總計：大寫欄讀不出來而頁面總計已知 → 推導；沒有大寫欄、但頁面上有「大寫」字樣 → 加推導欄位
信心度（kb_conf，經驗值，沒有校準；網頁右上角顯示）：寫在各規則裡。"""
import json
import math
import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fusion import key_text, fix_text_money, ROC_NOW
from ocr_core import taxid_valid, cn_amount, parse_cn_amount, round_half_up, canon, CN_NUM

DATA = Path(__file__).parent / "data"
DIGIT_SHAPE = str.maketrans({"(": "1", ")": "1", "|": "1", "l": "1", "I": "1", "[": "1", "]": "1",
                             "O": "0", "o": "0", "D": "0", "Q": "0", "S": "5", "B": "8", "Z": "2"})
TID_LABEL = re.compile(r"統\s*一?\s*編|統\s*編|編\s*號")
TID_LABELED = re.compile(r"統\s*一?\s*編\s*\S?\s*[:：]?\s*([0-9OoIl|()\[\]DQSBZ]{7,10})\s*$")
NOT_TID = re.compile(r"電\s*話|TEL|傳\s*真|FAX|手\s*機|行\s*動|[A-Z]{2}-?\d{8}", re.I)
BUYER_LABEL = re.compile(r"^\s*(?:[買賈]?\s*[受愛]\s*人|民\s*人)\s*[:：]?\s*")
TITLE = re.compile(r"^\s*(?:統\s*)?發\s*票\s*([（(])\s*([二三])\s*聯\s*式\s*([)）])\s*$")
COPY = re.compile(r"^\s*第\s*([一二三])\s*聯\s*$")
COPY_NAME = {"二": {"一": "存根聯", "二": "收執聯"}, "三": {"一": "存根聯", "二": "扣抵聯", "三": "收執聯"}}
DATE_RX = re.compile(r"(?<!\d)(\d{2,4})\s*(?:年|[-./])\s*(\d{1,2})\s*(?:月|[-./])\s*(\d{1,2})(?!\d)")
ROC_PREFIX = re.compile(r"^\s*中\s*[華华崋]?\s*民\s*[國国間四圖因困]?(?=\s*\d)")      # 「國」常被讀成 四 / 圖 / 因
CN_YEAR = "〇○零一二三四五六七八九"
PERIOD_CN = re.compile(r"(?<![〇○零一二三四五六七八九])([〇○零一二三四五六七八九]{2,3})(\s*年\s*[一二三四五六七八九十]{1,2}\s*[、,，\-~]?\s*"
                       r"[一二三四五六七八九十]{1,2}\s*月)")
NUM_LABELS = re.compile(r"單\s*[價价]|總\s*[價价]|金\s*額|小\s*計|合\s*計|總\s*計|數\s*量|NT\$?|\$|元整?|整", re.I)
TOTAL_LABELED = re.compile(r"(?:總\s*[價价]|總\s*計|合\s*計|應收總額|總\s*金\s*額)\s*[:：]?\s*\$?\s*(\d[\d,.]*)")
WORDS_LABEL = re.compile(r"大\s*[寫写]")
QP = re.compile(r"\(\s*\$?\s*(\d{1,6})\s*\)\s*[*xX×]\s*(\d{1,4})")          # 收銀機明細「($單價)*數量」（與 receipt.py 相同）
INV_FULL = re.compile(r"([A-Z]{2})\s*-?\s*(\d{8})(?!\d)")
INV_TAIL = re.compile(r"([A-Z]{2})\s*-?\s*(\d{0,7})\s*$")
DAYS = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def nfkc(s: Optional[str]) -> str:
    return unicodedata.normalize("NFKC", s or "")


def lcs(a: str, b: str) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b):
            cur.append(prev[j] + 1 if ca == cb else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class Registry:
    """統編 → 營業人名稱、地址（唯讀 SQLite，build_registry.py 產生）。檔案不存在時查不到（K4 不啟用）。"""
    def __init__(self, path: Path = DATA / "registry.sqlite"):
        self.con = None
        if path.exists():
            self.con = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        self._cache: Dict[str, Optional[Dict[str, str]]] = {}

    def data_date(self):
        """[Phase 15] 登記資料的日期（meta.data_date，例：28-NOV-26）→ datetime.date；沒有 → None。"""
        if self.con is None:
            return None
        import datetime
        r = self.con.execute("SELECT v FROM meta WHERE k = 'data_date'").fetchone()
        try:
            return datetime.datetime.strptime(r[0].strip().title(), "%d-%b-%y").date() if r else None
        except ValueError:
            return None

    def get(self, tid: str) -> Optional[Dict[str, str]]:
        if self.con is None:
            return None
        if tid not in self._cache:
            r = self.con.execute("SELECT name, addr, org, since FROM biz WHERE id = ?", (tid,)).fetchone()
            self._cache[tid] = dict(zip(("name", "addr", "org", "since"), r)) if r else None
        return self._cache[tid]


def _known_path() -> Path:
    import os
    return Path(os.environ["KNOWN_PARTIES"]) if os.environ.get("KNOWN_PARTIES") else DATA / "known_parties.json"


def load_known() -> Dict[str, str]:
    p = _known_path()
    return json.loads(p.read_text(encoding="utf-8")).get("buyers", {}) if p.exists() else {}


def load_sellers() -> Dict[str, Dict[str, Any]]:
    """[Phase 15] 供應商主檔（known_parties.json 的 "sellers"：統編 → {name, phones, addr}；通常由公司 ERP 匯出）。"""
    p = _known_path()
    return json.loads(p.read_text(encoding="utf-8")).get("sellers", {}) if p.exists() else {}


_REG: Optional[Registry] = None
_KNOWN: Optional[Dict[str, str]] = None


def resources():
    global _REG, _KNOWN
    if _REG is None:
        _REG, _KNOWN = Registry(), load_known()
    return _REG, _KNOWN


# ------------------------------------------------------------------ 欄位工具（組好的結果格式）
def cands(f, s) -> List[str]:
    """這個欄位的所有讀值候選（依可信順序）：目前的值、整頁 OCR、各軌原始讀值、各軌 N-best。"""
    out = []
    for x in [f["values"].get(s), f.get("e1")] + [t.get("raw") for t in f.get("tracks") or []] + \
             [c for t in f.get("tracks") or [] for c, _ in t.get("nbest") or []]:
        if x and x not in out:
            out.append(x)
    return out


def disp(f, v):
    if v is not None and f["type"] in ("int", "money") and re.fullmatch(r"\d+", v):
        return f"{int(v):,}"
    return v


def set_val(f, s, v, rule, conf, note=""):
    old = f["values"].get(s)
    cv = canon(f["type"], v) if f["type"] != "text" else v
    f["values"][s], f["canon"][s] = disp(f, cv) if f["type"] != "text" else v, cv
    fl = dict((f.get("flags") or {}).get(s) or {})
    fl.update(kb=rule, doc_ok=True)
    f.setdefault("flags", {})[s] = fl
    f.setdefault("kb_conf", {})[s] = round(conf, 4)
    f.setdefault("kb_info", {})[s] = {"rule": rule, "from": old, "note": note}
    return old


def new_field(res, key, label, value, roi, s, rule, conf, note, systems_all):
    for f in res["fields"]:
        if f["key"] == key and f.get("kb_derived"):
            f["values"][s] = f["canon"][s] = value
            f["flags"][s] = {"fmt_ok": True, "derived": True, "doc_ok": True, "kb": rule}
            f["kb_conf"][s] = round(conf, 4)
            f["kb_info"][s] = {"rule": rule, "from": None, "note": note}
            return f
    f = {"id": len(res["fields"]), "key": key, "label": label, "type": "text", "group": "kb", "row": None, "roi": roi,
         "values": {m: None for m in systems_all}, "canon": {m: None for m in systems_all},
         "flags": {"E4": None, "E5": None}, "tracks": [], "e1": "", "e1_score": 0.0, "red_ratio": 0.0, "ev": [],
         "decider": None, "gate": {}, "kb_derived": True, "kb_conf": {}, "kb_info": {}}
    res["fields"].append(f)
    return new_field(res, key, label, value, roi, s, rule, conf, note, systems_all)


def near(a, b, k=3.0) -> bool:
    """兩個框是否相鄰（距離 ≤ k × 較高的框高）。"""
    if not a or not b:
        return False
    h = max(a[3] - a[1], b[3] - b[1], 1)
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    return dx <= k * h and dy <= k * h


def money_of(s: Optional[str]) -> Optional[int]:
    """主要是金額的字串 → 整數（「$8.000」「8,000」「1140-」「1140 單價」→ 8000 / 8000 / 1140 / 1140）；其他 → None。"""
    t = NUM_LABELS.sub("", nfkc(s)).strip().rstrip("-").strip()
    t = re.sub(r"\s+", "", t)
    if re.fullmatch(r"[1-9]\d{0,2}(?:[,.]\d{3})+", t):
        return int(re.sub(r"[,.]", "", t))
    if re.fullmatch(r"\d{1,9}", t):
        return int(t)
    return None


# ------------------------------------------------------------------ K7
def k7_labeled_taxid(res, s, log):
    for f in res["fields"]:
        if f["type"] != "text" or f.get("kb_derived"):
            continue
        best = None
        for c in cands(f, s)[:6]:
            m = TID_LABELED.search(nfkc(c))
            if not m:
                continue
            d = m.group(1).translate(DIGIT_SHAPE)
            if re.fullmatch(r"\d{8}", d):
                ok = taxid_valid(d)
                if best is None or (ok and not best[1]):
                    best = (d, ok)
        cur = f["values"].get(s) or ""
        if best and best[0] != cur:
            old = set_val(f, s, best[0], "taxid_label", 0.9 if best[1] else 0.5,
                          "「統一編號」標籤後的數字（依字形換成數字）" + ("" if best[1] else "；檢查碼不符，請人工確認"))
            f["flags"][s]["fmt_ok"] = best[1]
            log.append((s, f["key"], old, best[0], "K7"))


# ------------------------------------------------------------------ K4
def corroborated(res, s, info) -> bool:
    """登記資料的名稱或地址有一段（≥ 6 字、占該欄位 ≥ 60%）出現在頁面上 → 這個統編確實屬於這張單據
    （印章裡的統編旁邊常常沒有讀到「統一編號」字樣；只靠檢查碼，電話號碼碰巧合法的機率約 1/5）。"""
    keys = [key_text(info.get("name") or ""), key_text(info.get("addr") or "")]
    for f in res["fields"]:
        if f.get("kb_derived") or f["group"] == "vlm":
            continue
        for c in [f["values"].get(s), f.get("e1")]:
            kc = key_text(c or "")
            if len(kc) >= 6 and any(k and (L := lcs(kc, k)) >= 6 and L >= 0.6 * len(kc) for k in keys):
                return True
    return False


def date_digits(*texts) -> set:
    """[Phase 20] 文字裡的西元日期 → 8 碼（「2019.12.03」→ 20191203）：剛好通過統編檢查碼的日期不能當統編（台鐵 / 高鐵票）。"""
    return {f"{d.group(1)}{int(d.group(2)):02d}{int(d.group(3)):02d}" for c in texts
            for d in re.finditer(r"((?:19|20)\d{2})\s*[./\-年]\s*(\d{1,2})\s*[./\-月]\s*(\d{1,2})", nfkc(c) or "")}


def find_taxids(res, s, reg, known) -> List[Tuple[str, dict, Dict[str, Any]]]:
    """頁面上通過檢查碼、在登記資料裡（或是已知買受人）、而且附近有「統一編號」字樣的 8 碼統編。"""
    label_boxes = [ln["box"] for ln in res.get("lines", []) if TID_LABEL.search(ln["text"] or "")]
    label_boxes += [f["roi"] for f in res["fields"] if f.get("roi") and TID_LABEL.search(f["values"].get(s) or "")]
    hits, seen = [], set()
    for f in res["fields"]:
        if f.get("kb_derived") or f["group"] == "vlm":
            continue
        dates = date_digits(f["values"].get(s), f.get("e1"))   # [Phase 20] 日期的 8 碼不是統編
        for c in [f["values"].get(s), f.get("e1")]:
            c = nfkc(c)
            if not c or NOT_TID.search(c):
                continue
            for m in re.finditer(r"\d{8,10}", c):
                run = m.group(0)
                for i in range(len(run) - 7):
                    w = run[i:i + 8]
                    if w in seen or w in dates or not taxid_valid(w):
                        continue
                    info = {"name": known[w], "addr": "", "known": True} if w in known else reg.get(w)
                    if not info:
                        continue
                    ctx = f["type"] == "taxid" or TID_LABEL.search(c) or any(near(f["roi"], b) for b in label_boxes) \
                        or corroborated(res, s, info)
                    if ctx:
                        seen.add(w)
                        hits.append((w, info, f, run))
    return hits


BUYER_CTX = re.compile(r"買\s*受\s*人|買\s*方")
SELLER_CTX = re.compile(r"營\s*業\s*人|專\s*用\s*章|賣\s*方|負\s*責\s*人")


def tid_role(res, src) -> Optional[str]:
    """統編的角色：旁邊有「買受人」→ 買方；在章裡、或旁邊有「營業人 / 專用章 / 負責人」→ 賣方；看不出來 → None。
    三聯式發票同時印買方與賣方的統編，不能把查到的名稱一律當成賣方。"""
    near_txt = " ".join(ln["text"] or "" for ln in res.get("lines", []) if near(src.get("roi"), ln["box"], k=2.0))
    if BUYER_CTX.search(near_txt) or BUYER_CTX.search(src.get("e1") or ""):
        return "buyer"
    if src.get("group") == "stamp" or (src.get("red_ratio") or 0) > 0.3 or SELLER_CTX.search(near_txt):
        return "seller"
    return None


ROLE_LABEL = {"seller": "賣方登記名稱（統編查財政部登記）", "buyer": "買受人登記名稱（統編查財政部登記）"}


def k4_registry(res, s, reg, known, log, systems_all):
    for tid, info, src, run in find_taxids(res, s, reg, known):
        if info.get("known"):
            continue
        if run != tid and src["type"] == "text":            # 「會438754310」：印章梅花被讀成 0 → 取登記資料確認的 8 碼
            old = set_val(src, s, tid, "registry_tid", 0.97, f"8 碼窗口通過檢查碼、且是登記中的統編（{info['name']}）")
            log.append((s, src["key"], old, tid, "K4"))
        name, kn = info["name"], key_text(info["name"])
        best = None
        for f in res["fields"]:
            if f["type"] != "text" or f.get("kb_derived") or f["group"] == "vlm":
                continue
            for c in cands(f, s)[:8]:
                kc = key_text(c)
                if len(kc) < 2:
                    continue
                d = lev(kc, kn)
                if d <= max(1, round(0.2 * len(kn))) and (best is None or d < best[1]):
                    best = (f, d, c)
        if best:
            f, d, c = best
            if f["values"].get(s) != name:
                old = set_val(f, s, name, "registry_name", 0.97 if d <= 1 else 0.92,
                              f"統編 {tid} 的營業登記名稱（候選「{c}」差 {d} 字）")
                log.append((s, f["key"], old, name, "K4"))
        else:
            role = tid_role(res, src)
            new_field(res, f"registry_{tid}", ROLE_LABEL.get(role, f"統編 {tid} 的登記名稱（財政部）"), name, src.get("roi"), s,
                      "registry_name", 0.9, f"統編 {tid}（{info.get('org', '')}，設立 {info.get('since', '')}）；"
                      "登記資料是現況，名稱可能與單據印的不同", systems_all)
            log.append((s, f"registry_{tid}", None, name, f"K4+({role or '?'})"))
        ka = key_text(info.get("addr") or "")
        if len(ka) < 6:
            continue
        for f in res["fields"]:                            # 地址：只在候選中選擇（登記地址是現況，可能已搬遷 → 不改寫）
            if f["type"] != "text" or f.get("kb_derived") or f["group"] == "vlm":
                continue
            cs = cands(f, s)[:8]
            cur = key_text(cs[0]) if cs else ""
            if len(cur) < 5 or lcs(cur, ka) / len(cur) < 0.7:
                continue
            top = max(cs, key=lambda c: (lcs(key_text(c), ka), c == cs[0]))
            if top != cs[0] and lcs(key_text(top), ka) > lcs(cur, ka):
                old = set_val(f, s, top, "registry_addr", 0.9, f"候選中與統編 {tid} 的登記地址最一致的讀值")
                log.append((s, f["key"], old, top, "K4"))


# ------------------------------------------------------------------ K5
def k5_known_buyer(res, s, reg, known, log, systems_all):
    if not known:
        return
    ids_on_page = {tid for tid, info, _, _ in find_taxids(res, s, reg, known) if info.get("known")}
    for tid, name in known.items():
        kn = key_text(name)
        best = None
        for f in res["fields"]:
            if f["type"] != "text" or f.get("kb_derived") or f["group"] == "vlm":
                continue
            for c in cands(f, s)[:6]:
                lab = BUYER_LABEL.match(c or "")
                kv = key_text(BUYER_LABEL.sub("", c or ""))
                if len(kv) < 4:
                    continue
                L = lcs(kv, kn)
                cover, prec = L / len(kn), L / len(kv)
                if (f["key"] == "buyer" or lab or kv in kn) and cover >= 0.5 and prec >= 0.75:
                    if best is None or cover > best[1]:
                        best = (f, cover, c)
        if best:
            f, cover, c = best
            if f["values"].get(s) != name:
                old = set_val(f, s, name, "known_buyer", 0.5 + 0.5 * cover, f"已知買受人（候選「{c}」涵蓋 {cover:.0%}）")
                log.append((s, f["key"], old, name, "K5"))
        elif tid in ids_on_page:
            src = next((f for f in res["fields"] if tid in nfkc(f["values"].get(s) or f.get("e1") or "")), None)
            new_field(res, "buyer_known", "買受人（依統編推導）", name, src.get("roi") if src else None, s,
                      "known_buyer", 0.95, f"頁面上有買受人統編 {tid}", systems_all)
            log.append((s, "buyer_known", None, name, "K5+"))


# ------------------------------------------------------------------ K1
def k1_lexicon(res, s, log):
    kind = None
    for f in res["fields"]:
        if f["type"] != "text" or f.get("kb_derived"):
            continue
        v = f["values"].get(s) or ""
        m = TITLE.match(nfkc(v))
        if m:
            new = f"統一發票{m.group(1)}{m.group(2)}聯式{m.group(3)}"
            if new != v:
                old = set_val(f, s, new, "lexicon", 0.95, "發票標題是固定字（字距大的「統一」常漏框）")
                log.append((s, f["key"], old, new, "K1"))
        mk = re.search(r"([二三])\s*聯\s*式", f["values"].get(s) or "")
        kind = kind or (mk.group(1) if mk else None)
    if not kind:
        return
    for f in res["fields"]:
        if f["type"] != "text" or f.get("kb_derived"):
            continue
        m = COPY.match(f["values"].get(s) or "")
        if m and m.group(1) in COPY_NAME[kind]:
            new = f"第{m.group(1)}聯 {COPY_NAME[kind][m.group(1)]}"
            old = set_val(f, s, new, "lexicon", 0.9, f"統一發票使用辦法：{kind}聯式第{m.group(1)}聯 = {COPY_NAME[kind][m.group(1)]}")
            log.append((s, f["key"], old, new, "K1"))


# ------------------------------------------------------------------ K2
def _year_ok(ys: str) -> Optional[str]:
    y = int(ys)
    if len(ys) == 4:
        return ys if 1990 <= y <= ROC_NOW + 1912 else None
    if 70 <= y <= ROC_NOW:
        return ys
    if len(ys) == 2 and 100 <= int("1" + ys) <= ROC_NOW:      # 手寫單筆畫的「1」常漏讀：00 年 → 100 年
        return "1" + ys
    return None


def _date_score(c: str):
    """候選裡第一個完整、合理的日期：(分數, 修正後的字串)。3 = 原樣合理；2 = 補回年份開頭的 1；0 = 沒有。"""
    for m in DATE_RX.finditer(nfkc(c)):
        ys, mo, d = m.group(1), int(m.group(2)), int(m.group(3))
        y = _year_ok(ys)
        if y and 1 <= mo <= 12 and 1 <= d <= DAYS[mo - 1]:
            t = nfkc(c)
            fixed = t[:m.start(1)] + y + t[m.end(1):]
            return (3 if y == ys else 2), ROC_PREFIX.sub("中華民國", fixed)
    return 0, None


def k2_dates(res, s, log):
    for f in res["fields"]:
        if f["type"] != "text" or f.get("kb_derived"):
            continue
        cs = cands(f, s)
        if not cs:
            continue
        cur = cs[0]
        is_date = f["key"].startswith("date") or any(DATE_RX.search(nfkc(c)) and "年" in c for c in cs[:2]) or \
            any(t.get("name") == "R2" and DATE_RX.search(nfkc(t.get("raw") or "")) and "年" in (t.get("raw") or "")
                for t in f.get("tracks") or [])          # [Phase 15] 第二辨識模型讀到完整日期
        if is_date:
            scored = [(_date_score(c), i) for i, c in enumerate(cs[:12])]
            (sc, fixed), i = max(scored, key=lambda x: (x[0][0], -x[1]))
            if sc and fixed != cur:
                old = set_val(f, s, fixed, "date_grammar", 0.9 if sc == 3 else 0.8,
                              ("候選中第一個完整、合理的日期" if i else "日期格式校正") + ("；補回年份開頭的 1" if sc == 2 else ""))
                f["flags"][s]["date_fix"] = True
                log.append((s, f["key"], old, fixed, "K2"))
                continue
        m = PERIOD_CN.search(cur)                           # 國字期別：「〇〇年五、六月份」少了「一」
        if m and len(m.group(1)) == 2:
            dig = "".join(str(CN_YEAR.index(ch) - 2 if CN_YEAR.index(ch) >= 3 else 0) for ch in m.group(1))
            if int(dig) < 70 and 100 <= int("1" + dig) <= ROC_NOW:
                new = cur[:m.start(1)] + "一" + cur[m.start(1):]
                old = set_val(f, s, new, "date_grammar", 0.8, "期別年份是三位數（民國 100 年起），補回開頭的「一」")
                f["flags"][s]["date_fix"] = True
                log.append((s, f["key"], old, new, "K2"))


# ------------------------------------------------------------------ K3
def _num_fields(res, s):
    out = []
    for f in res["fields"]:
        if f.get("kb_derived") or f["group"] == "vlm" or f.get("geometric") or re.fullmatch(r"r\d+\.\w+", f["key"]):
            continue
        if f["type"] == "text" and money_of(f["values"].get(s)) is None:
            continue
        if f["type"] not in ("text", "money"):
            continue
        vals = []
        for c in cands(f, s)[:8]:
            v = money_of(c) if f["type"] == "text" else (int(canon("money", c)) if (canon("money", c) or "").isdigit() else None)
            if v is not None and (v, c) not in vals:
                vals.append((v, c))
        if vals:
            out.append((f, vals))
    return out


def k3_arith(res, s, log) -> Optional[int]:
    """回傳頁面總計（K6 用）。"""
    nf = _num_fields(res, s)
    rows = [f for f in res["fields"] if re.fullmatch(r"r\d+\.amount", f["key"])]
    amts = [f["canon"].get(s) for f in rows]
    S = sum(int(a) for a in amts) if rows and all(a and a.isdigit() for a in amts) else None
    best = None                                         # 三元組：a + round(0.05a) = c
    for i, (fa, va) in enumerate(nf):
        for ka, (a, ca) in enumerate(va):
            if a < 100:
                continue
            b = round_half_up(a * 0.05)
            for j, (fb, vb) in enumerate(nf):
                if j == i:
                    continue
                for kb, (bb, cb) in enumerate(vb):
                    if bb != b:
                        continue
                    for k, (fc, vc) in enumerate(nf):
                        if k in (i, j):
                            continue
                        for kc, (cc, ccs) in enumerate(vc):
                            if cc == a + b:
                                cost = (ka > 0) + (kb > 0) + (kc > 0)
                                if best is None or cost < best[0]:
                                    best = (cost, [(fa, ca, a), (fb, cb, b), (fc, ccs, cc)])
    total = None
    if best:
        for f, c, v in best[1]:
            if f["values"].get(s) != c and money_of(f["values"].get(s)) != v:
                new = fix_text_money(c) if f["type"] == "text" else str(v)
                old = set_val(f, s, new, "arith", 0.95, "銷售額 + 營業稅（5%）= 總計 三個欄位一致的讀值")
                log.append((s, f["key"], old, new, "K3"))
        total = best[1][2][2]
    targets = {total: "銷售額 + 營業稅 = 總計"} if total else {}
    if S:
        targets[S] = "明細金額合計"
        targets[round_half_up(S * 1.05)] = "明細金額合計 × 1.05（含稅）"
    for f in res["fields"]:                              # 標籤總計：「總價 1140」「合計 $40」
        for c in [f["values"].get(s), f.get("e1")]:
            m = TOTAL_LABELED.search(nfkc(c or ""))
            v = money_of(m.group(1)) if m else None
            if v:
                targets.setdefault(v, "標籤「總價 / 合計」的金額")
    for f, vals in nf:
        cur = money_of(f["values"].get(s)) if f["type"] == "text" else None
        if f["type"] != "text" or cur in targets:
            continue
        hit = next(((v, c) for v, c in vals[1:] if v in targets), None)
        if hit:
            new = fix_text_money(hit[1])
            old = set_val(f, s, new, "arith", 0.9, f"候選中等於{targets[hit[0]]}（{hit[0]:,}）的讀值")
            log.append((s, f["key"], old, new, "K3"))
    for q in res["fields"]:                             # 收銀機明細行「($20)*2」：同一行被截斷的金額「4」→ 單價 × 數量 = 40
        m = QP.search(nfkc(q["values"].get(s) or ""))
        if not m or not q.get("roi"):
            continue
        amt = int(m.group(1)) * int(m.group(2))
        qy0, qy1 = q["roi"][1], q["roi"][3]
        for f in res["fields"]:
            r, v = f.get("roi"), re.sub(r"\D", "", f["values"].get(s) or "")
            if f is q or not r or f["type"] != "text" or f.get("kb_derived") or not v or len(v) > 6:
                continue
            h = max(1, qy1 - qy0)                       # 收銀機的格式：「($20)*2」下一行是「品名　$40T」→ 同一行或下一行、偏右
            same_or_next = min(qy1, r[3]) - max(qy0, r[1]) >= 0.5 * min(h, r[3] - r[1]) or 0 <= r[1] - qy0 <= 2.2 * h
            right = r[0] >= q["roi"][0] + 0.5 * (q["roi"][2] - q["roi"][0])
            if same_or_next and right and str(amt).startswith(v) and v != str(amt) and len(re.sub(r"[\d$\s]", "", f["values"][s])) == 0:
                old = set_val(f, s, str(amt), "arith", 0.85, f"同一行的「{m.group(0)}」：單價 × 數量 = {amt}（讀值被截斷）")
                f["flags"][s]["derived"] = True
                log.append((s, f["key"], old, str(amt), "K3"))
    if total is None:
        tf = next((f for f in res["fields"] if f["key"] == "total" and ((f.get("flags") or {}).get(s) or {}).get("doc_ok")), None)
        if tf and (tf["canon"].get(s) or "").isdigit():
            total = int(tf["canon"][s])
    if total is None:
        lab = [v for v, why in targets.items() if why.startswith("標籤")]
        total = lab[0] if len(lab) == 1 else (S if S else None)
    return total


# ------------------------------------------------------------------ K6
def k6_words(res, s, total, log, systems_all):
    if not total:
        return
    want = cn_amount(total)
    words = [f for f in res["fields"] if f["key"].startswith("total_words") and not f.get("kb_derived")]
    for f in words:
        v = f["values"].get(s)
        if parse_cn_amount(v) == total or ((f.get("flags") or {}).get(s) or {}).get("derived"):
            continue
        got = [c for c in (v or "") if c in CN_NUM]
        wd = [c for c in want if c in CN_NUM]
        ev = lcs("".join(got), "".join(wd)) / max(1, len(wd))
        old = set_val(f, s, want, "arith_words", 0.5 + 0.45 * ev, f"中文大寫 = 頁面總計 {total:,}")
        f["flags"][s]["derived"] = True
        f["words_evidence"] = ev
        log.append((s, f["key"], old, want, "K6"))
    if words:
        return
    lab = next((ln for ln in res.get("lines", []) if WORDS_LABEL.search(ln["text"] or "")), None)
    if lab:
        new_field(res, "total_words_kb", "總計新臺幣（中文大寫，推導）", want, lab["box"], s, "arith_words", 0.85,
                  f"頁面有「大寫」欄、總計 {total:,}（算術一致）", systems_all)
        log.append((s, "total_words_kb", None, want, "K6+"))


# ------------------------------------------------------------------ K8
def k8_copies(res, s, log):
    """同一張發票的不同聯（複寫 / 並排的第二、三聯）內容相同：「中華民國100年5-6月份UE」的字軌號碼被截斷，
    另一聯同一行（字軌前的文字相同、字母相同、已讀到的數字是前綴）有完整的 8 碼 → 補齊。"""
    full = []
    for f in res["fields"]:
        v = nfkc(f["values"].get(s) or "")
        for m in INV_FULL.finditer(v):
            full.append((key_text(v[:m.start()]), m.group(1), m.group(2)))
    for f in res["fields"]:
        if f["type"] != "text" or f.get("kb_derived"):
            continue
        v = nfkc(f["values"].get(s) or "")
        if INV_FULL.search(v):
            continue
        m = INV_TAIL.search(v)
        if not m:
            continue
        pre = key_text(v[:m.start()])
        hit = [(L, d) for p, L, d in full if L == m.group(1) and d.startswith(m.group(2)) and len(pre) >= 4 and p == pre]
        if len({d for _, d in hit}) == 1:
            new = v[:m.start()] + m.group(1) + hit[0][1]
            old = set_val(f, s, new, "copy", 0.85, "同一張發票的另一聯有相同的前文與完整字軌號碼")
            log.append((s, f["key"], old, new, "K8"))


# ------------------------------------------------------------------ K9
# [Phase 15] 街道表（build_streets.py 從營業登記 170 萬筆地址整理；縣市 → 街道）：地址裡的街道不在該縣市的街道表、
# 且該縣市「長度相同、只差一個字」的街道剛好只有一條 → 改成那條（n06 環狀章「台北市觀泉街」→「龍泉街」）。
# 多於一條（中山二路 / 三路…）或沒有縣市 → 不改（保守）。
R_STREET = re.compile(r"(?P<city>[一-鿿]{2}[縣市])(?:[一-鿿]{1,3}?[區鄉鎮市])?(?:[一-鿿]{1,4}?[村里])?"
                      r"(?:\d+鄰)?(?P<street>[一-鿿0-9]{2,8}?(?:路|街|大道))")
_STREETS: Optional[Dict[str, set]] = None


def _streets() -> Dict[str, set]:
    global _STREETS
    if _STREETS is None:
        p = DATA / "streets.json"
        _STREETS = {c: set(v) for c, v in json.loads(p.read_text(encoding="utf-8"))["cities"].items()} if p.exists() else {}
    return _STREETS


def fix_street(text: Optional[str], char_prob=None):
    """→ (修正後的字串, 縣市, 原街道, 新街道, 說明) 或 None。
    char_prob(i, ch)：辨識模型在第 i 個字的位置讀成 ch 的機率（CTC）。只差一字的街道有好幾條時，選機率最大的那條，
    但要 ≥ 0.001 且 ≥ 第二名 × 5（n06「觀泉街」：龍 0.0034、老 0.0005、酒 ≈ 0 → 龍泉街，6.8 倍）；沒有 char_prob → 不選。"""
    st = _streets()
    if not st or not text:
        return None
    t = nfkc(text)
    m = R_STREET.search(t)
    if not m:
        return None
    city, street = m.group("city").replace("台", "臺"), m.group("street")
    S = st.get(city)
    if not S or street in S or len(street) < 3:
        return None
    cand = [x for x in S if len(x) == len(street) and sum(a != b for a, b in zip(x, street)) == 1]
    note = f"營業登記的街道表：{city}沒有「{street}」，只差一個字的街道只有「{cand[0]}」" if len(cand) == 1 else None
    if len(cand) > 1 and char_prob is not None and len(t) == len(text):
        o = m.start("street")
        sc = {x: math.prod(char_prob(o + j, a) for j, (a, b) in enumerate(zip(x, street)) if a != b) for x in cand}
        rk = sorted(cand, key=lambda x: -sc[x])
        if sc[rk[0]] >= 1e-3 and sc[rk[0]] >= 5 * sc[rk[1]]:
            diff = lambda x: "".join(a for a, b in zip(x, street) if a != b)      # noqa: E731
            note = (f"營業登記的街道表：{city}沒有「{street}」；只差一個字的有 {'、'.join(rk)}，辨識模型在那個字的機率 " +
                    "、".join(f"{diff(x)} {sc[x]:.4f}" for x in rk) + f" → 「{rk[0]}」（≥ 第二名 5 倍）")
            cand = rk[:1]
    if len(cand) != 1:
        return None
    return t[:m.start("street")] + cand[0] + t[m.end("street"):], city, street, cand[0], note


def k9_streets(res, s, log):
    for f in res["fields"]:
        if f["type"] != "text" or f.get("kb_derived"):
            continue
        r = fix_street(f["values"].get(s))
        if r:
            old = set_val(f, s, r[0], "street", 0.8, r[4])
            log.append((s, f["key"], old, r[0], "K9"))


def apply_knowledge(res: Dict[str, Any], systems: List[str], systems_all: List[str]) -> List[tuple]:
    """對每個方法（E4、E5）的值套用 K7 → K4 → K5 → K1 → K2 → K3 → K6 → K8 → K9；回傳修改紀錄（方法, 欄位, 原值, 新值, 規則）。"""
    reg, known = resources()
    log: List[tuple] = []
    for s in systems:
        k7_labeled_taxid(res, s, log)
        k4_registry(res, s, reg, known, log, systems_all)
        k5_known_buyer(res, s, reg, known, log, systems_all)
        k1_lexicon(res, s, log)
        k2_dates(res, s, log)
        total = k3_arith(res, s, log)
        k6_words(res, s, total, log, systems_all)
        k8_copies(res, s, log)
        k9_streets(res, s, log)
    res.setdefault("summary", {})["knowledge"] = [list(x) for x in log]
    return log
