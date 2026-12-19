"""[Phase 23] 交通票證：沒有印 key 的值，用「內容」判斷它是什麼欄位 → 補成 key → value 配對（how = "type"）。
車票幾乎不印 key：「台中 hh:mm → 台北 hh:mm」「Taichung」「成人」「NT$xxx 信用卡」「限購票當日有效」都只有值，
schema 的 _apply_transport（Phase 20）只補起訖站、票價、座位、票號、發車時間；其他值讀到了卻不會成為任何欄位
（開發集的車票類錯誤大多是這種）。文獻：沒有 key 的值靠格式 / 單位 / 詞表判型（Phase 20 營養標示論文的「單位退避」）。

字表都是公開的通用知識（高鐵 / 台鐵站名的官方英文拼法、常見的票種 / 付款方式 / 車廂用語），不是開發集單據上的字串；
每一種只在「交通票證」類別、而且值的格式完全符合時才補，補的 key 用票面上通用的欄位名稱。TRANSIT_KB=0 關閉。
"""
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional

# 高鐵 12 站 ＋ 台鐵主要站的官方英文站名（小寫、去空白與標點後比對）
EN_STATIONS = {
    "nangang", "taipei", "banqiao", "taoyuan", "hsinchu", "miaoli", "taichung", "changhua", "yunlin", "chiayi", "tainan", "zuoying",
    "keelung", "badu", "qidu", "xizhi", "songshan", "wanhua", "shulin", "yingge", "zhongli", "neili", "yangmei", "hukou", "zhubei",
    "zhunan", "tongxiao", "yuanli", "dajia", "qingshui", "shalu", "fengyuan", "tanzi", "taiyuan", "wuri", "chenggong", "yuanlin",
    "tianzhong", "ershui", "douliu", "dounan", "minxiong", "xinying", "longtian", "shanhua", "yongkang", "baoan", "xinzuoying",
    "kaohsiung", "fengshan", "pingtung", "chaozhou", "fangliao", "taitung", "guanshan", "chishang", "yuli", "ruisui", "fenglin",
    "hualien", "xincheng", "suao", "suaoxin", "dongaou", "nanao", "luodong", "yilan", "jiaoxi", "toucheng", "fulong", "ruifang",
    "badouzi", "pingxi", "jingtong", "neiwan", "jiji", "shuili", "erhshui", "puli", "nantou",
}
TICKET_TYPE = re.compile(r"單程票|來回票|去程票|回程票|定期票|回數票|普通票|優待票|團體票|全票|半票|孩童票|兒童票|敬老票|愛心票|學生票|"
                         r"Regular\s*Ticket|One[-\s]?way|Round[-\s]?trip|Return\s*Ticket", re.I)
PASSENGER = re.compile(r"(?<![一-鿿])(?:成人|孩童|兒童|敬老|愛心|學生|軍警|團體)(?![一-鿿])")
PAYMENT = re.compile(r"手機電子票證|電子票證|信用卡|金融卡|現金|刷卡|悠遊卡|一卡通|愛金卡|有錢卡|行動支付|LINE\s*Pay|Apple\s*Pay|Google\s*Pay|"
                     r"街口支付|台灣\s*Pay|臺灣\s*Pay|Credit\s*Card|Cash", re.I)
TRA_PAY = re.compile(r"^\s*([刷支現])\s*[{\[（(]\s*(\d{3,5})\s*[}\]）)]\s*$")          # 台鐵：「刷{nnnn}」「支{nnnn}」= 付款方式代號 ＋ 交易序號
CABIN = re.compile(r"標準車?廂|商務車?廂|自由座|對號座|無座|Std\.?\s*Car|Standard\s*Car|Business\s*Car|Non[-\s]?reserved|NO\s*SEAT", re.I)
VALID = re.compile(r"限[^\s，,。]{0,10}有效")
ISSUE = re.compile(r"((?:19|20)\d{2}\s*[/.\-]\s*\d{1,2}\s*[/.\-]\s*\d{1,2})\s*發行")
TIME_TAG = re.compile(r"(?<!\d)(\d{1,2}:\d{2})\s*(開|到)")                               # 台鐵：「14:17開」「hh:mm到」
THSR_CUES = re.compile(r"車次\s*Train|標準廂|商務廂|自由座車廂|Std\.?\s*Car|Business\s*Car|Non[-\s]?reserved")


def enabled() -> bool:
    return os.environ.get("TRANSIT_KB", "1") != "0"


def _n(t: str) -> str:
    return unicodedata.normalize("NFKC", t or "").strip()


def _en_key(t: str) -> str:
    return re.sub(r"[^a-z]", "", _n(t).lower())


def _xov(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) / max(1.0, min(a[2] - a[0], b[2] - b[0]))


def _yov(a, b) -> float:
    return max(0.0, min(a[3], b[3]) - max(a[1], b[1])) / max(1.0, min(a[3] - a[1], b[3] - b[1]))


def _pair(key: str, value: str, box, rule: str) -> Dict[str, Any]:
    """key 沒有印出來 → key_box 用值自己的框（下游的 kv_out / seller_rank 都假設 key_box 存在）。"""
    b = [int(v) for v in box] if box else None
    return {"key": key, "value": value, "slot": None, "how": "type", "score": 1.0, "key_box": b, "value_box": b, "rule": rule}


def typed_pairs(res: Dict[str, Any], slots: Dict[str, Any], doc_type: Optional[str]) -> List[Dict[str, Any]]:
    """交通票證的整頁 E1 行 → 依內容判型的配對。slots：schema 已經決定的固定欄位（用起訖站的框找英文站名）。"""
    if not enabled():
        return []
    lines = [ln for ln in res.get("lines") or [] if ln.get("box") and (ln.get("text") or "").strip()]
    if not lines:
        return []
    hs = sorted(ln["box"][3] - ln["box"][1] for ln in lines)
    h = float(hs[len(hs) // 2]) or 1.0
    out: List[Dict[str, Any]] = []
    seen = set()

    def add(key, value, box, rule):
        k = (key, _n(value))
        if value and k not in seen:
            seen.add(k)
            out.append(_pair(key, _n(value), box, rule))

    # 1. 英文站名：在起 / 訖站（中文）的正下方（x 有重疊、上下 2.5 個行高內），或閱讀順序的第一個 / 最後一個
    en = [ln for ln in lines if re.fullmatch(r"[A-Za-z][A-Za-z .'\-]{1,24}", _n(ln["text"])) and _en_key(ln["text"]) in EN_STATIONS]
    used = set()
    for slot, key in (("from", "起程站 From"), ("to", "到達站 To")):
        sb = ((slots.get(slot) or {}).get("box")) if slots.get(slot) else None
        cand = None
        if sb:
            below = [ln for ln in en if id(ln) not in used and _xov(sb, ln["box"]) >= 0.3 and 0 <= ln["box"][1] - sb[1] <= 2.5 * h]
            cand = min(below, key=lambda ln: ln["box"][1] - sb[1]) if below else None
        if cand is None and len(en) >= 2:
            order = sorted((ln for ln in en if id(ln) not in used), key=lambda ln: (ln["box"][1], ln["box"][0]))
            cand = (order[0] if slot == "from" else order[-1]) if order else None
        if cand is not None:
            used.add(id(cand))
            add(key, cand["text"], cand["box"], "英文站名（站名表、在中文站名下方）")
    # 2. 到站時間：「hh:mm到」；或與訖站同一列、在它右邊的時間（高鐵「台北 hh:mm」）
    for ln in lines:
        for m in TIME_TAG.finditer(_n(ln["text"])):
            add("發車時間" if m.group(2) == "開" else "到達時間", m.group(1), ln["box"], f"「HH:MM{m.group(2)}」")
    tb = ((slots.get("to") or {}).get("box")) if slots.get("to") else None
    if tb:
        right = [ln for ln in lines if _yov(tb, ln["box"]) >= 0.5 and 0 <= ln["box"][0] - tb[0] <= 12 * h
                 for m in [re.search(r"(?<!\d)(\d{1,2}:\d{2})(?!\d)", _n(ln["text"]))] if m]
        if right:
            ln = min(right, key=lambda l: l["box"][0])
            add("到達時間", re.search(r"(?<!\d)(\d{1,2}:\d{2})(?!\d)", _n(ln["text"])).group(1), ln["box"], "訖站右邊的時間")
    # 3. 票種、旅客別、付款方式、車廂、有效期限、發行日期（詞表 / 格式）
    #    同一類在一頁上出現 ≥ 3 種不同的值 = 勾選式的選項清單（高鐵乘車證明：普通票 / 團體票 / 回數票 / 定期票）→ 不知道勾哪一個，不補
    def menu(rx):
        return len({m.group(0) for ln in lines for m in rx.finditer(_n(ln["text"]))}) >= 3
    skip = {rx for rx in (TICKET_TYPE, PASSENGER, PAYMENT, CABIN) if menu(rx)}
    for ln in lines:
        t = _n(ln["text"])
        for rx, key, rule in ((TICKET_TYPE, "票種", "票種詞表"), (PASSENGER, "票種", "旅客別詞表"), (PAYMENT, "付款方式", "付款方式詞表")):
            if rx not in skip:
                for m in rx.finditer(t):
                    add(key, m.group(0), ln["box"], rule)
        m = TRA_PAY.match(t)
        if m:
            add("付款方式", m.group(1), ln["box"], "台鐵付款代號「刷 / 支 / 現{序號}」")
            add("交易序號", m.group(2), ln["box"], "台鐵付款代號後面的序號")
        if CABIN not in skip and CABIN.search(t) and len(t) <= 16:
            add("車廂", t, ln["box"], "車廂 / 座位詞表（整行）")
        for m in VALID.finditer(t):
            add("有效期限", m.group(0), ln["box"], "「限…有效」")
        m = ISSUE.search(t)
        if m:
            add("發行日期", re.sub(r"\s+", "", m.group(1)), ln["box"], "「YYYY/MM/DD 發行」")
    # 4. 高鐵車票：訂位代號（獨立一行、7 碼數字）
    if doc_type and doc_type.startswith("高鐵") or any(THSR_CUES.search(_n(ln["text"])) for ln in lines):
        for ln in lines:
            if re.fullmatch(r"\d{7}", _n(ln["text"])):
                add("訂位代號", _n(ln["text"]), ln["box"], "高鐵票面獨立一行的 7 碼數字")
    return out


def thsr_operator(res: Dict[str, Any], doc_type: Optional[str]) -> bool:
    """高鐵票面沒有印業者名稱：票面固定的字（車次 Train、標準廂、自由座車廂、Std. Car…）≥ 2 種 → 業者 = 台灣高鐵。"""
    if not enabled():
        return False
    cues = {m.group(0).replace(" ", "").lower() for ln in res.get("lines") or [] for m in THSR_CUES.finditer(_n(ln.get("text") or ""))}
    return len(cues) >= 2 or bool(doc_type and doc_type.startswith("高鐵") and cues)
