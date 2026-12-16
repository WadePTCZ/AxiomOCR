"""[Phase 19] 通用的 key → value 配對（零 VLM：只用 OCR 文字 ＋ 框）。

依據：LayoutXLM / LiLT 都把欄位抽取分成兩段 —— 先判斷每段文字是 key 還是 value，再對 (key, value) 候選對打分；
而且「版面主要幫的是配對」（XFUND 中文 RE：純文字 0.51 → 加版面 0.71，SER 只多 0.015）。這裡不訓練大模型，
用多語 key 詞庫 ＋ 幾何關係 ＋ 值的型別，做同樣的兩段式：
 1. 切段：每一行用 key 詞庫找出 key 片段；「key：值」在同一行就拆成兩段（值的框依字元比例估）。
    不在詞庫、但以「：」結尾的短文字也當 key（一般欄位：「交貨地點：」「Cashier:」）→ 每個 key 都要找值。
 2. key 後面沒有值 → 找值：同一列右邊（right）、正下方附近（below）、表格欄頭往下同一欄（column）。
    值的型別要相容（金額 / 日期 / 時間 / 電話 / 稅號 / 號碼 / 文字）；型別不合的不配。
 3. 全域一對一：所有候選對依分數由高到低指派，一個值只給一個 key（貪婪法；同分時距離近的先）。
 4. 區塊：購買方 / 銷售方（Bill to / Seller）的位置決定「名稱、稅號、地址、電話、帳號」是誰的。
輸出 pairs()：[{"key", "slot", "value", "key_box", "value_box", "score", "how"}]，slot 是固定欄位名稱或 "other"。"""
import os
import pickle
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import key_fuzzy

# ------------------------------------------------------------------ key 詞庫（多語；越前面越具體）
# (slot, 正規式)。英文用字邊界；中文（簡繁都收）不用。同一段文字只取最長、最左的一個 key。
_B = r"(?<![A-Za-z])"
_E = r"(?![A-Za-z])"
# 英文收據常把字黏在一起（WildReceipt：SALESTAX、ORDERTOTAL、AMTDUE）→ 這些「詞頭」不要求左邊是字界
_TOT = r"(?:total[e]?|totaal|summe|gesamt(?:betrag)?|brutto|saldo|montant\s*ttc|ttc|importe|jumlah|grand\s*total)"
# 中文：簡繁兩種寫法 ＋ OCR 常見的形近誤讀（額 → 顏 / 頸 / 領 / 鎮；全 ↔ 金）
_E1 = r"[額额顏頸領鎮頜]"
# [Phase 20] 台灣的車票 / 乘車證明常是中英雙語標籤（「起程站 Dep. Station」「車號(Plate)」）→ 中文 key 後面可以接一段英文說明，當同一個 key
_EN = r"(?:\s*[\(（]?\s*[A-Za-z][A-Za-z.,/#$:\s]{0,26}[\)）]?){0,2}"   # 最多兩段（「車號(Plate)(No.)」）
_ST = r"(?:\s*/\s*[時时]\s*[間间])?"                                   # 「啟程站/時間」：斜線後的「時間」也是 key 的一部分
KEYS: List[Tuple[str, str]] = [
    # ---- [Phase 20] 台灣的車票、乘車證明、計程車、郵局證明單（參考資料\台灣發票收據 15 張）
    ("from", r"(?:起\s*程\s*站|起\s*站|出\s*發\s*站|上\s*車\s*站|乘\s*車\s*站|啟\s*程\s*站)" + _ST + _EN + r"|" + _B + r"(?:dep(?:\.|arture)?\s*station|origin)" + _E),
    ("to", r"(?:到\s*達\s*站|到\s*站|迄\s*站|目\s*的\s*站|下\s*車\s*站)" + _ST + _EN + r"|" + _B + r"(?:arr(?:\.|ival)?\s*station|destination)" + _E),
    # 「中華民國 100 年 12 月 7 日」；後面接「NNN 年」時第 4 個字讀錯也算（二聯式 OCR：「中華民周109年」）
    ("date", r"中\s*華\s*民\s*(?:國|[^\s\d](?=\s*\d{2,3}\s*年))(?=\s*\d)"),
    ("print_date", r"列\s*印\s*(?:日\s*期|時\s*間)"),                  # 列印日期不是單據日期（高鐵電子票證證明：乘車日期才是）
    ("date", r"(?:乘\s*車|搭\s*乘)\s*日(?:\s*期)?" + _EN),
    # 值黏在 key 前面：「14:17開」「15:00到」「128次」（台鐵票）
    ("dep_after", r"(?<=\d)\s*開(?![立車])"),
    ("arr_after", r"(?<=\d)\s*到(?![達站期])"),
    ("vehicle_left", r"(?<=\d)\s*次(?![數])"),
    ("vehicle_no", r"(?:車\s*次|班\s*次|車\s*號|車\s*牌(?:\s*號\s*碼)?)" + _EN + r"|" + _B + r"(?:train\s*no\.?|plate(?:\s*no\.?)?)" + _E),
    ("seat", r"(?:座\s*位|座\s*號|標\s*準\s*廂|商\s*務\s*廂|車\s*廂)" + _EN + r"|" + _B + r"(?:seat|car)\.?(?![A-Za-z])"),
    ("fare", r"(?:應\s*扣\s*票\s*款|票\s*價|票\s*款|車\s*資|車\s*費|跳\s*表\s*金\s*[額额]|扣\s*款\s*金\s*[額额])" + _EN + r"|" + _B + r"(?:ticket\s*fare|fare)" + _E),
    ("ticket_type", r"(?:票\s*種|票\s*證\s*類\s*別|全\s*票|半\s*票|優\s*待\s*票)" + _EN + r"|" + _B + r"ticket\s*type" + _E),
    ("doc_no", r"(?:卡\s*號\s*/\s*票\s*號|票\s*/\s*卡\s*號|票\s*號|序\s*號|證\s*明\s*單?\s*號(?:\s*碼)?|收\s*據\s*號\s*碼|控\s*管\s*編\s*號)" + _EN +
               r"|" + _B + r"ticket\s*no\.?" + _E),
    ("time", r"(?:上\s*車|進\s*站\s*時\s*間|發\s*車\s*時\s*間|開\s*車\s*時\s*間)(?!\s*站)" + _EN),
    ("end_time", r"(?:下\s*車|出\s*站\s*時\s*間|到\s*達\s*時\s*間)(?!\s*站)" + _EN),
    ("distance", r"里\s*程" + _EN),
    ("meter", r"(?:費\s*率\s*版\s*本|計\s*費\s*表\s*(?:廠\s*牌|器\s*號)|停\s*等\s*時\s*間)" + _EN),
    ("total", r"計\s*新\s*[臺台]\s*幣|合\s*計\s*新\s*[臺台]\s*幣"),
    ("cashier", r"經\s*辦\s*(?:員|人)|經\s*手\s*人|主\s*管|負\s*責\s*人" + _EN),
    ("remark", r"(?:備\s*註|摘\s*要|說\s*明|注\s*意\s*事\s*項)" + _EN),
    ("payment_method", r"(?:付\s*款\s*方\s*式|支\s*付\s*方\s*式)" + _EN),
    ("doc_no", r"第(?=\s*\d{3,}\s*[號号](?:\s|$))"),                  # 「第003744號」：單號夾在「第 … 號」中間（「第1092754520號函」不算）
    ("buyer", r"茲\s*證\s*明"),                                      # 證明單的句型「茲證明 天母商圈發展協會 本日確經購買 郵資券」
    ("other", r"本\s*日\s*確\s*經\s*購\s*買"),
    # 值寫在 key 的左邊：「台灣高速鐵路 發行」「國立臺灣師範大學 台照」「10:30 開 DEPARTURE」
    ("issuer", r"發\s*行(?!\s*日)|(?<![日期])開\s*立(?!\s*日)"),
    ("buyer_left", r"台\s*照|大\s*鑒"),
    ("dep_after", r"開\s*(?:DEPARTURE|Departure|departure)"),
    ("arr_after", r"到\s*(?:ARRIVAL|Arrival|arrival)"),
    # ---- 原本的
    ("address", r"地\s*址\s*[、,，及]\s*[電电]\s*[話话]"),               # 增值税发票：地址、電話 是一個 key
    ("bank", r"[開开]\s*[戶户]\s*[行]\s*及\s*[帳賬账]\s*[號号]"),
    # 「（大寫）/（小寫）」是總計的兩種寫法（國字 / 數字），不是另一個 key → 併進前面的 key 或略過
    ("total", r"[價价]\s*[稅税]\s*合\s*[計计](?:\s*[（(]\s*大\s*[寫写]\s*[)）])?|[總总]\s*[計计]|合\s*[計计]|[應应]\s*付|[總总]\s*金\s*" + _E1 +
              r"|[總总]\s*[價价]"),
    ("skip", r"[（(]\s*[大小]\s*[寫写]\s*[)）]"),
    ("cashier", r"收\s*款\s*人|[開开]\s*票\s*人|[復复]\s*核"),
    # 表格欄頭（值在下面同一欄；增值税发票的 金額 / 稅額 / 稅率 欄 → 合計列的值）
    ("col_item", r"貨物或應稅勞務[、,，]?\s*服務名稱|货物或应税劳务[、,，]?\s*服务名称|項目名稱|项目名称|品\s*名|" + _B + r"(?:item\s*description|description|items?)" + _E),
    ("col_qty", _B + r"(?:qty|quantity)" + _E + r"|[數数]\s*量"),
    ("col_unit_price", _B + r"(?:unit\s*price|u/?price)" + _E + r"|[單单]\s*[價价]"),
    ("col_spec", r"[規规]\s*格\s*型\s*[號号]|[單单]\s*位(?!\s*名)"),
    ("col_tax_rate", r"稅\s*率|税\s*率|" + _B + r"(?:tax\s*rate|vat\s*rate|gst\s*rate)" + _E),
    ("buyer_tax_id", r"買受人統一編號|买受人统一编号|購買方納稅人識別號|购买方纳税人识别号"),
    ("tax_id", _B + r"(?:gstin|gst\s*(?:reg(?:istration)?\.?\s*)?(?:no|id|#|number)|vat\s*(?:reg(?:istration)?\.?\s*)?(?:no|id|#|number)|"
               r"tax\s*(?:id|no|number|reg(?:istration)?(?:\s*no)?)|tin|npwp|abn|ein|co\.?\s*reg(?:\.|istration)?\s*no)" + _E +
               r"|統一編號|统一编号|統\s*編|纳税人识别号|納稅人識別號|稅\s*號|税\s*号"),
    ("bank", r"開戶行及帳號|开户行及账号|開戶行|开户行|" + _B + r"(?:bank|account\s*(?:no|number))" + _E),
    ("due_date", _B + r"(?:due\s*date|payment\s*due|due\s*on|pay\s*by)" + _E + r"|到\s*期\s*日|付款期限|繳費期限"),
    ("delivery_date", _B + r"(?:delivery\s*date|ship(?:ping)?\s*date)" + _E + r"|交\s*貨\s*日\s*期|交\s*货\s*日\s*期|送貨日期"),
    ("doc_no", _B + r"(?:invoice|inv|receipt|rcpt|bill|order|p\.?\s*o|purchase\s*order|doc(?:ument)?|ref(?:erence)?|transaction|trans|trx|txn|"
               r"check|chk|slip|cheque|nota|faktur|serial|rechnung(?:s)?)\s*(?:no\.?|number|num|#|nbr|id|nr\.?)" + _E +
               r"|" + _B + r"(?:no\.?|nº|№|nr\.?)(?=\s*[:：#]|\s*\d|\s*$)"
               r"|[發发]\s*票\s*[號号]\s*[碼码]|[發发]\s*票\s*[號号]|[單单]\s*[號号]|[單单]\s*[據据]\s*[號号]\s*[碼码]|[編编]\s*[號号]|[訂订]\s*[單单]\s*[號号]|"
               r"[採采]\s*[購购]\s*[單单]\s*[號号]|[號号]\s*[碼码]|請求書番号|登録番号"),
    ("date", _B + r"(?:(?:invoice|issue|bill|receipt|transaction|order|doc|txn)\s*date|date|tanggal|tgl|datum|fecha|data)" + _E +
             r"|[開开]\s*票\s*日\s*期|[開开]\s*立\s*日\s*期|交\s*易\s*日\s*期|付\s*款\s*日\s*期|[購购]\s*票\s*日\s*期|消\s*費\s*日\s*期|日\s*期|日\s*付"),
    ("time", _B + r"(?:time|jam|waktu|uhrzeit|hora|heure|ora)" + _E + r"|[時时]\s*[間间]"),
    ("buyer", _B + r"(?:buyer|bill(?:ed)?\s*to|sold\s*to|customer|client|ship\s*to|invoice\s*to|purchaser)" + _E +
              r"|購\s*買\s*方|购\s*买\s*方|買\s*受\s*人|买\s*受\s*人|客\s*戶|客\s*户"),
    ("seller", _B + r"(?:seller|vendor|supplier|sold\s*by|merchant|store\s*name|company\s*name)" + _E +
               r"|銷\s*售\s*方|销\s*售\s*方|賣\s*方|供\s*應\s*商|供\s*应\s*商|廠\s*商"),
    ("name", r"(?:營\s*利\s*事\s*業|公\s*司|店\s*家|商\s*店|單\s*位)?\s*名\s*稱|名\s*称|" + _B + r"name" + _E),   # [Phase 20]「營利事業名稱」整個是 key
    ("address", _B + r"(?:address|addr|alamat)" + _E + r"|地\s*址"),
    ("fax", r"傳\s*真|传\s*真|" + _B + r"fax" + _E),                       # [Phase 22] 傳真不是電話（環境檢驗報告）
    ("phone", _B + r"(?:tel|telephone|phone|ph|fax|mobile|hp|contact)" + _E + r"|電\s*話|电\s*话|手\s*機(?!\s*(?:電\s*子|票|條\s*碼|載\s*具))"),   # 「手機電子票證」是值
    # 黏字也要認：SALESTAX、TOTALTAX → 稅；SUBTOTALE、SUBTTL、NETSALES → 小計；ORDERTOTAL、AMTDUE → 總計（字尾是哪個詞就是哪一類）
    ("subtotal", r"sub\s*-?\s*(?:total[e]?|ttl|tot)|(?:item|food|merch(?:andise)?|mdse)\s*(?:total|st)|net\s*(?:sales|amount|total)|"
                 r"amount\s*before\s*tax|total\s*excl\w*|excl\.?\s*(?:tax|vat|gst)|taxable\s*amount|zwischensumme|netto|" + _B + r"(?:dpp|ht)" + _E +
                 r"|小\s*[計计]|未\s*[稅税]|[銷销]\s*售\s*" + _E1 + r"|[金全]\s*" + _E1),
    ("tax", r"(?:sales|total|state|city|local|county|food)?\s*tax(?:es|e)?(?!\s*(?:id|no|number|reg|invoice|rate|code))|" + _B +
            r"(?:gst|vat|sst|ppn|pb\s*-?\s*1|pajak|hst|pst|mwst|ust|iva|tva|btw|cukai)" + _E +
            r"|[稅税]\s*" + _E1 + r"|[營营]\s*[業业]\s*[稅税](?:\s*" + _E1 + r")?|消\s*費\s*税"),
    ("tips", _B + r"(?:tips?|gratuity|trinkgeld|propina)" + _E + r"|小\s*費"),
    # 「TOTAL NUMBER OF ITEMS SOLD = 8」是件數，不是總計
    ("count", r"total\s*(?:number\s*of\s*)?(?:items?|qty|quantity|pcs|count)(?:\s*sold)?|number\s*of\s*items(?:\s*sold)?|items?\s*sold|"
              r"item\s*count|jumlah\s*item|" + _B + r"(?:qty|quantity)\s*total" + _E + r"|[總总]\s*[數数]\s*量|件\s*數"),
    ("total", r"(?:order|dine\s*-?\s*in|take\s*-?\s*out|eat\s*-?\s*in|fuel|card|bill)?\s*" + _TOT + r"(?:\s*(?:amount|due|payable|to\s*pay|eur(?:o)?|aed|sales))?"
              r"(?:\s*\(?\s*incl\w*\.?\s*(?:of\s*)?(?:sales\s*)?(?:tax|vat|gst|mwst|ppn)\s*\)?)?"     # 「含稅總計」不是稅的 key
              r"|amount\s*(?:due|payable)|amt\s*due|balance\s*(?:due)?|net\s*payable|zu\s*zahlen|" + _B + r"(?:ttl|tl|due)" + _E),
    ("payment", _B + r"(?:cash|change[d]?|tender(?:ed)?|paid|payment|kembali(?:an)?|tunai|card|visa|master(?:card)?|debit|credit|contanti|bar|"
                     r"rückgeld|ruckgeld|efectivo|cambio|edc)" + _E + r"|找\s*零|[現现]\s*金|收\s*款|お\s*預\s*り|お\s*釣\s*り"),
    ("discount", _B + r"(?:disc(?:ount)?|diskon|saving|voucher|promo|coupon|rabatt)" + _E + r"|折\s*扣|[優优]\s*惠"),
    ("service", _B + r"(?:service\s*(?:charge|chrg|chg)?|svc\s*(?:chg|charge)?|serv\.?)" + _E + r"|服\s*務\s*費|服\s*务\s*费"),
    ("rounding", _B + r"(?:round(?:ing)?|pembulatan)" + _E),
    ("cashier", _B + r"(?:cashier|server|operator|staff|clerk|kasir)" + _E + r"|收\s*銀\s*員|收\s*银\s*员"),
]
_KRX = [(slot, re.compile(rx, re.I)) for slot, rx in KEYS]
TYPE = {"doc_no": "code", "date": "date", "due_date": "date", "delivery_date": "date", "time": "time", "buyer": "text",
        "seller": "text", "name": "text", "tax_id": "taxid", "buyer_tax_id": "taxid", "address": "text", "phone": "phone", "fax": "phone",
        "bank": "any", "subtotal": "amount", "tax": "amount", "total": "amount", "payment": "amount", "discount": "amount",
        "tips": "amount", "service": "amount", "rounding": "amount", "count": "qty",
        "from": "text", "to": "text", "vehicle_no": "any", "seat": "any", "fare": "amount", "ticket_type": "any", "end_time": "time",
        "distance": "any", "meter": "any", "remark": "any", "payment_method": "any", "issuer": "any", "buyer_left": "text",
        "dep_after": "time", "arr_after": "time", "vehicle_left": "any", "print_date": "date",
        "cashier": "any", "col_item": "text", "col_qty": "qty", "col_unit_price": "amount", "col_tax_rate": "rate", "other": "any"}
COLUMN_SLOTS = {"col_item", "col_qty", "col_unit_price", "col_tax_rate", "col_spec"}
LEFT_SLOTS = {"issuer", "buyer_left", "dep_after", "arr_after", "vehicle_left"}   # [Phase 20] 值在 key 的左邊（同一列）
NO_VALUE = {"skip"}                                     # 只是修飾語，不配值
# 欄頭也可能是一般的 key（增值税发票的「金額 / 稅額」在表頭，值在合計列）→ 同一列右邊沒有值時，往下同一欄找
COLUMN_LIKE = {"subtotal", "tax", "col_tax_rate", "col_unit_price", "col_qty"}
SECTION_SLOTS = {"name": "{}", "tax_id": "{}_tax_id", "address": "{}_addr", "phone": "{}_phone", "bank": "{}_bank"}

# [Phase 20] 日期後面黏著時間（「2021-12-2818:51:00」）：日只取 2 位，讓後面的「18:51」是時間
_DATE_RX = re.compile(r"\d{1,4}\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*(?:\d{1,2}(?=\d{1,2}\s*:\s*\d{2})|\d{1,4})|"
                      r"\d{1,2}\s*[-/ .]?\s*(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
                      r"\.?[-/ ,.]*\d{2,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{2,4}", re.I)
_TIME_RX = re.compile(r"(?<!\d)\d{1,2}\s*[:.]\s*\d{2}(?:\s*[:.]\s*\d{2})?(?!\d)")
_AMT_RX = re.compile(r"(?<![A-Za-z])[-(]?\s*(?:rm|rp|usd|myr|idr|sgd|nt\$|\$|€|£|¥|￥)?\s*\d[\d,.\s]*\d(?:\s*[-)])?(?![A-Za-z]{2})|(?<![\d.])\d(?![\d.])", re.I)


def norm(t: str) -> str:
    return unicodedata.normalize("NFKC", t or "").strip()


# 表單上印好的欄位字（不是填進去的值）：「縣市」「註記欄」「簽章」… → 不能當值（師大單據：地址 → 縣市、買受人 → 註記欄）
_FORM_LABEL = re.compile(r"^(?:[縣县]\s*市|[鄉乡]\s*[鎮镇](?:\s*市\s*[區区])?|[市區区]|路\s*街|段|巷|弄|[號号]|[樓楼]|[註注]\s*[記记]\s*[欄栏]?|"
                         r"[備备]\s*[註注](?:\s*[欄栏])?|[簽签]\s*章|蓋\s*章|印\s*章|[收存]\s*[執执據据根]\s*[聯联]|年|月|日|元|[張张]|[頁页]|"
                         r"[營营]\s*[業业]\s*人|[買买]\s*受\s*人|負\s*責\s*人|[統统]\s*一\s*[編编]\s*[號号]|[專专]\s*用\s*章)$")


_CN_AMT = re.compile(r"[壹貳贰參叁肆伍陸陆柒捌玖拾佰仟萬万零]{2,}.*[元圓圆整]|[元圓圆]\s*整")


def vtype_ok(kind: str, v: str) -> bool:
    """值的型別是否相容。"""
    t = norm(v)
    if not t or re.fullmatch(r"[\W_]+", t) or _FORM_LABEL.match(t.strip(" :：")):
        return False
    digits = sum(ch.isdigit() for ch in t)
    letters = len(re.findall(r"[A-Za-z一-鿿]", t))
    if kind == "amount":
        # 像錢：有小數兩位 / 千分位 / 幣別符號，或至少 2 位數；百分比、超過 11 位的連續數字（代碼、條碼）、日期、時間都不是
        # 只把「冒號」的時間排除：58.22 是金額，不是 58 分 22 秒
        if "%" in t or re.search(r"\d{12,}", t.replace(" ", "")) or _DATE_RX.search(t) or \
                re.fullmatch(r"\d{1,2}\s*:\s*\d{2}(?:\s*:\s*\d{2})?\s*(?:am|pm)?", t.strip(), re.I):
            return False
        # 代碼不是錢：去掉幣別後還有英文字又有 5 位以上數字（dd4298…(00001,…)、條碼），或連續 10 位以上數字
        bare = re.sub(r"(?i)(?<![A-Za-z])(?:rm|rp|usd|myr|idr|sgd|nt\$?|eur|aed|hkd|cny|rmb|jpy|twd)(?![A-Za-z])|[$€£¥￥]", "", t)
        if (re.search(r"[A-Za-z]", bare) and digits >= 5) or re.search(r"\d{10,}", bare.replace(" ", "")):
            return False
        money = re.search(r"\d[.,]\d{2}(?!\d)|\d{1,3}(?:[.,]\d{3})+(?!\d)|[$€£¥￥]|(?<![A-Za-z])(?:rm|rp|nt\$?)\s*\d|\d{2,}", t, re.I)
        if _CN_AMT.search(t):
            return True                                  # [Phase 20] 國字大寫金額（「捌百捌拾元整」）
        return bool(money) and letters <= max(3, len(t) // 3)
    if kind == "qty":
        return bool(re.fullmatch(r"[-\d.,\s]{1,8}(?:pcs|x|個|件)?", t, re.I))
    if kind == "rate":
        return bool(re.search(r"\d\s*%|免[稅税]|不征[稅税]", t)) or t.strip() in ("0", "0%")
    if kind == "date":
        return bool(_DATE_RX.search(t))
    if kind == "time":
        return bool(_TIME_RX.search(t))
    if kind == "phone":
        return digits >= 7 and letters <= 4
    if kind == "taxid":
        return len(re.sub(r"[^0-9A-Za-z]", "", t)) >= 8 and digits >= 6
    if kind == "code":
        return digits >= 3 and len(t) <= 30
    if kind == "text":
        return letters >= 2 and digits <= letters * 2
    return True


_PAREN_GLOSS = re.compile(r"(?:\s*[\(（]\s*[A-Za-z][^)）]{0,25}[\)）]){1,2}")


def _key_spans(t: str) -> List[Tuple[int, int, str]]:
    """一行文字裡的 key 片段（最長、最左、不重疊）。
    [Phase 20] 中文 key 後面緊接的括號英文（「聯絡電話(Tel.)」「車資(Total,$)」）是同一個 key 的說明 → 併進 key（括號裡的 Tel 不再算另一個 key）。"""
    found = []
    for slot, rx in _KRX:
        for m in rx.finditer(t):
            if m.end() > m.start():
                e = m.end()
                if re.match(r"[一-鿿]", t[e - 1]):
                    g = _PAREN_GLOSS.match(t, e)
                    e = g.end() if g else e
                found.append((m.start(), e, slot))
    found.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    out: List[Tuple[int, int, str]] = []
    for s, e, slot in found:
        if all(e <= a or s >= b for a, b, _ in out):
            out.append((s, e, slot))
    return sorted(out)


_CLF: Any = None


def _key_clf():
    """[Phase 20] key 分類器（字元 n-gram ＋ 邏輯迴歸，data/kv_keys.pkl）；KV_CLF=0 關閉。"""
    global _CLF
    if _CLF is None:
        p = Path(__file__).parent / "data" / "kv_keys.pkl"
        try:
            _CLF = pickle.load(open(p, "rb")) if p.exists() and os.environ.get("KV_CLF", "1") == "1" else False
        except Exception:                                # noqa: BLE001
            _CLF = False
    return _CLF or None


def _clf_span(t: str) -> List[Tuple[int, int, str]]:
    """詞庫找不到 key 時：一行開頭的英文字（數字 / 幣別之前）交給 key 分類器判斷是不是 key、是哪一種。
    只用在英文開頭（分類器是用英文 / 印尼文收據訓練的），機率 ≥ 門檻才算。"""
    m = re.match(r"^([^\d$€£¥￥#:：]{2,30})", t)
    k = _key_clf()
    if not m or not k or re.search(r"[一-鿿]", m.group(1)) or len(re.findall(r"[A-Za-z]", m.group(1))) < 2:
        return []
    x = re.sub(r"\s+", "", m.group(1)).upper()
    pr = k["clf"].predict_proba([x])[0]
    j = int(pr.argmax())
    slot = k["clf"].classes_[j]
    if slot == "nonkey" or pr[j] < k.get("thr", 0.6):
        return []
    return [(0, len(m.group(1).rstrip()), str(slot))]


def _sub_box(box, t: str, s: int, e: int):
    """字元 s..e 在整行框裡的位置（依字元比例；全形字算 2）。"""
    w = [2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in t]
    tot = max(1, sum(w))
    x0, y0, x1, y1 = box
    a = x0 + (x1 - x0) * sum(w[:s]) / tot
    b = x0 + (x1 - x0) * sum(w[:e]) / tot
    return [round(a), y0, round(b), y1]


def merge_spaced(lines: List[Dict[str, Any]], h: float) -> List[Dict[str, Any]]:
    """表單常把標籤字拉開（「名　　稱：」「合　　計」）→ OCR 拆成好幾個框。
    同一列、相距 ≤ 6 行高、合起來剛好是一個 key 的短框 → 併成一個框（只在合起來是 key 時才併，不動其他文字）。
    [Phase 21] 兩個單字框中間沒有別的框時距離放寬到 14 行高（「總　　　　計」）；合起來不是 key 時，
    用兩個框的辨識候選（alts）驗證是不是讀錯的 key（key_fuzzy：「全｜額」→「金額」）。"""
    out = [dict(ln) for ln in lines if ln.get("box") and (ln.get("text") or "").strip()]
    split = []                                   # [Phase 22] 直排的多字框（「電 話」「傳 真」上下兩列的第一個字被連成一個直排框「電傳」）
    for ln in out:                               # → 每個字一個框（上到下），之後與右邊同一列的框合併成「電話：…」「傳真：…」
        x0, y0, x1, y1 = ln["box"]
        t = norm(ln["text"]).replace(" ", "")
        if 2 <= len(t) <= 4 and re.fullmatch(r"[一-鿿]+", t) and (y1 - y0) >= 1.6 * h and (x1 - x0) <= 1.3 * h \
                and abs((y1 - y0) / len(t) - h) <= 0.45 * h:
            step = (y1 - y0) / len(t)
            split += [{"text": c, "box": [x0, round(y0 + i * step), x1, round(y0 + (i + 1) * step)], "split_from": t} for i, c in enumerate(t)]
        else:
            split.append(ln)
    out = split
    changed = True
    while changed:
        changed = False
        out.sort(key=lambda l: (l["box"][1], l["box"][0]))
        for i, a in enumerate(out):
            ta = norm(a["text"]).replace(" ", "")
            if not (1 <= len(ta) <= 2 and re.match(r"[一-鿿]", ta)):
                continue
            right = [b for b in out if b is not a and _yov(a["box"], b["box"]) >= 0.5 and 0 <= b["box"][0] - a["box"][2] <= 6 * h]
            if not right and len(ta) == 1 and key_fuzzy.enabled():
                right = [b for b in out if b is not a and _yov(a["box"], b["box"]) >= 0.5 and 6 * h < b["box"][0] - a["box"][2] <= 14 * h
                         and len(norm(b["text"]).replace(" ", "")) == 1
                         and not any(c is not a and c is not b and _yov(a["box"], c["box"]) >= 0.5 and c["box"][0] >= a["box"][2]
                                     and c["box"][2] <= b["box"][0] for c in out)]
            if not right:
                continue
            b = min(right, key=lambda b: b["box"][0])
            tb = norm(b["text"]).replace(" ", "")
            joined = ta + tb
            fixed = None
            # [Phase 22] 右邊的框是「標籤的後半 ＋ 冒號 ＋ 值」（「話：(03)5545022~7」）也可以併：值在同一行，之後 segment 會切開
            head = re.match(r"[一-鿿]{1,3}\s*[:：]", tb)
            ok = (len(tb) <= 8 or bool(head)) and any(m.start() == 0 and m.end() >= len(ta) + 1 for _, rx in _KRX for m in [rx.match(joined)] if m)
            if not ok and len(tb) <= 2 and a.get("alts") and b.get("alts"):
                fixed = key_fuzzy.fix(joined, a["alts"][:len(ta)] + b["alts"][:len(tb)])
                ok = fixed is not None
            if ok:
                a2 = {"text": fixed[0] if fixed else ta + tb, "box": [min(a["box"][0], b["box"][0]), min(a["box"][1], b["box"][1]),
                                                                    max(a["box"][2], b["box"][2]), max(a["box"][3], b["box"][3])]}
                if fixed:
                    a2["key_raw"] = joined
                elif a.get("alts") and b.get("alts") and len(a["alts"]) >= len(ta) and len(b["alts"]) >= len(tb):
                    a2["alts"] = a["alts"][:len(ta)] + b["alts"][:len(tb)]     # 合起來的 key 也能換成標準寫法（「全額」→「金額」）
                out = [x for x in out if x is not a and x is not b] + [a2]
                changed = True
                break
    return out


def segment(lines: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """→ (keys, values)。key：{"text","slot","box","line","inline"}；value：{"text","box","line"}。"""
    keys, vals = [], []
    for li, ln in enumerate(lines):
        t, box = norm(ln.get("text") or ""), ln.get("box")
        if not t or not box:
            continue
        kraw = ln.get("key_raw")
        if ln.get("alts"):
            sp0 = [s for s in _key_spans(t) if s[0] == 0]
            if not sp0:
                fx = key_fuzzy.fix_text(t, ln["alts"])               # [Phase 21] 開頭是讀錯的 key（「早價」）→ 標準寫法（CTC 機率驗證）
                if fx:
                    kraw, t = fx
            elif re.fullmatch(r"[一-鿿]{2,8}", t[:sp0[0][1]]) and t[:sp0[0][1]] not in key_fuzzy.CANON:
                f = key_fuzzy.fix(t[:sp0[0][1]], ln["alts"])         # 詞庫容許的誤讀（「全額」）→ 同一個欄位的標準寫法才換
                if f and f[1] == sp0[0][2]:
                    kraw, t = t[:sp0[0][1]], f[0] + t[sp0[0][1]:]
        spans = _key_spans(t)
        kept, prev = [], 0                                           # 嵌在長描述裡的字（「移動聯通電信4G手機雙卡雙待」）不是 key：
        for s, e, slot in spans:                                     # 前面有 5 個以上中文或 10 個以上英文、後面又沒有冒號 → 當成值的一部分
            pre = t[prev:s]                                          # （「STORE TEL」「Eat-In Total」這種短修飾語不算）
            if slot not in LEFT_SLOTS and (len(re.findall(r"[一-鿿]", pre)) > 5 or len(re.findall(r"[A-Za-z]", pre)) > 10) \
                    and not t[e:].lstrip().startswith((":", "：")):   # 值在左邊的 key（「國立臺灣師範大學 台照」）：前面的字就是值
                continue
            if slot in LEFT_SLOTS and not re.fullmatch(r"[\s:：.,，。)）]*(?:[A-Za-z][A-Za-z .]{0,11})?", t[e:]):
                continue                                             # 但要在行尾（「已開立購票證明之車票…」的「開立」不是 key）
            if re.match(r"\s*[為是係之的請如]", t[e:]):
                continue                                             # 後面接「為 / 是 / 之…」是句子（「自由座車廂為第10至12節」），不是「key：值」
            if slot == "payment" and kept and kept[-1][2] == "payment_method":
                continue                                             # 「付款方式：現金」：付款方式後面的「現金 / 刷卡」是值，不是另一個 key
            kept.append((s, e, slot)); prev = e
        spans = kept
        if not spans:
            spans = _clf_span(t)                                         # [Phase 20] 詞庫沒有 → key 分類器（長尾：TOTAAL、AMT DUE…）
        if not spans:
            m = re.match(r"^([^\d:：]{1,24}?)\s*[:：]\s*(.*)$", t)      # 一般欄位：「交貨地點：xxx」「Cashier: Amy」
            if m and len(re.findall(r"[A-Za-z一-鿿]", m.group(1))) >= 2:
                spans = [(m.start(1), m.end(1), "other")]
        if not spans:
            vals += _split_value(t, box, li, 0, len(t))
            continue
        if spans and spans[0][0] > 0 and re.fullmatch(r"[一-鿿]{1,6}", t[:spans[0][0]].strip()) \
                and re.match(r"\s*[:：]", t[spans[0][1]:]) and spans[0][2] not in LEFT_SLOTS:
            s0, e0, sl0 = spans[0]                                   # [Phase 22]「受驗單位：…」：key = 印出來的整個標籤（不是詞庫的「單位」）
            spans[0] = (0, e0, "other" if sl0 in COLUMN_SLOTS or sl0 in ("col_spec",) else sl0)
        if spans[0][0] > 0:                                          # key 前面的文字（例如店名後接「TEL」）→ 值
            pre = t[:spans[0][0]].strip(" :：-|")
            if pre:
                vals += _split_value(t, box, li, 0, spans[0][0])
        for i, (s, e, slot) in enumerate(spans):
            nxt = spans[i + 1][0] if i + 1 < len(spans) else len(t)
            raw = t[e:nxt]
            v = _strip_sep(raw)
            vs = e + raw.find(v) if v else e
            k = {"text": t[s:e], "slot": slot, "box": _sub_box(box, t, s, vs if v else nxt), "line": li, "inline": None}
            if kraw and s == 0:
                k["key_raw"] = kraw                                  # [Phase 21] 原本讀到的字（「早價」）
            if v:
                parts = _split_value(t, box, li, vs, nxt)
                if len(parts) == 1:
                    k["inline"] = parts[0]
                else:                                                # 「合計 ¥2987.18 ¥507.82」：好幾個值 → 都放進候選，讓欄頭 / 別的 key 也能拿
                    vals += parts
            keys.append(k)
    return keys, vals


_MONEY2 = re.compile(r"[$€£¥￥]?\s*-?\d[\d,]*[.,]\d{2}(?!\d)")


def _strip_sep(s: str) -> str:
    """去掉 key 與值之間的分隔符號（空白、冒號、點線、等號）；但「.74」開頭的點是小數點，要留著。"""
    s = s.strip(" :：-|=")
    s = re.sub(r"^\.+(?!\d)", "", s).rstrip(".")
    return s.strip(" :：-|=")


def _split_value(t: str, box, li: int, s: int, e: int) -> List[Dict[str, Any]]:
    """一段值的文字裡如果同時有日期與時間、或有兩個以上的金額 → 拆成各自的值（框依字元比例）；否則整段一個值。"""
    seg = t[s:e]
    stripped = _strip_sep(seg)
    if not stripped:
        return []
    cuts = []
    dm = _DATE_RX.search(seg)
    tm = next((m for m in _TIME_RX.finditer(seg) if not dm or m.start() >= dm.end() or m.end() <= dm.start()), None)
    if dm:                                               # [Phase 20] 日期後面緊接的時間（「2021-12-2818:51:00」）：從日期結尾開始找
        m2 = _TIME_RX.search(seg[dm.end():])
        if m2 and m2.start() <= 2:
            tm = (dm.end() + m2.start(), dm.end() + m2.end(), m2.group(0))
    if dm and tm:
        cuts = [(dm.start(), dm.end(), dm.group(0)), tm if isinstance(tm, tuple) else (tm.start(), tm.end(), tm.group(0))]
    else:
        ms = list(_MONEY2.finditer(seg))
        if len(ms) >= 2:
            cuts = [(m.start(), m.end(), m.group(0)) for m in ms]
    if not cuts:
        off = seg.find(stripped)
        return [{"text": stripped, "box": _sub_box(box, t, s + off, s + off + len(stripped)), "line": li}]
    return [{"text": x.strip(), "box": _sub_box(box, t, s + a, s + b), "line": li} for a, b, x in sorted(cuts)]


def rows_dynamic(lines: List[Dict[str, Any]], alpha: float = 0.4) -> List[List[Dict[str, Any]]]:
    """[Phase 20] 動態中心點行聚類 ＋ X 排序（文化大學碩論 2026，〈自然場景下繁體中文營養標示之強健性 OCR 後處理演算法研究〉附錄 A）：
    cy = (ymin + ymax) / 2；T = α × H̄（H̄ = 全圖文字框高度的平均，α = 0.4）；框依 cy 由上而下，
    與「目前這一列的平均 cy」相差 ≤ T 就併入，否則開新列；每列依 xmin 由左到右 → Z 字型的閱讀順序。"""
    bs = [ln for ln in lines if ln.get("box")]
    if not bs:
        return []
    T = alpha * sum(b["box"][3] - b["box"][1] for b in bs) / len(bs)
    rows, cur = [], []
    for ln in sorted(bs, key=lambda l: (l["box"][1] + l["box"][3]) / 2):
        cy = (ln["box"][1] + ln["box"][3]) / 2
        if cur and abs(cy - sum((x["box"][1] + x["box"][3]) / 2 for x in cur) / len(cur)) > T:
            rows.append(cur)
            cur = []
        cur.append(ln)
    rows.append(cur)
    return [sorted(r, key=lambda l: l["box"][0]) for r in rows]


def _yov(a, b):
    return max(0, min(a[3], b[3]) - max(a[1], b[1])) / max(1, min(a[3] - a[1], b[3] - b[1]))


_ROW_MODE = "pair"


def _same_row(k, v, h, rk=None, rv=None):
    """同一列（容許拍照歪斜：中心高度差 ≤ 0.6 行高 ＋ 水平距離的 5%，約 3°）。
    [Phase 20 實驗] KV_ROWS=paper / or / and：改用 / 加上論文的動態行聚類（rk、rv = 兩個框所在 OCR 行的列編號；None → 只用兩兩判斷）。"""
    dx = max(0, v[0] - k[2])
    pair = _yov(k, v) >= 0.5 or abs((k[1] + k[3]) / 2 - (v[1] + v[3]) / 2) <= 0.6 * h + 0.05 * dx
    if rk is None or rv is None:
        return pair
    paper = rk == rv
    return paper if _ROW_MODE == "paper" else (pair or paper) if _ROW_MODE == "or" else (pair and paper)


def _dcy(k, v, h):
    """兩個框中心的高度差（以行高為單位，最多 1）：同一列的配對先比「對得多齊」，再比距離。"""
    return min(1.0, abs((k[1] + k[3]) / 2 - (v[1] + v[3]) / 2) / max(1, h))


def _xov(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) / max(1, min(a[2] - a[0], b[2] - b[0]))


def _sections(keys, H):
    """購買方 / 銷售方的區塊錨點：[(y, "buyer"|"seller")]，由上而下。"""
    return sorted((k["box"][1], k["slot"]) for k in keys if k["slot"] in ("buyer", "seller"))


def _section_of(k, anchors):
    """離 key 最近、在它上方（或同一列）的錨點。"""
    best = None
    for y, who in anchors:
        if y <= k["box"][3]:
            best = who
    return best


_GLOSS = re.compile(r"[A-Za-z][A-Za-z.,/&'()\s-]{1,30}")


def _gloss_lines(lines, h):
    """[Phase 20] 中英雙語標籤（台北捷運：「票種：」下一行「Card Type」）：中文 key 行正下方、左邊對齊的一行短英文
    是同一個 key 的說明 —— 不是值，也不是另一個 key（「Card No.」會被詞庫當成付款的 key）→ 從行裡拿掉，文字併進 key。
    至少兩個中文 key 行底下都有這種英文行（雙語版面）才做，避免把一般的英文值當成說明。→ (新的行, {新行號: 說明文字})"""
    hits = {}
    for i, ln in enumerate(lines):
        t = norm(ln["text"])
        if not (re.search(r"[一-鿿]", t) and not re.search(r"[A-Za-z]", t) and (_key_spans(t) or re.search(r"[:：]\s*$", t))):
            continue
        kb = ln["box"]
        g = [j for j, x in enumerate(lines) if j != i and _GLOSS.fullmatch(norm(x["text"])) and len(norm(x["text"]).split()) <= 4
             and x["box"][1] + x["box"][3] > kb[1] + kb[3] and x["box"][1] - kb[3] <= 0.8 * h     # 在 key 下方（框可以重疊一點）
             and (abs(x["box"][0] - kb[0]) <= 1.5 * h or _xov(kb, x["box"]) >= 0.5)]
        if len(g) == 1:
            hits[i] = g[0]
    if len(hits) < 2:
        return lines, {}
    drop = set(hits.values())
    new, gmap = [], {}
    for i, ln in enumerate(lines):
        if i in drop:
            continue
        if i in hits:
            gmap[len(new)] = norm(lines[hits[i]]["text"])
        new.append(ln)
    return new, gmap


_SUMMARY = ("total", "payment", "payment_method", "rounding", "discount", "tips", "count")


def _item_row_values(keys, vals, h):
    """[Phase 21] 明細表的品項列：品名欄頭（col_item）正下方 12 行高內、同一列在其他 ≥ 2 個欄頭（數量 / 單價 / 金額…）下面都有值 →
    這一格是品名，就算字像 key（「車資」「服務費」）也當值（三聯式：「車資 | 2 | 32381 | 64762」）。
    只有一個值的列（「小計 12.00」）不受影響。
    只認欄頭下的第一列：品名欄裡、欄頭與這個 key 之間還有別的字 → 是品項後面的合計列 / 賣方區（增值稅「合计」「名称」），不動；
    總計 / 付款 / 折扣類的 key 不會是品名（「Grand Total | 3 | 45.00」），也不動。"""
    heads = [k for k in keys if k["slot"] in COLUMN_SLOTS or k["slot"] in COLUMN_LIKE]
    item_heads = [k for k in heads if k["slot"] == "col_item"]
    if not item_heads or len(heads) < 3:
        return keys, vals
    cy = lambda b: (b[1] + b[3]) / 2
    drop = set()
    for ki, k in enumerate(keys):
        kb = k["box"]
        if k["slot"] in COLUMN_SLOTS or k["slot"] in COLUMN_LIKE or k["slot"] in _SUMMARY or k["inline"]:
            continue
        above = [c for c in item_heads if cy(kb) >= cy(c["box"]) + 0.5 * h and kb[1] - c["box"][3] <= 12 * h and _xov(c["box"], kb) >= 0.3]
        if not above:
            continue
        c0 = max(above, key=lambda c: cy(c["box"]))
        if any(o is not k and _xov(c0["box"], o["box"]) >= 0.3 and cy(c0["box"]) + 0.5 * h < cy(o["box"]) < cy(kb) - 0.5 * h
               for o in keys + vals):
            continue
        row = [v for v in vals if _same_row(kb, v["box"], h) and v["box"][0] >= kb[2] - 0.5 * h]
        cols = {id(c) for c in heads if c["slot"] != "col_item" and c["box"][3] <= kb[1] + 0.3 * h
                and any(_xov(c["box"], v["box"]) >= 0.3 for v in row)}
        if len(cols) >= 2:
            drop.add(ki)
    if not drop:
        return keys, vals
    vals = vals + [{"text": keys[i]["text"], "box": keys[i]["box"], "line": keys[i]["line"]} for i in sorted(drop)]
    return [k for i, k in enumerate(keys) if i not in drop], vals


def pairs(lines: List[Dict[str, Any]], width: Optional[int] = None, height: Optional[int] = None) -> List[Dict[str, Any]]:
    hs = sorted(max(1, ln["box"][3] - ln["box"][1]) for ln in lines if ln.get("box")) or [20]
    h = hs[len(hs) // 2]
    lines = merge_spaced(lines, h)
    lines, gmap = _gloss_lines(lines, h)
    keys, vals = segment(lines)
    for k in keys:                                       # 雙語說明併進該行的第一個 key
        if k["line"] in gmap:
            k["text"] = k["text"] + " " + gmap.pop(k["line"])
    if key_fuzzy.enabled():
        keys, vals = _item_row_values(keys, vals, h)
    if not keys:
        return []
    W = width or max(ln["box"][2] for ln in lines if ln.get("box"))
    anchors = _sections(keys, height)
    global _ROW_MODE                                     # [Phase 20 實驗] 同一列的判斷：pair（預設）/ paper / or / and；α = KV_ALPHA
    _ROW_MODE = os.environ.get("KV_ROWS", "pair")
    rid: Dict[int, int] = {}
    if _ROW_MODE != "pair":
        ids = {id(ln): r for r, row in enumerate(rows_dynamic(lines, float(os.environ.get("KV_ALPHA", "0.4")))) for ln in row}
        rid = {i: ids[id(ln)] for i, ln in enumerate(lines) if id(ln) in ids}
    # 「key 本身是值」的情況（店名旁邊的 TEL 等）：沒有被當成 key 的行才是候選值；key 行裡的行內值也可以給別的 key
    pool = [dict(v, id=i) for i, v in enumerate(vals)]
    edges = []
    for ki, k in enumerate(keys):
        kind = TYPE.get(k["slot"], "any")
        kb = k["box"]
        if k["slot"] in NO_VALUE or (k["slot"] in ("buyer", "seller") and kb[3] - kb[1] > 1.5 * (kb[2] - kb[0]) and len(k["text"]) >= 2):
            continue                                                        # 直書的「購買方 / 銷售方」只是區塊標籤，不配值
        if k["inline"] and k["slot"] not in LEFT_SLOTS and vtype_ok(kind, k["inline"]["text"]):
            edges.append((3.0, ki, ("inline", ki), k["inline"], "inline"))  # 同一段文字裡的「key：值」最可信
            continue
        if k["slot"] in COLUMN_SLOTS and k["slot"] != "col_tax_rate":
            # 明細欄頭（品名 / 數量 / 單價）的值是每一列（交給明細表）；[Phase 20] 配對只給正下方第一格（單一品項的收據：「數量 → 11」），
            # 分數最低，不跟其他 key 搶
            below = [v for v in pool if vtype_ok(kind, v["text"]) and -0.3 * h <= v["box"][1] - kb[3] <= 2.5 * h and _xov(kb, v["box"]) >= 0.3]
            if below:
                v = min(below, key=lambda v: v["box"][1])
                edges.append((0.6 - 0.01 * max(0, v["box"][1] - kb[3]) / max(1, h), ki, v["id"], v, "column"))
            continue
        if k["slot"] in LEFT_SLOTS:                                         # 「台灣高速鐵路 發行」：只找同一列左邊
            for v in pool:
                vb = v["box"]
                if vtype_ok(kind, v["text"]) and _same_row(kb, vb, h, rid.get(k["line"]), rid.get(v["line"])) and vb[2] <= kb[0] + 0.5 * h:
                    gap = max(0, kb[0] - vb[2]) / max(1, W)
                    edges.append((2.0 - 0.5 * _dcy(kb, vb, h) - 0.2 * gap, ki, v["id"], v, "left"))
            continue
        for v in pool:
            vb = v["box"]
            if not vtype_ok(kind, v["text"]):
                continue
            if k["slot"] in COLUMN_LIKE and vb[1] > kb[3] + 0.5 * h and _xov(kb, vb) >= 0.3:
                # 欄頭 → 同一欄往下：值所在的列有「合計 / total」→ 那就是這一欄的合計（先給欄頭，不讓合計列的 key 拿走）；
                # 有幣別符號（¥2987.18）的通常是合計列（增值税发票的金額常印得比「合計」字高，不能只靠同一列）
                dy = (vb[1] - kb[3]) / max(1, h)
                on_total_row = any(t["slot"] == "total" and _same_row(t["box"], vb, h, rid.get(t["line"]), rid.get(v["line"]))
                                   and t["box"][2] <= vb[0] for t in keys)
                cur = bool(re.search(r"[$€£¥￥]", v["text"]))
                edges.append((1.0 + 0.6 * cur + 1.5 * on_total_row - 0.0001 * dy, ki, v["id"], v, "column"))
            elif _same_row(kb, vb, h, rid.get(k["line"]), rid.get(v["line"])) \
                    and (vb[0] >= kb[2] - 0.5 * h or (vb[0] > (kb[0] + kb[2]) / 2 and (vb[0] + vb[2]) / 2 > kb[2])):
                # 同一列右邊（容許歪斜；[Phase 20] 手寫 / 歪斜的框可能和 key 的框重疊一點：值從 key 的後半開始、中心在 key 右邊也算）
                gap = max(0, vb[0] - kb[2]) / max(1, W)
                edges.append((2.0 - 0.5 * _dcy(kb, vb, h) - 0.2 * gap, ki, v["id"], v, "right"))
            elif kind == "text" and vb[0] >= kb[2] - 0.5 * h and vb[0] - kb[2] <= 3 * h and vb[1] < kb[1] \
                    and vb[3] > kb[1] + 0.15 * (kb[3] - kb[1]) and (vb[1] + vb[3]) / 2 >= kb[1] - h:
                # [Phase 20] 手寫的值常寫在印刷標籤的右上方（「買受人：」的名字寫在線上，比標籤高半行）；分數低於同一列與正下方
                gap = max(0, vb[0] - kb[2]) / max(1, W)
                edges.append((1.45 - 0.2 * gap, ki, v["id"], v, "right"))
            elif vb[1] >= kb[3] - 0.3 * h and vb[1] - kb[3] <= 2.5 * h and (_xov(kb, vb) > 0 or abs(vb[0] - kb[0]) <= 3 * h):
                dy = (vb[1] - kb[3]) / max(1, h)                            # 正下方附近（欄頭的正下方通常是第一筆明細，分數低一點）
                edges.append(((1.2 if k["slot"] in COLUMN_LIKE else 1.5) - 0.2 * dy, ki, v["id"], v, "below"))
    # [Phase 20] 國字大寫金額只當備援：同一個 key 旁邊也有阿拉伯數字金額時用數字（「价税合计(大写) 叁仟…圆整 (小写)¥3495.00」）
    edges = [(s - 0.3 if TYPE.get(keys[ki]["slot"]) == "amount" and _CN_AMT.search(norm(v["text"])) and not re.search(r"\d", v["text"])
              else s, ki, vid, v, how) for s, ki, vid, v, how in edges]
    edges.sort(key=lambda e: -e[0])
    used_k, used_v, out, srcs = set(), set(), [], []
    for score, ki, vid, v, how in edges:
        if ki in used_k or vid in used_v:
            continue
        used_k.add(ki); used_v.add(vid)
        srcs.append(v)
        k = keys[ki]
        slot = k["slot"]
        if slot in SECTION_SLOTS:
            who = _section_of(k, anchors)
            slot = SECTION_SLOTS[slot].format(who) if who else slot
        # [Phase 20] 值本身說明了它是什麼（論文「單位退避」的想法）：「全票：165元」是票價；「班次：12:10:00」是發車時間
        if slot == "ticket_type" and re.search(r"[元圓]|NT\$|\$", v["text"]) and vtype_ok("amount", v["text"]):
            slot = "fare"
        elif slot == "issuer" and _DATE_RX.search(v["text"]):
            slot = "date"                                    # 「2019/12/24發行」：發行日期，不是發行者
        elif slot == "vehicle_no" and re.fullmatch(r"\d{1,2}\s*:\s*\d{2}(?:\s*:\s*\d{2})?", v["text"].strip()):
            slot = "time"
        out.append({"key": k["text"], "slot": slot, "value": v["text"], "key_box": k["box"], "value_box": v["box"],
                    "score": round(score, 3), "how": how, **({"key_raw": k["key_raw"]} if k.get("key_raw") else {})})
    # [Phase 20] 兩段式 key（「啟程站/時間」）：配到站名後，緊接在它下方 / 右邊、沒被別的 key 用掉的日期時間也屬於這個 key
    for o in out:
        if o["slot"] in ("from", "to") and re.search(r"/\s*[時时日]", o["key"]) and o["value_box"]:
            vb = o["value_box"]
            nxt = [v for v in pool if v["id"] not in used_v and (_DATE_RX.search(v["text"]) or _TIME_RX.search(v["text"]))
                   and ((-0.3 * h <= v["box"][1] - vb[3] <= 1.0 * h and abs(v["box"][0] - vb[0]) <= 1.5 * h)
                        or (_same_row(vb, v["box"], h) and 0 <= v["box"][0] - vb[2] <= 3 * h))]
            if nxt:
                v = min(nxt, key=lambda v: (v["box"][1], v["box"][0]))
                same = sorted([w for w in pool if w["line"] == v["line"] and w["id"] not in used_v
                               and (_DATE_RX.search(w["text"]) or _TIME_RX.search(w["text"]))], key=lambda w: w["box"][0])   # 同一行拆成的日期 ＋ 時間一起
                for w in same:
                    used_v.add(w["id"])
                    o["value"] = o["value"] + " " + w["text"]
                    vb = [min(vb[0], w["box"][0]), min(vb[1], w["box"][1]), max(vb[2], w["box"][2]), max(vb[3], w["box"][3])]
                o["value_box"] = vb
    # [Phase 20] 時間 key 的值是「日期 時間」被拆開的後半（「上車(Start): 2022-04-10 12:27」）：同一行、在 key 與時間之間、
    # 沒被別的 key 用掉的日期也屬於這個 key（日期在 key 左邊的「12/05/2018 Time: 10:31」不算）
    for o, v in zip(out, srcs):
        if TYPE.get(o["slot"]) == "time" and not _DATE_RX.search(o["value"]) and "line" in v:
            prev = [w for w in pool if w["line"] == v["line"] and w["id"] not in used_v and _DATE_RX.search(w["text"])
                    and w["box"][0] >= o["key_box"][0] and w["box"][2] <= v["box"][0] + 0.5 * h]
            if prev:
                w = max(prev, key=lambda w: w["box"][2])
                used_v.add(w["id"])
                o["value"] = w["text"] + " " + o["value"]
                vb = o["value_box"]
                o["value_box"] = [min(vb[0], w["box"][0]), min(vb[1], w["box"][1]), max(vb[2], w["box"][2]), max(vb[3], w["box"][3])]
    # 有 key 但找不到值：也列出來（value = None），網頁可以標成「有 key 沒有值」
    for ki, k in enumerate(keys):
        kb = k["box"]
        anchor = k["slot"] in ("buyer", "seller") and kb[3] - kb[1] > 1.5 * (kb[2] - kb[0])
        if ki not in used_k and k["slot"] not in COLUMN_SLOTS and k["slot"] not in NO_VALUE and not anchor:
            out.append({"key": k["text"], "slot": k["slot"], "value": None, "key_box": k["box"], "value_box": None, "score": 0.0, "how": None,
                        **({"key_raw": k["key_raw"]} if k.get("key_raw") else {})})
    out.sort(key=lambda p: (p["key_box"][1], p["key_box"][0]))
    return out
