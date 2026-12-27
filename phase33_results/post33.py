"""Phase 33（200）：kvllm33 的機率 → 配對，加上我們標註規則裡「一定成立」的幾條通用規則（不用 GPU）。
原因：公開資料集把「Date: 26-Aug-2019」整行標成值，模型在外文單據上常常照那個習慣 → 沒切開；幣別與金額被 OCR 分成兩行 → 值少了幣別。
只處理模型自己沒有切開 / 沒有配好的地方，模型已經切成 key ＋ 值的行不動：
  1. 冒號：一段文字裡有「標籤：值」→ 切成 key ＋ 值（時間 15:17、網址不算）；標籤前面黏著別的字 → 取字典裡最長的結尾
  2. 字典：一段的開頭是訓練資料裡的標籤、後面隔著空白或直接接數字 / 幣別，而且剩下的有數字 → 切開
  3. 模型說這一段是 key、但沒有任何值連到它，而且結尾是有數字的一小段（Car 1、Tafel #14）→ 切開
  4. 幣別自成一段（JPY、TWD、RM、¥）、右邊緊接著金額 → 併進那個值；幣別不能當 key
  6. 雙語標籤：key 是中文、值是「英文 ＋ 有數字的一段」，而且「中文＋英文」在字典裡（車次 ＋ Train 678）→ 英文併進 key
  5. 值的下一行（對齊、緊接著）連到同一個 key，而且第一行在 key 的右邊 → 接成多行的值
     值以街道用字（Calle、Rua、P.O. Box）或付款條件（Net 60）開頭 → 規則 2 不切
 17. 地址類的標籤（Ship to、Buyer、地址…）：值在標籤下面也一樣接（訓練答案約八成是合併的）、最多 6 行
  7. 標籤後面緊接句點（NO.nnnnnnnn）→ 句點算標籤的一部分（訓練頁 38 組裡 34 組這樣標）
  8. key 是「合計 2項 金額」→ 兩組：合計 → 2項、金額 → 值
  9. 保底：有欄名列（≥ 3 欄、≥ 2 個字典標籤）的表格，≥ 3 列、≥ 8 格，模型卻很少輸出（< 30%）→ 照欄位對齊配上欄名、合計列配列名
     （單獨用在國外訓練頁的精確率 70%、國內的雙語欄名會錯 → 只在模型整張表都沒輸出時用）
 10. 模型說「這是值、它的標籤是那一段」（機率 ≥ 0.9），那一段卻被判成一般文字 → 當成標籤（自由座車廂 → 10~12節）
 11. 值已經被 2 切開（Seat 9C → Seat ＋ 9C）→ 原本連到的那一段（Car 1）不算有值，再切一次
 12. 雙語標籤：中文標籤連到「英文標籤 ＋ 值」（車次 → Train 678）→ 車次 Train → 678
 13. 序、機、員的值只取第一個空白之前的號碼（序000153 0001：後面是另一個沒有標籤的號碼；訓練答案 35 組的值全都沒有空白）
 14. 「數字 ＋ 一個中文字」（1車、2天）、「第一聯」、單獨的年 / 月 / 日 / 號 / 元 不是標籤 → 丟掉（訓練答案 882 種標籤裡沒有這種）；值只有底線（空白欄）、只有印好的單位 元 / 度 → 是空的，也丟掉
 15. 保底：整段就是字典標籤、模型完全沒配，同一列右邊最近的一段是還沒用掉的純金額 / 純數字（≤ 15 個字高）→ 配起來（單獨用在訓練頁的精確率：國外 88%、國內 70%）
 16. 小數後面緊接著（同一行、沒有空白）一段只有 0 → 是小數的尾零（33.68｜0｜1.00 → 33.680、1.00）
 19. 中文大寫金額一格印一個字、被切成好幾段（壹｜千肆｜百伍拾）→ 同一列、同一個標籤的接成一個值（包含中間沒連到的大寫數字）
 20. 模型沒切開的一行值，正上方緊接著一列欄名（Date｜Time｜Num ／「18/03/18 15:17 06051」）→ 用空白切，每塊都要碰到自己的欄名、都要有數字，才切開各配各的（訓練頁：切對 4、誤切 0；公開資料 25 對 3）
 21. 欄名底下已經有 ≥ 3 個有數字的值，又有一個沒有數字的「值」在欄名正上方（FOB SHANGHAI ／ TOTAL AMOUNT）→ 是欄名的上半行，併進欄名（訓練頁 708 欄裡沒有一個值在欄名上面）
 22. 長表格：越下面的列，模型連到欄名的機率越低 → 沒有連到任何 key（< 0.5）的數字值，正上方同一欄、同格式的值已經連到上方的欄名、中間沒有別的欄名 → 沿用（訓練頁：沒有列名的格子 160 對 3 錯）
 23. 上下兩列都是純數字（數量 2 ／ 1、金額 120 ／ 1580）→ 是兩格，不接成一個值（我們的規則是一格一組；訓練頁 53 個換行的值只有 2 個是「數字＋數字」，都是 0）
 18. 勾選框：值裡只留有勾的選項、都沒勾就不輸出（我們的標註規則；只用在 ds = tw / intl，公開資料集會把沒勾的選項也當成值）
 24. 標籤結尾的 - / = > → | ~ _ 是分隔符號 → 去掉；中文標籤（或去掉編號之後在字典裡的標籤）前面的編號「1.」「(2)」→ 去掉
 25. 值結尾的 , ; 、 · → 去掉；數字後面的句點、公司 / 商行 / 數字後面唯一的「。」、沒有左括號的「)」→ 去掉
 26. 雙語標籤、但中文和英文各有自己的值（車站 ⇒ 板橋 ／ Station ⇒ Banqiao）→ 分成兩組
 27. 金額右邊緊接著的稅別字母 / 幣別 / 單位自成一段 → 併進那個值（離下一個金額比較近、或已經有幣別 → 不併；7 位以上、沒有千分位的是編號，字母 / 單位也不併）
 28. 同一列、都在標籤右邊的幾段（同一個標籤）→ 接成一個值；金額＋金額是兩格，不接；件數＋金額要接（1項 $150）；單獨一個大寫字母＋金額 → 字母是標籤的稅別（訓練頁：60 接、18 分）
 29. 標籤在左、值是右邊對齊的好幾行（最多 15 行）→ 接起來，編號的條列也算（訓練頁 51 / 51）
 30. 備註 / 注意事項 / Hinweise 這類標籤：後面對齊的文字行都算它的值；模型沒有配到值的，取正下方的文字（≥ 12 字）
 31. 公司名稱的正下方是「台北分公司」→ 同一個名稱，接起來；簽名欄印的 X 不是值 → 丟掉
 32. 有數字的一段被判成一般文字，但連結機率 ≥ 0.9、標籤在同一列的左邊、那個標籤還沒有值 → 是值（Fuel Rebate → 0.50-）
 33. 值是日期、右邊緊接著一個還沒用掉的時間 → 同一個值；值是「金額 標籤 值」（2,00€ IVA incluído 23%）→ 拆成兩組
 34. 期間 / 期限的標籤：連到它的段照閱讀順序接起來剛好是「自…起至…止」→ 一個值
 35. 欄名在上、值在下的同一格：同一列的兩段（A｜19%），後一段不是金額 → 接；年月日拆成幾段（民國｜083｜年）→ 接（標過的 309 份：接 11、分 0；三段以上多半是勾選的選項，不接）；
     旁邊的欄都只有一列（單列的表格）而這一欄有兩列、不都是數字 → 是同一格換行，接（接 11、分 0；旁邊的欄也有兩列時不動：接 2、分 6）；值前面緊接著沒用掉的「民國」→ 併進日期
 36. 強制汽車責任保險證（法定表格，版面固定）：「定額給付」是值的一部分，標籤是左邊那一段（每一個人死亡）；「保險費」後面的「新台幣」是值的開頭；一張只有一輛車 → 車種、牌照 / 引擎 / 車身號碼的幾列接成一個值
 37. 值以「Tel. / Fax / No.＋號碼」開頭 → 那個字屬於標籤（4,477 組答案沒有例外）；標籤是「@ 15.0%」→ 是前一個值的稅率，後面的金額配同一個標籤
 38. 一列全是標籤（n ≥ 2 個）、正下方那一列剛好 n 段、沒有標籤 → 第 i 個標籤配第 i 段（標過的 309 份：60 處裡 57 處依序）；只在模型配得矛盾（兩段搶同一個標籤、這一列有標籤落空）時才改（整列往旁邊偏移的 ATM 明細、停車票）
 39. 預印表格：左邊一欄標籤（≥ 4 列）、右邊一欄值整欄往上 / 下偏了一段 → 有把握的連結（≥ 0.9）投票出偏移量，沒把握的值照同樣的偏移配標籤（和欣客運的車票：值高出標籤半列）
 40. 同一個標籤剛好連到一個純日期和一個純時間（分兩行印）→ 一個值（標過的 309 份：43 組都是合成一個值、0 組分開）
 41. 同一行緊接著的兩段都是標籤（或後一段只是幣別 / 單位、值在下面），值只連到其中一段 → 模型多切了一刀，併回同一個標籤（Montant｜TTC、PRIJS｜€）；兩段各自都是字典標籤、合起來不是的不併（V1 國外 ＋15 組、弄壞 0；驗證頁 ＋1、弄壞 0）
 42. 金額（兩位小數）後面緊接著單獨的「-」→ 併回金額（0.50-，折扣的負號印在後面）
python -I post33.py --raw a.pt[,b.pt] [--off 1,2] [--show 40] [--sets b3v6,intl_val]     在驗證頁上逐條比較（驗收指標）"""
import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_a, sys.argv = sys.argv, sys.argv[:1]
from metric33 import nk                                   # noqa: E402
KEY, VAL = 2, 3
ALL = tuple(range(1, 43))
CAPS = re.compile(r"[零○〇壹貳貮弐參叁叄肆伍陸柒捌玖拾佰仟萬億元圓整正角分百千十X×※\s]+")
OFF, ON = "□☐◻▢", "☑☒■◼▣✓✔√"                          # 沒勾、有勾的方框
TYPO = str.maketrans({**dict.fromkeys("’‘′‛", "'"), **dict.fromkeys("“”„‟″", '"'), **dict.fromkeys("–—―−‐‑", "-"), **dict.fromkeys("・•‧∙", "·")})      # 印刷體分不出來的同形標點 → 輸出統一成一種（驗收的答案也照這個打字）
LABF = Path(os.environ.get("P33", "D:/p33")) / "tw/labels33.json"
ABBR = ("NIP|BDO|KRS|PTU A|PTU B|PTU C|IČO|IČ|DIČ|IČ DPH|DKP|FIK|BKP|SPZ|RZ|OIB|PIB|JIB|EIK|ЕИК|CUI|CIF|C.I.F.|NIF|N.I.F.|NIE|DNI|NIPC|RUC|RFC|NIT|RUT|RIF|CUIT|CPF|CNPJ|KVK|KvK-nr.|KvK nr.|BTW-nr.|BTW nr.|Bonnr.|Bon nr.|Kaartnr.|Verkoper|"
        "Kassanr.|Klantnr.|Factuurnr.|UID|UID-Nr.|UID Nr.|USt-ID|USt-ID-Nr.|USt-IdNr.|USt.-ID-Nr.|St.-Nr.|St.Nr.|St-Nr.|StNr.|Steuer-Nr.|Steuernr.|HRB|Bon-Nr.|Bon Nr.|Beleg-Nr.|Kassen-Nr.|Kas-Nr.|Filial-Nr.|Markt-Nr.|Kd-Nr.|Kunden-Nr.|TA-Nr.|"
        "SIRET|SIREN|RCS|R.C.S.|NAF|APE|Code APE|TVA intra.|N° TVA|P.IVA|P. IVA|P.I.|C.F.|Cod. Fisc.|C.F./P.IVA|REA|Scad.|CVR|CVR-nr.|CVR nr.|SE-nr.|Org.nr.|Org nr|Org. nr.|Y-tunnus|PVM kodas|KMKR|Reg. nr.|VKN|TCKN|Sıra No|Fiş No|"
        "VAT No.|VAT Reg. No.|VAT Reg No|VAT Number|GST No.|GST Reg. No.|GST ID|GSTIN|SST No.|SST ID|TIN|EIN|UEN|BRN|ABN|ACN|Co. Reg. No.|Reg. No.|Tax Invoice No.|Tax Invoice|"
        "PNR|CIV|RIT|Sklep|Inrit|Uitrit|Rij|Raumnummer|SCH#|ST#|OP#|TE#|TR#|TC#|REG#|CHK#|TRN#|TRANS#|INV#|REF#|AUTH#|STORE#|CHECK#|TABLE#|ORDER#|POS#|AID|TVR|TSI|TID|MID|RRN|STAN|ATC|AUTH CODE|APPR CODE|AUTH NO.|TRACE NO.|BATCH NO.").split("|")     # 不會跟一般字撞在一起的官方縮寫（稅號、公司登記、票務、刷卡單）；types33x 只收 ≥ 4 個字母的詞
CUR = r"(?:NT\$?|N\.T\.\$?|TWD|USD|US\$|HK\$|HKD|JPY|CNY|RMB|EUR|GBP|SGD|S\$|MYR|RM|KRW|THB|AUD|CAD|CHF|IDR|Rp\.?|[$€£¥￥₩฿元])"
CUR1 = re.compile(rf"^\s*{CUR}\s*$")
AMT = re.compile(r"^[\s(\-–]*\d[\d,.\s]*\d?[)\-–]?(?:/\w+)?\s*$")
NUMV = re.compile(rf"^\s*(?:{CUR}\s*)?[-–(]?\d[\d,.]*\)?\s*(?:元|円|원|{CUR})?\s*$")
DAY, CLOCK = r"(?:民國)?\s*\d{1,4}\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,4}日?", r"\d{1,2}[:：]\d{2}(?:[:：]\d{2})?"
ONE = "序機員店站"                                        # 單字標籤：後面直接是數字才算（序000030 機01）
NUM = r"(?:account|invoice|order|number|no\.?|nr\.?|n[°º]\.?|id|code|date|time|amount|reg\.?)"
ADDR = re.compile(r"^(?:the )?(?:ship(?:ped|ping)?|bill(?:ed|ing)?|sold|invoiced?|deliver(?:ed|y)?|mail(?:ing)?|remit|return)\s*(?:to|address|from)\b|\b(?:buyer|seller|consignee|consignor|customer|client|shipper|exporter|importer|vendor|supplier|notify party|address|adresse|anschrift|direcci[oó]n|indirizzo|destinatario|endere[cç]o|cliente|kunde|rechnungsadresse|lieferadresse)\s*[:：]?$|(?:地址|住址|住所|所在地|주소)\s*[:：]?$", re.I)
NOTE = re.compile(r"備註|附註|注意|須知|說明|條款|聲明|\bnotes?\b|comment|remark|hinweis|bemerkung|anmerkung|warranty|garantie|terms|conditions|observa|avvertenz|opmerking|uwagi|pozn[aá]mk", re.I)
UNIT = re.compile(rf"^\s*(?:[A-Z*]{{1,2}}|TX|[元円원]|{CUR}|D\.?A\.?|Kč|zł|PLN|SEK|NOK|DKK|HUF|RON|CZK|Frs?|FCFA|kg|Kw)\s*$")          # 金額右邊的稅別字母、幣別、單位
AMT2 = re.compile(rf"{CUR}\s*\d|\d[.,]\d\d(?!\d)")                                 # 文字裡已經有金額
DIG = re.compile(r"^\s*[+(]?\d[\d\s,./:()\-–*#]*[\dA-Za-z)]?\s*$")                    # 整段都是數字（數量、金額、日期、電話、編號）
DATE = re.compile(r"^\s*(?:\d{4}|\d{1,3})\s*[-/.年]\s*\d{1,2}\s*[-/.月]\s*\d{1,4}\s*日?\s*$")
TIME = re.compile(r"^\s*\d{1,2}\s*[:：]\s*\d{2}(?:\s*[:：]\s*\d{2})?\s*(?:[AaPp]\.?[Mm]\.?|Uhr|[hH])?\s*$")
YEAR = re.compile(r"^\s*(?:FY\s*)?(?:19|20)\d\d(?:\s*[-–/]\s*\d{2,4})?\s*$")
SUM = re.compile(r"合計|小計|總計|總額|TOTAL|SUMME|TOTALE|SUBTOTAL|합계|総計", re.I)
STREET = re.compile(r"^\s*(?:(?:calle|plaza|avenida|av\.?|avda\.?|paseo|rua|travessa|praça|largo|rue|avenue|boulevard|bd\.?|place|chemin|route|impasse|via|viale|piazza|corso|vicolo|street|road|p\.?\s?o\.?\s?box)\b|net\s*\d{1,3}\b(?![.,]\d))", re.I)     # 值本身的開頭（街道用字、付款條件 Net 60）→ 不當成標籤切開
BAD = re.compile(r"^第.聯|^https?$|^www", re.I)            # 冒號前面不是標籤的固定寫法（第二聯：扣抵聯）


def ticked(v):
    """值裡有勾選框 → 只留有勾的選項；都沒勾 → 空字串（方框在選項前面 □是 ☑否、後面 是□ 否√ 都可以；只有一個勾、沒有文字 → 不動）"""
    if not re.search(f"[{OFF}{ON}]", v) or not re.sub(rf"[{OFF}{ON}\s]", "", v):
        return v
    if v.rstrip()[-1] in OFF + ON:
        return " ".join(t.strip() for t, b in re.findall(rf"([^{OFF}{ON}]+)([{OFF}{ON}])", v) if b in ON)
    return " ".join(re.sub(r"\s+\d+\s*$", "", t).strip() for b, t in re.findall(rf"([{OFF}{ON}])([^{OFF}{ON}]*)", v) if b in ON)


def wide(c):
    return unicodedata.east_asian_width(c) in "WF"


def labels():
    """標籤字典：lex33、types33 的一般欄名 ＋ 我們規則的訓練資料（第一、二批、國外訓練頁）的 key ＋ 公開訓練資料裡 ≥ 5 份文件都當 key 用的文字（正規化後）"""
    import lex33
    import types33
    keep = lambda S: {k for k in S if re.search(r"[^\W\d_]", k) and (len(k) >= 3 or any(wide(c) for c in k) and len(k) >= 2 or k == "NO") and not CUR1.match(k)}     # noqa: E731
    tai = lambda S: S | {w.replace(a, b) for w in S for a, b in ("台臺", "臺台") if a in w}      # noqa: E731（新台幣 / 新臺幣兩種寫法都算）
    gen = keep({nk(w) for ws in (*lex33.words(), types33.words()) for w in ws}) | {w for w in keep(set(map(nk, types33.words(more=True)))) if len(w) >= 4}    # 後面這組 = types33x 的 11 種語言（短的詞容易撞到別的語言 → 只收 ≥ 4 個字母）
    gen |= {nk(v) for w in ABBR for u in (w, w.rstrip(".")) for v in (u, u.upper(), u.title())}
    gen |= {w.upper() for w in gen if len(w) >= 4 and re.search("[a-z]{3}", w)}      # 收據常整行大寫（BONNR.、WISSELGELD）
    if LABF.exists():
        return tai(set(json.loads(LABF.read_text(encoding="utf-8"))) | gen)
    from vlm33 import answers
    val = {json.loads(l)["doc"] for l in open("D:/p33/tw/intl_val.jsonl", encoding="utf-8")}   # 驗證頁不進字典
    own = {nk(k) for i, p in answers().items() if not i.startswith("b3_") and i not in val for k, _ in p}
    df = defaultdict(set)
    for f in ("D:/p33/aligned/train.jsonl", "D:/p33/extra/kvp10k/aligned/train.jsonl", "D:/p33/extra/sibr/aligned/train.jsonl"):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            for s in r["spans"]:
                if s[3] == KEY:
                    df[nk(r["lines"][s[0]]["text"][s[1]:s[2]])].add(f"{r['ds']}|{str(r['doc'])[:14]}")
    L = keep(own | {k for k, d in df.items() if len(d) >= 5})
    LABF.write_text(json.dumps(sorted(L), ensure_ascii=False), encoding="utf-8")
    return tai(L | gen)


def edge(t, i):
    """在 i 切開合不合理：左右不是同一個英文字 / 同一串數字的中間"""
    a, b = t[i - 1], t[i]
    return not (a.isalnum() and b.isalnum() and not wide(a) and not wide(b) and (a.isdigit() == b.isdigit()))


def tag(t, a, c, L):
    """t[a:c] = 數字後面緊接著標籤、中間沒有空白（1/1合計、0614店名、147.28元個人自理）→ 標籤的起點；不是這種 → None
    依序：最後一個數字之後的中文在字典裡 → 去掉開頭的單位 → 字典裡最長的結尾 → 最後一個數字之後的中文（≥ 2 字）。前面只有「字母＋數字」（h1合計）→ 不切"""
    if not re.search(r"\d\S*[㐀-鿿]$", t[a:c]) or nk(t[a:c]) in L or re.match(r"[A-Za-z]\w?[㐀-鿿]+$", t[a:c]):
        return None
    m = re.search(r"[\d\-*#]([元圓項個件張筆點]?)([㐀-鿿]*)$", t[a:c]); s = next((i for i in range(a + 1, c) if edge(t, i) and nk(t[i:c]) in L), None)
    if m and nk(m[1] + m[2]) in L:
        return a + m.start(1)
    if m and m[1] and len(m[2]) > 1:
        return a + m.start(2)
    return s if s is not None else a + m.start(1) if m and not m[1] and len(m[2]) > 1 else None


def colon(t, L):
    """→ [(key 起, key 迄, 值起, 值迄)]（t 的位置）"""
    cs = [m.start() for m in re.finditer("[:：]", t) if not (0 < m.start() < len(t) - 1 and t[m.start() - 1].isdigit() and t[m.start() + 1].isdigit()) and t[m.start() + 1:m.start() + 3] != "//"]
    out, st = [], 0
    for n, c in enumerate(cs):
        end = cs[n + 1] if n + 1 < len(cs) else len(t)
        ka, va, vb = st, c + 1, end
        if n + 1 < len(cs):                                # 中間 = 值 ＋ 下一個標籤：標籤 = 結尾連續沒有數字的詞（都沒有數字 → 最後一個詞）
            w = [m.start() for m in re.finditer(r"\S+", t[va:end])]
            k = len(w)
            while k > 0 and not re.search(r"\d", t[va + w[k - 1]:end].split()[0]):
                k -= 1
            k = k or len(w) - 1
            q = tag(t, va + w[-1], end, L) if w else None         # 頁：1/1合計：1個 → 最後一個詞裡黏著下一個標籤
            vb = q if q else va + w[k] if 0 < k < len(w) else va if len(w) <= 1 else end
            st = vb
        while ka < c and t[ka].isspace():
            ka += 1
        if nk(t[ka:c]) not in L:                          # 標籤前面黏著別的字：最後一個有數字的詞之後；中文長句 → 字典裡最長的結尾
            m = list(re.finditer(r"\S*\d\S*\s+", t[ka:c]))
            ka = ka + m[-1].end() if m and re.search(r"[^\W\d_]", t[ka + m[-1].end():c]) else ka
            if sum(map(wide, t[ka:c])) > 12 or re.search(r"[㐀-鿿)）\d][A-Za-z.]+$", t[ka:c]) and nk(t[ka:c]) not in L:
                s = next((i for i in range(ka + 1, c - 1) if edge(t, i) and nk(t[i:c]) in L), None)
                ka = s if s is not None else ka
            ka = tag(t, ka, c, L) or ka
            if out and c - ka >= 3 and t[c - 1] in ONE and all(map(wide, t[ka:c])) and re.match(r"\s*\d", t[va:]) and not any(nk(t[i:c]) in L for i in range(ka, c - 1)):
                ka = c - 1                                 # 店號：268 台大小福機：002 → 標籤是最後那個字
        if re.search(r"[^\W\d_]", t[ka:c]) and nk(t[va:vb]) and len(t[ka:c].split()) <= 8 and c - ka <= 45 and not re.search("[，。；]", t[ka:c]) and not BAD.match(t[ka:c]):
            out.append((ka, c + 1, va, vb))
    return out


def head(t, p, L):
    """t[p:] 以字典標籤開頭、後面隔著空白或直接接數字 / 幣別 → 標籤的結尾；沒有 → None"""
    for i in range(min(len(t) - 1, p + 40), p + 1, -1):
        k = nk(t[p:i])
        if t[i - 1] in "#№" and t[i - 2].isspace():       # Store #1714 → 標籤 Store、值 #1714；SCH# 2 → 標籤 SCH#
            continue
        if (k in L or k[-1:] == "#" and k[:-1] in L) and edge(t, i) and (t[i].isspace() or t[i - 1].isspace() or (wide(t[i - 1]) or k in ("NO", "NO.") or len(k) >= 3 and t[i - 1] in ".#°º") and re.match(rf"[#\d]|{CUR}", t[i:])):
            return i
    return p + 1 if t[p] in ONE and p + 1 < len(t) and re.match(r"\s?[#A-Z]{0,3}\d", t[p + 1:]) else None


def prefix(t, L):
    """字典標籤 ＋ 有數字的值 → [(key 起, key 迄, 值起, 值迄)]；一行好幾組（場號0995 繳費機001 序AKL1775）就逐組切。
    不切：稅率（VAT 7%、Tax (10.0%)）屬於標籤的一部分；值太長（地址、句子）"""
    p, out = len(t) - len(t.lstrip()), []
    if STREET.match(t):
        return out
    m = re.fullmatch(r"\s*([^\W\d_]{3,})(\d{1,12})\s*", t)
    if m and not wide(t[m.end(1) - 1]) and nk(m[1]) in L:  # 空白沒讀到：Bon41 → Bon ＋ 41（整段只有標籤和數字才切）
        return [(m.start(1), m.end(1), m.start(2), m.end(2))]
    while p < len(t) - 1:
        i = head(t, p, L)
        if i is None:
            break
        m = re.match(rf"\s*(?:{NUM}\s+){{1,2}}(?=\S*\d)", t[i:], re.I)            # Bank | Account Number 1144 → 編號一類的詞併進標籤
        i += m.end() if m else 0
        m = re.match(rf"\s*(?:[^\W\d_]{{2,}}\.?\s+){{1,3}}(?=(?:{CUR}\s*)?\d[\d.,]*[.,]\d\d\s*(?:{CUR}|[A-Za-z]{{1,3}})?\s*$)", t[i:])      # CARTE | MANUELLE 72,10 eur → 金額前面的詞也是標籤
        i += m.end() if m and not wide(t[p]) else 0
        j = next((j for j in range(i + 1, len(t) - 1) if re.search(r"\d", t[i:j]) and (t[j - 1].isspace() or wide(t[j]) and not wide(t[j - 1])) and not t[j].isspace() and head(t, j, L)), len(t))
        if t[p] in ONE and i == p + 1:                     # 單字標籤的值只有一個詞（序046964 08/01）
            j = min(j, i + re.match(r"\s?\S+", t[i:]).end())
        v = t[i:j].strip()
        if not re.search(r"\d", v) or len(v.split()) > 3 or len(v) > 24 or v[0] in ",.、/-" or re.match(r"[(@]*\s*\d+(?:\.\d*)?\s*%", v) or v[-1] in ":：":
            break
        out.append((p, i, i, j)); p = j
    return out


def tail(t):
    """「Car 1」「Tafel #14」「2項」不算：前面是沒有數字的詞、最後一個詞有數字 → 切開的位置"""
    m = re.match(r"^\s*((?:[^\s\d]+\s+){1,4})(?=[#№]?\s?\S*\d\S*\s*$)", t)
    return m.end() if m and re.search(r"[^\W\d_]", m[1]) else None


def xs_of(text, box):
    w = [2.0 if wide(c) else 1.0 for c in text]
    tot, out, a = sum(w) or 1.0, [box[0]], 0.0
    for v in w:
        a += v
        out.append(box[0] + (box[2] - box[0]) * a / tot)
    return out


def table(tx, bx, L):
    """→ [[(欄名段, 值段, 第幾列)…]…]：每張表一個清單。欄的界線 = 相鄰欄名中間；一列要 ≥ 2 格；同一欄有兩段的那一格不算；自成一段的幣別不算一格（之後由規則 4 併進金額）；
    合計列（第一段是 Total… / 合計…、右邊全是金額）→ 列名配每一個金額"""
    R, out, n = [], [], 0
    for i in sorted(range(len(bx)), key=lambda i: (bx[i][1] + bx[i][3]) / 2):
        c, h = (bx[i][1] + bx[i][3]) / 2, bx[i][3] - bx[i][1]
        if R and abs(c - R[-1][0]) < 0.5 * min(h, R[-1][1]):
            R[-1][2].append(i)
        else:
            R.append((c, h, [i]))
    lab = [nk(t) in L for t in tx]; year = [bool(YEAR.match(t)) for t in tx]; cur = [bool(CUR1.match(t)) for t in tx]
    while n < len(R):
        c, h, r = R[n]; n += 1; r = sorted(r, key=lambda i: bx[i][0])
        if len(r) < 3 or sum(lab[i] for i in r) < 2 or any(re.search(r"\d", tx[i]) and not year[i] and not lab[i] for i in r) or sum(lab[i] or year[i] for i in r) < 0.6 * len(r):
            continue
        q = R[n][2] if n < len(R) else []
        if len(q) >= 2 and all(lab[i] or year[i] for i in q) and R[n][0] - c < 3 * h:             # 兩層欄名（Acct. Balance 底下是 2004-2005｜2005-2006）→ 用下面那層
            r = sorted([i for i in r if not any(min(bx[i][2], bx[j][2]) > max(bx[i][0], bx[j][0]) for j in q)] + q, key=lambda i: bx[i][0]); c = R[n][0]; n += 1
        ed = [(bx[a][2] + bx[b][0]) / 2 for a, b in zip(r, r[1:])]; T, m = [], n
        while m < len(R):
            c2, h2, q = R[m]; q = sorted([i for i in q if not cur[i]], key=lambda i: bx[i][0])
            if c2 - c > 5 * max(h, h2) or sum(lab[i] for i in q) >= 2:
                break
            m += 1; col = [sum((bx[i][0] + bx[i][2]) / 2 > e for e in ed) for i in q]
            if len(q) >= 2 and SUM.search(tx[q[0]]) and all(NUMV.match(tx[i]) for i in q[1:]):
                T += [(q[0], i, m) for i in q[1:]]; c = c2
            elif len(set(col)) >= 2 and not lab[q[0]] and not SUM.search(tx[q[0]]):
                T += [(r[k], i, m) for k, i in zip(col, q) if col.count(k) == 1]; c = c2
        cols = defaultdict(list)
        for k, i, _ in T:
            cols[k].append(bool(DIG.match(tx[i]) or NUMV.match(tx[i])))
        if any(len(v) >= 3 and sum(v) >= 0.8 * len(v) for v in cols.values()):                     # 真的表格至少有一欄是數字（數量、金額、日期）
            out.append(T); n = m
    return out


def under(t, b, H):
    """規則 20：一行值 t（框 b）、欄名 H = [(編號, x0, y0, x1, y1)…] → [(欄名編號, 值, 框)…]；不符合條件 → []"""
    h = b[3] - b[1]; H = [q for q in H if q[4] <= b[1] + 0.5 * h and b[1] - q[4] <= 1.5 * h and q[3] > b[0] - 0.5 * h and q[1] < b[2] + 0.5 * h]
    if not H:
        return []
    m = max(H, key=lambda q: q[4]); H = sorted((q for q in H if min(q[4], m[4]) - max(q[2], m[2]) > 0.5 * min(q[4] - q[2], m[4] - m[2])), key=lambda q: q[1]); xs, G = xs_of(t, b), []
    for w in re.finditer(r"\S+", t):
        u, v = xs[w.start()], xs[w.end()]; j = max(range(len(H)), key=lambda j: min(v, H[j][3]) - max(u, H[j][1]))
        if min(v, H[j][3]) <= max(u, H[j][1]) or G and j < G[-1][0]:
            return []
        if G and G[-1][0] == j:
            G[-1][2] = w.end()
        else:
            G.append([j, w.start(), w.end()])
    return [(H[j][0], t[p:q], [xs[p], b[1], xs[q], b[3]]) for j, p, q in G] if len(G) > 1 and all(re.search(r"\d", t[p:q]) for _, p, q in G) else []


def shape(t):
    return re.sub(r"\s+", "", re.sub(r"\d[\d.,:/-]*", "9", t))


def down(tx, bx, lab, lk):
    """規則 22：就地改 lk（由上往下，沿用過的也能再往下傳）"""
    N, num = len(tx), [bool(re.search(r"\d", t)) for t in tx]
    for j in sorted((j for j in range(N) if lab[j] == VAL and num[j] and lk[j, :N].max() < 0.5), key=lambda j: bx[j][1]):
        x0, y0, x1, y1 = bx[j]; h, c = y1 - y0, None
        for i in range(N):
            if i == j or lab[i] != VAL or not num[i] or shape(tx[i]) != shape(tx[j]):
                continue
            u0, v0, u1, v1 = bx[i]; g = min(h, v1 - v0)
            if v1 <= y0 + 0.3 * g and y0 - v1 <= 8 * h and min(abs(x0 - u0), abs(x1 - u1)) <= 0.6 * g and min(x1, u1) - max(x0, u0) >= 0.5 * min(x1 - x0, u1 - u0) and (c is None or v1 > bx[c][3]):
                c = i
        k = int(lk[c, :N].argmax()) if c is not None else 0
        if c is None or lk[c, k] < 0.5 or lab[k] != KEY or bx[k][3] > bx[c][1] + 0.3 * h or min(bx[k][2], max(x1, bx[c][2])) <= max(bx[k][0], min(x0, bx[c][0])):
            continue
        if not any(lab[q] == KEY and q != k and bx[q][1] > bx[c][3] - 0.5 * h and bx[q][3] < y0 + 0.5 * h and min(bx[q][2], x1) > max(bx[q][0], x0) for q in range(N)):
            lk[j] = lk[c]


def order(tx, bx, lab, lk, L):
    """規則 38：就地改 lab、lk（標籤 = 模型說是標籤，或整段就在標籤字典裡、而且那一列過半是模型說的標籤）"""
    N = len(tx); I = [i for i in range(N) if tx[i].strip() and bx[i][2] > bx[i][0]]; R = bands(I, bx)
    for a, b in zip(R, R[1:]):
        n = len(a); h = bx[a[0]][3] - bx[a[0]][1]
        if n < 2 or len(b) != n or 2 * sum(lab[i] == KEY for i in a) <= n or any(lab[i] != KEY and nk(tx[i]) not in L for i in a) or any(lab[i] == KEY for i in b) or 2 * sum(lab[i] == VAL for i in b) < n or min(bx[i][1] for i in b) - max(bx[i][3] for i in a) > 1.5 * h:
            continue
        c = [int(lk[i, :N].argmax()) if lab[i] == VAL else -1 for i in b]
        if c == a or not set(c) & set(a) or set(a) <= set(c) or any(lab[i] == VAL and int(lk[i, :N].argmax()) in a for i in range(N) if i not in b):
            continue
        for k, v in zip(a, b):
            lab[k], lab[v] = KEY, VAL; lk[v] = 0; lk[v, k] = 0.7


def offset(tx, bx, lab, lk):
    """規則 39：就地改 lab、lk"""
    N = len(tx); cy = lambda b: (b[1] + b[3]) / 2; cj = lambda t: bool(re.search("[㐀-鿿]", t)); done = set()      # noqa: E731
    for s in sorted((i for i in range(N) if lab[i] == KEY), key=lambda i: bx[i][1]):
        h = bx[s][3] - bx[s][1]; col = [i for i in range(N) if lab[i] == KEY and i not in done and abs(bx[i][0] - bx[s][0]) < 0.6 * h]
        if s in done or len(col) < 4:
            continue
        done |= set(col); col.sort(key=lambda i: bx[i][1]); G = []
        for i in col:                                      # 中文標籤正下方的英文 → 同一列
            if G and cj(tx[G[-1][0]]) and len(G[-1]) == 1 and not cj(tx[i]) and bx[i][1] - bx[G[-1][-1]][3] < 0.3 * h:
                G[-1].append(i)
            else:
                G.append([i])
        c = [(bx[g[0]][1] + bx[g[-1]][3]) / 2 for g in G]
        if len(G) < 4:
            continue
        gap = sorted(b - a for a, b in zip(c, c[1:]))[(len(G) - 1) // 2]; right = max(bx[i][2] for i in col); row = {i: n for n, g in enumerate(G) for i in g}
        near = {i: row.get(i, next((n for n, g in enumerate(G) if any(abs(cy(bx[i]) - cy(bx[j])) < 0.5 * h for j in g)), None)) if lab[i] == KEY and bx[i][0] < right + h else None for i in range(N)}      # 同一列的另一個標籤（票種｜票價）
        V = [i for i in range(N) if lab[i] != KEY and bx[i][0] > right - 0.5 * h and bx[i][0] < right + 6 * h and c[0] - 1.2 * gap < cy(bx[i]) < c[-1] + 1.2 * gap and tx[i].strip()]
        d = [(cy(bx[i]) - c[n], n) for i in V if lab[i] == VAL and lk[i, :N].max() >= 0.9 and (n := near[int(lk[i, :N].argmax())]) is not None]
        if len(d) < 2 or len({n for _, n in d}) < 2:
            continue
        m = sorted(x for x, _ in d)[len(d) // 2]
        if not 0.3 * gap < abs(m) < 1.2 * gap or any(abs(x - m) > 0.25 * gap for x, _ in d):
            continue
        used = {n for _, n in d}
        for i in V:
            if lk[i, :N].max() >= 0.9 and lab[i] == VAL or not re.search(r"\w", tx[i]):
                continue
            n = min(range(len(G)), key=lambda n: abs(cy(bx[i]) - m - c[n]))
            if abs(cy(bx[i]) - m - c[n]) < 0.25 * gap and n not in used and near.get(int(lk[i, :N].argmax())) is not None:
                lab[i] = VAL; lk[i] = 0; lk[i, G[n][0]] = 0.7; used.add(n)


def overcut(segs, lines, tx, bx, lab, lk, grp, L):
    """規則 41：就地改 lab、grp。同一行裡緊接著的兩段（中間最多一個空白）都是標籤，值只連到其中一段 → 模型多切了一刀（Montant｜TTC）→ 併回同一個標籤；
    標籤後面緊接的一段只有幣別 / 單位、值在下面一列（PRIJS｜€）→ 也是標籤的一部分。兩段各自都在標籤字典裡、合起來不在（Gleis｜Reservierung，後面那一欄是空的）→ 是兩個欄名，不併；中文接中文 → 合起來在字典裡才併。
    連結的機率相加，所以要在配對之前併"""
    N = len(tx); at = {i: g for g in grp.values() for i in g}
    for a in range(N - 1):
        b = a + 1
        if segs[a][0] != segs[b][0] or lab[a] != KEY or len(lines[segs[a][0]]["text"][segs[a][2]:segs[b][1]].strip()) or segs[b][1] - segs[a][2] > 1:
            continue
        un = bool(re.fullmatch(rf"\s*[(（]?\s*(?:{CUR}|kg|%|元|円)\s*[)）]?\s*", tx[b])); u = un and lab[b] != KEY
        if not (lab[b] == KEY or u) or at.get(a) is None or at.get(a) is at.get(b) or re.search(r"[:：]\s*$", tx[a]):
            continue
        own = [[j for j in range(N) if lab[j] == VAL and j not in (a, b) and lk[j, x] > lk[j, y] and lk[j, a] + lk[j, b] >= 0.5] for x, y in ((a, b), (b, a))]
        if all(own) or u and (own[1] or not own[0] or any(bx[j][1] < bx[b][3] - 0.4 * (bx[b][3] - bx[b][1]) for j in own[0])) or not u and not any(own):
            continue
        if not u and nk(tx[a] + tx[b]) not in L and (nk(tx[a]) in L and nk(tx[b]) in L or wide(tx[a].strip()[-1:] or " ") and wide(tx[b].strip()[:1] or " ") or not un and not all(re.search(r"[^\W\d_]", z) for z in (tx[a], tx[b]))):
            continue
        for k in [k for k, g in grp.items() if b in g]:
            grp[k] = [i for i in grp[k] if i != b]
            if not grp[k]:
                del grp[k]
        lab[b] = KEY; at[a].append(b); at[b] = at[a]


CNT = re.compile(r"^\s*\d+\s*(?:[*xX×]\s*(?:PCS|\d+)?|項|本|個|件|張|人|筆|瓶|杯|份|組|台|pcs?|items?)\s*$", re.I)       # 3*PCS、1項：後面的金額和它是同一個值


def row(g):
    """規則 28：標籤在左邊，同一列連到它的好幾塊 → 接成一個值（標過的 309 頁：接 60 對、分 18 對）。
    後面那塊是金額 → 只有前面是幣別、「1項」這種數量才接（稅前｜稅額、應稅｜稅額是兩個值）；前面只是一個大寫字母（稅別 A｜4.87）→ 字母屬於標籤；
    前面是純數字、後面是文字 → 標籤是代號 / 項目類（0000 交易成功）、或後面以單位開頭才接；都是文字 → 相距 ≤ 3.5 個字高（Male｜Female 是選項）；中文大寫金額留給規則 19"""
    K = g[0][1][-1]; hk = K[3] - K[1]; ov = lambda a, b: min(a[3], b[3]) - max(a[1], b[1]) > 0.5 * min(a[3] - a[1], b[3] - b[1])      # noqa: E731
    q = sorted([x for x in g if ov(x[3][0], K) and x[3][0][0] >= K[2] - 0.5 * hk], key=lambda x: x[3][0][0]); i = 0
    while i + 1 < len(q):
        a, b = q[i], q[i + 1]; A, B = a[3][-1], b[3][0]; gap = (B[0] - A[2]) / max(1, min(A[3] - A[1], B[3] - B[1])); s, t = a[2].strip(), b[2].strip(); num = bool(NUMV.match(t))
        if ov(A, B) and num and re.fullmatch("[A-Z]", s) and AMT2.search(t):
            b[0], b[1] = b[0] + " " + s, b[1] + a[3]; b[6] = [*b[6], *a[5]]; g.remove(a); q.pop(i); a[0] = None; continue
        ok = CUR1.match(s) or s.endswith(("新台幣", "新臺幣", "民國")) or CNT.match(s) or re.search("車種|種類|類別", a[0]) if num else re.search("代[號碼]|項目|類別|説明|說明|種類", a[0]) or re.match("[元通次張個件本年月日時分號樓]", t) if AMT.match(s) or re.fullmatch(r"民國\s*\d+", s) else gap < 3.5 or re.search(r"\d", s + t) and gap < 8
        if ov(A, B) and ok and not (CAPS.fullmatch(s) and CAPS.fullmatch(t)):
            z = s + t; a[2] = s + ("" if sum(map(wide, z)) > 0.3 * len(z) and not re.search(r"[\dA-Za-z)]$", s) else " ") + t
            a[3] += b[3]; a[5] += b[5]; a[4] = min(a[4], b[4]); g.remove(b); q.pop(i + 1); b[0] = None
        else:
            i += 1


def notes(r, segs, tx, bx, lab, out, L):
    """規則 30：備註、注意事項這一類的標籤，值 = 後面整段文字（就地改 out）：
    已經接到第一行 → 往下把緊接著、對齊的行都收進來（還沒用掉的；或是編號接著往下數的 2. 3. …，它們裡面的小欄位照樣各自留著）；
    整段就是這種標籤（在字典裡）、但沒有配到任何值 → 從它正下方（或右邊）那一行開始收，至少 12 個字才算"""
    ln, N = r["lines"], len(segs); used = {segs[i][0] for q in out for i in q[5] + q[6]}; num = lambda t: int(m[1]) if (m := re.match(r"\s*\(?(\d{1,2})(?:[.、)）\s]|(?=[㐀-鿿]))", t)) else ord(t.strip()[0]) - 0x245F if t.strip()[:1] and "①" <= t.strip()[0] <= "⑳" else None      # noqa: E731

    def grow(last, x0s, no):
        """→ 往下接的行"""
        got = []
        while True:
            h = last[3] - last[1]; c = []
            for i, l in enumerate(ln):
                b = l["box"]; hb = b[3] - b[1]
                if i in got or not l["text"].strip() or not -0.5 * h < b[1] - last[3] < 0.9 * min(h, hb) or not 0.6 * h < hb < 1.7 * h or not min(abs(b[0] - x) for x in x0s) < 1.6 * h:
                    continue
                n = num(l["text"])
                if i in used and not (n is not None and no and n == no + 1):
                    continue
                c.append((b[1], i, n))
            if not c:
                return got
            _, i, n = min(c); got.append(i); last = ln[i]["box"]; no = n or no
    for q in out:
        if NOTE.search(q[0]) and len(q[2]) >= 6 and not NUMV.match(q[2]) and segs[q[5][-1]][2] >= len(ln[segs[q[5][-1]][0]]["text"].rstrip()) - 1 if q[5] else False:
            k, v = q[1][0], q[3][0]
            if not (v[0] >= q[1][-1][2] - (k[3] - k[1]) or v[1] >= k[1]):
                continue
            for i in grow(q[3][-1], (v[0], k[0], q[3][-1][0]), num(q[2])):
                t = ln[i]["text"].strip(); z = q[2] + t; q[2] += ("" if sum(map(wide, z)) > 0.3 * len(z) else " ") + t; q[3] = [*q[3], ln[i]["box"]]; used.add(i)
    for i in range(N):
        li, a, b = segs[i]; t = tx[i].strip()
        if li in used or not NOTE.search(t) or nk(t) not in L and not re.search(r"[㐀-鿿](?:須知|注意事項|備註|附註|說明|條款)\s*[:：]?$", t) or a > 1 or b < len(ln[li]["text"].rstrip()) or lab[i] == VAL:
            continue
        k = ln[li]["box"]; h = k[3] - k[1]
        c = [(abs(l["box"][1] - k[3]), j) for j, l in enumerate(ln) if j not in used and j != li and -0.5 * h < l["box"][1] - k[3] < 1.2 * h and abs(l["box"][0] - k[0]) < 3 * h and l["text"].strip()]
        if not c:
            continue
        j = min(c)[1]; J = [j, *grow(ln[j]["box"], (ln[j]["box"][0], k[0]), num(ln[j]["text"]))]; z = [ln[x]["text"].strip() for x in J]; w = "".join(z)
        if len(w) >= 12 and not any(re.search(r"[:：]", x) for x in z[:1]):
            out.append([t, [k], ("" if sum(map(wide, w)) > 0.3 * len(w) else " ").join(z), [ln[x]["box"] for x in J], 0.5, [], [i]]); used |= {li, *J}


def bands(I, bx):
    """段照中心高度分成一列一列（中心差 < 0.5 倍字高 = 同一列），列內由左到右"""
    c = lambda i: (bx[i][1] + bx[i][3]) / 2      # noqa: E731
    out = []
    for i in sorted(I, key=c):
        if out and c(i) - sum(map(c, out[-1])) / len(out[-1]) < 0.5 * (bx[i][3] - bx[i][1]):
            out[-1].append(i)
        else:
            out.append([i])
    return [sorted(g, key=lambda i: bx[i][0]) for g in out]


def add(a, b, front=False):
    """把 b 接到 a 後面（或前面），b 作廢"""
    x, y = (b, a) if front else (a, b); z = x[2] + y[2]
    a[2], a[3], a[5] = x[2].strip() + ("" if sum(map(wide, z)) > 0.3 * len(z) and not re.search(r"[A-Za-z)]$", x[2].strip()) else " ") + y[2].strip(), x[3] + y[3], x[5] + y[5]; a[4] = min(a[4], b[4]); b[0] = None


def cells(out):
    """規則 35：欄名在上、值在下，同一格被拆成好幾段 → 就地接起來"""
    by, G = defaultdict(list), []
    for q in out:
        by[json.dumps(q[1])].append(q)
    box = lambda q: [min(b[0] for b in q[3]), min(b[1] for b in q[3]), max(b[2] for b in q[3]), max(b[3] for b in q[3])]      # noqa: E731
    for g in by.values():
        K = g[0][1][-1]; h = K[3] - K[1]; u = [q for q in g if q[3][0][1] + q[3][0][3] > 2 * K[3] - 0.4 * h and min(q[3][-1][2], K[2]) - max(q[3][0][0], K[0]) > -1.5 * h]
        if not u:
            continue
        rows = bands(range(len(u)), [box(q) for q in u]); rows = [[u[i] for i in w] for w in rows]
        for w in rows:
            i = 0; roc = all(re.fullmatch(r"\s*(?:民國|\d{1,3}|[年月日]|\d{1,3}\s*[年月日])\s*", q[2]) for q in w) and any(re.search("[民年月日]", q[2]) for q in w)
            while i + 1 < len(w):
                a, b = w[i], w[i + 1]; A, B = a[3][-1], b[3][0]
                if (roc or len(w) == 2 and not NUMV.match(re.sub(r"^[\s:：]+", "", b[2])) and not re.fullmatch(r"\s*[xX×*]\s*", a[2]) and len(rows) <= 3 and not (re.search(r"\d\d", a[2]) and re.search(r"\d\d", b[2]))) and -0.5 * h < B[0] - A[2] < 4 * min(A[3] - A[1], B[3] - B[1]):
                    add(a, b); w.pop(i + 1)
                else:
                    i += 1
        G.append((K, h, rows))
    for K, h, rows in G:
        sib = [len(r) for k, _, r in G if k is not K and abs(k[1] + k[3] - K[1] - K[3]) < 1.2 * h]
        if len(rows) == 2 and sib and max(sib) == 1:
            a, b = rows[0][-1], rows[1][0]; A, B = box(a), box(b)
            if not (NUMV.match(a[2]) and NUMV.match(b[2])) and shape(a[2]) != shape(b[2]) and not (re.search(r"\d:\d\d", a[2]) and re.search(r"\d:\d\d", b[2])) and B[1] - A[3] < 0.6 * min(A[3] - A[1], B[3] - B[1]):
                add(a, b)


def twolang(out):
    """規則 26：雙語標籤（車站 Station）連到兩個值，一個中文、一個英文 → 各配各的語言"""
    by, new = defaultdict(list), []
    for q in out:
        by[json.dumps(q[1])].append(q)
    cj, la = (lambda t: bool(re.search("[㐀-鿿]", t))), (lambda t: bool(re.search("[A-Za-z]{3}", t)))        # noqa: E731
    for g in by.values():
        m = re.fullmatch(r"\s*([㐀-鿿][^A-Za-z]*?)[\s:：/]*([A-Za-z][A-Za-z .'()/-]*?)[\s:：]*", g[0][0]); a, b = ([q for q in g if f(q[2]) and not h(q[2])] for f, h in ((cj, la), (la, cj)))
        if m and len(g) == 2 and len(a) == len(b) == 1:
            k = g[0][1]; a[0][0], b[0][0] = m[1].strip(), m[2].strip()
            if len(k) >= 2:
                a[0][1], b[0][1] = k[:1], k[1:]
        new += g
    return new


def decode(r, o, tau=0.5, on=ALL, L=None):
    import numpy as np
    L = L if L is not None else labels()
    segs, ro, pvm, lk = [list(s) for s in o["segs"]], np.asarray(o["role"], np.float32), np.asarray(o["prev"], np.float32), np.array(o["link"], np.float32)
    N, lab, lines = len(segs), ro.argmax(1), r["lines"]
    tx = [lines[l]["text"][a:b] for l, a, b in segs]
    bx = []
    for l, a, b in segs:
        xs = xs_of(lines[l]["text"], lines[l]["box"]); bx.append([xs[a], lines[l]["box"][1], xs[b], lines[l]["box"][3]])
    cur = [bool(4 in on and CUR1.match(t)) for t in tx]
    for i in range(N):                                     # 幣別右邊（3 倍字高以內）沒有金額 → 照一般的段處理（幣別 → JPY）
        h = bx[i][3] - bx[i][1]
        if cur[i] and not any(AMT.match(tx[j]) and min(bx[i][3], bx[j][3]) - max(bx[i][1], bx[j][1]) > 0.5 * min(h, bx[j][3] - bx[j][1]) and -0.3 * h <= bx[j][0] - bx[i][2] < 3 * h for j in range(N) if j != i):
            cur[i] = False
    if 10 in on:
        for j in range(N):
            k = int(lk[j].argmax())
            if lab[j] == VAL and k < N and k != j and lab[k] not in (KEY, VAL) and lk[j, k] >= 0.9 and not cur[k] and re.search(r"[^\W\d_]", tx[k]):
                lab[k] = KEY
    if 32 in on:
        for j in range(N):
            k = int(lk[j].argmax()) if lab[j] not in (KEY, VAL) and re.search(r"\d", tx[j]) and not cur[j] else N
            if k < N and k != j and lk[j, k] >= 0.9 and (lab[k] == KEY or nk(tx[k]) in L) and not any(lab[i] == VAL and lk[i, k] >= 0.5 for i in range(N) if i != j) and bx[j][0] >= bx[k][2] - 0.3 * (bx[k][3] - bx[k][1]) and min(bx[j][3], bx[k][3]) - max(bx[j][1], bx[k][1]) > 0.5 * min(bx[j][3] - bx[j][1], bx[k][3] - bx[k][1]):
                lab[j], lab[k] = VAL, KEY
    if 38 in on:
        order(tx, bx, lab, lk, L)
    if 39 in on:
        offset(tx, bx, lab, lk)
    if 22 in on:
        down(tx, bx, lab, lk)
    # ---- 多行合併（和 kvllm33.decode 相同）
    par = list(range(N))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    taken = set()
    for j in sorted(range(N), key=lambda j: -float(pvm[j].max())):
        i = int(pvm[j].argmax())
        if i < N and i != j and lab[i] == lab[j] and lab[j] in (KEY, VAL) and i not in taken and not cur[i] and not cur[j]:
            if 23 in on and lab[j] == VAL and DIG.match(tx[i]) and DIG.match(tx[j]) and abs(bx[i][1] + bx[i][3] - bx[j][1] - bx[j][3]) > 1.2 * min(bx[i][3] - bx[i][1], bx[j][3] - bx[j][1]):
                continue
            a, b = find(i), find(j)
            if a != b:
                par[b] = a; taken.add(i)
    grp = defaultdict(list)
    for j in range(N):
        if lab[j] in (KEY, VAL) and not cur[j]:
            grp[find(j)].append(j)
    if 41 in on:
        overcut(segs, lines, tx, bx, lab, lk, grp, L)
    ks = [v for v in grp.values() if lab[v[0]] == KEY]
    vs = [v for v in grp.values() if lab[v[0]] == VAL]
    P = []                                                 # (key 段, 值段, 機率)；段 = [(行, 起, 迄)]
    for v in vs:
        s = [(float(lk[v][:, k].sum(1).mean()), n) for n, k in enumerate(ks)]
        if s and max(s)[0] >= tau:
            P.append((ks[max(s)[1]], v, max(s)[0]))
    # ---- 1–3：模型沒切開的段
    cut = {}                                               # 段 → [(key 起迄, 值起迄)]（行裡的位置）
    for rnd, (i, (l, a, b)) in [(n, x) for n in range(2 if 11 in on else 1) for x in enumerate(segs)]:
        if i in cut:
            continue
        if i == 0:
            linked = {j for k, v, _ in P if not any(x in cut for x in v) for j in k}
        t = tx[i]
        c = [(a + p, a + q, a + u, a + w) for p, q, u, w in colon(t, L)] if 1 in on else []
        if not c and 2 in on and i not in linked:
            c = [(a + p, a + q, a + u, a + w) for p, q, u, w in prefix(t, L)]
        if not c and 3 in on and lab[i] == KEY and i not in linked and (p := tail(t)):
            c = [(a, a + p, a + p, b)]
        if c:
            cut[i] = c
    out = []
    text = lambda l, a, b: lines[l]["text"][a:b].strip()                                    # noqa: E731

    def ent(v):
        t = [text(*segs[i]) for i in v]
        z = "".join(t)
        return ("" if sum(map(wide, z)) > 0.3 * len(z) else " ").join(t), [bx[i] for i in v]
    for k, v, p in P:
        if any(i in cut for i in v) or any(i in cut for i in k):
            continue
        out.append([*ent(sorted(k)), *ent(sorted(v)), p, sorted(v), sorted(k)])
    for i, c in cut.items():
        l = segs[i][0]; xs = xs_of(lines[l]["text"], lines[l]["box"]); y0, y1 = lines[l]["box"][1], lines[l]["box"][3]
        for ka, kb, va, vb in c:
            out.append([text(l, ka, kb), [[xs[ka], y0, xs[kb], y1]], text(l, va, vb), [[xs[va], y0, xs[vb], y1]], 0.9, [i], []])
        k = next((k for k, v, _ in P if v == [i]), None)
        if 12 in on and k and len(c) == 1 and not any(j in cut for j in k) and not any(map(wide, out[-1][0])):
            kt, kb = ent(sorted(k))
            if any(map(wide, kt)) and not re.search("[A-Za-z:：]", kt):
                out[-1][0], out[-1][1] = kt + " " + out[-1][0], kb + out[-1][1]
    if 20 in on:
        H = [(n, min(bx[i][0] for i in k), min(bx[i][1] for i in k), max(bx[i][2] for i in k), max(bx[i][3] for i in k)) for n, k in enumerate(ks) if not any(i in cut for i in k)]
        for i in range(N):
            if lab[i] == VAL and i not in cut and not cur[i] and (g := under(tx[i], bx[i], H)):
                out = [q for q in out if q[5] != [i]] + [[*ent(sorted(ks[n])), v.strip(), [b], 0.8, [i], sorted(ks[n])] for n, v, b in g]
    if 9 in on:
        used = {i for q in out for i in q[5] + q[6]}
        for T in table(tx, bx, L):
            if len(T) >= 8 and len({m for _, _, m in T}) >= 3 and sum(i in used for _, i, _ in T) < 0.3 * len(T):
                out += [[tx[k].strip(), [bx[k]], tx[i].strip(), [bx[i]], 0.6, [i], [k]] for k, i, _ in T if i not in used and tx[i].strip()]
    if 15 in on:
        used = {i for q in out for i in q[5] + q[6]}
        for i in range(N):
            if i in used or cur[i] or nk(tx[i]) not in L:
                continue
            h = bx[i][3] - bx[i][1]
            c = [(bx[j][0] - bx[i][2], j) for j in range(N) if j != i and j not in used and not cur[j] and bx[j][0] >= bx[i][2] - 0.3 * h and min(bx[i][3], bx[j][3]) - max(bx[i][1], bx[j][1]) > 0.5 * min(h, bx[j][3] - bx[j][1])]
            if c and min(c)[0] <= 15 * h and NUMV.match(tx[min(c)[1]]):
                j = min(c)[1]; out.append([tx[i].strip(), [bx[i]], tx[j].strip(), [bx[j]], 0.5, [j], [i]]); used |= {i, j}
    # ---- 5：同一個 key 的下一行（第一行在 key 的右邊，不是表格的欄）
    if 5 in on:
        by = defaultdict(list)
        for q in out:
            by[json.dumps(q[1])].append(q)
        for g in by.values():
            if 28 in on:
                row(g)
            g.sort(key=lambda q: q[3][0][1])
            i, n = 0, 0
            while i + 1 < len(g):
                a, b = g[i], g[i + 1]
                A, B, K = a[3][-1], b[3][0], a[1][-1]
                h = min(A[3] - A[1], B[3] - B[1])
                right = a[3][0][0] >= K[2] - h and min(a[3][0][3], K[3]) - max(a[3][0][1], K[1]) > 0.4 * h
                ad = 17 in on and ADDR.search(a[0].strip()) and (right or a[3][0][1] >= K[3] - 0.5 * h); no = 29 in on and NOTE.search(a[0])
                am = (AMT.match(re.sub("[元圓]$", "", a[2])), AMT.match(b[2]))
                if (right and n < (15 if 29 in on else 2) or ad and n < 5 or no and n < 15) and -0.5 * h < B[1] - A[3] < 0.9 * h and (abs(B[0] - A[0]) < 1.5 * h or abs(B[0] - a[1][0][0]) < 1.5 * h or abs(B[0] - a[3][0][0]) < 1.5 * h and 29 in on) and not (all(am) if 29 in on and (right or no) else any(am)) and (29 in on and (right or no) or not re.match(r"\d{1,2}[.、]", b[2])):
                    z = a[2] + b[2]
                    a[2] += ("" if sum(map(wide, z)) > 0.3 * len(z) else " ") + b[2]; a[3] += b[3]; a[5] += b[5]; g.pop(i + 1); b[0] = None; n += 1
                else:
                    i += 1; n = 0
        out = [q for q in out if q[0] is not None]
    if 30 in on:
        notes(r, segs, tx, bx, lab, out, L)
    if 31 in on:
        used = {i for q in out for i in q[5] + q[6]}
        for q in out:
            B = q[3][-1]; h = B[3] - B[1]
            if re.search("公司$", q[2]) and "分公司" not in q[2]:
                c = [i for i in range(N) if i not in used and re.fullmatch("[㐀-鿿]{2,8}(?:分公司|營業處|營業所|分店|門市)", tx[i].strip()) and -0.3 * h < bx[i][1] - B[3] < 0.9 * h and min(bx[i][2], B[2]) - max(bx[i][0], q[1][0][0]) > 0.5 * (bx[i][2] - bx[i][0])]
                if len(c) == 1:
                    q[2] += tx[c[0]].strip(); q[3] = [*q[3], bx[c[0]]]; q[5] = [*q[5], c[0]]; used.add(c[0])
        out = [q for q in out if not (re.search("簽名|簽章|[Ss]ignature|SIGNATURE", q[0]) and re.fullmatch(r"[xX×✕✗.\s_]+", q[2]))]
    if 33 in on:
        used = {i for q in out for i in q[5] + q[6]}
        for q in out[:]:
            B = q[3][-1]; h = B[3] - B[1]
            if DATE.match(q[2]):                           # 日期的右邊緊接著還沒用掉的時間 → 同一個值
                c = [i for i in range(N) if i not in used and TIME.match(tx[i]) and min(bx[i][3], B[3]) - max(bx[i][1], B[1]) > 0.5 * min(h, bx[i][3] - bx[i][1]) and -0.3 * h <= bx[i][0] - B[2] < 4 * h]
                if len(c) == 1:
                    q[2] += " " + tx[c[0]].strip(); q[3] = [*q[3], bx[c[0]]]; q[5] = [*q[5], c[0]]; used.add(c[0])
            m = len(q[3]) == 1 and re.match(rf"^((?:{CUR}\s*)?\d[\d.,]*[.,]\d\d(?:\s*{CUR})?)\s+([^\d:：]{{3,30}}?)\s*[:：]?\s+(\S*\d\S*)$", q[2])
            if m and nk(m[2]) in L:                        # 2,00€ IVA incluído 23% → 金額後面還有一組「標籤 值」
                xs = xs_of(q[2], q[3][0]); y0, y1 = q[3][0][1], q[3][0][3]
                out.append([m[2].strip(), [[xs[m.start(2)], y0, xs[m.end(2)], y1]], m[3], [[xs[m.start(3)], y0, xs[m.end(3)], y1]], q[4], q[5], []]); q[3] = [[xs[0], y0, xs[m.end(1)], y1]]; q[2] = m[1]
    if 34 in on:
        for k in ks:
            kt, kb = ent(sorted(k)); I = [i for i in range(N) if i not in k and i not in cut and lk[i][k].sum() >= 0.5 and (lab[i] != KEY or tx[i].strip() in "自至")]
            if not re.search("期間$|期限$", nk(kt)) or len(I) < 3 or not (rows := bands(I, bx)):
                continue
            I = [i for g in rows for i in g]; t = "".join(tx[i].strip() for i in I)
            if re.fullmatch(r"自?(?:中華)?(?:民國)?\d{2,4}年\d{1,2}月\d{1,2}日?.{0,8}起?至(?:中華)?(?:民國)?\d{2,4}年\d{1,2}月\d{1,2}日?.{0,20}", re.sub(r"\s", "", t)):
                out = [q for q in out if not set(q[5]) & set(I)] + [[kt, kb, t, [bx[i] for i in I], 0.9, I, sorted(k)]]
    if 35 in on:
        cells(out); out = [q for q in out if q[0] is not None]; used = {i for q in out for i in q[5] + q[6]}
        for q in out:
            B = q[3][0]; h = B[3] - B[1]
            c = [i for i in range(N) if i not in used and re.fullmatch(r"\s*民國\s*", tx[i]) and min(bx[i][3], B[3]) - max(bx[i][1], B[1]) > 0.4 * min(h, bx[i][3] - bx[i][1]) and -0.5 * h < B[0] - bx[i][2] < 3 * h] if re.match(r"\s*\d{2,3}\s*[年./]", q[2]) else []
            if len(c) == 1:
                q[2], q[3], q[5] = "民國" + q[2].strip(), [bx[c[0]], *q[3]], [c[0], *q[5]]; used.add(c[0])
    if 36 in on and any("被保險汽車" in l["text"] or "強制" in l["text"] and "保險" in l["text"] for l in lines):
        used = {i for q in out for i in q[5] + q[6]}; ov = lambda a, b: min(a[3], b[3]) - max(a[1], b[1]) > 0.4 * min(a[3] - a[1], b[3] - b[1])      # noqa: E731
        for q in out:
            if re.fullmatch("定額給付", nk(q[0])):
                c = [i for i in range(N) if i not in q[6] and re.search("死亡", tx[i]) and ov(bx[i], q[1][-1]) and bx[i][2] <= q[1][0][0] + 5]
                if len(c) == 1:
                    q[0], q[1], q[2], q[3], q[6] = tx[c[0]].strip(), [bx[c[0]]], "定額給付" + q[2].strip(), q[1] + q[3], c
            elif re.fullmatch("保險費(?:新[台臺]幣)?", nk(q[0])) and not re.match(r"\s*新[台臺]幣", q[2]):
                c = [i for i in range(N) if re.fullmatch(r"\s*新[台臺]幣\s*", tx[i]) and ov(bx[i], q[3][0]) and bx[i][2] <= q[3][0][0] + 0.5 * (bx[i][3] - bx[i][1])]
                if c:
                    q[0], q[2] = q[0][:q[0].index("費") + 1], tx[c[0]].strip() + q[2].strip()
        by = defaultdict(list)
        for q in out:
            if re.search("汽車車種$|車身號碼$", nk(q[0])):
                by[nk(q[0])].append(q)
        for g in by.values():
            g.sort(key=lambda q: (q[3][0][1] + q[3][0][3]) / 2)
            for b in g[1:]:
                add(g[0], b)
        out = [q for q in out if q[0] is not None]
    if 37 in on:
        for q in out:
            m = re.match(r"\s*((?:Tel|TEL|Tél|Fax|FAX|No|Nr|N[°º])\.?)\s*[:：]?\s*(?=[\d+(])", q[2])
            if m and re.search(r"[A-Za-zÀ-ÿ]\W*$", q[0]):
                K, B = q[1][-1], q[3][0]; q[0] = q[0].strip() + " " + m[1] if min(K[3], B[3]) - max(K[1], B[1]) > 0.5 * min(K[3] - K[1], B[3] - B[1]) and B[0] >= K[0] else m[1]; q[2] = q[2][m.end():]
            if re.fullmatch(r"\s*@\s*\d[\d.,]*\s*%?\s*", q[0]):
                K = q[1][-1]; h = K[3] - K[1]; c = [p for p in out if p is not q and p[0] is not None and min(p[3][-1][3], K[3]) - max(p[3][-1][1], K[1]) > 0.5 * h and -0.5 * h < q[1][0][0] - p[3][-1][2] < 3 * h]
                if len(c) == 1:
                    c[0][2] = c[0][2].strip() + " " + q[0].strip(); c[0][3] = c[0][3] + q[1]; q[0], q[1], q[6] = c[0][0], c[0][1], c[0][6]
    if 26 in on:
        out = twolang(out)
    if 21 in on:
        by = defaultdict(list)
        for q in out:
            by[json.dumps(q[1])].append(q)
        for g in by.values():
            K = g[0][1][0]; up = [q for q in g if not re.search(r"\d", q[2]) and q[3][-1][3] <= K[1] + 0.3 * (K[3] - K[1]) and K[1] - q[3][-1][3] < K[3] - K[1] and min(K[2], q[3][-1][2]) > max(K[0], q[3][-1][0])]
            if len(up) == 1 and sum(bool(re.search(r"\d", q[2])) and q[3][0][1] > K[1] for q in g) >= 3:
                t = up[0][2]; out = [q for q in out if q is not up[0]]
                for q in g:
                    q[0], q[1] = t + ("" if wide(t[-1]) and wide(q[0][0]) else " ") + q[0], up[0][3] + q[1]
    if 16 in on:
        z = {i for i in range(1, N) if segs[i][0] == segs[i - 1][0] and segs[i][1] == segs[i - 1][2] and re.fullmatch(r"0+\s*", tx[i]) and re.search(r"\d\.\d+$", tx[i - 1])}
        out = [q for q in out if not q[5] or not set(q[5]) <= z]
        for q in out:
            if q[5] and q[5][-1] + 1 in z:
                q[2] += tx[q[5][-1] + 1].strip(); q[3] = [*q[3], bx[q[5][-1] + 1]]
    if 42 in on:                                           # 同一行裡緊接在金額後面、單獨一個「-」→ 負號印在後面（0.50-）
        for q in out:
            j = q[5][-1] + 1 if q[5] else N
            if j < N and segs[j][0] == segs[j - 1][0] and tx[j].strip() in "-–−" and tx[j].strip() and segs[j][1] == segs[j - 1][2] and not tx[j - 1][-1:].isspace() and re.search(r"[.,]\d\d$", q[2]) and NUMV.match(q[2]):
                q[2] += "-"; q[3] = [*q[3], bx[j]]; q[5] = [*q[5], j]
    # ---- 4：幣別
    if 4 in on:
        for q in out:
            if not AMT.match(q[2]):
                continue
            B = q[3][0]; h = B[3] - B[1]
            c = [i for i in range(N) if cur[i] and min(bx[i][3], B[3]) - max(bx[i][1], B[1]) > 0.5 * min(h, bx[i][3] - bx[i][1]) and -0.3 * h <= B[0] - bx[i][2] < 3 * h]
            if c:
                i = max(c, key=lambda i: bx[i][2]); q[2] = tx[i].strip() + " " + q[2]; q[3] = [bx[i], *q[3]]
    if 27 in on:
        used = {i for q in out for i in q[5] + q[6]}
        for q in out:
            if q[0] is None or not NUMV.match(q[2]):
                continue
            B = q[3][-1]; h = B[3] - B[1]
            c = [i for i in range(N) if UNIT.match(tx[i]) and min(bx[i][3], B[3]) - max(bx[i][1], B[1]) > 0.5 * min(h, bx[i][3] - bx[i][1]) and -0.5 * h <= bx[i][0] - B[2] < (3 if re.search("[^A-Z* ]|[A-Z]{2}", tx[i]) else 1.6) * h]
            if c:
                i = min(c, key=lambda i: bx[i][0]); hc = bool(re.search(CUR, tx[i]))
                if not hc and re.fullmatch(r"\d{7,}", q[2].strip()) and not re.search("[元円원]", tx[i]):
                    continue                                # 7 位以上、沒有千分位的數字是編號，不是金額（NO nnnnnnnn｜EA）
                if hc and (re.search(CUR, q[2]) or any(NUMV.match(tx[j]) and min(bx[j][3], bx[i][3]) - max(bx[j][1], bx[i][1]) > 0.5 * h and -0.5 * h <= bx[j][0] - bx[i][2] <= bx[i][0] - B[2] for j in range(N) if j != i)):
                    continue                                # 已經有幣別、或這個幣別離右邊下一個金額更近
                o = next((o for o in out if o is not q and o[5] == [i]), None)
                if i not in used or o is not None and o[1] == q[1]:
                    q[2] += ("" if wide(tx[i].strip()[0]) and tx[i].strip()[0] in "元円원" else " ") + tx[i].strip(); q[3] = [*q[3], bx[i]]; q[5] = [*q[5], i]; used.add(i)
                    if o is not None:
                        o[0] = None
        out = [q for q in out if q[0] is not None]
    if 6 in on:
        for q in out:
            m = re.match(r"^([A-Za-z][A-Za-z./ ]*?)[\s.:]+(?=\S*\d\S*$)", q[2])
            if m and any(wide(c) for c in q[0]) and nk(q[0] + m[1]) in L:
                q[0], q[2] = q[0] + " " + m[1], q[2][m.end():]
    if 7 in on:
        for q in out:
            l, _, b = segs[q[6][-1]] if q[6] else (0, 0, 0)
            if q[6] and re.search(r"[A-Za-z]$", q[0]) and re.match(r"\.(?!\.)", lines[l]["text"][b:]):
                q[0] += "."; q[2] = re.sub(r"^\.\s*", "", q[2])
    if 8 in on:
        for q in out[:]:
            m = re.match(r"^((?:合|總|共|小)計|共)\s*(\d+\s*項)\s*[:：]?\s*(\S*金額\S*)$", q[0])
            if m:
                q[0] = m[3]; out.append([m[1], q[1], m[2], q[1], *q[4:]])
    if 13 in on:
        for q in out:
            if re.fullmatch(r"[序機机員]\s*[:：]?", q[0].strip()) and (m := re.match(r"([A-Z]{0,4}\d+)\s+\S", q[2].strip())):
                q[2] = m[1]
    if 14 in on:
        out = [q for q in out if not re.fullmatch(r"(?:\d+\s*[\u4e00-\u9fff]|第.聯|[年月日號元])\s*[:：]?", q[0].strip()) and not re.fullmatch(r"[_\s]+|[元度]", q[2].strip())]
    if 19 in on:
        by = defaultdict(list)
        for q in out:
            if CAPS.fullmatch(q[2]):
                by[json.dumps(q[1])].append(q)
        for g in by.values():
            q, no = min(g, key=lambda q: q[3][0][0]), {i for o_ in out if not any(o_ is x for x in g) for i in o_[5] + o_[6]}
            y0, y1 = q[3][0][1], q[3][0][3]
            if len(g) > 1 and re.search("[壹貳貮參叁肆伍陸柒捌玖拾佰仟]", "".join(x[2] for x in g)) and all(min(y1, x[3][0][3]) - max(y0, x[3][0][1]) > 0.3 * (y1 - y0) for x in g):
                I = sorted({i for x in g for i in x[5]} | {i for i in range(N) if i not in no and i not in cut and tx[i].strip() and CAPS.fullmatch(tx[i]) and min(y1, bx[i][3]) - max(y0, bx[i][1]) > 0.3 * (y1 - y0) and bx[i][0] >= q[1][-1][2] - (y1 - y0)}, key=lambda i: bx[i][0])
                q[2], q[3], q[5] = "".join(tx[i].strip() for i in I), [bx[i] for i in I], I; out = [o_ for o_ in out if o_ is q or not any(o_ is x for x in g)]
        if 28 in on:                                       # 新台幣｜零萬貳仟…：大寫金額接好之後再接前面的幣別
            by = defaultdict(list)
            for q in out:
                by[json.dumps(q[1])].append(q)
            for g in by.values():
                row(g)
            out = [q for q in out if q[0] is not None]
    if 40 in on:
        by = defaultdict(list)
        for q in out:
            by[json.dumps([q[0], q[1]])].append(q)
        for g in by.values():
            a, b = ([q for q in g if re.fullmatch(p, q[2].strip(" :："))] for p in (DAY, CLOCK))
            if len(g) == 2 and len(a) == len(b) == 1:
                a[0][2] = a[0][2].strip() + " " + b[0][2].strip(" :："); a[0][3] = a[0][3] + b[0][3]; b[0][0] = None
        out = [q for q in out if q[0] is not None]
    if 18 in on and r["ds"] in ("tw", "intl"):
        for q in out:
            q[2] = ticked(q[2])
        out = [q for q in out if not re.search(f"[{OFF}]", q[0])]
    res = []
    for kt, kb, vt, vb, p, _, _ in out:
        kt, vt = re.sub(r"[\s:：]+$", "", kt).strip().translate(TYPO), re.sub(r"^[\s:：]+(?=\S)|^\.{2,}", "", vt).strip().translate(TYPO)
        if 24 in on:
            kt = re.sub(r"(?<=[^\W_])[\s/\-=>→|~_]+$", "", kt); m = re.match(r"\(?\d{1,2}[.、)]\s*(?=[㐀-鿿])|\d(?=[㐀-鿿])", kt)
            if m and (m[0].strip()[-1] in ".、)" or nk(kt) not in L and nk(kt[m.end():]) in L):
                kt = kt[m.end():]
        if 25 in on:
            vt = re.sub(r"(?<=\S)[\s,，;；、]+$", "", vt); vt = re.sub(r"(?<=\d)[.。]$", "", vt) if not re.search(r"[A-Za-z㐀-鿿]", vt) else re.sub(r"(公司|商行|企業社|\d)。$", r"\1", vt) if len(re.findall("[，。；]", vt)) == 1 else vt
            vt = vt[:-1].strip() if vt[-1:] in ")）" and not re.search("[(（]", vt) and len(vt) > 1 else vt
        if kt and vt:
            res.append({"key": kt, "value": vt, "kb": kb, "vb": vb, "page": r["page"], "p": round(p, 4)})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--sets", default="b3v6,intl_val"); ap.add_argument("--show", type=int, default=0); ap.add_argument("--tau", type=float, default=0.5)
    a = ap.parse_args(_a[1:])
    import torch
    from accept33 import doc, score
    from vlm33 import answers
    G, L = answers(), labels()
    print("標籤字典", len(L))
    S = {}
    for s in a.sets.split(","):
        docs = defaultdict(list)
        for l in open(f"D:/p33/tw/{s}.jsonl", encoding="utf-8"):
            r = json.loads(l); docs[r["doc"]].append(r)
        S[s] = {d: (rs, doc([{"key": k, "value": v} for k, v in G[d]], [x for r in rs for x in r["lines"]])) for d, rs in docs.items()}
    V = [("沒有規則", ()), ("1", (1,)), ("2", (2,)), ("3", (3,)), ("4", (4,)), ("5", (5,)), ("6", (6,)), ("7", (7,)), ("8", (8,)), ("9", (9,)), ("1–8", (1, 2, 3, 4, 5, 6, 7, 8)), ("1–9", (1, 2, 3, 4, 5, 6, 7, 8, 9)), ("＋10", (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)), ("＋11", (1, 2, 3, 4, 5, 6, 7, 8, 9, 11)), ("＋11、12", (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12)), ("全部", ALL)]
    for raw in a.raw.split(","):
        R = torch.load(raw, weights_only=False); print("==", Path(raw).name)
        for name, on in V:
            msg, tot, hits = [], [0] * 5, {}
            for s in a.sets.split(","):
                t = [0] * 5
                for d, (rs, g) in S[s].items():
                    pr = [p for r in rs if (o := R.get(f"{r['ds']}|{r['id']}")) for p in decode(r, o, a.tau, on, L)]
                    z = score(g, pr); hits[d] = (z[5], pr, g)
                    t = [x + y for x, y in zip(t, z[:5])]
                f = lambda t: "召回 {:.1f} 精確 {:.1f} F1 {:.1f} 配對 {:.1f}".format(100 * t[0] / t[2], 100 * t[0] / max(1, t[1]), 200 * t[0] / (t[1] + t[2]), 100 * t[4] / max(1, t[3]))     # noqa: E731
                msg.append(f"{s} {f(t)}"); tot = [x + y for x, y in zip(tot, t)]
            print(f"{name:6s}", "｜".join(msg), "｜合計", f(tot))
            if name == "沒有規則":
                base = hits
        if a.show:
            for d in hits:
                n1, n0 = hits[d][0] - base[d][0], base[d][0] - hits[d][0]
                P1 = {(nk(p["key"]), nk(p["value"])) for p in hits[d][1]} - {(nk(p["key"]), nk(p["value"])) for p in base[d][1]}
                bad = [x for x in P1 if x not in {(k, nk(v)) for k, v in hits[d][2]["gt"]}]
                if n1 or n0 or bad:
                    print(d[:16], "多對", sorted(n1)[:8], "｜變錯", sorted(n0)[:8], "｜新增但錯", bad[:8])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
