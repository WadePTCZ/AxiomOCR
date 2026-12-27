"""Phase 33（198）：公開來源的真實欄位名稱 → 依「值的型態」分類的標籤庫，給合成單據用（開放詞彙）。
為什麼：驗證頁上，訓練時看過的標籤配對率 90–93%，沒看過的只有 58%（國內）/ 75%（國外）→ 標籤的種類要多很多。
來源：(1) Odoo 17 社群版翻譯檔的欄位名稱（field_description）與報表用字（report_*），10 種語言，LGPL-3；(2) 政府資料開放平臺 5 萬個資料集的「主要欄位說明」，政府資料開放授權條款。只在本機當訓練詞彙。
沒有看任何驗證頁 / 驗收集。
python -I labels33.py → D:/p33/extra/labels/x.json = {語言: {型態: [標籤…]}, "_bi": {語言: [[原文, 英文, 型態]…]}, "_opt": {語言: [選項值…]}, "_org": [機關名稱…]}"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
from trad import to_trad                                  # noqa: E402

DL = Path("D:/p33/dl")
LG = {"zh_TW": "tw", "zh_CN": "cn", "de": "de", "fr": "fr", "es": "es", "it": "it", "pt": "pt", "pt_BR": "pt", "ja": "ja", "ko": "ko"}
# 英文原文 → 值的型態（由上往下，第一個符合的）
EN = [("email", r"e-?mail"), ("tel", r"\b(phone|mobile|fax|tel)\b"), ("date", r"\b(date|deadline|birthday|expir\w+|valid until|due on)\b"),
      ("pct", r"%|percent|\brate\b"), ("code", r"\b(id|code|reference|ref|number|no|barcode|serial|lot|iban|bic|swift|vat|registry|plate|passport|ssn|sku|sequence|tin)\b|#"),
      ("amount", r"\b(amounts?|totals?|price|costs?|tax(es)?|balance|debit|credit|margin|revenue|salary|wage|discount|fees?|subtotal|payments?|residual|untaxed|due|paid|refund|charges?|value|expenses?|income|budget)\b"),
      ("qty", r"\b(quantity|qty|count|weight|volume|hours|days|size|capacity|length|width|height|distance|odometer|units?|nights|people|seats|persons)\b"),
      ("time", r"\b(time|hour|from|to|start|end|begin|check-?in|check-?out)\b"),
      ("person", r"\b(employee|manager|salesperson|responsible|contact|user|customer|vendor|attendee|driver|approver|guest|applicant|coach|owner|recipient|cashier|buyer|name|partner|author|signed by|representative|technician|operator)\b"),
      ("addr", r"\b(address|street|city|state|country|region|place|venue)\b"),
      ("org", r"\b(company|bank|school|department|team|warehouse|store|shop|location|branch|carrier|manufacturer|provider|supplier|organizer|laboratory)\b")]
BAD = re.compile(r"[%{}<>\n\\_=&;!\"]|\.\.\.|\?$|\.$|^(is|has|show|hide|use|can|allow|enable|display|technical|force|json|kanban|website|message|activity|followers?|last (updated|modified)|created|color|image|icon|url|alias|access|token|smtp|api|css|xml|html|rating|sms|default|parent|child|related|active|sequence)\b"
                 r"|\b(json|domain|mixin|widget|module|template|kanban|wizard|tree view|model|field|image|journal items?|ids|smtp|server|cron|xml|css|follower|chatter|view|menu|button)\b", re.I)
# 中文（政府資料開放平臺）：看結尾與關鍵字
ZH = [("email", r"信箱|郵件|e-?mail"), ("tel", r"電話|手機|傳真|分機|專線"), ("date", r"日期|年月日|生日|期限|截止日?|日$|年月$|年度?$|期間|起訖"),
      ("code", r"編號|代碼|代號|號碼?$|字號|證號|序號|統編|條碼|郵遞區號"), ("pct", r"率$|比例|百分比|比率|佔比|成長"),
      ("amount", r"金額|費用?$|費$|稅$|稅額|款項?$|價|元$|收入|支出|餘額|成本|小計|總計|合計|押金|保證金|利息|補助|薪資?|獎金|預算|決算|折舊|欠繳|保費|規費|罰鍰|所得|盈餘|營業額|負債|資產"),
      ("qty", r"數量|數$|人口|面積|重量|長度|高度|寬度|容量|度數|坪|公尺|公斤|公噸|公頃|平方|次$|溫度|濕度|雨量|里程|戶$|時數|產量|存量|用量|大小|深度|速度"),
      ("time", r"時間|時刻|時段|時分"), ("addr", r"地址|住址|地點|位置|所在地|路段|里別|鄉鎮|縣市|行政區|起點|迄點|段$|站$"),
      ("person", r"姓名|人$|人員$|負責人|代表|承辦|聯絡人|經手|作者|校長|醫師|教師|導師|主任|局長|首長|講師|教練|船長|司機|駕駛"),
      ("org", r"機關|單位|公司|廠商|學校|醫院|商店|店名|局別|科別|部門|機構|銀行|分行|會名|團體|廠名|名稱$|處所")]


def po(f):
    """→ [(參考行, msgid, msgstr)]"""
    out = []
    for blk in re.split(r"\n\s*\n", f.read_text(encoding="utf-8")):
        ref, cur, T = "", None, {"msgid": "", "msgstr": ""}
        for l in blk.splitlines():
            if l.startswith("#:"):
                ref += l + "\n"
            elif l.startswith("#~"):
                break
            else:
                m = re.match(r'(msgid|msgstr)\s+"(.*)"$', l) or re.match(r'()"(.*)"$', l)
                if m:
                    cur = m[1] or cur
                    if cur in T:
                        T[cur] += m[2].replace('\\"', '"').replace("\\n", "\n")
        out.append((ref, T["msgid"], T["msgstr"]))
    return out


def kind(t, table):
    return next((k for k, p in table if re.search(p, t, re.I)), "text")


def main():
    X, opt, bi = defaultdict(lambda: defaultdict(Counter)), defaultdict(set), defaultdict(set)
    for f in sorted((DL / "odoo").glob("*.po")):
        lg = LG[f.stem.split(".")[1]]
        for ref, a, b in po(f):
            field, rep, sel = "field_description:" in ref, re.search(r"arch_db:\w+\.(report|portal|.*document|.*receipt|.*label)", ref), "fields.selection,name" in ref
            a, b = a.strip().rstrip(":").strip(), to_trad(b.strip().rstrip(":：").strip())
            if not (field or rep or sel) or not a or len(a) > 40 or BAD.search(a) or len(a) < 2:
                continue
            for g, t in (("en", a), (lg, b)):
                if not t or len(t) > (44 if g not in ("tw", "cn", "ja", "ko") else 16) or re.search(r"[%{}<>\n\\_=&;!\"]|\.\.\.|[?？。]$|^#", t) or (g != "en" and t == a and g in ("tw", "cn", "ja", "ko")):
                    continue
                if sel and not field:
                    opt[g].add(t)
                else:
                    X[g][kind(a, EN)][t] += 1
                    if g != "en" and t != a:
                        bi[g].add((t, a, kind(a, EN)))
    csv.field_size_limit(10 ** 9)
    C, org = Counter(), Counter()
    with open(DL / "datagov/list.csv", encoding="utf-8-sig", errors="replace") as fi:
        for r in csv.DictReader(fi):
            org[(r.get("提供機關") or "").strip()] += 1
            for x in set(re.split(r"[、;；,，\n\r]+", r.get("主要欄位說明") or "")):
                m = re.match(r"^[\x20-\x7e]*[(（]([^()（）]*[\u4e00-\u9fff][^()（）]*)[)）]$", x.strip())        # IssueDate(資料日期) → 資料日期
                x = (m[1] if m else x).strip().strip(":：")
                if 2 <= len(x) <= 14 and re.search(r"[\u4e00-\u9fff]", x) and not re.search(r"[_=/\\\[\]{}<>\"'|]|\d{2,}|代碼說明|欄位|資料集|Seq", x):
                    C[x] += 1
    for t, n in C.items():
        X["tw"][kind(t, ZH)][t] += min(n, 50)
    out = {g: {k: [t for t, _ in v.most_common()] for k, v in d.items()} for g, d in X.items()}
    out["_bi"] = {g: sorted(v) for g, v in bi.items()}
    out["_opt"] = {g: sorted(v) for g, v in opt.items()}
    out["_org"] = [o for o, n in org.most_common(1500) if 4 <= len(o) <= 16]
    p = Path("D:/p33/extra/labels"); p.mkdir(parents=True, exist_ok=True)
    (p / "x.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    for g, d in out.items():
        if isinstance(d, dict) and not g.startswith("_"):
            print(g, sum(map(len, d.values())), {k: len(v) for k, v in d.items()})
            print("   ", {k: v[:3] + v[len(v) // 2: len(v) // 2 + 3] for k, v in d.items()})
    print("選項", {g: len(v) for g, v in out["_opt"].items()}, "雙語", {g: len(v) for g, v in out["_bi"].items()}, "機關", len(out["_org"]))


if __name__ == "__main__":
    main()
