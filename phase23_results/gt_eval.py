"""Phase 23：使用者 GT（參考資料/*/GT/*.json，巢狀語意欄位）的評分器。
python -I gt_eval.py <快取資料夾（run_dev.py 的輸出）> [--sys E4] [--out 結果.json] [--show]
環境變數 WEBAPP = 用哪一版的程式重算 schema（預設 webapp/）。

每個 GT 葉節點（路徑 → 值）分類：
  kv      印出來的 key → value（有對應的固定欄位或印刷 key）→ 算「讀得到」與「配對對」
  title   單據標題 / 種類（document_title、proof_type、document_type）→ 只算讀得到
  stamp   章、簽名、手寫的名字、章裡的日期 / 局號（stamps、remarks、signature、post_office_stamp…）→ 只算讀得到
  long    超過 40 字的說明（notices、注意事項）→ 只算讀得到
  derived 推論出來的值（iso 日期 / 時間、幣別、順序、位置、件數、檢查碼）→ 不算（日期用 iso 對固定欄位的日期）
讀得到（OCR）：值（正規化）出現在系統輸出的任何文字裡（E1 整頁行、每個欄位的讀值、固定欄位、配對、品項）；數字以數值比對。
字元召回（CR）：GT 值與系統文字裡最像的一段的編輯距離 d → 1 − d / len(GT)（Sellers 近似子字串比對；正規化同「讀得到」寬鬆）。
配對對（KV）：系統的固定欄位（slots / items）或印刷的 key → value 配對裡，key 符合這個欄位、值也符合。
  寬鬆：去標點後相等或互相包含（長度差 ≤ 20%）、數字相等；嚴格：只做 NFKC 與去空白後完全相同（數字仍以數值比對）。
  另外報「值被抽成某個欄位的值」（不管 key）＝ KV-any，用來分開「沒抽出來」與「key 配錯」。
"""
import argparse
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
ap = argparse.ArgumentParser()
ap.add_argument("runs")
ap.add_argument("--sys", default="E4")
ap.add_argument("--out")
ap.add_argument("--show", action="store_true")
A = ap.parse_args()
_wp = os.environ.get("WEBAPP", str(PROJ / "webapp"))
sys.path.insert(0, _wp)
os.environ.setdefault("KV_MODE", "conf")
from schema import extract_schema                        # noqa: E402
from trad import to_trad                                 # noqa: E402

GT_DIRS = {"ntnu": PROJ / "參考資料" / "國立臺灣師範大學" / "GT", "tw": PROJ / "參考資料" / "台灣發票收據" / "GT"}

# ------------------------------------------------------------------ 欄位對應（路徑的正規式 → 類別、固定欄位、印刷 key 的正規式）
DERIVED = re.compile(r"(iso_date|iso_datetime|currency|(^|\.)order$|position$|total_count|total_receipts|total_tickets|total_tickets_visible|"
                     r"check_digit|copies_visible|background_document|annotations_on_image|\.datetime$|^print_url$|passenger_label|"
                     r"^tickets\[\]\.date$|certificates\[\]\.station_zh$)")   # [事後] ISO 日期、日文站名的中文翻譯：不是印出來的字
STAMP = re.compile(r"(stamp|remarks|signature|owner_stamp|post_office_stamp)")
TITLE = re.compile(r"(document_title|proof_type|document_type|certificates\[\]\.title)")
K_NO = r"號碼|編號|序號|票號|卡號|控管|訂位|交易|收據|號|No|NO|番号|代碼"
MAP = [  # (路徑正規式, 固定欄位, 印刷 key 正規式)
    (r"seller\.name$|^operator$", ["seller"], r"賣方|店名|商號|營業人|公司名稱|名稱|發行|開立"),
    (r"seller\.tax_id$", ["seller_tax_id"], r"統一編號|統編|賣方"),
    (r"seller\.(phone|secondary_phone|mobile_phones\[\])$|^(contact_phone|service_phone)$", ["seller_phone"], r"電話|TEL|Tel|tel|手機|行動|客服|電"),
    (r"seller\.address$", ["seller_addr"], r"地址|住址|址"),
    (r"seller\.owner$", [], r"負責人"),
    (r"buyer\.(name|business_name)$|receipts\[\]\.buyer\.name$", ["buyer"], r"買受人|買方|茲證明|台照|客戶|抬頭"),
    (r"buyer\.tax_id$", ["buyer_tax_id"], r"統一編號|統編|買受人"),
    (r"buyer\.deduction_category$", [], r"進貨|固定資產|扣抵"),
    (r"^(date|datetime|issue_date|departure_valid_date)\.(roc_date|raw)$|tickets\[\]\.date_raw$", ["date"], r"日期|日|年"),
    (r"^print_date\.raw$", [], r"列印"),
    (r"^datetime\.time$", ["time"], r"時間|時"),
    (r"boarding_datetime\.raw$", ["date", "time"], r"乘車|搭乘|時間|日期"),
    (r"^entry\.(datetime_raw|station)$", ["from", "time"], r"進站|入站|起"),
    (r"^exit\.(datetime_raw|station)$", ["to"], r"出站|下車|到"),
    (r"start_time\.raw$", ["time"], r"上車|開始"),
    (r"end_time\.raw$", ["time"], r"下車|結束"),
    (r"issued_info\.(datetime_raw|station)$", [], r"列印|開立|發行|售票"),
    (r"(total_amount\.numeric|amounts\.total_amount|amount\.total|amount\.numeric|fare\.total_amount|fare_details\.total_fare|"
     r"payment\.total|amounts\.grand_total|receipts\[\]\.amount\.numeric)$", ["total"], r"總計|合計|總額|金額|應收|實收|車資|票價|跳表|NT"),
    (r"(amounts\.sales_amount|fare_details\.sales_amount|payment\.subtotal)$", ["subtotal"], r"銷售額|小計|未稅"),
    (r"(amounts\.business_tax|fare_details\.business_tax)$", ["tax"], r"稅額|營業稅|稅"),
    (r"chinese_capital$", ["total_words"], r"大寫|新臺幣|新台幣|合計"),
    (r"(fare\.amount|fare\.meter_fare|tickets\[\]\.fare\.amount|amount\.ticket_fare|deduct_value\.amount)$", ["total"],
     r"票價|車資|跳表|運價|金額|扣款|扣|NT|費"),
    (r"(amount\.raw|fare\.raw|tickets\[\]\.fare\.raw|deduct_value\.raw)$", ["total"], r"票價|車資|金額|扣款|扣|NT|總計|合計"),
    (r"amounts\.paid_out$", [], r"支出|付出"),
    (r"payment\.cash_received$", [], r"現金|收"),
    (r"payment\.change$", [], r"找零|找"),
    (r"payment\.method$|tickets\[\]\.payment_method$", [], r"付款|支付|刷|現金"),
    (r"^invoice_number$", ["invoice_no"], r"發票號碼|號碼|號"),
    (r"^invoice_track$", ["invoice_no"], r"發票號碼|字軌|號碼"),
    (r"^invoice_period$", ["period"], r"期別|月份|期"),
    (r"^tax_category$", ["tax_type"], r"課稅別|應稅|稅別"),
    (r"^copy_type$", ["doc_copy"], r"聯"),
    (r"(serial_number|receipt_number|control_number|card_number|card_or_ticket_number|ticket_number|ticket_serial|reservation_number|"
     r"transaction_code|barcode_number|transaction_codes\.\w+|certificates\[\]\.ticket_number)$", ["doc_no", "invoice_no"], K_NO),
    (r"plate_number$|tickets\[\]\.train_number$", ["vehicle_no"], r"車號|車牌|車次|次"),
    (r"(tickets\[\]\.seat|route_segments\[\]\.seat|route_segments\[\]\.seat_en)$", ["seat"], r"座|車廂|SEAT|Seat"),
    (r"(tickets\[\]\.car|route_segments\[\]\.car|cabin_class\.(zh|en)|seat_info\.(zh|en)|seat_status(_en)?)$", ["seat"], r"車廂|廂|座|車|Car|CAR"),
    (r"(^departure_station(\.zh|\.code)?|tickets\[\]\.departure\.station_(zh|en)|route_segments\[\]\.from_(zh|en))$", ["from"],
     r"起程|起站|出發|上車|進站|起|Dep|From|發"),
    (r"(^arrival_station(\.zh|\.code)?|tickets\[\]\.arrival\.station_(zh|en)|route_segments\[\]\.to_(zh|en))$", ["to"],
     r"到達|到站|迄|下車|出站|到|Arr|To"),
    (r"tickets\[\]\.departure\.(time|raw)$", ["time"], r"開|出發|發車"),
    (r"tickets\[\]\.arrival\.(time|raw)$", [], r"到|抵達"),
    (r"(ticket_type|passenger_type|ticket_category|tickets\[\]\.ticket_category|card_type|tickets\[\]\.train_class\.(zh|en)|direction)$", [],
     r"票種|票別|全票|半票|成人|單程|車種|卡別|票卡|種"),
    (r"distance_km$", [], r"里程|公里|距離"),
    (r"wait_time$", [], r"停等|等候"),
    (r"fare_version$", [], r"費率"),
    (r"meter_info\.brand$", [], r"廠牌|計費表"),
    (r"meter_info\.serial_number$", [], r"器號|計費表"),
    (r"(^handler|receipts\[\]\.handler)$", [], r"經辦|經手|承辦"),
    (r"(item_purchased|receipts\[\]\.item_purchased)$", [], r"購買|品名|項目|確經"),
    (r"tickets\[\]\.issue_date$", [], r"發行|開立"),
    (r"tickets\[\]\.validity$", [], r"有效|限"),
    (r"venue_details\.\w+$", [], r"人數|館|廳|棟"),
    (r"certificates\[\]\.(station_jp|station_zh|line|operator|note|datetime_raw)$", [], r"駅|線|発行|日|時"),
]
MAPC = [(re.compile(rx), slots, re.compile(kx)) for rx, slots, kx in MAP]


def nz(t):
    t = unicodedata.normalize("NFKC", to_trad(str(t or ""))).replace("臺", "台")
    return re.sub(r"[\s:：,，.。()（）\-－/·・、]", "", t).lower()


def ns(t):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(t or "")))


def num(t):
    if isinstance(t, (int, float)) and not isinstance(t, bool):
        return Decimal(str(t))
    s = unicodedata.normalize("NFKC", str(t or "")).replace(",", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    if len(m) != 1:
        return None
    try:
        return Decimal(m[0])
    except InvalidOperation:
        return None


MONEY = re.compile(r"(NT\$?|NT:|NTD|\$)?\s*[\d,]+(\.\d+)?")      # [事後] 'NT: 3025.00'、'NT$90' 也以數值比對


def is_num_value(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) or bool(MONEY.fullmatch(str(v).strip()))


CN_D = {c: i for i, c in enumerate("〇一二三四五六七八九")}
CN_D.update({"○": 0, "零": 0, "十": 10})


def _cn_int(t):
    t = t.replace("○", "〇")
    if t.isdigit():
        return int(t)
    if "十" in t:                                         # 十、十一、二十
        a, _, b = t.partition("十")
        return (CN_D.get(a, 1) if a else 1) * 10 + (CN_D.get(b, 0) if b else 0)
    if all(c in CN_D for c in t):
        return int("".join(str(CN_D[c]) for c in t))
    return None


def period_key(t):
    """[事後] 發票期別的語意比對：(民國年, 起月, 迄月)；'中華民國100年5-6月份' = '100年05-06月' = '一〇〇年五、六月份'。"""
    t = unicodedata.normalize("NFKC", str(t or "")).replace("中華民國", "").replace("民國", "")
    m = re.search(r"([0-9〇○一二三四五六七八九]{2,4})\s*年\s*([0-9〇○一二三四五六七八九十]{1,3})\s*[-~、,，至]\s*([0-9〇○一二三四五六七八九十]{1,3})\s*月", t)
    if not m:
        return None
    y, a, b = (_cn_int(x) for x in m.groups())
    if None in (y, a, b):
        return None
    return (y - 1911 if y > 1911 else y, a, b)


def parts_of(g):
    """[事後] GT 'X (Y)'：Y 是註解 / 翻譯 → 寬鬆比對時 X、Y 任一個也算；
    [事後 2] 沒有括號的中英並列「台灣高鐵 Taiwan High Speed Rail」也一樣（中文段、英文段任一個）。"""
    m = re.fullmatch(r"(.+?)\s*[（(]([^()（）]+)[)）]\s*", str(g))
    if m:
        return [str(g), m.group(1), m.group(2)]
    m = re.fullmatch(r"([^A-Za-z]*[一-鿿][^A-Za-z]*?)\s+([A-Za-z][A-Za-z .,&'\-]+)", str(g).strip())
    return [str(g)] + ([m.group(1), m.group(2)] if m else [])


def same(p, g, strict):
    if p is None:
        return False
    if not strict and not is_num_value(g):
        return any(_same1(p, x, False) for x in parts_of(g))
    return _same1(p, g, strict)


def _same1(p, g, strict):
    if is_num_value(g):
        a, b = num(p), num(g)
        return a is not None and b is not None and a == b
    if strict:
        return ns(p) == ns(g) and ns(g) != ""
    a, b = nz(p), nz(g)
    return bool(a and b) and (a == b or ((a in b or b in a) and abs(len(a) - len(b)) <= max(1, 0.2 * len(b))))


def readable(g, text_n, text_s, nums):
    if is_num_value(g):
        v = num(g)
        return v is not None and v in nums
    return any(nz(x) and nz(x) in text_n for x in parts_of(g)), (ns(g) and ns(g) in text_s)


def sellers(pat, text):
    """近似子字串比對：pat 與 text 任一段的最小編輯距離（向量化 DP）。"""
    import numpy as np
    m, n = len(pat), len(text)
    if m == 0:
        return 0
    if n == 0:
        return m
    t = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    idx = np.arange(n + 1)
    prev = np.zeros(n + 1, dtype=np.int64)                 # 第 0 列：任何位置開始都免費
    for i, ch in enumerate(pat, 1):
        cost = (t != ord(ch)).astype(np.int64)
        e = np.empty(n + 1, dtype=np.int64)
        e[0] = i
        e[1:] = np.minimum(prev[:-1] + cost, prev[1:] + 1)
        prev = np.minimum.accumulate(e - idx) + idx        # 同一列往右的插入（D[i][j-1] + 1）
    return int(prev.min())


def char_recall(g, text_n):
    a = nz(g)
    return 1.0 - min(len(a), sellers(a, text_n)) / len(a) if a else None


def leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{p}.{k}" if p else k)
    elif isinstance(x, list):
        for v in x:
            yield from leaves(v, p + "[]")
    elif x not in (None, ""):
        yield p, x


def kind_of(path, v):
    if DERIVED.search(path) and not path.endswith("datetime_raw"):
        return "derived"
    if TITLE.search(path):
        return "title"
    if STAMP.search(path):
        return "stamp"
    if isinstance(v, str) and len(v) > 40 or path.startswith("notices"):
        return "long"
    return "kv"


agg = defaultdict(lambda: defaultdict(int))
per_doc, misses, odd, per_field = {}, [], [], []
runs = Path(A.runs)
for tag, gdir in GT_DIRS.items():
    for gf in sorted(gdir.glob("*.json")):
        stem = unicodedata.normalize("NFC", gf.stem)
        rf = runs / f"{tag}__{stem}.json"
        if not rf.exists():
            continue
        gt = json.loads(gf.read_text(encoding="utf-8"))
        pages = json.loads(rf.read_text(encoding="utf-8"))["pages"]
        scs = [extract_schema(pg, A.sys) for pg in pages]
        slots = defaultdict(list)
        for sc in scs:
            for s in sc["slots"]:
                if s.get("value") is not None:
                    slots[s["key"]].append(s["value"])
        items = [it for sc in scs for it in sc.get("items") or []]
        pairs = [p for sc in scs for p in sc.get("pairs") or [] if p.get("value") not in (None, "")]
        outs = [ln["text"] for pg in pages for ln in pg.get("lines") or []]
        outs += [f["values"].get(A.sys) or "" for pg in pages for f in pg.get("fields") or []]
        outs += [str(s.get("display") or s.get("value") or "") for sc in scs for s in sc["slots"]]
        outs += [f'{p["key"]}{p["value"]}' for p in pairs]
        outs += [str(it.get(k)) for it in items for k in ("desc", "qty", "price", "amount") if it.get(k) is not None]
        alltext = " ".join(outs)
        text_n, text_s = nz(alltext), ns(alltext)
        nums = {num(m) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", unicodedata.normalize("NFKC", alltext)) if num(m) is not None}
        all_vals = [v for vs in slots.values() for v in vs] + [p["value"] for p in pairs] + \
                   [str(it.get(k)) for it in items for k in ("desc", "qty", "price", "amount") if it.get(k) is not None]
        # 日期：GT 的 iso → 固定欄位 date（ISO）
        isos = {p.rsplit(".", 1)[0]: v for p, v in leaves(gt) if p.endswith("iso_date")}
        r = defaultdict(int)
        for li, (path, v) in enumerate(leaves(gt)):
            k = kind_of(path, v)
            r[f"n_{k}"] += 1
            if k == "derived":
                continue
            rd = readable(v, text_n, text_s, nums)
            rl, rs = (rd, rd) if isinstance(rd, bool) else rd
            r[f"read_{k}"] += bool(rl)
            r[f"read_strict_{k}"] += bool(rs)
            cr = 1.0 if rl else char_recall(v, text_n)
            if cr is not None:
                r[f"cr_{k}"] += cr
                r[f"ncr_{k}"] += 1
            pf = {"doc": f"{tag}/{stem}", "i": li, "path": path, "kind": k, "read": bool(rl), "read_s": bool(rs), "cr": cr}
            per_field.append(pf)
            if k != "kv":
                continue
            # items[] 另外比對
            ok_l = ok_s = False
            m = next(((s, kx) for rx, s, kx in MAPC if rx.search(path)), None)
            if path.startswith("items[]"):
                part = {"description": "desc", "quantity": "qty", "unit_price": "price", "amount": "amount", "total_price": "amount"}.get(path.split(".")[-1])
                if part:
                    ok_l = any(same(it.get(part), v, False) for it in items)
                    ok_s = any(same(it.get(part), v, True) for it in items)
                m = m or ([], re.compile(r"品名|數量|單價|金額|單位"))
            if m is None:
                r["unmapped"] += 1
                misses.append({"doc": f"{tag}/{stem}", "path": path, "gt": v, "why": "沒有對應"})
                continue
            sl, kx = m
            cand = [x for s in sl for x in slots.get(s, [])]
            # 日期固定欄位是 ISO：GT 的 raw 日期用同一個父節點的 iso 比
            parent = path.rsplit(".", 1)[0]
            if "date" in sl and parent in isos:
                ok_l = ok_l or any(str(x) == str(isos[parent]) for x in slots.get("date", []))
                ok_s = ok_s or any(str(x) == str(isos[parent]) for x in slots.get("date", []))
            if path.endswith("invoice_period") and period_key(v):
                ok_l = ok_l or any(period_key(x) == period_key(v) for x in slots.get("period", []))
                ok_s = ok_s or any(period_key(x) == period_key(v) for x in slots.get("period", []))
            if path.endswith("invoice_track"):
                ok_l = ok_l or any(ns(x).upper().startswith(ns(v).upper()) for x in slots.get("invoice_no", []))
                ok_s = ok_s or any(ns(x).upper().startswith(ns(v).upper()) for x in slots.get("invoice_no", []))
            elif path.endswith("invoice_number"):
                ok_l = ok_l or any(ns(x).endswith(ns(v)) for x in slots.get("invoice_no", []))
                ok_s = ok_s or any(ns(x).endswith(ns(v)) for x in slots.get("invoice_no", []))
            ok_l = ok_l or any(same(x, v, False) for x in cand) or any(kx.search(p["key"]) and same(p["value"], v, False) for p in pairs)
            ok_s = ok_s or any(same(x, v, True) for x in cand) or any(kx.search(p["key"]) and same(p["value"], v, True) for p in pairs)
            anyv = any(same(x, v, False) for x in all_vals)
            pf.update(ok=bool(ok_l), ok_s=bool(ok_s), any=bool(anyv or ok_l))
            r["kv_ok"] += ok_l
            r["kv_ok_strict"] += ok_s
            r["kv_any"] += anyv or ok_l
            if ok_l and not rl:
                odd.append({"doc": f"{tag}/{stem}", "path": path, "gt": v})
            if not ok_l:
                misses.append({"doc": f"{tag}/{stem}", "path": path, "gt": v, "read": bool(rl), "any": anyv,
                               "why": "OCR 沒讀到" if not rl else ("抽成別的 key 的值" if anyv else "讀到了但沒有成為任何欄位的值")})
        # [事後 2] 配對的精確率：系統的每一組配對（key ＋ 值），值與這份 GT 的任何一個非推論值相同 → 對；GT 沒列的合理配對也算錯 → 下界
        gvals = [v for pth, v in leaves(gt) if kind_of(pth, v) != "derived"]
        for p in pairs:
            r["pp_n"] += 1
            r["pp_ok"] += any(same(p["value"], g, False) for g in gvals)
        per_doc[f"{tag}/{stem}"] = dict(r)
        for kk, vv in r.items():
            agg[tag][kk] += vv
            agg["all"][kk] += vv

res = {"per_doc": per_doc, "agg": {k: dict(v) for k, v in agg.items()}, "misses": misses, "per_field": per_field}
for t in ("ntnu", "tw", "all"):
    a = agg[t]
    n = a["n_kv"]
    print(f"[{t}] kv 欄位 {n}（沒有對應 {a['unmapped']}）｜讀得到 {a['read_kv'] / max(1, n):.1%}（嚴格 {a['read_strict_kv'] / max(1, n):.1%}）｜"
          f"key → value 對 {a['kv_ok'] / max(1, n):.1%}（嚴格 {a['kv_ok_strict'] / max(1, n):.1%}；值有被抽成欄位 {a['kv_any'] / max(1, n):.1%}）｜"
          f"標題讀得到 {a['read_title']}/{a['n_title']}、章 / 手寫 {a['read_stamp']}/{a['n_stamp']}、長說明 {a['read_long']}/{a['n_long']}；推論值（不算）{a['n_derived']}")
    print(f"      配對精確率（值是 GT 的某個值；下界）：{a['pp_ok'] / max(1, a['pp_n']):.1%}（{a['pp_ok']} / {a['pp_n']} 組）")
    crs = {k: a[f"cr_{k}"] / a[f"ncr_{k}"] for k in ("kv", "title", "stamp", "long") if a[f"ncr_{k}"]}
    ncr = sum(a[f"ncr_{k}"] for k in ("kv", "title", "stamp", "long"))
    print(f"      字元召回 CR：全部 {sum(a[f'cr_{k}'] for k in ('kv', 'title', 'stamp', 'long')) / max(1, ncr):.1%}（{ncr} 個值）｜"
          + "、".join(f"{k} {v:.1%}" for k, v in crs.items()))
if A.show:
    from collections import Counter
    print("錯的原因：", Counter(m["why"] for m in misses))
    print("配對對但「讀得到」判成沒讀到（評分器不一致）：", len(odd))
    for o in odd:
        print("  ", o)
if A.out:
    Path(A.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
