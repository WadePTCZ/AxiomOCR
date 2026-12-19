"""Phase 32（176）：各資料集的標註 → 統一的實體格式（之後 align32.py 再轉到 OCR 段落）。只讀標註，不看任何模型的輸出。
每份文件：{"entities": [{"id", "box"（原始影像座標 x0,y0,x1,y1）, "text", "role", "field"}], "links": [(key 實體 id, value 實體 id)],
          "rows": [[同一個品項的實體 id…]], "regions": [{"box", "field", "role_mode"}]（FATURA 的區域標註）, "has": {"role", "field", "link", "row"}}
role ∈ other / header / key / value / ignore（ignore = 不算損失）；field ∈ FIELDS（統一的欄位表；key 的 field = 它標的欄位）。
has = 這個資料集提供哪些監督（沒有的那一種在訓練時遮掉，不當成負例）。
欄位表（事先定好；國內 / 國外收據與發票共同的欄位，對到 webapp schema 的固定欄位）："""
import json
import re
import sys
from pathlib import Path

FIELDS = ["none",
          "seller.name", "seller.address", "seller.phone", "seller.tax_id", "seller.other",
          "buyer.name", "buyer.address", "buyer.tax_id", "buyer.other",
          "doc.title", "doc.number", "doc.date", "doc.time", "doc.due_date", "doc.other",
          "amount.subtotal", "amount.tax", "amount.discount", "amount.total", "amount.total_words", "amount.paid", "amount.change",
          "amount.other",
          "item.name", "item.qty", "item.unit_price", "item.amount", "item.other"]
ROLES = ["other", "header", "key", "value"]

CORD_F = {"menu.nm": "item.name", "menu.cnt": "item.qty", "menu.unitprice": "item.unit_price", "menu.price": "item.amount",
          "menu.num": "item.other", "menu.sub_nm": "item.other", "menu.sub_cnt": "item.other", "menu.sub_price": "item.other",
          "menu.sub_unitprice": "item.other", "menu.sub_etc": "item.other", "menu.discountprice": "item.other", "menu.etc": "item.other",
          "menu.itemsubtotal": "item.other", "menu.vatyn": "item.other", "void_menu.nm": "none", "void_menu.price": "none",
          "sub_total.subtotal_price": "amount.subtotal", "sub_total.tax_price": "amount.tax", "sub_total.discount_price": "amount.discount",
          "sub_total.service_price": "amount.other", "sub_total.othersvc_price": "amount.other", "sub_total.etc": "amount.other",
          "total.total_price": "amount.total", "total.cashprice": "amount.paid", "total.creditcardprice": "amount.paid",
          "total.emoneyprice": "amount.paid", "total.changeprice": "amount.change", "total.menuqty_cnt": "amount.other",
          "total.menutype_cnt": "amount.other", "total.total_etc": "amount.other"}
WR_F = {1: "seller.name", 3: "seller.address", 5: "seller.phone", 7: "doc.date", 9: "doc.time", 11: "item.name", 13: "item.qty",
        15: "item.amount", 17: "amount.subtotal", 19: "amount.tax", 21: "amount.other", 23: "amount.total"}
FAT_F = {"TITLE": "doc.title", "NUMBER": "doc.number", "DATE": "doc.date", "DUE_DATE": "doc.due_date", "PO_NUMBER": "doc.other",
         "SELLER_NAME": "seller.name", "SELLER_ADDRESS": "seller.address", "SELLER_EMAIL": "seller.other", "SELLER_SITE": "seller.other",
         "GSTIN_SELLER": "seller.tax_id", "GSTIN": "seller.tax_id", "BUYER": "buyer", "BILL_TO": "buyer", "SEND_TO": "buyer.other",
         "GSTIN_BUYER": "buyer.tax_id", "SUB_TOTAL": "amount.subtotal", "TAX": "amount.tax", "DISCOUNT": "amount.discount",
         "TOTAL": "amount.total", "AMOUNT_DUE": "amount.other", "TOTAL_WORDS": "amount.total_words",
         "NOTE": "none", "CONDITIONS": "none", "PAYMENT_DETAILS": "mask", "OTHER": "mask", "INVOICE_INFO": "mask", "TABLE": "mask",
         "LOGO": "ignore"}
# 增值税发票：key（question）的文字 → 欄位（簡體 / 繁體都比；由上而下第一個「名称 / 纳税人识别号 / 地址电话」是購買方、第二個是銷售方）
VAT_KEYS = [(r"开票日期|開票日期", "doc.date"), (r"^(No|NO|No\.|发票号码|發票號碼)$", "doc.number"), (r"发票代码|發票代碼|校验码|校驗碼", "doc.other"),
            (r"合计金额|合計金額|^合\s*计$|^合\s*計$", "amount.subtotal"), (r"合计税额|合計稅額", "amount.tax"),
            (r"小写|小寫", "amount.total"), (r"大写|大寫|价税合计|價稅合計", "amount.total_words"),
            (r"货物或应税劳务|貨物或應稅勞務|项目名称|項目名稱|^名\s*称$|^名\s*稱$", "NAME"),
            (r"纳税人识别号|納稅人識別號|统一社会信用代码|統一社會信用代碼", "TAXID"), (r"地\s*址|电\s*话|電\s*話", "ADDR"),
            (r"开户行|開戶行|账号|帳號", "BANK"), (r"规格型号|規格型號|^单位$|^單位$|税率|稅率|^税额$|^稅額$", "item.other"),
            (r"^数\s*量$|^數\s*量$", "item.qty"), (r"^单\s*价$|^單\s*價$", "item.unit_price"), (r"^金\s*额$|^金\s*額$", "item.amount")]


def _box4(pts):
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _union(bs):
    return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]


def xfund_doc(it):
    data = _cache_json(it["ann"]["file"])
    d = next(x for x in data["documents"] if x["id"] == it["ann"]["doc_id"])
    lab = {"question": "key", "answer": "value", "header": "header", "other": "other"}
    ents, ids = [], set()
    for e in d["document"]:
        if not (e.get("text") or "").strip():
            continue
        ents.append({"id": e["id"], "box": list(map(float, e["box"])), "text": e["text"], "role": lab.get(e.get("label"), "other"), "field": None})
        ids.add(e["id"])
    role = {e["id"]: e["role"] for e in ents}
    links = sorted({(a, b) for e in d["document"] for a, b in e.get("linking") or []
                    if a in ids and b in ids and role[a] == "key" and role[b] == "value"})
    return {"entities": ents, "links": links, "rows": [], "has": {"role": True, "field": False, "link": True, "row": False}}


def funsd_doc(it):
    g = json.loads(Path(it["ann"]["file"]).read_text(encoding="utf-8"))
    lab = {"question": "key", "answer": "value", "header": "header", "other": "other"}
    ents, ids = [], set()
    for e in g["form"]:
        if not (e.get("text") or "").strip():
            continue
        ents.append({"id": e["id"], "box": list(map(float, e["box"])), "text": e["text"], "role": lab.get(e.get("label"), "other"), "field": None})
        ids.add(e["id"])
    role = {e["id"]: e["role"] for e in ents}
    links = set()
    for e in g["form"]:
        for a, b in e.get("linking") or []:
            if a in ids and b in ids:
                if role[a] == "key" and role[b] == "value":
                    links.add((a, b))
                elif role[b] == "key" and role[a] == "value":
                    links.add((b, a))
    return {"entities": ents, "links": sorted(links), "rows": [], "has": {"role": True, "field": False, "link": True, "row": False}}


def cord_doc(it):
    """每一行（valid_line）的 key 字（is_key = 1）與值字各成一個實體；同 group_id ＋ 同類別：key → value；同 group_id 的 menu.* = 同一個品項。"""
    g = json.loads(Path(it["ann"]["file"]).read_text(encoding="utf-8"))
    ents, links, groups = [], [], {}
    for li, ln in enumerate(g["valid_line"]):
        f = CORD_F.get(ln["category"], "none")
        for is_key in (1, 0):
            ws = [w for w in ln["words"] if bool(w.get("is_key")) == bool(is_key) and w["text"].strip()]
            if not ws:
                continue
            box = _union([_box4([(w["quad"][f"x{k}"], w["quad"][f"y{k}"]) for k in (1, 2, 3, 4)]) for w in ws])
            e = {"id": len(ents), "box": box, "text": " ".join(w["text"] for w in ws), "role": "key" if is_key else "value", "field": f,
                 "_g": (ln["category"], ln.get("group_id")), "_menu": ln["category"].startswith("menu.")}
            ents.append(e)
            groups.setdefault(ln.get("group_id"), []).append(e)
    for gid, es in groups.items():
        for k in [e for e in es if e["role"] == "key"]:
            for v in [e for e in es if e["role"] == "value" and e["_g"][0] == k["_g"][0]]:
                links.append((k["id"], v["id"]))
    rows = [[e["id"] for e in es if e["_menu"] and e["role"] == "value"] for gid, es in groups.items()]
    rows = [r for r in rows if len(r) >= 2]
    for e in ents:
        e.pop("_g"); e.pop("_menu")
    return {"entities": ents, "links": links, "rows": rows, "has": {"role": True, "field": True, "link": True, "row": True}}


def wildreceipt_doc(it):
    """25 類：*_key / *_value；連結 = 同一欄位的 key → 同列右邊或下方最近的 value（Prod_*_key 是欄頭 → 同一欄的每一格）；品項列 = 同列的 Prod 值。"""
    line = Path(it["ann"]["file"]).read_text(encoding="utf-8").splitlines()[it["ann"]["line"]]
    r = json.loads(line)
    ents = []
    for k, a in enumerate(r["annotations"]):
        if not a["text"].strip():
            continue
        lab = a["label"]
        role = "ignore" if lab == 0 else ("other" if lab == 25 else ("value" if lab % 2 == 1 else "key"))
        field = WR_F.get(lab if lab % 2 == 1 else lab - 1, "none") if role in ("key", "value") else ("none" if role == "other" else None)
        ents.append({"id": k, "box": _box4(list(zip(a["box"][0::2], a["box"][1::2]))), "text": a["text"], "role": role, "field": field, "_c": lab})
    links = []
    for kk in [e for e in ents if e["role"] == "key"]:
        vals = [v for v in ents if v["role"] == "value" and v["_c"] == kk["_c"] - 1]
        if not vals:
            continue
        kx0, ky0, kx1, ky1 = kk["box"]
        kh = max(1.0, ky1 - ky0)
        if kk["_c"] in (12, 14, 16):                      # 欄頭（Item / Qty / Price）→ 同一欄、在它下面的每一格
            for v in vals:
                vx0, vy0, vx1, vy1 = v["box"]
                if vy0 >= ky0 and min(kx1, vx1) - max(kx0, vx0) > -0.5 * kh:
                    links.append((kk["id"], v["id"]))
            continue

        def dist(v):
            vx0, vy0, vx1, vy1 = v["box"]
            same_row = min(ky1, vy1) - max(ky0, vy0) > 0.3 * kh and vx0 >= kx0
            below = vy0 >= ky0 and vy0 - ky1 < 3 * kh
            return (0 if same_row else 1, abs((vy0 + vy1) / 2 - (ky0 + ky1) / 2) + abs(vx0 - kx1) * 0.1) if (same_row or below) else None
        cand = [(dist(v), v) for v in vals if dist(v) is not None]
        if cand:
            links.append((kk["id"], min(cand, key=lambda x: x[0])[1]["id"]))
    rows = []
    for nm in [e for e in ents if e["_c"] == 11]:
        y0, y1 = nm["box"][1], nm["box"][3]
        h = max(1.0, y1 - y0)
        same = [e["id"] for e in ents if e["_c"] in (13, 15) and min(y1, e["box"][3]) - max(y0, e["box"][1]) > 0.4 * h]
        if same:
            rows.append([nm["id"]] + same)
    for e in ents:
        e.pop("_c")
    return {"entities": ents, "links": sorted(set(links)), "rows": rows, "has": {"role": False, "field": True, "link": True, "row": True},
            "note": "role 只有 key / value / other 的類別標註（Others = 25 才是 other；沒標 key 的欄位標籤也算 other）→ role 監督用 has.role = False 保守處理"}


def sroie_doc(it):
    """task1 的文字行（框 ＋ 文字）＋ task2 的 4 個欄位字串：行的文字是欄位字串的一部分 → 該欄位（店名 / 地址 / 日期 / 總計）。key 沒有標 → 只有欄位監督。"""
    kie = json.loads(Path(it["ann"]["kie"]).read_text(encoding="utf-8", errors="ignore"))
    ents = []
    for k, line in enumerate(Path(it["ann"]["lines"]).read_text(encoding="utf-8", errors="ignore").splitlines()):
        parts = line.split(",", 8)
        if len(parts) < 9 or not parts[8].strip():
            continue
        try:
            pts = list(map(float, parts[:8]))
        except ValueError:
            continue
        ents.append({"id": k, "box": _box4(list(zip(pts[0::2], pts[1::2]))), "text": parts[8].strip(), "role": None, "field": "none"})
    nz = lambda s: re.sub(r"\s+", "", (s or "").upper())   # noqa: E731
    comp, addr, date, total = (nz(kie.get(k)) for k in ("company", "address", "date", "total"))
    tot_lines = []
    for e in ents:
        t = nz(e["text"])
        if not t:
            continue
        if comp and len(t) >= 3 and t in comp:
            e["field"] = "seller.name"
        elif addr and len(t) >= 4 and t in addr:
            e["field"] = "seller.address"
        elif date and date in t:
            e["field"] = "doc.date"
        elif total and re.search(r"(?<![\d.])" + re.escape(total) + r"(?![\d])", t):
            tot_lines.append(e)
    # 總計：同一個金額常出現好幾行（TOTAL、CASH、ROUNDED…）→ 有「TOTAL」字樣的行優先，否則第一行
    if tot_lines:
        pick = next((e for e in tot_lines if re.search(r"TOTAL|AMOUNT|NETT?\b|DUE", e["text"].upper()) and
                     not re.search(r"SUB\s*-?\s*TOTAL|EXCL|GST\s*\(|TAX", e["text"].upper())), tot_lines[0])
        pick["field"] = "amount.total"
        for e in tot_lines:
            if e is not pick:
                e["field"] = None                            # 同金額的其他行：不確定 → 不算損失
    return {"entities": ents, "links": [], "rows": [], "has": {"role": False, "field": True, "link": False, "row": False}}


def fatura_doc(it, H=841.0):
    """FATURA 只有區域標註（PDF 點座標，原點在左下 → y = H − y）：區域的類別 → 欄位；區域裡的 key / 值在 OCR 段落那一步分（align32）。"""
    g = json.loads(Path(it["ann"]["file"]).read_text(encoding="utf-8"))
    regions = []

    def add(name, bbox, text):
        (x0, y0), (x1, y1) = bbox
        b = [min(x0, x1), H - max(y0, y1), max(x0, x1), H - min(y0, y1)]
        key = re.sub(r"\(.*$", "", name)
        f = FAT_F.get(name) or FAT_F.get(key) or ("amount.tax" if re.match(r"GST|VAT|TAX", name) else "mask")
        regions.append({"box": b, "class": name, "field": f, "text": text or ""})
    for name, v in g.items():
        if isinstance(v, dict) and "bbox" in v:
            add(name, v["bbox"], v.get("text"))
        elif isinstance(v, list):                          # TABLE：[[{"bbox"}]]；OTHER / INVOICE_INFO：清單
            stack = list(v)
            while stack:
                x = stack.pop()
                if isinstance(x, list):
                    stack += x
                elif isinstance(x, dict) and "bbox" in x:
                    add(name, x["bbox"], x.get("text"))
    return {"entities": [], "links": [], "rows": [], "regions": regions,
            "has": {"role": True, "field": True, "link": True, "row": False}}


def vat_doc(it):
    """PaddleOCR KIE 格式（question / answer / linking），同 XFUND；欄位由 key 的文字決定（VAT_KEYS），值的欄位 = 連到的 key 的欄位。"""
    line = Path(it["ann"]["file"]).read_text(encoding="utf-8").splitlines()
    line = [l for l in line if "\t" in l][it["ann"]["line"]]
    anns = json.loads(line.split("\t", 1)[1])
    lab = {"question": "key", "answer": "value", "header": "header", "other": "other"}
    ents = []
    for a in anns:
        if not (a.get("transcription") or "").strip():
            continue
        ents.append({"id": a["id"], "box": _box4(a["points"]), "text": a["transcription"], "role": lab.get(str(a.get("label", "")).lower(), "other"),
                     "field": None})
    byid = {e["id"]: e for e in ents}
    links = set()
    for a in anns:
        for x, y in a.get("linking") or []:
            if x in byid and y in byid:
                if byid[x]["role"] == "key" and byid[y]["role"] == "value":
                    links.add((x, y))
                elif byid[y]["role"] == "key" and byid[x]["role"] == "value":
                    links.add((y, x))
    order = {}
    for e in sorted([e for e in ents if e["role"] == "key"], key=lambda e: (e["box"][1], e["box"][0])):
        t = re.sub(r"\s", "", e["text"]).rstrip(":：")
        f = next((ff for pat, ff in VAT_KEYS if re.search(pat, t)), "none")
        if f in ("NAME", "TAXID", "ADDR", "BANK"):
            n = order.get(f, 0)
            order[f] = n + 1
            if f == "NAME" and re.search(r"货物|貨物|项目|項目", t):
                f = "item.name"
            else:
                who = "buyer" if n == 0 else "seller"
                f = {"NAME": f"{who}.name", "TAXID": f"{who}.tax_id", "ADDR": f"{who}.address", "BANK": f"{who}.other"}[f]
        e["field"] = f
    for k, v in links:
        if byid[v]["field"] is None:
            byid[v]["field"] = byid[k]["field"]
    for e in ents:
        if e["field"] is None:
            e["field"] = "none" if e["role"] in ("other", "header") else None
    return {"entities": ents, "links": sorted(links), "rows": [], "has": {"role": True, "field": True, "link": True, "row": False}}


_JC = {}


def _cache_json(p):
    if p not in _JC:
        _JC[p] = json.loads(Path(p).read_text(encoding="utf-8"))
    return _JC[p]


LOAD = {"funsd": funsd_doc, "cord": cord_doc, "wildreceipt": wildreceipt_doc, "sroie": sroie_doc, "fatura": fatura_doc, "vat": vat_doc}


def load(it):
    return xfund_doc(it) if it["ds"].startswith("xfund_") else LOAD[it["ds"]](it)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    m = json.loads(Path("D:/p32/manifest.json").read_text(encoding="utf-8"))["items"]
    stats = {}
    for it in m:
        g = load(it)
        s = stats.setdefault(it["ds"], {"docs": 0, "ents": 0, "links": 0, "rows": 0, "regions": 0, "fields": {}})
        s["docs"] += 1; s["ents"] += len(g["entities"]); s["links"] += len(g["links"]); s["rows"] += len(g["rows"])
        s["regions"] += len(g.get("regions") or [])
        for e in g["entities"] + (g.get("regions") or []):
            if e.get("field") not in (None, "none"):
                s["fields"][e["field"]] = s["fields"].get(e["field"], 0) + 1
    for ds, s in stats.items():
        top = sorted(s["fields"].items(), key=lambda x: -x[1])[:8]
        print(f"{ds:12s} 份 {s['docs']:5d} 實體 {s['ents']:6d} 連結 {s['links']:5d} 品項列 {s['rows']:5d} 區域 {s['regions']:5d}  {top}")
