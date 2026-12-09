"""Phase 17：dataset/ 全部資料集的評測文件清單與 GT（只讀，不執行資料集裡的任何東西）。
每份文件：(doc_id, 影像路徑, slots GT {欄位: [值…]}, values GT [(鍵, 值)…], 叢集)
  slots  = 固定欄位（KIE，eval_foreign 的比對法）；values = 資料集標註的關鍵值有沒有被讀出來（score_ntnu 的 exact / char）；
  叢集   = bootstrap 重抽的單位（FATURA = 版型，同版型 200 張高度相關；其他 = 文件本身）。
切分（與以前的訓練資料不重疊）：
  SROIE：測試集沒有 KIE 標註 → 用 task2train 去重（X…(1).txt 是重複檔），扣掉 KIE 排序器訓練用的 files[50:210]
  CORD：test 100 張（7 張影像在 CORD-1k-002）；WildReceipt：test.txt 472 張；FATURA：策略二 10 個未見版型 × 200 張；
  增值税发票：train ＋ val 全部 38 張（沒有被任何規則 / 模型訓練用過）；師大：10 張（開發集，規則是看著它設計的）。"""
import glob
import json
import os
import re
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
DS = PROJ / "dataset"
sys.path.insert(0, str(PROJ / "webapp"))
AMT = re.compile(r"\d[\d,]*\.\d{2}")
DATE = re.compile(r"\d{1,2}[-/ .][A-Za-z]{3,9}[-/ .,]*\d{2,4}|\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|[A-Za-z]{3,9}\.? \d{1,2},? \d{4}")
FATURA_TEST = [50, 7, 32, 39, 2, 12, 4, 49, 10, 25]


def ntnu():
    gt = json.loads((PROJ / "phase11_results" / "gt_ntnu.json").read_text(encoding="utf-8"))
    for did, d in gt["docs"].items():
        yield did, str(PROJ / "phase11_results" / "ntnu_images" / f"{did}.png"), {}, d["fields"], did


def sroie():
    d = glob.glob(str(DS / "SROIE (ICDAR 2019)" / "*" / "0325updated.task2train(626p)"))[0]
    files = sorted(glob.glob(d + "/*.txt"))
    base = lambda p: re.sub(r"\(\d+\)$", "", Path(p).stem)
    trained = {base(p) for p in files[50:210]}            # Phase 15 排序器的訓練文件（run_foreign SPLIT=train，N=160）
    seen = set()
    for t in files:
        b = base(t)
        if b in seen or b in trained:
            continue
        img = str(Path(t).with_name(b + ".jpg"))
        if not os.path.exists(img):
            img = t[:-4] + ".jpg"
            if not os.path.exists(img):
                continue
        seen.add(b)
        g = json.loads(Path(t).read_text(encoding="utf-8", errors="ignore"))
        slots = {"seller": [g.get("company")], "date": [g.get("date")], "seller_addr": [g.get("address")], "total": [g.get("total")]}
        vals = [(k, g[k]) for k in ("company", "date", "address", "total") if g.get(k)]
        yield b, img, slots, vals, b


def cord():
    root = DS / "CORD A Consolidated Receipt Dataset for Post-OCR Parsing"
    keep = ("total.total_price", "sub_total.subtotal_price", "sub_total.tax_price", "total.cashprice", "total.changeprice",
            "menu.price", "menu.nm")
    imgs = {Path(p).stem: p for p in glob.glob(str(root / "**" / "test" / "image" / "*.png"), recursive=True)}
    for j in sorted(glob.glob(str(root / "CORD-1k-001" / "CORD" / "test" / "json" / "*.json"))):
        img = imgs.get(Path(j).stem)
        if not img:
            continue
        g = json.loads(Path(j).read_text(encoding="utf-8"))
        slots, vals = {}, []
        for ln in g.get("valid_line", []):
            v = " ".join(w["text"] for w in ln["words"] if not w.get("is_key"))
            if not v.strip():
                continue
            s = {"total.total_price": "total", "sub_total.subtotal_price": "subtotal", "sub_total.tax_price": "tax"}.get(ln["category"])
            if s:
                slots.setdefault(s, []).append(v)
            if ln["category"] in keep:
                vals.append((ln["category"], v))
        yield Path(j).stem, img, slots, vals, Path(j).stem


def wildreceipt():
    d = DS / "Wildreceipt" / "wildreceipt"
    lab = {1: "seller", 3: "seller_addr", 5: "seller_phone", 7: "date", 9: "time", 17: "subtotal", 19: "tax", 23: "total"}
    vlab = {1: "store_name", 3: "store_addr", 5: "tel", 7: "date", 9: "time", 11: "item", 13: "qty", 15: "price", 17: "subtotal",
            19: "tax", 23: "total"}
    for line in (d / "test.txt").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        img = str(d / r["file_name"])
        if not os.path.exists(img):
            continue
        slots = {}
        for a in sorted(r["annotations"], key=lambda a: (min(a["box"][1::2]), min(a["box"][0::2]))):
            if a["label"] in lab and a["text"].strip():
                slots.setdefault(lab[a["label"]], []).append(a["text"])
        if "seller_addr" in slots:                       # 地址常被標成好幾段 → 也接受合併後的字串
            slots["seller_addr"].append(" ".join(slots["seller_addr"]))
        vals = [(vlab[a["label"]], a["text"]) for a in r["annotations"] if a["label"] in vlab and a["text"].strip()]
        did = Path(r["file_name"]).parent.name + "_" + Path(img).stem
        yield did, img, slots, vals, did


def fatura(per=200):
    d = DS / "FATURA Dataset" / "FATURA" / "invoices_dataset_final"
    for inst in range(per):                               # 版型輪流（前 n 張就涵蓋全部 10 個版型）
        for k in FATURA_TEST:
            img, ann = d / "images" / f"Template{k}_Instance{inst}.jpg", d / "Annotations" / "Original_Format" / f"Template{k}_Instance{inst}.json"
            if not img.exists() or not ann.exists():
                continue
            g = json.loads(ann.read_text(encoding="utf-8"))
            txt = lambda key: (g.get(key) or {}).get("text") if isinstance(g.get(key), dict) else None
            slots, vals = {}, []
            if txt("NUMBER"):
                slots["doc_no"] = [txt("NUMBER").split()[-1].lstrip("#:")]
                vals.append(("NUMBER", txt("NUMBER").split()[-1]))
            for key, slot in (("DATE", "date"), ("DUE_DATE", "due_date")):
                if txt(key):
                    slots[slot] = [re.sub(r"^[^:]*:\s*", "", txt(key)).strip()]
                    m = DATE.search(txt(key))
                    if m:
                        vals.append((key, m.group(0)))
            if txt("SELLER_NAME"):
                slots["seller"] = [txt("SELLER_NAME").strip()]
                vals.append(("SELLER_NAME", txt("SELLER_NAME").strip()))
            if txt("GSTIN"):                                 # [Phase 19] 「GSTIN 37LT…」沒有冒號時標籤也要去掉（以前會把 GSTIN 留在 GT 裡）
                slots["seller_tax_id"] = [re.sub(r"^\s*(?:[^:]*:|GST\s*IN|GSTIN)\s*", "", txt("GSTIN"), flags=re.I).strip()]
            if txt("BUYER"):
                b = re.sub(r"^\s*(bill\s*to|buyer|sold\s*to)\s*:?\s*", "", txt("BUYER"), flags=re.I).split("\n")[0].strip()
                slots["buyer"] = [b]
            for key, slot in (("SUB_TOTAL", "subtotal"), ("TOTAL", "total")):
                if txt(key):
                    m = AMT.findall(txt(key))
                    if m:
                        slots[slot] = [m[-1]]
                        if key == "TOTAL":
                            vals.append(("TOTAL", m[-1]))
            tax = next((k2 for k2 in g if re.match(r"(GST|TAX|VAT)", k2, re.I) and isinstance(g[k2], dict)), None)
            if tax and g[tax].get("text"):
                m = AMT.findall(g[tax]["text"])
                if m:
                    slots["tax"] = [m[-1]]
            yield f"T{k}_I{inst}", str(img), slots, vals, f"T{k}"


def vat():
    from trad import to_trad
    d = DS / "增值税发票数据集" / "zzsfp"
    for split in ("train.json", "val.json"):
        for line in (d / split).read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            name, js = line.split("\t", 1)
            img = d / "imgs" / name
            if not img.exists():
                continue
            anns = json.loads(js)
            q = {a["id"]: a["transcription"] for a in anns if a.get("label", "").lower() == "question"}
            vals, slots, names, tids = [], {}, [], []
            for a in sorted(anns, key=lambda a: (min(p[1] for p in a["points"]), min(p[0] for p in a["points"]))):
                if a.get("label", "").lower() != "answer" or not a["transcription"].strip():
                    continue
                key = next((q[i] for pair in a.get("linking", []) for i in pair if i in q), "answer")
                v = to_trad(a["transcription"])
                vals.append((to_trad(key), v))
                k = to_trad(key).replace(" ", "")
                if k in ("No", "NO", "No."):
                    slots["invoice_no"] = [v]
                elif "開票日期" in k:
                    slots["date"] = [v]
                elif k == "名稱":
                    names.append(v)
                elif "納稅人識別號" in k:
                    tids.append(v)
                elif "小寫" in k or ("價稅合計" in k and re.search(r"\d", v)):
                    slots["total"] = [v]
                elif k == "金額" or k == "合計金額":
                    slots.setdefault("subtotal", []).append(v)
                elif k == "稅額" or k == "合計稅額":
                    slots.setdefault("tax", []).append(v)
            if names:                                        # 由上而下：購買方在上、銷售方在下
                slots["buyer"] = [names[0]]
                if len(names) > 1:
                    slots["seller"] = [names[-1]]
            if tids:
                slots["buyer_tax_id"] = [tids[0]]
                if len(tids) > 1:
                    slots["seller_tax_id"] = [tids[-1]]
            yield Path(name).stem, str(img), slots, vals, Path(name).stem


SETS = {"NTNU": ntnu, "VAT": vat, "CORD": cord, "SROIE": sroie, "WildReceipt": wildreceipt, "FATURA": fatura}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for name, fn in SETS.items():
        docs = list(fn())
        nslot = sum(len([v for vs in d[2].values() for v in vs if v]) for d in docs)
        nval = sum(len(d[3]) for d in docs)
        print(f"{name}: {len(docs)} 份；slots GT {nslot}；values GT {nval}；叢集 {len({d[4] for d in docs})}")
