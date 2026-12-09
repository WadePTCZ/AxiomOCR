"""國外資料集：零 VLM 管線（E4 ＋ 知識層，GPU）跑樣本，存結果 JSON 與固定欄位 GT，給 eval_foreign.py 離線評分（Phase 14）。
python run_foreign.py <project_dir> <out_dir> <每個資料集張數> [資料集,…]
資料集（只讀，不執行裡面的任何東西）：SROIE（task2：company / date / address / total）、CORD（test：total / subtotal / tax）、
WildReceipt（test：店名 / 地址 / 電話 / 日期 / 時間 / 小計 / 稅 / 總計）、FATURA（策略二 10 個沒看過的版型 × 每版型 n/10 張：
號碼 / 日期 / 到期日 / 賣方 / 買方 / 小計 / 稅 / 總計）。"""
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
PROJ, OUT, N = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
ONLY = sys.argv[4].split(",") if len(sys.argv) > 4 else ["SROIE", "CORD", "WildReceipt", "FATURA"]
DS = PROJ / "dataset"
sys.path.insert(0, str(PROJ / "webapp"))
from runner import Pipeline, load_document   # noqa: E402

AMT = re.compile(r"\d[\d,]*\.\d{2}")
# Phase 15：SPLIT=train → 取訓練用的樣本（與評測的 50 張不重疊）：SROIE 第 51 張起、CORD train、WildReceipt train.txt、
# FATURA 策略二的 40 個「訓練版型」（評測用的 10 個未見版型不碰）
SPLIT = os.environ.get("SPLIT", "eval")
FATURA_TEST = [50, 7, 32, 39, 2, 12, 4, 49, 10, 25]


def sroie():
    d = glob.glob(str(DS / "SROIE (ICDAR 2019)" / "*" / "0325updated.task2train(626p)"))[0]
    files = sorted(glob.glob(d + "/*.txt"))
    for t in (files[50:50 + N] if SPLIT == "train" else files[:N]):
        img = t[:-4] + ".jpg"
        if os.path.exists(img):
            g = json.loads(Path(t).read_text(encoding="utf-8", errors="ignore"))
            yield Path(img).stem, img, {"seller": [g.get("company")], "date": [g.get("date")], "seller_addr": [g.get("address")],
                                        "total": [g.get("total")]}


def cord():
    d = DS / "CORD A Consolidated Receipt Dataset for Post-OCR Parsing" / "CORD-1k-001" / "CORD" / ("train" if SPLIT == "train" else "test")
    n = 0
    for j in sorted(glob.glob(str(d / "json" / "*.json"))):
        img = str(d / "image" / (Path(j).stem + ".png"))
        if not os.path.exists(img):
            continue
        g = json.loads(Path(j).read_text(encoding="utf-8"))
        gt = {}
        for ln in g.get("valid_line", []):
            v = " ".join(w["text"] for w in ln["words"] if not w.get("is_key"))
            slot = {"total.total_price": "total", "sub_total.subtotal_price": "subtotal", "sub_total.tax_price": "tax"}.get(ln["category"])
            if slot and v.strip():
                gt.setdefault(slot, []).append(v)
        yield Path(j).stem, img, gt
        n += 1
        if n >= N:
            break


def wildreceipt():
    d = DS / "Wildreceipt" / "wildreceipt"
    lab = {1: "seller", 3: "seller_addr", 5: "seller_phone", 7: "date", 9: "time", 17: "subtotal", 19: "tax", 23: "total"}
    n = 0
    for line in (d / ("train.txt" if SPLIT == "train" else "test.txt")).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        img = str(d / r["file_name"])
        if not os.path.exists(img):
            continue
        gt = {}
        for a in sorted(r["annotations"], key=lambda a: (min(a["box"][1::2]), min(a["box"][0::2]))):
            if a["label"] in lab and a["text"].strip():
                gt.setdefault(lab[a["label"]], []).append(a["text"])
        if "seller_addr" in gt:                           # 地址常被標成好幾段 → 也接受合併後的字串
            gt["seller_addr"].append(" ".join(gt["seller_addr"]))
        yield Path(img).stem, img, gt
        n += 1
        if n >= N:
            break


def fatura():
    d = DS / "FATURA Dataset" / "FATURA" / "invoices_dataset_final"
    temps = [k for k in range(1, 51) if k not in FATURA_TEST] if SPLIT == "train" else FATURA_TEST
    per = max(1, N // len(temps))
    for k in temps:
        for inst in range(per):
            img, ann = d / "images" / f"Template{k}_Instance{inst}.jpg", d / "Annotations" / "Original_Format" / f"Template{k}_Instance{inst}.json"
            if not img.exists() or not ann.exists():
                continue
            g = json.loads(ann.read_text(encoding="utf-8"))
            txt = lambda key: (g.get(key) or {}).get("text") if isinstance(g.get(key), dict) else None
            gt = {}
            if txt("NUMBER"):
                gt["doc_no"] = [txt("NUMBER").split()[-1].lstrip("#:")]
            for key, slot in (("DATE", "date"), ("DUE_DATE", "due_date")):
                if txt(key):
                    gt[slot] = [re.sub(r"^[^:]*:\s*", "", txt(key)).strip()]
            if txt("SELLER_NAME"):
                gt["seller"] = [txt("SELLER_NAME").strip()]
            if txt("GSTIN"):                                  # Phase 15：國外稅號
                gt["seller_tax_id"] = [re.sub(r"^[^:]*:\s*", "", txt("GSTIN")).strip()]
            if txt("BUYER"):
                b = re.sub(r"^\s*(bill\s*to|buyer|sold\s*to)\s*:?\s*", "", txt("BUYER"), flags=re.I).split("\n")[0].strip()
                gt["buyer"] = [b]
            for key, slot in (("SUB_TOTAL", "subtotal"), ("TOTAL", "total")):
                if txt(key):
                    m = AMT.findall(txt(key))
                    if m:
                        gt[slot] = [m[-1]]
            tax = next((k2 for k2 in g if re.match(r"(GST|TAX|VAT)", k2, re.I) and isinstance(g[k2], dict)), None)
            if tax and g[tax].get("text"):
                m = AMT.findall(g[tax]["text"])              # 只收 2 位小數的金額（「TAX: 1%」的 1 不是稅額）
                if m:
                    gt["tax"] = [m[-1]]
            yield f"T{k}_I{inst}", str(img), gt


GT_ONLY = os.environ.get("GT_ONLY") == "1"                  # 只重寫 GT（修正 GT 的取法時，不必重跑 OCR）
pipe = None if GT_ONLY else Pipeline()
for name, fn in (("SROIE", sroie), ("CORD", cord), ("WildReceipt", wildreceipt), ("FATURA", fatura)):
    if name not in ONLY:
        continue
    od = OUT / name; od.mkdir(parents=True, exist_ok=True)
    times = []
    for did, img, gt in fn():
        if GT_ONLY:
            (od / f"{did}.gt.json").write_text(json.dumps({"image": img, "gt": gt}, ensure_ascii=False), encoding="utf-8")
            continue
        if (od / f"{did}.json").exists():
            continue
        t = time.perf_counter()
        res, _ = pipe.process_page(load_document(Path(img))[0], False, lambda m: None)
        times.append(time.perf_counter() - t)
        (od / f"{did}.json").write_text(json.dumps([res], ensure_ascii=False), encoding="utf-8")
        (od / f"{did}.gt.json").write_text(json.dumps({"image": img, "gt": gt}, ensure_ascii=False), encoding="utf-8")
    print(f"{name}: {len(times)} 張，平均 {sum(times) / max(1, len(times)):.1f} s / 張", flush=True)
