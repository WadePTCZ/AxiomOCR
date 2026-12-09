"""Phase 20（116）：店名 / 地址排序器的更多訓練資料 —— 訓練切分跑整頁 OCR（E1：PaddleOCR det ＋ rec），連同 GT 存起來。
  WildReceipt train.txt（1,267 張）：GT 店名 = Store_name_value、地址 = Store_addr_value（依閱讀順序，另存合併字串）
  FATURA 訓練版型（50 個版型扣掉 10 個測試版型 = 40 個，每個取前 25 張）：GT 店名 = SELLER_NAME、地址 = SELLER_ADDRESS（去掉「Address:」）
與評測文件不重疊（WildReceipt 評測用 test.txt；FATURA 評測用 FATURA_TEST 的 10 個版型）。
python -I ocr_train.py <輸出資料夾> [WildReceipt,FATURA]"""
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "webapp"))
from ocr_core import PaddleEngine                        # noqa: E402
from runner import load_document                         # noqa: E402

DS = PROJ / "dataset"
OUT = Path(sys.argv[1])
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else ["WildReceipt", "FATURA"]
FATURA_TEST = {50, 7, 32, 39, 2, 12, 4, 49, 10, 25}


def wr_docs():
    d = DS / "Wildreceipt" / "wildreceipt"
    for line in (d / "train.txt").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        anns = sorted(r["annotations"], key=lambda a: (min(a["box"][1::2]), min(a["box"][0::2])))
        name = [a["text"] for a in anns if a["label"] == 1 and a["text"].strip()]
        addr = [a["text"] for a in anns if a["label"] == 3 and a["text"].strip()]
        gt = {}
        if name:
            gt["seller"] = name + ([" ".join(name)] if len(name) > 1 else [])
        if addr:
            gt["seller_addr"] = addr + ([" ".join(addr)] if len(addr) > 1 else [])
        yield Path(r["file_name"]).parent.name + "_" + Path(r["file_name"]).stem, d / r["file_name"], gt


def fatura_docs(per=25):
    d = DS / "FATURA Dataset" / "FATURA" / "invoices_dataset_final"
    for k in range(1, 51):
        if k in FATURA_TEST:
            continue
        for inst in range(per):
            img, ann = d / "images" / f"Template{k}_Instance{inst}.jpg", d / "Annotations" / "Original_Format" / f"Template{k}_Instance{inst}.json"
            if not img.exists() or not ann.exists():
                continue
            g = json.loads(ann.read_text(encoding="utf-8"))
            txt = lambda key: (g.get(key) or {}).get("text") if isinstance(g.get(key), dict) else None
            gt = {}
            if txt("SELLER_NAME"):
                gt["seller"] = [txt("SELLER_NAME").strip()]
            if txt("SELLER_ADDRESS"):
                a = re.sub(r"^\s*address\s*:?\s*", "", txt("SELLER_ADDRESS"), flags=re.I).strip()
                gt["seller_addr"] = [a.replace("\n", " ")] + [x.strip() for x in a.split("\n") if x.strip()]
            yield f"T{k}_I{inst}", img, gt


eng = PaddleEngine("ch")
for ds, gen in (("WildReceipt", wr_docs), ("FATURA", fatura_docs)):
    if ds not in ONLY:
        continue
    od = OUT / ds; od.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    for did, img_path, gt in gen():
        f = od / f"{did}.json"
        if f.exists() or not gt or not Path(img_path).exists():
            continue
        img = load_document(Path(img_path))[0]
        lines = [{"box": [int(min(p[0] for p in poly)), int(min(p[1] for p in poly)), int(max(p[0] for p in poly)), int(max(p[1] for p in poly))],
                  "text": t, "score": round(s, 4)} for poly, t, s in eng.page_ocr(img)]
        f.write_text(json.dumps({"image": str(img_path), "width": img.shape[1], "height": img.shape[0], "lines": lines, "gt": gt},
                                ensure_ascii=False), encoding="utf-8")
        n += 1
        if n % 200 == 0:
            print(f"{ds}: {n} 張（{time.time() - t0:.0f} s）", flush=True)
    print(f"{ds}: 完成 {n} 張（{time.time() - t0:.0f} s）", flush=True)
