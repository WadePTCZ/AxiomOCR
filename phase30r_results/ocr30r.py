"""Phase 30R：XFUND-zh val 的 E1 模式 OCR（指南 §4.3 的 OCR30_UPTO=E1：只有整頁 OCR，固定欄位與 key → value 配對由 schema 在 E1 文字行上算）。
程式 = 凍結的 P22（git 7d6754e，phase23_results/frozen/p22head/webapp）= Phase 30 的「現行」。
python -I ocr30r.py <凍結的 webapp 資料夾> <影像資料夾> <輸出資料夾> [--upto E1] [--glob "zh_val_*.jpg"]
一張影像一個 json：{"image", "pages": [process_page 的結果：width / height / lines / schema（E1）…], "sec"}；已存在的跳過（可以中斷後續跑）。
凍結的複本找不到專案的 output/ 與 onnx/ → 要先設 MODELS_DIR、OCR_ONNX_DIR（否則退回慢 9 倍的 Paddle CPU 後端）。只印頁數 / 秒數。"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("webapp")
ap.add_argument("img_dir")
ap.add_argument("out")
ap.add_argument("--upto", default="E1", choices=["E1", "E1b", "E4"])
ap.add_argument("--glob", default="zh_val_*.jpg")
A = ap.parse_args()
for k in ("MODELS_DIR", "OCR_ONNX_DIR"):
    if not os.environ.get(k):
        sys.exit(f"{k} 沒有設定（凍結的複本會退回 Paddle CPU 後端）")
W = Path(A.webapp).resolve()
sys.path.insert(0, str(W))
import runner                                            # noqa: E402
runner.torch_before_paddle()
from runner import Pipeline, load_document               # noqa: E402

OUT = Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)
natural = lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]   # noqa: E731
files = sorted(Path(A.img_dir).glob(A.glob), key=natural)
pipe = Pipeline()
print(f"程式：{W}、模式 {A.upto}、{len(files)} 張", flush=True)
t_all = time.time()
for f in files:
    out = OUT / f"{f.stem}.json"
    if out.exists():
        continue
    t = time.time()
    try:
        pages = [pipe.process_page(im, False, lambda m: None, plan={"upto": A.upto})[0] for im in load_document(f)]
        out.write_text(json.dumps({"image": f.name, "pages": pages, "sec": round(time.time() - t, 1)}, ensure_ascii=False, default=str),
                       encoding="utf-8")
        print(f"{f.stem}: {len(pages)} 頁、{time.time() - t:.1f} s", flush=True)
    except Exception as e:                               # noqa: BLE001
        print(f"{f.stem}: 失敗 {type(e).__name__}: {e}", flush=True)
print(f"完成 {time.time() - t_all:.0f} s", flush=True)
