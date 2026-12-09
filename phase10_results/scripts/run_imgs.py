"""幾張影像跑 webapp pipeline（不含決策模型），印出有角色的欄位。python run_imgs.py <webapp_dir> <img> ..."""
import os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, sys.argv[1])
import cv2
from runner import Pipeline

pipe = Pipeline()
for p in sys.argv[2:]:
    t = time.perf_counter()
    res, _ = pipe.process_page(cv2.imread(p), False, lambda m: None)
    s = res["summary"]
    print(f"== {p.split(chr(92))[-1]}: {s['n_fields']} fields, rows {s['n_rows']}, header {s['header_found']}, {time.perf_counter() - t:.0f}s")
    for f in res["fields"]:
        if f["group"] in ("header", "table", "totals"):
            print(f"   {f['label']:<10} E1={f['values']['E1']!s:<16} E4={f['values']['E4']!s}")
