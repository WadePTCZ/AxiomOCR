"""rec-only 速度：batch 6（預設，同批補白到最寬）vs 每張單獨。python batch_speed.py <webapp_dir> <po_131.png> <res.json>"""
import json, os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.path.insert(0, sys.argv[1])
import cv2
from ocr_core import PaddleEngine, make_tracks
from layout import region_crop

eng = PaddleEngine("ch", enable_mkldnn=False)
img = cv2.imread(sys.argv[2])
res = json.load(open(sys.argv[3], encoding="utf-8"))
crops = []
for f in res["fields"]:
    crops += make_tracks(region_crop(img, f["roi"]))[0]
eng.rec_only(crops[:6])                                   # 暖機
t = time.perf_counter(); a = eng.rec_only(crops); t6 = time.perf_counter() - t
t = time.perf_counter(); b = [eng.rec_only([c])[0] for c in crops]; t1 = time.perf_counter() - t
diff = sum(x["text"] != y["text"] for x, y in zip(a, b))
print(f"{len(crops)} crops: batch6 {t6:.1f}s, single {t1:.1f}s, text differs on {diff}")
