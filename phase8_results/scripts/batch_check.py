"""rec-only 結果是否依批次組成而變：同一張裁切圖單獨讀 vs 和其他裁切圖一起讀。python batch_check.py <webapp_dir> <po_131.png> <res.json>"""
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.path.insert(0, sys.argv[1])
import cv2
import numpy as np
from ocr_core import PaddleEngine, nbest_constrained, allowed_mask
from layout import region_crop

eng = PaddleEngine("ch", enable_mkldnn=False)
bs = getattr(getattr(eng.rec, "batch_sampler", None), "batch_size", None)
print("rec batch_size =", bs)
img = cv2.imread(sys.argv[2])
res = json.load(open(sys.argv[3], encoding="utf-8"))
rois = {f["key"]: f["roi"] for f in res["fields"]}
target = region_crop(img, rois["r5.qty"])
others = [region_crop(img, rois[k]) for k in rois if k != "r5.qty"]
m = allowed_mask("int", eng.chars)
for name, batch in [("alone", [target]), ("with 6 wide crops", others[:6] + [target]), ("with all", others + [target])]:
    r = eng.rec_only(batch)[-1]
    nb, _ = nbest_constrained(r["probs"], eng.chars, m)
    print(f"{name:<18} text={r['text']} score={r['score']:.4f} T={r['probs'].shape[0]} nbest={[(a, round(b, 3)) for a, b in nb]}")
