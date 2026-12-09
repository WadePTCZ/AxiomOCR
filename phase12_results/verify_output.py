"""確認 output/ 裡的模型可以直接載入使用（路徑含空白、硬連結）。
python verify_output.py <project_dir>
- PaddleOCR：用 output/E1 的 det / rec 資料夾跑一張師大單據，與預設快取的結果逐行比較（應完全相同）
- 決策模型：DECIDER_PATH = output/E5/H2O-Lightning-4B 載入
- OCRia-1：VLM_PATH = output/E6/OCRia-1 載入，讀一個裁切"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(sys.argv[1]).resolve()
OUT = PROJ / "output"
sys.path.insert(0, str(PROJ / "webapp"))
import cv2                                                      # noqa: E402
from paddleocr import PaddleOCR                                 # noqa: E402

img = str(PROJ / "phase11_results/ntnu_images/n06.png")
kw = dict(lang="ch", device="cpu", enable_mkldnn=False, use_doc_orientation_classify=False,
          use_doc_unwarping=False, use_textline_orientation=False)
E1 = OUT / "E1_fullpage_ocr"
t = time.perf_counter()
a = PaddleOCR(text_detection_model_name="PP-OCRv6_medium_det", text_detection_model_dir=str(E1 / "PP-OCRv6_medium_det"),
              text_recognition_model_name="PP-OCRv6_medium_rec", text_recognition_model_dir=str(E1 / "PP-OCRv6_medium_rec"), **kw)
ta = a.predict(img)[0]["rec_texts"]
b = PaddleOCR(**kw)
tb = b.predict(img)[0]["rec_texts"]
print(f"PaddleOCR from output/: {len(ta)} lines; default cache: {len(tb)} lines; identical={ta == tb} ({time.perf_counter() - t:.1f}s)")

import torch                                                    # noqa: E402
from ocr_core import Decider                                    # noqa: E402
t = time.perf_counter()
d = Decider(str(OUT / "E5_decider_h2o_lightning_4b/H2O-Lightning-4B"))
print(f"Decider loaded from output/ ({time.perf_counter() - t:.1f}s), VRAM {torch.cuda.memory_allocated() / 2**30:.1f} GB")
del d
import gc                                                       # noqa: E402
gc.collect(); torch.cuda.empty_cache()

from vlm_reader import VLMReader                                # noqa: E402
t = time.perf_counter()
v = VLMReader(str(OUT / "E6_dual_reader_ocria1/OCRia-1"))
v.load()
im = cv2.imread(img)
crop = im[0:max(1, im.shape[0] // 8), :]
print(f"OCRia-1 loaded from output/ ({time.perf_counter() - t:.1f}s); crop read: {v.read_crops([crop])}")
v.unload()
