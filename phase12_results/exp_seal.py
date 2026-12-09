"""印章專用管線（PaddleOCR SealRecognition：印章文字偵測（彎曲文字）→ 拉直 → CTC 辨識；非生成式）讀師大單據上的環狀章。
python exp_seal.py <webapp_dir> <ntnu_dir> <out_json>"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
sys.stdout.reconfigure(encoding="utf-8")
W, NT, OUTP = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(W))
import cv2                                                     # noqa: E402
from trad import to_trad                                       # noqa: E402
from fusion import key_text                                    # noqa: E402
import paddlex.utils.deps as _deps                             # noqa: E402
# PaddleX 檢查整個 ocr extra（einops、tiktoken、openpyxl…），印章管線本身用不到 → 只在這個實驗裡略過檢查，不改動環境
_deps.is_extra_available = lambda extra: True
_deps.require_extra = lambda *a, **k: None
from paddleocr import SealRecognition                          # noqa: E402

STAMPS = [  # (單據, 印章, 裁切框, 要找的字串)
    ("n06", "阿溪水果專賣店（環狀，沒有統編）", (845, 350, 1205, 630), ["阿溪水果專賣店"]),
    ("n02", "大明五金行（藍色方章，含地址）", (1095, 500, 1480, 845), ["大明五金行", "三民路3段528號1樓"]),
    ("n01", "一鳳行有限公司", (1100, 520, 1500, 900), ["一鳳行有限公司"]),
]
t = time.perf_counter()
pipe = SealRecognition(device="cpu", enable_mkldnn=False, use_doc_orientation_classify=False, use_doc_unwarping=False,
                       use_layout_detection=False)
out = {"load_s": round(time.perf_counter() - t, 1), "items": []}
for doc, name, (x0, y0, x1, y1), want in STAMPS:
    im = cv2.imread(str(NT / f"{doc}.png"))[y0:y1, x0:x1].copy()
    t = time.perf_counter()
    res = list(pipe.predict(im))[0]
    texts = []
    for sr in res.get("seal_res_list", []) or []:
        texts += [to_trad(x) for x in (sr.get("rec_texts") or [])]
    joined = key_text(" ".join(texts))
    out["items"].append({"doc": doc, "stamp": name, "texts": texts, "hits": {w: key_text(w) in joined for w in want},
                         "seconds": round(time.perf_counter() - t, 1)})
    print(doc, name, texts, {w: key_text(w) in joined for w in want}, flush=True)
OUTP.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
