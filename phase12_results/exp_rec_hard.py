"""零 VLM 剩下的 8 個錯（E4 ＋ 知識層讀不到的欄位）：把這 8 個區域裁下來，讓各個 CTC 辨識模型直接讀，看有沒有模型讀得對。
（不經偵測：裁切框是人工框的，等於「假設偵測完美」時，換辨識模型能不能救回來）
python exp_rec_hard.py <webapp_dir> <ntnu_dir> <out_json> [模型,…]"""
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
from paddleocr import TextRecognition                          # noqa: E402

MODELS = sys.argv[4].split(",") if len(sys.argv) > 4 else \
    ["PP-OCRv6_medium_rec", "PP-OCRv5_server_rec", "ch_SVTRv2_rec", "PP-OCRv4_server_rec_doc", "chinese_cht_PP-OCRv3_mobile_rec"]
HARD = [  # (單據, 欄位, 裁切框, GT 中要出現的字串)
    ("n01", "手寫日期", (660, 110, 1185, 185), "100年5月20日"),
    ("n01", "手寫買受人", (180, 132, 990, 252), "國立台灣師範大學"),
    ("n01", "手寫品名", (35, 345, 445, 462), "環保大提袋"),
    ("n02", "手寫日期", (740, 138, 1215, 218), "100年6月15日"),
    ("n03", "手寫日期", (740, 138, 1215, 218), "100年6月15日"),
    ("n02", "章內地址", (1105, 735, 1475, 840), "三民路3段528號1樓"),
    ("n06", "店章名稱", (845, 350, 1205, 630), "阿溪水果專賣店"),
    ("n07", "手寫日期", (750, 15, 1200, 130), "100年6月1日"),
]
crops = []
for doc, field, (x0, y0, x1, y1), gt in HARD:
    im = cv2.imread(str(NT / f"{doc}.png"))
    crops.append(im[y0:y1, x0:x1].copy())
out = {"items": [{"doc": d, "field": f, "gt": g} for d, f, _, g in HARD], "models": {}}
for mn in MODELS:
    t = time.perf_counter()
    try:
        rec = TextRecognition(model_name=mn, device="cpu", enable_mkldnn=False)
    except Exception as e:                                  # 模型只放在連不到的來源（例：ch_SVTRv2_rec）→ 記錄後跳過
        out["models"][mn] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        print(mn, "SKIPPED", type(e).__name__, flush=True)
        OUTP.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        continue
    rs = []
    for (doc, field, _, gt), c in zip(HARD, crops):
        o = list(rec.predict(input=c, batch_size=1))[0]
        txt = to_trad(o["rec_text"])
        rs.append({"text": txt, "score": round(float(o["rec_score"]), 4), "hit": key_text(gt) in key_text(txt)})
    out["models"][mn] = {"reads": rs, "hits": sum(r["hit"] for r in rs), "seconds": round(time.perf_counter() - t, 1)}
    print(mn, out["models"][mn]["hits"], "/", len(HARD), [r["text"] for r in rs], flush=True)
    del rec
    OUTP.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")   # 每個模型跑完就存，中斷也不會全丟
