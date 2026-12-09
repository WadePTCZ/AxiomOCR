"""換辨識模型的實驗（Q4「調整模型內部架構」）：同一批欄位框（與管線的 T0 原圖軌相同的裁切），改用其他 CTC 辨識模型讀。
全部是非生成式（CTC，每個輸出字都對應影像上的時間步），沒有 VLM / LLM。
python exp_rec_models.py <webapp_dir> <src_dir（n01.json…）> <ntnu_dir> <out_dir> [模型名稱,…]
輸出：
  <out_dir>/<模型>/<id>.units.json：文字欄位換成該模型的讀值（數值 / 角色欄位維持 E4，隔離辨識模型的影響）
  <out_dir>/vote/<id>.units.json：各模型讀值逐欄位多數決（同票取 PP-OCRv6）
  <out_dir>/reads.json：每個欄位各模型的讀值與分數"""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
sys.stdout.reconfigure(encoding="utf-8")
W, src, ntnu, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, str(W))
from runner import load_document                                 # noqa: E402
from layout import region_crop                                   # noqa: E402
from trad import to_trad                                         # noqa: E402
from fusion import key_text                                      # noqa: E402
from paddleocr import TextRecognition                            # noqa: E402

MODELS = sys.argv[5].split(",") if len(sys.argv) > 5 else \
    ["PP-OCRv6_medium_rec", "PP-OCRv5_server_rec", "ch_SVTRv2_rec", "PP-OCRv4_server_rec_doc", "chinese_cht_PP-OCRv3_mobile_rec"]
docs = {}
for p in sorted(src.glob("n[0-9][0-9].json")):
    pages = json.loads(p.read_text(encoding="utf-8"))
    imgs = load_document(ntnu / f"{p.stem}.png")
    items = []
    for pi, (res, img) in enumerate(zip(pages, imgs)):
        for f in res["fields"]:
            if f["group"] == "vlm" or not f.get("roi") or f.get("geometric") or f.get("kb_derived"):
                continue
            items.append((pi, f, region_crop(img, f["roi"], f.get("parts"), vertical=f.get("vertical", False))))
    docs[p.stem] = (pages, items)
reads = {d: [{"page": pi, "key": f["key"], "type": f["type"], "E4": f["values"].get("E4")} for pi, f, _ in items]
         for d, (pages, items) in docs.items()}
times = {}
for mn in MODELS:
    t0 = time.perf_counter()
    rec = TextRecognition(model_name=mn, device="cpu", enable_mkldnn=False)
    for d, (pages, items) in docs.items():
        for r, (pi, f, crop) in zip(reads[d], items):
            o = list(rec.predict(input=crop, batch_size=1))[0]
            r[mn] = [to_trad(o["rec_text"]), round(float(o["rec_score"]), 4)]
    times[mn] = round(time.perf_counter() - t0, 1)
    print(mn, times[mn], "s", flush=True)
    del rec
for mn in MODELS + ["vote"]:
    (out / mn).mkdir(parents=True, exist_ok=True)
    for d, rs in reads.items():
        units = []
        for r in rs:
            if r["type"] != "text":
                v = r["E4"]
            elif mn == "vote":
                c = Counter(key_text(r[m][0]) for m in MODELS if r[m][0])
                top = c.most_common(1)[0] if c else None
                v = r[MODELS[0]][0]
                if top and top[1] >= 2 and key_text(v) != top[0]:
                    v = next(r[m][0] for m in MODELS if key_text(r[m][0]) == top[0])
            else:
                v = r[mn][0]
            if v:
                units.append(v)
        (out / mn / f"{d}.units.json").write_text(json.dumps(units, ensure_ascii=False, indent=0), encoding="utf-8")
(out / "reads.json").write_text(json.dumps({"times_s": times, "reads": reads}, ensure_ascii=False, indent=1), encoding="utf-8")
