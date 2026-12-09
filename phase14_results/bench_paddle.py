"""PaddleOCR 推論裝置 / 設定的速度與輸出一致性比較（Phase 14）。
python bench_paddle.py <project_dir> <out.json> <影像...>
環境變數：OCR_DEVICE（cpu / gpu:0）、OCR_MKLDNN（0 / 1）。
每張：整頁 OCR（E1）計時；再把整頁偵測到的每一行裁下來，逐張 rec_only（與 webapp 的 RecCache 相同：一次一張）計時。
輸出：設定、每張時間、每行文字與分數（給 compare 用）。"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
P = Path(sys.argv[1]); sys.path.insert(0, str(P / "webapp"))
import numpy as np                       # noqa: E402
from ocr_core import PaddleEngine        # noqa: E402
from runner import load_document         # noqa: E402

out_path = Path(sys.argv[2])
t0 = time.perf_counter()
eng = PaddleEngine("ch")
load_s = time.perf_counter() - t0
cfg = {"device": eng.device, "mkldnn": os.environ.get("OCR_MKLDNN", "0"), "load_s": round(load_s, 2)}
print("config", cfg, flush=True)
res = {"config": cfg, "images": {}}
warm = load_document(Path(sys.argv[3]))[0]
eng.page_ocr(warm)                        # 暖機（第一次呼叫含初始化）
for p in sys.argv[3:]:
    img = load_document(Path(p))[0]
    t = time.perf_counter()
    lines = eng.page_ocr(img)
    t_page = time.perf_counter() - t
    crops = []
    for poly, _, _ in lines:
        xs, ys = [q[0] for q in poly], [q[1] for q in poly]
        x0, y0, x1, y1 = int(max(0, min(xs))), int(max(0, min(ys))), int(max(xs)), int(max(ys))
        if x1 - x0 >= 4 and y1 - y0 >= 4:
            crops.append(img[y0:y1, x0:x1].copy())
    t = time.perf_counter()
    recs = [eng.rec_only([c])[0] for c in crops]
    t_rec = time.perf_counter() - t
    res["images"][Path(p).stem] = {
        "page_s": round(t_page, 3), "rec_s": round(t_rec, 3), "n_lines": len(lines), "n_crops": len(crops),
        "lines": [[t, round(s, 4)] for _, t, s in lines],
        "boxes": [[round(float(min(q[0] for q in poly)), 1), round(float(min(q[1] for q in poly)), 1)] for poly, _, _ in lines],
        "recs": [[r["text"], round(r["score"], 4), int(np.argmax(r["probs"], -1).sum())] for r in recs]}
    print(Path(p).stem, f"page {t_page:.2f}s ({len(lines)} lines)  rec {t_rec:.2f}s ({len(crops)} crops, {1000 * t_rec / max(1, len(crops)):.1f} ms/crop)", flush=True)
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
