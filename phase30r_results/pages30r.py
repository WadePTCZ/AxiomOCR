"""Phase 30R：重新產生 OCR 用的頁面影像（凍結 P22 的 load_document：PDF 150 dpi、長邊 ≤ 2400、一頁多張單據切開），存 PNG 給方法 B（要影像）。
python -I pages30r.py <凍結的 webapp> <OCR 快取資料夾> <原始檔資料夾> <輸出資料夾>
核對：頁數與快取相同；每頁的寬高與快取的 width / height 同比例（E1 字太小時整頁放大過，座標在放大後的框架）。
輸出 <輸出資料夾>/<快取檔名>__p<k>.png ＋ pages.json（每頁的影像寬高、快取寬高、比例）。發票樣本含個資：輸出只放在 D:/p30r（不進 git）。"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.stdout.reconfigure(encoding="utf-8")
W, CACHE, SRC, OUT = (Path(a).resolve() for a in sys.argv[1:5])
sys.path.insert(0, str(W))
import cv2                                               # noqa: E402
from runner import load_document                         # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
meta, bad = {}, []
for cf in sorted(CACHE.glob("*.json")):
    c = json.loads(cf.read_text(encoding="utf-8"))
    imgs = load_document(SRC / c["image"])
    if len(imgs) != len(c["pages"]):
        bad.append((cf.stem, "pages", len(imgs), len(c["pages"])))
        continue
    for k, (im, pg) in enumerate(zip(imgs, c["pages"])):
        h, w = im.shape[:2]
        rx, ry = pg["width"] / w, pg["height"] / h
        if abs(rx - ry) > 0.01 * max(rx, ry):
            bad.append((cf.stem, k, (w, h), (pg["width"], pg["height"])))
        name = f"{cf.stem}__p{k}.png"
        cv2.imencode(".png", im)[1].tofile(str(OUT / name))
        meta[f"{cf.stem}|{k}"] = {"png": name, "img_wh": [w, h], "cache_wh": [pg["width"], pg["height"]], "scale": round(rx, 4)}
(OUT / "pages.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
sc = sorted({v["scale"] for v in meta.values()})
print(f"{len(meta)} 頁；比例 {sc}；不一致 {len(bad)}：{bad[:5]}")
