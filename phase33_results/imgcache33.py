"""Phase 33（192）：把每一頁的影像先縮好存起來（長邊 ≤ 1600 的 JPEG）→ 訓練時讀一張只要幾毫秒。
影像 = OCR 看到的那一頁（整張縮到 ≤ 2400、多份文件的影像裁成一份一頁）→ 框 ÷ 頁寬高 = 影像上的相對位置。
python -I imgcache33.py <jsonl> [<jsonl>…]    → D:/p33/img/<ds>/<id>.jpg；同名已存在就跳過"""
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("D:/p33/img")
SIDE = 1600


def name(r):
    return ROOT / r["ds"] / (re.sub(r"[^\w\-#.]", "_", str(r["id"])) + ".jpg")


def make(r):
    f = name(r)
    if f.exists() or not r.get("image"):
        return 0
    im = cv2.imdecode(np.fromfile(r["image"], np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    s = min(1.0, 2400 / max(h, w))
    if r.get("crop"):
        if s < 1:
            im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        x0, y0, x1, y1 = r["crop"]
        im = im[y0:y1, x0:x1]
    h, w = im.shape[:2]
    if abs(h / w - r["H"] / r["W"]) > 0.02 * h / w:
        return f"{r['ds']}|{r['id']}: 影像 {w}×{h} 與頁面 {r['W']}×{r['H']} 的比例不同"
    s = SIDE / max(h, w)
    if s < 1:
        im = cv2.resize(im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    f.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(f))
    return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    R = [json.loads(l) for f in sys.argv[1:] for l in open(f, encoding="utf-8")]
    R = [{k: r.get(k) for k in ("ds", "id", "image", "crop", "W", "H")} for r in R]
    n, bad = 0, []
    with Pool(8) as p:
        for x in p.imap_unordered(make, R, chunksize=16):
            if isinstance(x, str):
                bad.append(x)
            else:
                n += x
    print(f"{len(R)} 頁，新存 {n}，比例不符 {len(bad)}", *bad[:8], sep="\n  ")
