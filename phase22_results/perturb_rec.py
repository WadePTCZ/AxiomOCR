"""Phase 22：同一個框在真實擾動下的辨識結果分布（「傳 有機率讀成 傅」要量成機率，不是猜）。
python perturb_rec.py <page.png> <輸出.json> <名稱> x0 y0 x1 y1 [<名稱> x0 y0 x1 y1 ...]
每個框：縮放 × JPEG 品質 × 模糊 × 平移（±2 px）的全組合 → 統計 rec 的輸出文字（to_trad 前後）與目標字的機率。
"""
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
import runner                                            # noqa: E402
runner.torch_before_paddle()
from ocr_core import PaddleEngine                        # noqa: E402
from trad import to_trad                                 # noqa: E402

img = cv2.imread(sys.argv[1])
out = Path(sys.argv[2])
args = sys.argv[3:]
boxes = [(args[i], tuple(int(v) for v in args[i + 1:i + 5])) for i in range(0, len(args), 5)]
SCALES = (0.5, 0.6, 0.75, 1.0, 1.25, 1.5)
JPEG = (30, 50, 75, 95)
BLUR = (0.0, 0.6, 1.2)
SHIFT = (-2, 0, 2)

eng = PaddleEngine()
res = {}
for name, (x0, y0, x1, y1) in boxes:
    crops, conds = [], []
    for s, q, b, dx, dy in itertools.product(SCALES, JPEG, BLUR, SHIFT, SHIFT):
        c = img[max(0, y0 + dy):y1 + dy, max(0, x0 + dx):x1 + dx]
        if (y1 - y0) / max(1, x1 - x0) >= 1.5:          # 直排（例如「電傳」）：與 PaddleOCR 相同，轉成橫的
            c = np.rot90(c)
        c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
        if b > 0:
            c = cv2.GaussianBlur(c, (0, 0), b)
        ok, enc = cv2.imencode(".jpg", c, [cv2.IMWRITE_JPEG_QUALITY, q])
        crops.append(cv2.imdecode(enc, cv2.IMREAD_COLOR))
        conds.append({"scale": s, "jpeg": q, "blur": b, "dx": dx, "dy": dy})
    recs = []
    for i in range(0, len(crops), 64):
        recs += eng.rec_only(crops[i:i + 64])
    raw = Counter(r["text"] for r in recs)
    trad = Counter(to_trad(r["text"]) for r in recs)
    by_scale = {}
    for s in SCALES:
        sub = [to_trad(r["text"]) for r, c in zip(recs, conds) if c["scale"] == s]
        by_scale[str(s)] = dict(Counter(sub).most_common(4))
    res[name] = {"box": [x0, y0, x1, y1], "n": len(recs), "raw": dict(raw.most_common(8)), "trad": dict(trad.most_common(8)),
                 "by_scale": by_scale}
    print(f"{name}: n={len(recs)} 原始 {dict(raw.most_common(5))} → 轉繁體 {dict(trad.most_common(5))}")
    for s, d in by_scale.items():
        print(f"    縮放 {s}: {d}")
out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
