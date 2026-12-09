"""列出 E1 文字行（框、文字、分數），並畫在圖上。python dump_lines.py <image>"""
import sys, pickle
from pathlib import Path
import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
p = Path(sys.argv[1])
img = cv2.imread(str(p))
lines = pickle.loads(p.with_suffix(".lines.pkl").read_bytes())
vis = img.copy()
for i, (poly, text, score) in enumerate(lines):
    pts = np.array(poly, np.int32)
    x0, y0 = pts[:, 0].min(), pts[:, 1].min(); x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    print(f"{i:2d} [{x0:4d},{y0:4d},{x1:4d},{y1:4d}] {score:.3f} {text}")
    cv2.polylines(vis, [pts], True, (0, 160, 0), 2)
    cv2.putText(vis, str(i), (int(x0), int(y0) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 1)
cv2.imwrite(str(p.with_suffix(".lines.png")), vis)
