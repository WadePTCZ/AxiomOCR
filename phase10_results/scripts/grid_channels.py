"""比較 R 通道與最暗通道（min(B,G,R)）偵測到的格線量與儲存格數。python grid_channels.py <webapp_dir> <img> ..."""
import sys
sys.path.insert(0, sys.argv[1])
import cv2
import numpy as np
import layout


def lines_mass(gray):
    H, W = gray.shape
    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    hl = cv2.morphologyEx(inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, W // 25), 1)))
    return int((hl > 0).sum())


for p in sys.argv[2:]:
    img = cv2.imread(p)
    r, mn = img[..., 2].copy(), img.min(axis=2)
    cells_r, _ = layout.detect_cells(img)
    fake = np.dstack([mn, mn, mn])                    # 讓 detect_cells 用最暗通道
    cells_m, _ = layout.detect_cells(fake)
    print(f"{p.split(chr(92))[-1]}: 水平線像素 R={lines_mass(r)}  min={lines_mass(mn)}  ratio={lines_mass(r) / max(1, lines_mass(mn)):.2f}  "
          f"cells R={len(cells_r)}  min={len(cells_m)}")
