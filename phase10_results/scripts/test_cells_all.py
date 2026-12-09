"""比較 detect_cells（R 通道）與 detect_cells_all（加紅色表格）的格子數。python test_cells_all.py <webapp_dir> <img> ..."""
import sys
sys.path.insert(0, sys.argv[1]); sys.stdout.reconfigure(encoding="utf-8")
import cv2
from layout import detect_cells, detect_cells_all

for p in sys.argv[2:]:
    im = cv2.imread(p)
    a, b = len(detect_cells(im)[0]), len(detect_cells_all(im))
    print(f"{p.split(chr(92))[-2]}/{p.split(chr(92))[-1]:<24} R {a:3d} -> all {b:3d} ({b - a:+d})")
