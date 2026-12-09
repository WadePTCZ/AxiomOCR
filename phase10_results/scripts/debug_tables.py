"""印出每頁的儲存格群（表格候選）：範圍、格數、列數、面積比例。python debug_tables.py <webapp_dir> <img> ..."""
import sys
sys.path.insert(0, sys.argv[1]); sys.stdout.reconfigure(encoding="utf-8")
import cv2
from layout import detect_cells

for p in sys.argv[2:]:
    img = cv2.imread(p); H, W = img.shape[:2]
    cells, _ = detect_cells(img)
    parent = list(range(len(cells)))
    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a
    for i, a in enumerate(cells):
        for j in range(i + 1, len(cells)):
            b = cells[j]
            if a[0] - 15 <= b[2] and b[0] - 15 <= a[2] and a[1] - 15 <= b[3] and b[1] - 15 <= a[3]:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(cells)):
        groups.setdefault(find(i), []).append(i)
    print(f"== {p.split(chr(92))[-1]} {W}x{H}")
    for g in sorted(groups.values(), key=lambda g: min(cells[i][1] for i in g)):
        bx = [min(cells[i][0] for i in g), min(cells[i][1] for i in g), max(cells[i][2] for i in g), max(cells[i][3] for i in g)]
        n_rows = len({round((cells[i][1] + cells[i][3]) / 20) for i in g})
        area = (bx[2] - bx[0]) * (bx[3] - bx[1]) / (W * H)
        if len(g) >= 3:
            print(f"   {len(g):3d} cells, {n_rows} rows, area {area:.3f}, box {bx}")
