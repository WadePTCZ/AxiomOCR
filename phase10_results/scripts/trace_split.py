"""逐步追蹤 split_documents 在某張圖上的判斷。python trace_split.py <webapp_dir> <img>"""
import sys
sys.path.insert(0, sys.argv[1])
import cv2
import layout

img = cv2.imread(sys.argv[2]); H, W = img.shape[:2]
cells, _ = layout.detect_cells(img)
parent = list(range(len(cells)))
def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a
for i, a in enumerate(cells):
    for j in range(i + 1, len(cells)):
        b = cells[j]
        if a[0] - 15 <= b[2] and b[0] - 15 <= a[2] and a[1] - 15 <= b[3] and b[1] - 15 <= a[3]:
            parent[find(i)] = find(j)
groups = {}
for i in range(len(cells)):
    groups.setdefault(find(i), []).append(i)
tables = []
for g in groups.values():
    bx = [min(cells[i][0] for i in g), min(cells[i][1] for i in g), max(cells[i][2] for i in g), max(cells[i][3] for i in g)]
    n_rows = len({round((cells[i][1] + cells[i][3]) / 20) for i in g})
    if (bx[2] - bx[0]) * (bx[3] - bx[1]) >= 0.03 * W * H and n_rows >= 4:
        tables.append(bx)
print("tables", tables)
ink = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 200
for axis, lo, hi, size in ((1, 1, 3, H), (0, 0, 2, W)):
    ts = sorted(tables, key=lambda b: b[lo])
    ov = any(ts[k][hi] > ts[k + 1][lo] for k in range(len(ts) - 1))
    print("axis", axis, "sorted", ts, "overlap", ov)
    if ov:
        continue
    profile = ink.sum(axis=axis) < 0.01 * ink.shape[axis]
    print("profile len", len(profile), "thr", 0.01 * ink.shape[axis])
    for k in range(len(ts) - 1):
        a, b = ts[k][hi], ts[k + 1][lo]
        best, run, start = (0, None), 0, a
        for p in range(a, b):
            run, start = (run + 1, start) if profile[p] else (0, p + 1)
            if run > best[0]:
                best = (run, start + run // 2)
        print("gap", a, b, "best", best, "need", 0.01 * size)
    break
