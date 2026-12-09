"""追查 po_047：指定文字的 E1 行落在哪個儲存格，那格的文字行、紅色比例、是否多行。python debug_po047.py <webapp_dir> <img> <lines.pkl> <text>..."""
import pickle, sys
sys.path.insert(0, sys.argv[1]); sys.stdout.reconfigure(encoding="utf-8")
import cv2
import numpy as np
import layout
from layout import _bbox, _ink, _band_ids, detect_cells, detect_cells_all, merge_combs, RED_ONLY

img = cv2.imread(sys.argv[2]); lines = pickle.loads(open(sys.argv[3], "rb").read())
cells_r = detect_cells(img)[0]
cells, parts = merge_combs(detect_cells_all(img))
print("R cells", len(cells_r), "all cells", len(cells), "same set:", sorted(map(tuple, cells_r)) == sorted(map(tuple, detect_cells_all(img))))
boxes = [_bbox(p) for p, _, _ in lines]
lh = float(np.median([b[3] - b[1] for b in boxes]))
lband = _band_ids([(b[1] + b[3]) / 2 for b in boxes], 0.5 * lh)
lred = [_ink(img, b)[1] for b in boxes]
for want in sys.argv[4:]:
    for li, (p, t, s) in enumerate(lines):
        if want in t:
            b = boxes[li]; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            hits = [i for i, c in enumerate(cells) if c[0] <= cx <= c[2] and c[1] <= cy <= c[3]]
            print(f"line {li} {t!r} box {b} red {lred[li]:.2f} -> cells {[(i, cells[i]) for i in hits]}")
            for i in hits:
                inside = [lj for lj, bb in enumerate(boxes) if cells[i][0] <= (bb[0] + bb[2]) / 2 <= cells[i][2] and cells[i][1] <= (bb[1] + bb[3]) / 2 <= cells[i][3]]
                print("     cell lines:", [(lines[lj][1], round(lred[lj], 2), lband[lj]) for lj in inside], "cell red", round(_ink(img, cells[i], 5)[1], 2))
