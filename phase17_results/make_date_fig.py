"""簡報圖：手寫日期偵測補框（n02 / n03 / n07）。藍框 = 預設偵測的文字行；紅框 = 補框後讀出日期的區域（date_hw 欄位）。
python make_date_fig.py → phase17_results/date_box_fig.png"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
from runner import load_document                    # noqa: E402

tiles = []
for did in ("n02", "n03", "n07"):
    d = json.loads((HERE / "runs_p17" / "NTNU" / f"{did}.json").read_text(encoding="utf-8"))
    pg = d["pages"][0]
    img = load_document(Path(d["image"]))[0]
    f = next(f for f in pg["fields"] if f["key"] == "date_hw")
    x0, y0, x1, y1 = f["roi"]
    X0, Y0, X1, Y1 = max(0, x0 - 260), max(0, y0 - 70), min(img.shape[1], x1 + 60), min(img.shape[0], y1 + 60)
    vis = img.copy()
    for ln in pg["lines"]:
        b = ln["box"]
        if b[2] > X0 and b[0] < X1 and b[3] > Y0 and b[1] < Y1:
            cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (200, 120, 30), 2)
    cv2.rectangle(vis, (x0, y0), (x1, y1), (40, 40, 220), 4)
    crop = vis[Y0:Y1, X0:X1]
    s = 900 / crop.shape[1]
    crop = cv2.resize(crop, (900, int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
    pad = np.full((crop.shape[0] + 20, 920, 3), 255, np.uint8)
    pad[10:10 + crop.shape[0], 10:910] = crop
    tiles.append(pad)
    print(did, f["values"]["E4"], f["roi"])
H = sum(t.shape[0] for t in tiles)
out = np.full((H, 920, 3), 255, np.uint8)
y = 0
for t in tiles:
    out[y:y + t.shape[0]] = t
    y += t.shape[0]
cv2.imwrite(str(HERE / "date_box_fig.png"), out)
print("saved", HERE / "date_box_fig.png", out.shape)
