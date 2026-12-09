"""印出版面分析的列 / 儲存格文字，用來除錯。python debug_layout.py <image>"""
import os, sys, json, pickle
from pathlib import Path
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.path.insert(0, str(Path(__file__).parent))
import cv2
from layout import detect_cells, analyze, match_header, match_label, _bbox

from ocr_core import PaddleEngine
sys.stdout.reconfigure(encoding="utf-8")
img = cv2.imread(sys.argv[1])
eng = PaddleEngine()
cache = Path(sys.argv[1]).with_suffix(".lines.pkl")
if cache.exists():
    lines = pickle.loads(cache.read_bytes())
else:
    lines = eng.page_ocr(img)
    cache.write_bytes(pickle.dumps(lines))
cells, grid = detect_cells(img)
cv2.imwrite(str(Path(sys.argv[1]).with_suffix(".grid.png")), grid)
for i, c in enumerate(cells):
    txt = [t for p, t, s in lines if c[0] <= (_bbox(p)[0] + _bbox(p)[2]) / 2 <= c[2] and c[1] <= (_bbox(p)[1] + _bbox(p)[3]) / 2 <= c[3]]
    print(i, c, txt, "H=", match_header(" ".join(txt)), "L=", match_label(" ".join(txt)))
lay = analyze(img, lines, eng.rec_only_dedup)
print("n_rows", lay["n_rows"], "header", lay["header_found"])
for f in lay["fields"]:
    print(f["key"], f["label"], f["type"], f["roi"], "parts" if f.get("parts") else "", f.get("e1_override") or "")
