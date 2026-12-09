"""逐格比較 E1 文字（中心點指派）與 rec-only 讀整格的文字。python cell_texts.py <webapp_dir> <image> [<image> ...]"""
import os, sys, pickle
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.path.insert(0, sys.argv[1])
import cv2
from ocr_core import PaddleEngine
from layout import detect_cells, merge_combs, region_crop, _inset, _bbox, match_label, match_header, _ink

eng = PaddleEngine("ch", enable_mkldnn=False)
out_dir = Path(os.environ.get("OUT_DIR", "."))
for path in sys.argv[2:]:
    img = cv2.imread(path)
    cache = out_dir / (Path(path).stem + ".lines.pkl")
    lines = pickle.loads(cache.read_bytes()) if cache.exists() else eng.page_ocr(img)
    cache.write_bytes(pickle.dumps(lines))
    cells, parts = merge_combs(detect_cells(img)[0])
    print(f"==== {Path(path).name}: {len(cells)} cells")
    for i, c in sorted(enumerate(cells), key=lambda t: ((t[1][1] + t[1][3]) // 40, t[1][0])):
        e1 = " ".join(t for p, t, s in lines if c[0] <= (_bbox(p)[0] + _bbox(p)[2]) / 2 <= c[2] and c[1] <= (_bbox(p)[1] + _bbox(p)[3]) / 2 <= c[3])
        r = eng.rec_only([region_crop(img, _inset(c), parts.get(i))])[0]
        print(f"{i:3d} {c} ink={_ink(img, c, 5)[0]:.3f}/{_ink(img, c, 5)[1]:.2f} E1={e1!r:<34} REC={r['text']!r} ({r['score']:.2f}) "
              f"H={match_header(r['text'])} L={match_label(r['text'])}")
