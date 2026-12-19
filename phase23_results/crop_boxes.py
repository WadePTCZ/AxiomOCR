"""Phase 23：從原始影像裁出指定的框（與管線看到的同一張頁面：load_document 的切分 ＋ 結果裡的 upscale）。
python -I crop_boxes.py <影像> <快取 json> <輸出資料夾> x0,y0,x1,y1 [...]   （框外多留 3 個框高）"""
import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
from runner import load_document, upscale_image   # noqa: E402

import unicodedata


def nfc_path(p: Path) -> Path:
    """師大的檔名用 CJK 相容字（U+F997 等）：以 NFC 比對資料夾裡的實際檔名。"""
    if p.exists():
        return p
    want = unicodedata.normalize("NFC", p.name)
    return next((q for q in p.parent.iterdir() if unicodedata.normalize("NFC", q.name) == want), p)


img_path, run_json, out = nfc_path(Path(sys.argv[1])), nfc_path(Path(sys.argv[2])), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
pages = load_document(img_path)
res = json.loads(run_json.read_text(encoding="utf-8"))["pages"]
for pi, (im, r) in enumerate(zip(pages, res)):
    if r.get("upscale"):
        im = upscale_image(im, r["upscale"])
    for spec in sys.argv[4:]:
        x0, y0, x1, y1 = (int(v) for v in spec.split(","))
        m = 3 * max(x1 - x0, y1 - y0) // 2
        H, W = im.shape[:2]
        c = im[max(0, y0 - m):min(H, y1 + m), max(0, x0 - 4 * m):min(W, x1 + 4 * m)].copy()
        cv2.rectangle(c, (x0 - max(0, x0 - 4 * m), y0 - max(0, y0 - m)), (x1 - max(0, x0 - 4 * m), y1 - max(0, y0 - m)), (0, 0, 255), 1)
        k = max(1, 400 // max(1, c.shape[0]))
        c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
        (out / f"p{pi}_{x0}_{y0}.png").write_bytes(cv2.imencode(".png", c)[1].tobytes())
        print(out / f"p{pi}_{x0}_{y0}.png")
