"""Phase 23 簡報用的圖（只用快取的結果與原始影像，不跑 OCR）→ presentation/figs/p23_*.png（figs/ 不進版控）。
python -I make_figs23.py
 1. p23_vertical.png：環境檢驗報告的「電傳」直框（偵測黏連）與開發集 4 個真的直書（行重組不能動的）
 2. p23_split.png：一圖多張的切分（高鐵票 4 張、台鐵票 2 張、乘車證明 4 張）＋ 切分範圍"""
import json
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
FIGS = PROJ / "presentation" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJ / "webapp"))
from runner import load_document                         # noqa: E402


def nfc_path(p: Path) -> Path:
    if p.exists():
        return p
    w = unicodedata.normalize("NFC", p.name)
    return next(q for q in p.parent.iterdir() if unicodedata.normalize("NFC", q.name) == w)


def imread(p: Path):
    return cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def crop(img, box, mx, my):
    x0, y0, x1, y1 = box
    H, W = img.shape[:2]
    return img[max(0, y0 - my):min(H, y1 + my), max(0, x0 - mx):min(W, x1 + mx)].copy(), (max(0, x0 - mx), max(0, y0 - my))


def tile(img, h=230):
    k = h / img.shape[0]
    out = cv2.resize(img, (max(1, int(img.shape[1] * k)), h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(out, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))


# 1. 直框：環境檢驗報告（Phase 22 的 150 dpi 頁面）＋ 4 個真的直書（基準執行的快取座標）
tiles = []
etr = imread(PROJ / "phase22_results" / "etr" / "trace150" / "page.png")
c, (ox, oy) = crop(etr, [53, 242, 84, 304], 40, 30)
c = c[:, :min(c.shape[1], 362 - ox + 40)]
cv2.rectangle(c, (53 - ox, 242 - oy), (84 - ox, 304 - oy), (0, 0, 220), 2)
tiles.append(tile(c))
for tag, stem, box in (("ntnu", "電子-三聯式發票(第三聯收執聯)", [11, 768, 36, 846]), ("ntnu", "電子-三聯式發票(第二聯扣抵聯)", [57, 310, 84, 372]),
                       ("ntnu", "電子-三聯式發票(第二聯扣抵聯)", [410, 909, 452, 977]), ("tw", "統一發票三聯式", [371, 220, 386, 266])):
    run = json.loads(nfc_path(HERE / "runs" / "base" / f"{tag}__{stem}.json").read_text(encoding="utf-8"))
    src = nfc_path(Path(run["image"]))
    pg = load_document(src)[0]
    if run["pages"][0].get("upscale"):
        from runner import upscale_image
        pg = upscale_image(pg, run["pages"][0]["upscale"])
    c, (ox, oy) = crop(pg, box, 3 * (box[2] - box[0]), (box[3] - box[1]) // 2)
    cv2.rectangle(c, (box[0] - ox, box[1] - oy), (box[2] - ox, box[3] - oy), (0, 0, 220), 2)
    tiles.append(tile(c))
row = np.concatenate([np.pad(t, ((0, max(0, 242 - t.shape[0])), (0, 0), (0, 0)), constant_values=255)[:242] for t in tiles], axis=1)
(FIGS / "p23_vertical.png").write_bytes(cv2.imencode(".png", row)[1].tobytes())
print("p23_vertical.png", row.shape)

# 2. 一圖多張：切分範圍（d4 = 最後版本的開發集執行）
tiles = []
for stem in ("高鐵票2", "台鐵車票", "日本乘車證明"):
    run = json.loads((HERE / "runs" / "d4" / f"tw__{stem}.json").read_text(encoding="utf-8"))
    pg = load_document(nfc_path(Path(run["image"])))[0]
    for p in run["pages"]:
        sp = p["summary"].get("doc_split")
        if sp:
            x0, y0, x1, y1 = sp["box"]
            cv2.rectangle(pg, (x0 + 4, y0 + 4), (x1 - 4, y1 - 4), (0, 0, 220), max(3, pg.shape[1] // 300))
            cv2.putText(pg, str(sp["index"]), (x0 + 16, y0 + 60), cv2.FONT_HERSHEY_SIMPLEX, max(1.2, pg.shape[1] / 700), (0, 0, 220), 4)
    tiles.append(tile(pg, 420))
row = np.concatenate(tiles, axis=1)
(FIGS / "p23_split.png").write_bytes(cv2.imencode(".png", row)[1].tobytes())
print("p23_split.png", row.shape)
