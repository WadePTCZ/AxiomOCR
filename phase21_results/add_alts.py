"""Phase 21 ②：替已經跑好的管線快取補上 key 候選字（key_fuzzy.annotate → line["alts"]），不必重跑整條 OCR。
頁面影像用 runner.load_document 重新產生（同樣的縮放與一頁多張切割），所以框的座標與快取一致。
python -I add_alts.py <快取資料夾> <輸出資料夾> [影像資料夾] [--cb | --cb-only]
  每個 <doc>.json 的 "image" 指向原圖；快取只是頁面清單（師大 ntnu_pages）時，原圖用 <影像資料夾>/<doc>.*
  --cb：另外補勾選框（④ checkbox.detect → page["checkboxes"]）；--cb-only：只補勾選框（不跑辨識）"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / os.environ.get("WEBAPP", "webapp")))
from runner import load_document, upscale_image       # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
CB = "--cb" in sys.argv or "--cb-only" in sys.argv
ALTS = "--cb-only" not in sys.argv
src, dst = Path(args[0]), Path(args[1])
img_dir = Path(args[2]) if len(args) > 2 else None
dst.mkdir(parents=True, exist_ok=True)
if ALTS:
    from key_fuzzy import annotate                     # noqa: E402
    from ocr_core import PaddleEngine                  # noqa: E402
    eng = PaddleEngine()
if CB:
    from checkbox import detect                        # noqa: E402
n_files = n_lines = n_cb = 0
t0 = time.time()
for f in sorted(src.glob("*.json")):
    if f.name.endswith(".e5p.json"):
        continue
    d = json.loads(f.read_text(encoding="utf-8"))
    pages = d if isinstance(d, list) else d.get("pages") or []
    img_path = next(iter(sorted(img_dir.glob(f.stem + ".*"))), Path("-")) if isinstance(d, list) else Path(d["image"])
    if not img_path.exists():                            # 舊電腦的絕對路徑（gilbe）→ 換成這台的專案資料夾
        parts = img_path.parts
        k = next((i for i, p in enumerate(parts) if p == "OCR experiment"), None)
        img_path = PROJ.joinpath(*parts[k + 1:]) if k is not None else img_path
    imgs = load_document(img_path) if img_path.exists() else []
    if len(imgs) != len(pages):
        print(f"  ✗ {f.name}: 頁數不符（影像 {len(imgs)}、快取 {len(pages)}）→ 原樣複製")
    else:
        for img, pg in zip(imgs, pages):
            if pg.get("upscale"):                        # ③ 管線放大過的頁面：座標是放大後的
                img = upscale_image(img, pg["upscale"])
            if img.shape[1] != int(pg.get("width") or img.shape[1]):
                print(f"  ✗ {f.name}: 頁寬不符（影像 {img.shape[1]}、快取 {pg.get('width')}）→ 這頁不補")
                continue
            if ALTS:
                n_lines += annotate(eng, img, pg.get("lines") or [])
            if CB:
                cbs = detect(img, [ln for ln in pg.get("lines") or [] if ln.get("box") and ln.get("text")])
                pg.pop("checkboxes", None)
                if cbs:
                    pg["checkboxes"] = cbs
                    n_cb += 1
    (dst / f.name).write_text(json.dumps(d, ensure_ascii=False, default=str), encoding="utf-8")
    n_files += 1
print(f"{n_files} 份、補候選字 {n_lines} 行、有勾選框的頁 {n_cb}、{time.time() - t0:.1f} s")
