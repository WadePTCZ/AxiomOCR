"""Phase 20：台灣發票收據 15 張（參考資料\\台灣發票收據）跑零 VLM 的管線（E1–E4 ＋ 知識層），結果存成與 Phase 17 相同格式的快取。
python -I run_tw.py <輸出資料夾，例 phase20_results/tw_runs>
每張：{"image", "pages": [process_page 的結果…], "sec"}；一張圖可能被切成好幾頁（例如一張紙上兩張票）。"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "webapp"))
from runner import Pipeline, load_document               # noqa: E402

SRC = PROJ / "參考資料" / "台灣發票收據"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
pipe = Pipeline()
for img_path in sorted(SRC.iterdir()):
    if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp", ".pdf"):
        continue
    t = time.time()
    try:
        pages = []
        for img in load_document(img_path):
            res, _ = pipe.process_page(img, False, lambda m: None)
            pages.append(res)
        (OUT / f"{img_path.stem}.json").write_text(json.dumps({"image": str(img_path), "pages": pages, "sec": round(time.time() - t, 1)},
                                                              ensure_ascii=False, default=str), encoding="utf-8")
        print(f"{img_path.name}: {len(pages)} 頁、{sum(len(p.get('lines') or []) for p in pages)} 行、{time.time() - t:.1f} s")
    except Exception as e:                               # noqa: BLE001
        print(f"{img_path.name}: 失敗 {type(e).__name__}: {e}")
