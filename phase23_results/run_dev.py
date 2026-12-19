"""Phase 23：在使用者寫好 GT 的 25 張（師大 10 ＋ 台灣發票收據 15）上跑零 VLM 管線（E1–E4），快取格式與 run_test.py 相同。
python -I run_dev.py <程式資料夾 webapp> <輸出資料夾>
檔名用 NFC 比對（師大的檔名有 CJK 相容字）。只印每張的頁數 / 秒數。"""
import json
import os
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
W, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(W))
import runner                                            # noqa: E402
runner.torch_before_paddle()
from runner import Pipeline, load_document               # noqa: E402

PROJ = Path(__file__).resolve().parent.parent
SETS = {"ntnu": PROJ / "參考資料" / "國立臺灣師範大學", "tw": PROJ / "參考資料" / "台灣發票收據"}
ETR = PROJ / "參考資料" / "20261216" / "清華科技檢驗股份有限公司歐陸環境檢驗報告.pdf"   # [Phase 23] 「電」「傳」黏連的那一份 → etr.json
OUT.mkdir(parents=True, exist_ok=True)
pipe = Pipeline()
t_all = time.time()
JOBS = [(tag, img) for tag, d in SETS.items()
        for img in sorted(p for p in d.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".pdf"))]
if ETR.exists():
    JOBS.append(("etr", ETR))
for tag, img in JOBS:
    if True:
        stem = unicodedata.normalize("NFC", img.stem)
        out = OUT / ("etr.json" if tag == "etr" else f"{tag}__{stem}.json")
        if out.exists():
            continue
        t = time.time()
        try:
            pages = []
            for im in load_document(img):
                for _sub, res, _ in pipe.process_image(im, False, lambda m: None):   # [Phase 23] 一張影像可能有好幾份單據
                    pages.append(res)
            out.write_text(json.dumps({"image": str(img), "pages": pages, "sec": round(time.time() - t, 1)}, ensure_ascii=False, default=str),
                           encoding="utf-8")
            print(f"{tag}/{stem}: {len(pages)} 頁、{time.time() - t:.1f} s", flush=True)
        except Exception as e:                           # noqa: BLE001
            print(f"{tag}/{stem}: 失敗 {type(e).__name__}: {e}", flush=True)
print(f"合計 {time.time() - t_all:.0f} s")
