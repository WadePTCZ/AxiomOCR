"""Phase 21：凍結的版本在測試集（或任何 GT 列出的圖）上跑零 VLM 管線（E1–E4 ＋ 知識層），快取格式與 phase20_results/run_tw.py 相同。
python -I run_test.py <程式資料夾 webapp> <GT.json> <影像資料夾> <輸出資料夾>
  程式資料夾：Phase 20 版 = phase21_results/frozen/p20_webapp（部署包 output/webapp 的複本）；Phase 21 版 = phase21_results/frozen/p21_webapp。
只印每張的頁數 / 行數 / 秒數，不印內容（評測前不看測試集的輸出）。"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
W, GT, SRC, OUT = (Path(a).resolve() for a in sys.argv[1:5])
sys.path.insert(0, str(W))
from runner import Pipeline, load_document               # noqa: E402

OUT.mkdir(parents=True, exist_ok=True)
docs = json.loads(GT.read_text(encoding="utf-8"))["docs"]
pipe = Pipeline()
t_all = time.time()
for did, g in sorted(docs.items()):
    img_path = SRC / g["file"]
    out = OUT / f"{Path(g['file']).stem}.json"
    if out.exists():
        continue
    t = time.time()
    try:
        pages = []
        for img in load_document(img_path):
            res, _ = pipe.process_page(img, False, lambda m: None)
            pages.append(res)
        out.write_text(json.dumps({"image": str(img_path), "webapp": str(W), "pages": pages, "sec": round(time.time() - t, 1)},
                                  ensure_ascii=False, default=str), encoding="utf-8")
        print(f"{g['file']}: {len(pages)} 頁、{sum(len(p.get('lines') or []) for p in pages)} 行、{time.time() - t:.1f} s", flush=True)
    except Exception as e:                               # noqa: BLE001
        print(f"{g['file']}: 失敗 {type(e).__name__}: {e}", flush=True)
print(f"合計 {time.time() - t_all:.0f} s")
