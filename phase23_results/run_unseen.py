"""Phase 23 ③ 未見單據測試（PROTOCOL3.md）：凍結的程式在一組影像上跑零 VLM 管線（E1–E4），一張影像一個快取檔（strict_eval.py 的格式）。
python -I run_unseen.py <凍結的 webapp 資料夾> <GT.json> <影像資料夾> <輸出資料夾>
有 process_image（Phase 23：一圖多張切分）就用它，否則用 process_page（Phase 22）。只印每張的頁數 / 秒數（不印文字內容）。"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
W, GT, IMG, OUT = (Path(a).resolve() for a in sys.argv[1:5])
sys.path.insert(0, str(W))
import runner                                            # noqa: E402
runner.torch_before_paddle()
from runner import Pipeline, load_document               # noqa: E402

docs = json.loads(GT.read_text(encoding="utf-8"))["docs"]
OUT.mkdir(parents=True, exist_ok=True)
pipe = Pipeline()
multi = hasattr(pipe, "process_image")
print(f"程式：{W}（{'process_image' if multi else 'process_page'}）、{len(docs)} 份", flush=True)
t_all = time.time()
for doc, g in docs.items():
    out = OUT / f"{doc}.json"
    if out.exists():
        continue
    t = time.time()
    try:
        pages = []
        for im in load_document(IMG / g["file"]):
            if multi:
                pages += [res for _sub, res, _ in pipe.process_image(im, False, lambda m: None)]
            else:
                pages.append(pipe.process_page(im, False, lambda m: None)[0])
        out.write_text(json.dumps({"image": g["file"], "pages": pages, "sec": round(time.time() - t, 1)}, ensure_ascii=False, default=str),
                       encoding="utf-8")
        print(f"{doc}: {len(pages)} 頁、{time.time() - t:.1f} s", flush=True)
    except Exception as e:                               # noqa: BLE001
        print(f"{doc}: 失敗 {type(e).__name__}: {e}", flush=True)
print(f"合計 {time.time() - t_all:.0f} s")
