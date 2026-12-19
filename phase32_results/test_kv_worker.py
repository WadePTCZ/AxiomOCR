"""Phase 32（173e）：部署包 GPU 模式的路徑 —— 網頁程序是 runtime/py312gpu（沒有 torch）→ kv_neural 用 worker（runtime/py312 ＋ torch）。
用部署包的 py312gpu 執行：
  output/runtime/py312gpu/python.exe -I test_kv_worker.py
同 verify_d4_port.py 的輸入（30R 的發票 OCR 快取 ＋ 頁面影像）→ kv_neural.page_pairs（worker）→ 與 30R 存的 C4 / B2 候選解碼的配對比對。只印統計。"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
OUT = PROJ / "output"
MODEL = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "D4"
os.environ["KV_NEURAL_MODEL"] = MODEL
MC, MB = ("C4", "B2") if MODEL == "D4" else ("M1", "M2")
os.environ.setdefault("MODELS_DIR", str(OUT))
os.environ.setdefault("VLM_PYTHON", str(OUT / "runtime" / "py312" / "python.exe"))
sys.path.insert(0, str(OUT / "webapp"))
import importlib.util                                      # noqa: E402
assert importlib.util.find_spec("torch") is None, "這個測試要在沒有 torch 的 py312gpu 跑"
import kv_neural as K                                     # noqa: E402

print("模型資料夾", K.model_dir(), "；worker 模式", K.use_worker(), flush=True)
CACHE = PROJ / "phase30r_results" / "runs_inv" / "p22"
PAGES = Path("D:/p30r/pages/invoices")
meta = json.loads((PAGES / "pages.json").read_text(encoding="utf-8"))
saved = {m: json.loads(Path(f"D:/p30r/pred/{m}_invoices.json").read_text(encoding="utf-8"))["docs"] for m in (MC, MB)}
saved["C4"], saved["B2"] = saved[MC], saved[MB]
n_same = n_now = n_30 = pages = same_pages = 0
ts = []
t0 = time.time()
for cf in sorted(CACHE.glob("*.json")):
    c = json.loads(cf.read_text(encoding="utf-8"))
    for k, pg in enumerate(c["pages"]):
        im = cv2.imdecode(np.fromfile(str(PAGES / meta[f"{cf.stem}|{k}"]["png"]), np.uint8), cv2.IMREAD_COLOR)
        t = time.time()
        out = K.page_pairs(pg.get("lines") or [], pg["width"], pg["height"], im)
        ts.append(time.time() - t)
        rc, rb = saved["C4"][cf.stem]["pages"][k], saved["B2"][cf.stem]["pages"][k]
        d30 = K.decode({(i, j): p for i, j, p in rc["cand"]}, {(i, j): p for i, j, p in rb["cand"]}, rc["ser"]) if rc["cand"] or rb["cand"] else []
        a = {(i, j) for i, j, _ in d30}
        b = {(p["i"], p["j"]) for p in out["pairs"]}
        pages += 1; n_30 += len(a); n_now += len(b); n_same += len(a & b); same_pages += a == b
dev = out.get("device")
K.release()
print(json.dumps({"model": MODEL, "pages": pages, "device": dev, "pairs_30r": n_30, "pairs_worker": n_now, "same": n_same, "pages_identical": same_pages,
                  "first_page_s": round(ts[0], 1), "median_s": round(sorted(ts)[len(ts) // 2], 3), "total_s": round(time.time() - t0, 1)},
                 ensure_ascii=False), flush=True)
