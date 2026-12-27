"""[Phase 32] key → value 連結器 D4（kv_neural.py）的獨立程序：GPU 版 PaddleOCR 的環境（py312gpu）沒有 torch → 網頁伺服器跑 PaddleOCR，
D4 在這裡跑（torch 環境 py312；與 decider_worker.py 同一個模式）。同程序與 worker 用同一份 kv_neural.Predictor（結果相同）。
啟動：python kv_neural_worker.py [port]（預設 8003，只聽 127.0.0.1）；通常由 kv_neural.Client 自動啟動。
  GET  /health   → {"state": "loading" | "ready" | "error", "device", "load_s", "n_pages"}
  POST /predict  body = {"lines": [{"box", "text"}], "width", "height", "image768": base64（768×768×3 uint8 BGR）} → kv_neural.Predictor.page 的結果
  POST /shutdown"""
import base64
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np                                        # noqa: E402
from fastapi import FastAPI, HTTPException, Request       # noqa: E402

import kv_neural                                          # noqa: E402

app = FastAPI(title="kv_neural worker")
STATE = {"state": "loading", "error": None, "device": None, "load_s": None, "n_pages": 0}
PRED = {"m": None}
LOCK = threading.Lock()


def _load():
    try:
        d = kv_neural.model_dir()
        if d is None:
            raise FileNotFoundError("找不到模型資料夾 kv_neural_NEW（KV_NEURAL_DIR 或 output/E4_constraint_solver/kv_neural_NEW）")
        PRED["m"] = kv_neural.Predictor(d)
        STATE.update(state="ready", device=str(PRED["m"].dev), load_s=PRED["m"].load_s)
    except Exception as e:                                # noqa: BLE001
        STATE.update(state="error", error=f"{type(e).__name__}: {e}")


@app.get("/health")
def health():
    return STATE


@app.post("/predict")
async def predict(req: Request):
    if STATE["state"] != "ready":
        raise HTTPException(503, STATE.get("error") or STATE["state"])
    b = await req.json()
    img = np.frombuffer(base64.b64decode(b["image768"]), np.uint8).reshape(kv_neural.IMG, kv_neural.IMG, 3)
    with LOCK:
        out = PRED["m"].page(b["lines"], b["width"], b["height"], img)
        STATE["n_pages"] += 1
    return out


@app.post("/shutdown")
def shutdown():
    threading.Thread(target=lambda: (time.sleep(0.3), os._exit(0)), daemon=True).start()
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    threading.Thread(target=_load, daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("KV_NEURAL_PORT", "8003")),
                log_level="warning")
