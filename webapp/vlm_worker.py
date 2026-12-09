"""第二讀者 OCRia-1 的獨立程序（Phase 14）。
GPU 版 PaddleOCR（CUDA 12.9 / cuDNN 9.9）與 torch（cu130）的 cuDNN DLL 同名、不能在同一個程序 → 網頁伺服器跑零 VLM 管線，
VLM 在這裡跑；只做「讀」：整頁轉錄與欄位裁切，融合邏輯仍在 runner.fuse_page（同一份程式）。
啟動：python vlm_worker.py [port]（預設 8001，只聽 127.0.0.1）；通常由 vlm_client.VLMClient 自動啟動。
  GET  /health      → {"state": "loading" | "compiling" | "ready" | "error", ...}
  POST /read_page   body = PNG → {"md", "conf", "seconds"}
  POST /read_crops  body = {"images": [base64 PNG...], "batch": 4} → {"reads": [[text, conf]...], "seconds"}
  POST /shutdown"""
import base64
import os
import sys
import threading
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import cv2                                            # noqa: E402
import numpy as np                                    # noqa: E402
from fastapi import FastAPI, HTTPException, Request   # noqa: E402
from fastapi.responses import JSONResponse            # noqa: E402

from vlm_reader import VLMReader                      # noqa: E402

app = FastAPI(title="OCRia-1 worker")
# [Phase 17] LAZY_LOAD=1（Docker）：啟動時不載入，等網頁 POST /load；網頁要換決策模型時 POST /unload 釋放 GPU 記憶體
# （16 GB GPU 放不下 OCRia-1 ＋ 決策模型；本機模式是直接關掉 worker 程序）
LAZY = os.environ.get("LAZY_LOAD") == "1"
STATE = {"state": "idle" if LAZY else "loading", "error": None, "t0": time.time(), "ready_s": None, "n_pages": 0, "n_crops": 0}
VR = VLMReader()
LOCK = threading.Lock()


def _load():
    try:
        VR.load(lambda m: None)
        STATE["state"] = "compiling"
        VR.warmup()
        STATE["state"] = "ready"; STATE["ready_s"] = round(time.time() - STATE["t0"], 1)
    except Exception as e:
        STATE["state"] = "error"; STATE["error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}"


if not LAZY:
    threading.Thread(target=_load, daemon=True).start()


@app.post("/load")
def load():
    if STATE["state"] in ("idle", "error"):
        STATE.update(state="loading", error=None, t0=time.time())
        threading.Thread(target=_load, daemon=True).start()
    return {"state": STATE["state"]}


@app.post("/unload")
def unload():
    with LOCK:
        VR.unload()
        STATE["state"] = "idle"
    return {"ok": True}


def _png(b: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "無法解碼影像")
    return img


def _ready():
    if STATE["state"] != "ready":
        raise HTTPException(503, f"OCRia-1 尚未就緒（{STATE['state']}）")


@app.get("/health")
def health():
    import torch
    out = dict(STATE)
    out["gpu_mem_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    out["compiled"] = VR.compile_page
    return out


@app.post("/read_page")
async def read_page(request: Request):
    _ready()
    img = _png(await request.body())
    with LOCK:
        t = time.perf_counter()
        md, p = VR.read_page(img)
        STATE["n_pages"] += 1
    return JSONResponse({"md": md, "conf": p, "seconds": round(time.perf_counter() - t, 2)})


@app.post("/read_crops")
async def read_crops(request: Request):
    _ready()
    body = await request.json()
    crops = [_png(base64.b64decode(s)) for s in body.get("images", [])]
    with LOCK:
        t = time.perf_counter()
        reads = VR.read_crops(crops, batch=int(body.get("batch", 4)), min_h=int(body.get("min_h", 96))) if crops else []
        STATE["n_crops"] += len(crops)
    return JSONResponse({"reads": [[a, b] for a, b in reads], "seconds": round(time.perf_counter() - t, 2)})


@app.post("/shutdown")
def shutdown():
    threading.Timer(0.3, lambda: os._exit(0)).start()
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("VLM_PORT", "8001"))
    # [Phase 16] HOST：預設只聽本機；Docker 容器裡設 0.0.0.0（只在 compose 的內部網路，不對外開埠）
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=port, log_level="warning")
