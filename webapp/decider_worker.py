"""E5 決策模型 H2O-Lightning-4B 的獨立程序（Phase 17）。
GPU 版 PaddleOCR（CUDA 12.9 / cuDNN 9.9）與 torch（cu130）的 cuDNN DLL 同名、不能在同一個程序 → 網頁伺服器跑 PaddleOCR，
決策模型在這裡跑（與 vlm_worker.py 同一個模式）。只做「選 / 驗證」：呼叫政策仍在 ocr_core.decider_stage（同一份程式）。
啟動：python decider_worker.py [port]（預設 8002，只聽 127.0.0.1）；通常由 decider_client.DeciderClient 自動啟動。
  GET  /health   → {"state": "loading" | "ready" | "error", "device", "n_calls", ...}
  POST /choose   body = {"image": base64 PNG, "key", "ftype", "options": [...]} → {"probs", "first", "mass", "n_forward"}
  POST /verify   body = {"image": base64 PNG, "key", "ftype", "value"} → {"p_yes", "mass", "n_forward"}
  POST /shutdown"""
import base64
import io
import os
import sys
import threading
import time
import traceback
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from fastapi import FastAPI, HTTPException, Request   # noqa: E402
from fastapi.responses import JSONResponse            # noqa: E402
from PIL import Image                                 # noqa: E402

app = FastAPI(title="Decider worker")
# LAZY_LOAD=1（Docker）：啟動時不載入，等網頁 POST /load；網頁要換 OCRia-1 時 POST /unload 釋放 GPU 記憶體（本機模式是直接關掉程序）
LAZY = os.environ.get("LAZY_LOAD") == "1"
STATE = {"state": "idle" if LAZY else "loading", "error": None, "t0": time.time(), "ready_s": None, "device": None}
DEC = {"m": None}
LOCK = threading.Lock()


def _load():
    try:
        from ocr_core import Decider
        from model_paths import model_dir                # 部署包（output/E5_…）裡的權重優先
        d = Decider(model_dir("H2O-Lightning-4B") or "h2oai/h2o-lightning-4b")
        DEC["m"] = d
        STATE["device"] = d.device_name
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
        if DEC["m"] is not None:
            import gc
            import torch
            DEC["m"] = None
            gc.collect(); torch.cuda.empty_cache()
        STATE["state"] = "idle"
    return {"ok": True}


def _ready():
    if STATE["state"] != "ready":
        raise HTTPException(503, f"決策模型尚未就緒（{STATE['state']}）")


def _img(s: str) -> Image.Image:
    try:
        return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")
    except Exception:                                 # noqa: BLE001
        raise HTTPException(400, "無法解碼影像")


@app.get("/health")
def health():
    import torch
    out = dict(STATE)
    out["gpu_mem_gb"] = round(torch.cuda.memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
    out["n_calls"] = DEC["m"].n_calls if DEC["m"] is not None else 0
    return out


@app.post("/choose")
async def choose(request: Request):
    _ready()
    b = await request.json()
    img = _img(b["image"])
    with LOCK:
        d = DEC["m"]; n0 = d.n_calls
        probs, first, mass = d.choose(img, b["key"], b["ftype"], list(b["options"]))
        n = d.n_calls - n0
    return JSONResponse({"probs": [float(x) for x in probs], "first": [float(x) for x in first], "mass": float(mass), "n_forward": n})


@app.post("/verify")
async def verify(request: Request):
    _ready()
    b = await request.json()
    img = _img(b["image"])
    with LOCK:
        d = DEC["m"]; n0 = d.n_calls
        p_yes, mass = d.verify(img, b["key"], b["ftype"], b["value"])
        n = d.n_calls - n0
    return JSONResponse({"p_yes": float(p_yes), "mass": float(mass), "n_forward": n})


@app.post("/shutdown")
def shutdown():
    threading.Timer(0.3, lambda: os._exit(0)).start()
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("DECIDER_PORT", "8002"))
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=port, log_level="warning")
