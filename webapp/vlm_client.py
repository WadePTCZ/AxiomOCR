"""網頁伺服器端的 OCRia-1 用戶端（Phase 14）：介面與 vlm_reader.VLMReader 相同（loaded / load / read_page / read_crops / unload），
實際推論在另一個程序（vlm_worker.py，torch 環境）。GPU 版 PaddleOCR 與 torch 的 cuDNN DLL 不能共存於同一程序。
環境變數：VLM_PYTHON（worker 用的 python，預設 %LOCALAPPDATA%\\ocr-experiment\\py312\\Scripts\\python.exe）、VLM_PORT（預設 8001）、
[Phase 16] VLM_URL（worker 在別的主機 / 容器，例如 Docker 的 http://vlm:8001：只連線、不自己啟動）、OCR_ENV_DIR（環境資料夾）。"""
import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

HERE = Path(__file__).parent
STATE_TEXT = {"loading": "載入 OCRia-1（約 10 GB）", "compiling": "編譯 OCRia-1 解碼（只在啟動時一次，約 2 分鐘）"}


def worker_python() -> str:
    p = os.environ.get("VLM_PYTHON")
    if p and Path(p).exists():
        return p
    base = Path(os.environ["OCR_ENV_DIR"]) if os.environ.get("OCR_ENV_DIR") else Path(os.environ.get("LOCALAPPDATA", "")) / "ocr-experiment"
    d = base / "py312" / "Scripts" / "python.exe"
    return str(d) if d.exists() else sys.executable


class VLMClient:
    def __init__(self, port: Optional[int] = None):
        self.port = port or int(os.environ.get("VLM_PORT", "8001"))
        self.remote = os.environ.get("VLM_URL", "").rstrip("/")            # [Phase 16] Docker：另一個容器
        self.url = self.remote or f"http://127.0.0.1:{self.port}"
        self.proc: Optional[subprocess.Popen] = None

    # ------------------------------------------------------------ HTTP
    def _get(self, path, timeout=3.0):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def _post(self, path, data: bytes, ctype: str, timeout=900.0):
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": ctype}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def health(self) -> Optional[dict]:
        try:
            return self._get("/health")
        except Exception:
            return None

    @property
    def loaded(self) -> bool:
        h = self.health()
        return bool(h and h.get("state") == "ready")

    # ------------------------------------------------------------ 生命週期
    def start(self):
        """worker 沒在跑就啟動（背景、不開視窗）；已在跑（例如上一個伺服器留下的）就沿用。
        VLM_URL 指定的遠端 worker（Docker）不由這裡啟動：[Phase 17] 送 /load 請它載入模型（LAZY_LOAD=1 時啟動後是 idle）。"""
        if self.remote:
            try:
                self._post("/load", b"{}", "application/json", timeout=10)
            except Exception:                             # noqa: BLE001  舊版 worker 沒有 /load：啟動時已在載入
                pass
            return
        if self.health() is not None:
            return
        log = open(HERE / "vlm_worker.log", "ab")
        flags = 0x08000000 if os.name == "nt" else 0                     # CREATE_NO_WINDOW
        env = dict(os.environ)
        for k in ("OCR_DEVICE", "PYTHONHOME", "PYTHONPATH", "SERVER_LOG"):
            env.pop(k, None)
        env["HOST"] = "127.0.0.1"                          # [Phase 18] 網頁開放區網時，worker 仍只聽本機（它有 /shutdown）
        self.proc = subprocess.Popen([worker_python(), str(HERE / "vlm_worker.py"), str(self.port)], cwd=str(HERE),
                                     stdout=log, stderr=log, creationflags=flags, env=env)

    def load(self, progress: Callable[[str], None] = lambda m: None, timeout: float = 1200.0):
        self.start()
        t0 = time.time()
        last = None
        while time.time() - t0 < timeout:
            h = self.health()
            st = (h or {}).get("state", "starting")
            if st == "ready":
                return
            if st == "idle" and self.remote:              # [Phase 17] 遠端 worker 還沒開始載入（例如剛被 /unload）→ 再請一次
                self.start()
            if st == "error":
                raise RuntimeError(f"OCRia-1 worker 錯誤：{h.get('error')}")
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"OCRia-1 worker 結束（代碼 {self.proc.returncode}），見 webapp\\vlm_worker.log")
            if st != last:
                progress(STATE_TEXT.get(st, "啟動 OCRia-1 worker…") + f"（已等 {int(time.time() - t0)} 秒）")
                last = st
            time.sleep(2.0)
        raise TimeoutError("OCRia-1 worker 逾時未就緒")

    def unload(self):
        if self.remote:                                   # 別的容器的 worker 不關閉：[Phase 17] 請它釋放模型（GPU 記憶體）
            try:
                self._post("/unload", b"{}", "application/json", timeout=120)
            except Exception:                             # noqa: BLE001
                pass
            return
        try:
            self._post("/shutdown", b"{}", "application/json", timeout=5)
        except Exception:
            pass
        t0 = time.time()                                  # [Phase 17] 等程序真的結束（GPU 記憶體釋放）再讓決策模型載入
        while self.health() is not None and time.time() - t0 < 30:
            time.sleep(0.5)
        self.proc = None

    # ------------------------------------------------------------ 讀
    def read_page(self, bgr: np.ndarray, progress: Callable[[str], None] = lambda m: None) -> Tuple[str, float]:
        progress("E6：OCRia-1 整頁轉錄（補漏）")
        ok, enc = cv2.imencode(".png", bgr)
        r = self._post("/read_page", enc.tobytes(), "image/png")
        return r["md"], float(r["conf"])

    def read_crops(self, crops: List[np.ndarray], batch: int = 4, progress: Callable[[str], None] = lambda m: None,
                   min_h: int = 96) -> List[Tuple[str, float]]:
        if not crops:
            return []
        progress(f"E6：OCRia-1 重讀 {len(crops)} 個欄位")
        imgs = [base64.b64encode(cv2.imencode(".png", c)[1].tobytes()).decode("ascii") for c in crops]
        r = self._post("/read_crops", json.dumps({"images": imgs, "batch": batch, "min_h": min_h}).encode("utf-8"),
                       "application/json")
        return [(a, float(b)) for a, b in r["reads"]]
