"""網頁伺服器端的 E5 決策模型用戶端（Phase 17）：介面與 ocr_core.Decider 相同（choose / verify / n_calls / device_name），
實際推論在另一個程序（decider_worker.py，torch 環境）→ GPU 版 PaddleOCR 的環境也能用 E5。
環境變數：DECIDER_PORT（預設 8002）、DECIDER_URL（worker 在別的主機 / 容器：只連線、不自己啟動）；
worker 用的 python 與 OCRia-1 worker 相同（vlm_client.worker_python：VLM_PYTHON / OCR_ENV_DIR / 預設環境）。"""
import base64
import io
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from vlm_client import worker_python

HERE = Path(__file__).parent


class DeciderClient:
    def __init__(self, port: Optional[int] = None):
        self.port = port or int(os.environ.get("DECIDER_PORT", "8002"))
        self.remote = os.environ.get("DECIDER_URL", "").rstrip("/")
        self.url = self.remote or f"http://127.0.0.1:{self.port}"
        self.proc: Optional[subprocess.Popen] = None
        self.n_calls, self.device_name = 0, "worker"

    # ------------------------------------------------------------ HTTP
    def _get(self, path, timeout=3.0):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def _post(self, path, body: dict, timeout=600.0):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def health(self) -> Optional[dict]:
        try:
            return self._get("/health")
        except Exception:                                 # noqa: BLE001
            return None

    @property
    def loaded(self) -> bool:
        h = self.health()
        return bool(h and h.get("state") == "ready")

    # ------------------------------------------------------------ 生命週期
    def start(self):
        """worker 沒在跑就啟動（背景、不開視窗）；已在跑就沿用。DECIDER_URL 指定的遠端 worker（Docker）不由這裡啟動，只送 /load。"""
        if self.remote:
            try:
                self._post("/load", {}, timeout=10)
            except Exception:                             # noqa: BLE001
                pass
            return
        if self.health() is not None:
            return
        log = open(HERE / "decider_worker.log", "ab")
        flags = 0x08000000 if os.name == "nt" else 0                     # CREATE_NO_WINDOW
        env = dict(os.environ)
        for k in ("OCR_DEVICE", "PYTHONHOME", "PYTHONPATH", "SERVER_LOG"):
            env.pop(k, None)
        env["HOST"] = "127.0.0.1"                          # [Phase 18] 網頁開放區網時，worker 仍只聽本機（它有 /shutdown）
        self.proc = subprocess.Popen([worker_python(), str(HERE / "decider_worker.py"), str(self.port)], cwd=str(HERE),
                                     stdout=log, stderr=log, creationflags=flags, env=env)

    def load(self, progress: Callable[[str], None] = lambda m: None, timeout: float = 900.0):
        self.start()
        t0 = time.time()
        last = None
        while time.time() - t0 < timeout:
            h = self.health()
            st = (h or {}).get("state", "starting")
            if st == "ready":
                self.device_name = h.get("device") or "worker"
                return
            if st == "idle" and self.remote:              # 遠端 worker 還沒開始載入（例如剛被 /unload）→ 再請一次
                self.start()
            if st == "error":
                raise RuntimeError(f"決策模型 worker 錯誤：{h.get('error')}")
            if self.proc is not None and self.proc.poll() is not None:
                raise RuntimeError(f"決策模型 worker 結束（代碼 {self.proc.returncode}），見 webapp\\decider_worker.log")
            if st != last:
                progress(f"載入決策模型 H2O-Lightning-4B（獨立程序，約 9 GB；已等 {int(time.time() - t0)} 秒）…")
                last = st
            time.sleep(1.0)
        raise TimeoutError("決策模型 worker 逾時未就緒")

    def unload(self):
        if self.remote:                                   # 別的容器的 worker 不關閉：請它釋放模型（GPU 記憶體）
            try:
                self._post("/unload", {}, timeout=120)
            except Exception:                             # noqa: BLE001
                pass
            return
        asked = True
        try:
            self._post("/shutdown", {}, timeout=5)
        except Exception:                                 # noqa: BLE001
            asked = False                                 # [Phase 18] worker 正在算（CPU 上一題可能要幾分鐘）就不會回應
        if self.proc is not None:                         # 等程序真的結束（GPU 記憶體釋放）再讓 OCRia-1 載入
            try:
                self.proc.wait(timeout=30 if asked else 1)
            except Exception:                             # noqa: BLE001
                # [Phase 18] 不回應 → 強制結束（/T：連同 venv 啟動器帶起的 python），不留下佔約 9 GB 的孤兒程序
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
                else:
                    self.proc.kill()
        else:
            t0 = time.time()
            while self.health() is not None and time.time() - t0 < 30:
                time.sleep(0.5)
        self.proc = None

    # ------------------------------------------------------------ 決策（介面同 ocr_core.Decider）
    @staticmethod
    def _b64(image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def choose(self, image, key, ftype, options):
        r = self._post("/choose", {"image": self._b64(image), "key": key, "ftype": ftype, "options": list(options)})
        self.n_calls += int(r.get("n_forward", 0))
        return np.asarray(r["probs"]), np.asarray(r["first"]), float(r["mass"])

    def verify(self, image, key, ftype, value):
        r = self._post("/verify", {"image": self._b64(image), "key": key, "ftype": ftype, "value": value})
        self.n_calls += int(r.get("n_forward", 0))
        return float(r["p_yes"]), float(r["mass"])
