"""[Phase 18] 部署包的 start.bat / stop.bat / status.bat 的幫手（只用標準函式庫；.bat 本身是純 cmd、不用 PowerShell）。
python ctl.py running [--port N]          → 伺服器有回應：結束碼 0，否則 1
python ctl.py wait [--port N] [--browser] → 等伺服器就緒（最多 5 分鐘），印出裝置、加速、模型狀態與區網網址；--browser 開瀏覽器
python ctl.py status [--port N]           → 印出目前狀態
python ctl.py stop [--port N]             → 請伺服器自己結束（關閉 API，只接受本機）；沒回應時用 server.pid 強制結束（連同 worker）
中文訊息由 Python 印（cmd 讀 UTF-8 批次檔時多位元組字元可能被切斷）。"""
import json
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).parent
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:                                        # noqa: BLE001
    pass


def arg(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a and a.index(name) + 1 < len(a) else default


PORT = int(arg("--port", os.environ.get("PORT", "8000")))
WIN = os.name == "nt"                                    # [Phase 44] Ubuntu 用 start.sh / stop.sh，提示的指令不同
BASE = f"http://127.0.0.1:{PORT}"


def health(timeout=3.0):
    try:
        with urllib.request.urlopen(BASE + "/api/health", timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:                                    # noqa: BLE001
        return None


def show(h):
    dev = h.get("device") or "偵測中"
    acc = {"openvino": "OpenVINO（CPU）加速", "igpu": "OpenVINO（Intel 內顯）", "npu": "OpenVINO（NPU）", "paddle": "Paddle"}.get(h.get("accel") or "", "")
    print(f"  裝置：{'GPU（' + str(h.get('gpu')) + '）' if str(dev).startswith('gpu') else dev}{'，' + acc if acc and not str(dev).startswith('gpu') else ''}")
    print(f"  PaddleOCR：{h.get('engine')}")
    print(f"  E4 配對：{h.get('pair')}")
    print(f"  決策模型（E5）：{h.get('decider')}")
    print(f"  OCRia-1（E6）：{h.get('vlm')}")
    if h.get("low_mem"):
        print(f"  記憶體 {h.get('ram_gb')} GB：模型輪流載入（每個階段做完就放掉，下一份文件再載入）")
    print(f"  這台電腦：http://127.0.0.1:{PORT}/")
    if h.get("lan"):
        urls = h.get("lan_urls") or []
        print("  同一個區網的其他電腦：" + ("、".join(urls) if urls else "（找不到區網 IP）"))
        print("    連不上時：以系統管理員身分執行 allow_lan.bat（開放防火牆的 TCP 埠），並把網路設成「私人網路」" if WIN else f"    連不上時開放防火牆：sudo ufw allow {PORT}/tcp")
    else:
        print("  只有這台電腦能連（start.bat local）；要給區網的人用：start.bat 不加 local" if WIN else "  只有這台電腦能連；要給區網的人用：./stop.sh 之後 HOST=0.0.0.0 ./start.sh")


def cmd_wait():
    t0 = time.time()
    print("等伺服器就緒", end="", flush=True)
    h = None
    while time.time() - t0 < 300:
        h = health()
        if h and h.get("device"):
            break
        print(".", end="", flush=True)
        time.sleep(2)
    print()
    if not h:
        log = HERE / "server.err.log"
        print(f"伺服器沒有回應。錯誤紀錄（{log}）的最後幾行：")
        if log.exists():
            for ln in log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]:
                print("  " + ln)
        return 1
    print(f"伺服器已啟動（{time.time() - t0:.0f} 秒）：")
    show(h)
    print(f"  要關閉請執行 {'stop.bat' if WIN else './stop.sh'}。紀錄：{HERE / 'server.log'}、{HERE / 'server.err.log'}")
    print("  這個視窗可以關閉：伺服器會繼續在背景執行。")
    if "--browser" in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}/")
    return 0


def python_alive(pid) -> bool:
    """這個 PID 還在、而且是 python（PID 可能被別的程式重用 → 不是 python 就不動）。"""
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, errors="replace").stdout
    return str(pid) in out and "python" in out.lower()


def kill_tree(pid):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def cmd_stop():
    pidf = HERE / "server.pid"
    try:                                                 # 先記下 PID：伺服器關閉時會自己刪掉 server.pid
        pid = int(pidf.read_text(encoding="ascii").strip())
    except (ValueError, OSError):
        pid = None
    running = health() is not None
    if not running:
        print("伺服器沒有在執行。")
    else:
        try:
            req = urllib.request.Request(BASE + "/api/admin/shutdown", data=b"{}", method="POST",
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()
        except Exception:                                # noqa: BLE001
            pass
        t0 = time.time()
        while health(1.0) is not None and time.time() - t0 < 20:
            time.sleep(0.5)
    # [Phase 18] 程序真的結束才算關閉：用 NPU 時驅動釋放資源，程序在停止回應後還要幾秒才結束（埠與記憶體也還佔著）
    t0 = time.time()
    while running and pid and python_alive(pid) and time.time() - t0 < 30:
        time.sleep(0.5)
    if pid and python_alive(pid):                        # 關閉 API 沒成功（或伺服器卡住）→ 依 PID 強制結束（/T 連同 worker 子程序）
        kill_tree(pid)
    pidf.unlink(missing_ok=True)
    for p in (8001, 8002, 8003):                         # 伺服器異常結束時可能留下的 worker（只聽本機；[Phase 32] 8003 = key → value 連結器 D4）
        try:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{p}/shutdown", data=b"{}", method="POST"), timeout=2)
        except Exception:                                # noqa: BLE001
            pass
    ok = health(1.0) is None
    print("伺服器已關閉，記憶體 / GPU 已釋放。" if ok else "關閉失敗：伺服器仍在回應。")
    return 0 if ok else 1


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "running":
        return 0 if health() else 1
    if cmd == "wait":
        return cmd_wait()
    if cmd == "stop":
        return cmd_stop()
    h = health()
    if not h:
        print("伺服器沒有在執行。")
        return 1
    print("伺服器執行中：")
    show(h)
    return 0


if __name__ == "__main__":
    sys.exit(main())
