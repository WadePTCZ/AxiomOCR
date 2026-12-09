"""Phase 18：從部署包（複本）只用 cmd 實測 start.bat / status.bat / stop.bat。
start.bat → 狀態、區網 IP 連線、關閉 API 只接受本機（從區網 IP 要 403）、各埠綁的位址（worker 只能是 127.0.0.1）→
經由區網 IP 跑範例 po_047（有 GT）→（--repeat：再跑一次只到 E4，量模型輪流後 PaddleOCR 重新載入）→（--n06 方法：n06 再跑一次）→
status.bat → stop.bat → 部署包的程序都結束、埠釋放、GPU 記憶體。
python -I bundle_cmd_test.py <部署包> <紀錄資料夾> <標籤> [start.bat 參數 ...] [--env K=V] [--methods E1,…] [--repeat] [--n06 E1,…]
start.bat 的輸出寫進檔案、stdin 接 NUL：伺服器會繼承 cmd 的 handle，不能是管線（否則呼叫端永遠等不到結束）。"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import psutil

sys.stdout.reconfigure(encoding="utf-8")
B, LOG, TAG = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
LOG.mkdir(parents=True, exist_ok=True)
N06 = Path(__file__).resolve().parents[1] / "phase11_results" / "ntnu_images" / "n06.png"
# 乾淨的環境：開發機的 OCR_* / LOW_MEM / CUDA_VISIBLE_DEVICES 等不能帶進去（模擬新電腦），只用 --env 指定的
env = {k: v for k, v in os.environ.items()
       if not re.match(r"^(OCR_|LOW_MEM|DECIDER_|VLM_|E5_MODE|HOST$|PORT$|SERVER_LOG|CUDA_VISIBLE|PYTHON|KMP_|PADDLE_|JOB_KEEP)", k)}
bat, methods, repeat, n06, port = [], "E1,E1b,E2,E3,E4", False, None, 8000
rest, i = sys.argv[4:], 0
while i < len(rest):
    a = rest[i]
    if a == "--env":
        k, v = rest[i + 1].split("=", 1)
        env[k] = v
        i += 2
        continue
    if a == "--methods":
        methods = rest[i + 1]
        i += 2
        continue
    if a == "--repeat":
        repeat = True
        i += 1
        continue
    if a == "--n06":
        n06 = rest[i + 1]
        i += 2
        continue
    if a == "port":
        port = int(rest[i + 1])
    bat.append(a)
    i += 1
if "nobrowser" not in bat:
    bat.append("nobrowser")
BASE = f"http://127.0.0.1:{port}"
R = {"tag": TAG, "bundle": str(B), "start_args": bat, "env": {k: env[k] for k in ("CUDA_VISIBLE_DEVICES", "LOW_MEM", "OCR_ACCEL") if k in env}}


def run_bat(name, args, timeout=900):
    log = LOG / f"{TAG}_{Path(name).stem}.log"
    cmdline = f'cmd.exe /s /c ""{B / name}" {" ".join(args)}"'
    t = time.time()
    with open(log, "wb") as fh:
        p = subprocess.run(cmdline, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, env=env, timeout=timeout)
    out = log.read_bytes().decode("utf-8", errors="replace")
    print(f"=== {name} {' '.join(args)}（結束碼 {p.returncode}，{time.time() - t:.1f} 秒）\n{out.rstrip()}\n", flush=True)
    return {"rc": p.returncode, "s": round(time.time() - t, 1)}


def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def health(base=BASE):
    try:
        return get(base + "/api/health", 3)
    except Exception:                                        # noqa: BLE001
        return None


def post_code(url):
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=b"{}", method="POST"), timeout=10) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception as e:                                   # noqa: BLE001
        return type(e).__name__


def listening(p):
    out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True, text=True, errors="replace").stdout
    return sorted({ln.split()[1] for ln in out.splitlines() if "LISTENING" in ln and ln.split()[1].endswith(f":{p}")})


def bundle_procs():
    r = []
    for p in psutil.process_iter(["pid", "exe", "cmdline"]):
        try:
            if p.info["exe"] and str(B).lower() in p.info["exe"].lower():
                r.append(f"{p.pid} {Path(p.info['exe']).name} {' '.join(p.info['cmdline'] or [])[-50:]}")
        except Exception:                                    # noqa: BLE001
            pass
    return r


def gpu_used_mb():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return int(out.split()[0])
    except Exception:                                        # noqa: BLE001
        return None


def multipart(fields, file=None):
    b = uuid.uuid4().hex
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items())
    if file is not None:
        body += (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{file.name}"\r\n'
                 f"Content-Type: image/png\r\n\r\n").encode() + file.read_bytes() + b"\r\n"
    return body + f"--{b}--\r\n".encode(), f"multipart/form-data; boundary={b}"


def job(base, what, m):
    fields = {"methods": m, "modules": "kb,ring,rec2,kie", "use_decider": str("E5" in m).lower(), "use_vlm": str("E6" in m).lower()}
    body, ct = multipart(fields, None if isinstance(what, str) else what)
    url = base + (f"/api/samples/{what}" if isinstance(what, str) else "/api/jobs")
    t0 = time.time()
    with urllib.request.urlopen(urllib.request.Request(url, data=body, headers={"Content-Type": ct}, method="POST"), timeout=60) as r:
        jid = json.loads(r.read().decode("utf-8"))["job_id"]
    last = None
    while True:
        j = get(f"{base}/api/jobs/{jid}", 30)
        if j.get("stage") != last:
            print(f"  {time.time() - t0:7.1f} s  {j.get('stage')}", flush=True)
            last = j.get("stage")
        if j["status"] in ("done", "error"):
            break
        time.sleep(1.0)
    s = (j.get("pages") or [{}])[0].get("summary", {})
    res = {"what": what if isinstance(what, str) else what.name, "methods": m, "status": j["status"], "error": j.get("error"),
           "elapsed_s": round(time.time() - t0, 1), "gt": s.get("gt"), "e5_changed": s.get("e5_changed"), "timing": s.get("timing")}
    print("  →", json.dumps({k: res[k] for k in ("status", "error", "elapsed_s", "gt", "e5_changed")}, ensure_ascii=False), flush=True)
    return res


R["gpu_mb_before"] = gpu_used_mb()
R["start"] = run_bat("start.bat", bat)
h = health()
R["health"] = {k: (h or {}).get(k) for k in ("device", "gpu", "accel", "low_mem", "ram_gb", "lan", "lan_urls", "engine", "decider", "vlm", "models")}
print("health：", json.dumps(R["health"], ensure_ascii=False, indent=1))
lan = ((h or {}).get("lan_urls") or [None])[0]
base_job = BASE
if lan:
    base_job = lan.rsplit("/demo", 1)[0]
    R["lan_health"] = health(base_job) is not None
    R["lan_admin_shutdown"] = post_code(base_job + "/api/admin/shutdown")        # 區網來的關閉請求：要 403
    print(f"區網 {base_job}：health {'OK' if R['lan_health'] else '失敗'}；從區網 IP 呼叫關閉 API → {R['lan_admin_shutdown']}")
R["jobs"] = [job(base_job, "po_047", methods)]
if repeat:
    R["jobs"].append(job(base_job, "po_047", "E1,E1b,E2,E3,E4"))
if n06:
    R["jobs"].append(job(base_job, N06, n06))
R["listen"] = {p: listening(p) for p in (port, 8001, 8002)}
print("監聽：", R["listen"])
R["gpu_mb_running"] = gpu_used_mb()
R["status"] = run_bat("status.bat", ["port", str(port)] if port != 8000 else [])
R["stop"] = run_bat("stop.bat", ["port", str(port)] if port != 8000 else [])
time.sleep(3)
R["after_stop"] = {"health": health() is not None, "listen": {p: listening(p) for p in (port, 8001, 8002)},
                   "bundle_procs": bundle_procs(), "gpu_mb": gpu_used_mb()}
print("stop 之後：", json.dumps(R["after_stop"], ensure_ascii=False))
(LOG / f"{TAG}.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
