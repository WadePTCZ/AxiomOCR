"""網頁 API 端到端測試：上傳影像 → 等完成 → 印出耗時、固定欄位文字。python api_test.py <影像> [use_vlm 0|1] [port]"""
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
img, use_vlm = Path(sys.argv[1]), (sys.argv[2] if len(sys.argv) > 2 else "1") == "1"
base = f"http://127.0.0.1:{sys.argv[3] if len(sys.argv) > 3 else 8000}"
h = json.loads(urllib.request.urlopen(base + "/api/health", timeout=5).read().decode("utf-8"))
print("health:", h)
bd = uuid.uuid4().hex
body = b"".join([
    f"--{bd}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{img.name}\"\r\nContent-Type: image/png\r\n\r\n".encode(),
    img.read_bytes(), b"\r\n",
    f"--{bd}\r\nContent-Disposition: form-data; name=\"use_decider\"\r\n\r\nfalse\r\n".encode(),
    f"--{bd}\r\nContent-Disposition: form-data; name=\"use_vlm\"\r\n\r\n{'true' if use_vlm else 'false'}\r\n".encode(),
    f"--{bd}--\r\n".encode()])
t0 = time.time()
req = urllib.request.Request(base + "/api/jobs", data=body, headers={"Content-Type": f"multipart/form-data; boundary={bd}"})
jid = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8"))["job_id"]
while True:
    j = json.loads(urllib.request.urlopen(f"{base}/api/jobs/{jid}", timeout=30).read().decode("utf-8"))
    if j["status"] in ("done", "error"):
        break
    time.sleep(0.5)
print("status:", j["status"], "| 伺服器耗時:", j.get("elapsed"), "s | 用戶端:", round(time.time() - t0, 1), "s")
if j["status"] == "error":
    print(j.get("error"))
for p in j.get("pages", []):
    print("timing:", p["summary"]["timing"])
    print(p["schema"]["text"])
