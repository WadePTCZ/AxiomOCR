"""網頁 API 實測（部署包 / Docker）：上傳一張單據、指定方法，輪詢到完成，印出時間、計畫、各方法的欄位數與日誌。
python api_job_test.py <url，例 http://127.0.0.1:8000> <影像> <methods，例 E1,E1b,E2,E3,E4,E5,E6> [out.json]
不需要任何專案程式（只用標準函式庫），在本機或容器外都能跑。"""
import json
import mimetypes
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
url, img, methods = sys.argv[1].rstrip("/"), Path(sys.argv[2]), sys.argv[3]
out = Path(sys.argv[4]) if len(sys.argv) > 4 else None


def get(path, timeout=10):
    with urllib.request.urlopen(url + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


b = uuid.uuid4().hex
fields = {"methods": methods, "modules": "kb,ring,rec2,kie", "use_decider": str("E5" in methods).lower(), "use_vlm": str("E6" in methods).lower()}
body = b"".join(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8") for k, v in fields.items())
body += (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{img.name}\"\r\n"
         f"Content-Type: {mimetypes.guess_type(img.name)[0] or 'application/octet-stream'}\r\n\r\n").encode("utf-8") + img.read_bytes() + f"\r\n--{b}--\r\n".encode()
req = urllib.request.Request(url + "/api/jobs", data=body, headers={"Content-Type": f"multipart/form-data; boundary={b}"}, method="POST")
t0 = time.time()
with urllib.request.urlopen(req, timeout=60) as r:
    jid = json.loads(r.read().decode("utf-8"))["job_id"]
h0 = get("/api/health")
print(f"job {jid}；health：device={h0.get('device')} 決策模型={h0.get('decider')} OCRia-1={h0.get('vlm')}")
last = None
while True:
    j = get(f"/api/jobs/{jid}", timeout=30)
    if j.get("stage") != last:
        print(f"  {time.time() - t0:6.1f} s  {j.get('stage')}", flush=True)
        last = j.get("stage")
    if j["status"] in ("done", "error"):
        break
    time.sleep(1.0)
el = time.time() - t0
pages = j.get("pages") or []
summ = {"status": j["status"], "error": j.get("error"), "elapsed_s": round(el, 1), "plan": j.get("plan"), "pages": len(pages)}
if pages:
    s = pages[0]["summary"]
    summ.update(timing=s.get("timing"), e5_mode=s.get("e5_mode"), e5_changed=s.get("e5_changed"), use_vlm=s.get("use_vlm"),
                n_fields={m: sum(1 for f in pages[0]["fields"] if (f.get("values") or {}).get(m)) for m in ("E1", "E4", "E5", "E6")})
print(json.dumps(summ, ensure_ascii=False, indent=1))
h1 = get("/api/health")
print(f"完成後 health：決策模型={h1.get('decider')} OCRia-1={h1.get('vlm')}")
if out:
    out.write_text(json.dumps({"summary": summ, "health_before": h0, "health_after": h1, "log": j.get("log")}, ensure_ascii=False, indent=1), encoding="utf-8")
