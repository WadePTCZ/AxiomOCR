"""Phase 35 ④：換上之後，用真的網頁伺服器跑幾份單據，和量測時的輸出比（固定欄位、品項要相同；配對印出差幾組、可靠度最多差多少）。
python -I check35.py <量測的夾> <份的編號，逗號分隔> [--port 8010] [--methods E1,E1b,E2,E3,E4]        只印統計，不印內容"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from home35 import PROJ, docs                             # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("ids"); ap.add_argument("--port", default="8010"); ap.add_argument("--methods", default="E1,E1b,E2,E3,E4"); a = ap.parse_args()
U = f"http://127.0.0.1:{a.port}"; out = Path(a.dir).resolve(); D = {k: f for k, _, _, f, _ in docs()}
get = lambda u: json.loads(urllib.request.urlopen(U + u, timeout=30).read())      # noqa: E731


def post(f):
    b = uuid.uuid4().hex; body = b"".join([f"--{b}\r\nContent-Disposition: form-data; name=\"methods\"\r\n\r\n{a.methods}\r\n--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"t{f.suffix}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode(), f.read_bytes(), f"\r\n--{b}--\r\n".encode()])
    return json.loads(urllib.request.urlopen(urllib.request.Request(U + "/api/jobs", body, {"Content-Type": f"multipart/form-data; boundary={b}"}), timeout=120).read())["job_id"]


env = {**os.environ, "OCR_DEVICE": "auto", "PADDLE_PDX_MODEL_SOURCE": "huggingface", "CUDA_VISIBLE_DEVICES": "-1", "PORT": a.port, "HOST": "127.0.0.1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "REVIEW_DATA": str(out / "review_test")}      # start.bat -Cpu 的設定；確認頁的資料放測試夾
srv = subprocess.Popen([str(PROJ / "webapp/.venv/Scripts/python.exe"), str(PROJ / "webapp/app.py")], cwd=PROJ / "webapp", env=env, stdout=open(out / "srv.log", "wb"), stderr=subprocess.STDOUT)
try:
    t = time.time()
    while True:
        try:
            if get("/api/health")["engine"].startswith("就緒"):
                break
        except OSError:
            pass
        assert srv.poll() is None and time.time() - t < 300, "伺服器沒有起來"; time.sleep(2)
    print(f"伺服器就緒 {time.time() - t:.0f} 秒", flush=True); bad = 0
    for k in a.ids.split(","):
        t = time.time(); j = post(D[k]); first = None; last = ""
        while True:
            r = get(f"/api/jobs/{j}")
            if first is None and r.get("pages"):
                first = time.time() - t
            if r["stage"] != last:
                last = r["stage"]; print(f"   {time.time() - t:5.0f} 秒 {last[:70]}", flush=True)
            if r["status"] in ("done", "error"):
                break
            time.sleep(1)
        assert r["status"] == "done", r.get("error"); (out / "web").mkdir(exist_ok=True); (out / "web" / f"{k}.json").write_text(json.dumps(r["pages"], ensure_ascii=False), encoding="utf-8")
        m = json.loads((out / "new" / f"{k}.json").read_text(encoding="utf-8"))["pages"]; assert len(m) == len(r["pages"]), "頁數不同"
        for n, (x, y) in enumerate(zip(m, r["pages"])):
            p = lambda s: {(q["key"], str(q["value"]), q["how"]): q["score"] if q["how"] == "kv33" else 0 for q in s["pairs"]}      # noqa: E731
            s = [x["schema"]["slots"] == y["schema"]["slots"], x["schema"]["items"] == y["schema"]["items"]]; bad += not all(s); A, B = p(x["schema"]), p(y["schema"]); lost, more = [round(A[q], 2) for q in A if q not in B], [round(B[q], 2) for q in B if q not in A]
            print(f"{k} 第 {n + 1} 頁：固定欄位{'相同' if s[0] else '不同'}、品項{'相同' if s[1] else '不同'}；配對 {len(A)} → {len(B)} 組，少了的可靠度 {lost}、多出的 {more}，共同的可靠度最多差 {max([abs(A[q] - B[q]) for q in A if q in B], default=0):.3f}　{y['summary'].get('kv33_error', '')}", flush=True)
        print(f"{k}：第一次看到結果 {first:.0f} 秒、全部完成 {time.time() - t:.0f} 秒", flush=True)
    print("固定欄位與品項全部相同" if not bad else f"有 {bad} 頁的固定欄位或品項不同")
finally:
    try:
        urllib.request.urlopen(urllib.request.Request(U + "/api/admin/shutdown", b"", method="POST"), timeout=10).read(); srv.wait(30)
    except Exception:                                     # noqa: BLE001
        srv.kill()
