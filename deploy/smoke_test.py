"""[Phase 44] 安裝好、網頁啟動之後的檢查：送一張合成範例（webapp/samples/po_131.png）跑 E1–E4，等配對完成，和開發機的配對（deploy/smoke_po_131.json）比。
python smoke_test.py [http://127.0.0.1:8000]         結束碼 0 = 配對系統有跑、而且九成以上的配對相同（不同的處理器，機率會差一點點，少數組可能不同）
python smoke_test.py --save <網頁 API 的結果.json>    （開發機用）做出 smoke_po_131.json"""
import json
import mimetypes
import sys
import time
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent; REF = HERE / "smoke_po_131.json"; IMG = HERE.parent / "webapp/samples/po_131.png"
get = lambda s: [(p["key"], p["value"]) for q in s["pages"] for p in q["kv33"] or []]      # noqa: E731


def call(url, data=None, head=None):
    return json.loads(urllib.request.urlopen(urllib.request.Request(url, data=data, headers=head or {}), timeout=120).read().decode("utf-8"))


def main(base="http://127.0.0.1:8000"):
    b = uuid.uuid4().hex; body = b"".join((f'--{b}\r\nContent-Disposition: form-data; name="methods"\r\n\r\nE1,E2,E3,E4\r\n'.encode(), f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{IMG.name}"\r\nContent-Type: {mimetypes.guess_type(IMG)[0]}\r\n\r\n'.encode(), IMG.read_bytes(), f"\r\n--{b}--\r\n".encode()))
    t, seen = time.time(), []; j = call(base + "/api/jobs", body, {"Content-Type": f"multipart/form-data; boundary={b}"})["job_id"]
    while True:
        s = call(f"{base}/api/jobs/{j}")
        if s.get("stage") and s["stage"] not in seen: seen.append(s["stage"]); print(f"{time.time() - t:6.0f} 秒 {s['stage']}", flush=True)
        if s["status"] in ("done", "error"): break
        time.sleep(2)
    if s["status"] == "error": print("失敗：", s.get("error")); return 1
    P, R = get(s), [tuple(x) for x in json.loads(REF.read_text(encoding="utf-8"))]; same = len([p for p in R if p in P]); err = [q["summary"].get("kv33_error") for q in s["pages"] if q["summary"].get("kv33_error")]
    print(f"配對 {len(P)} 組；開發機 {len(R)} 組，其中 {same} 組一字不差｜錯誤 {err or '沒有'}")
    for p in R: p in P or print("  少了", p)
    for p in P: p in R or print("  多了", p)
    return 0 if not err and same >= 0.9 * len(R) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["--save"]: REF.write_text(json.dumps(get(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))), ensure_ascii=False, indent=0) + "\n", encoding="utf-8", newline="\n"); print("存好", REF.name)
    else: sys.exit(main(*sys.argv[1:]))
