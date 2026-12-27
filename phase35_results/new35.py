"""Phase 35 ②：新系統（webapp/kv33.py）跑同一批頁面影像（一批 8 頁，和確認頁相同）→ <夾>/kv33/<頁>.json；再組成「換過配對清單」的頁面 → <夾>/new/<份>.json
python -I new35.py <home35.py 的輸出夾>"""
import copy
import json
import shutil
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "webapp"))
import kv33                                               # noqa: E402

out = Path(sys.argv[1]).resolve(); (out / "kv33").mkdir(exist_ok=True); (out / "new").mkdir(exist_ok=True)
if x := kv33.missing():
    sys.exit(x)
todo = [f for f in sorted((out / "img").glob("*.png")) if not (out / "kv33" / f"{f.stem}.json").exists()]
for b in range(0, len(todo), 8):
    B = todo[b:b + 8]; t0 = time.time(); w = out / "work"; shutil.rmtree(w, ignore_errors=True)
    R = kv33.run([{"id": f.stem, "image": f.as_posix(), "pdf": True} for f in B], w, lambda m: print(f"  {time.time() - t0:5.0f} 秒 {m}", flush=True))      # pdf = 不要再切
    for f in B:
        (out / "kv33" / f"{f.stem}.json").write_text(json.dumps(R[f.stem], ensure_ascii=False), encoding="utf-8")
    print(f"{b + len(B)}/{len(todo)} 頁：{time.time() - t0:.0f} 秒", flush=True)
from schema import extract_schema                         # noqa: E402
for f in sorted((out / "old").glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    for k, res in enumerate(d["pages"]):
        old = copy.deepcopy(res["schema"]); x = json.loads((out / "kv33" / f"{f.stem}p{k}.json").read_text(encoding="utf-8")); res["kv33"] = x["pairs"]; res["kv33_lines"] = [{"text": ln["text"]} for ln in x["page"]["lines"]]; res["schema"] = sc = json.loads(json.dumps(extract_schema(res, "E4"), default=str))
        assert sc["slots"] == old["slots"] and sc["items"] == old["items"], ("固定欄位或品項變了", f.stem, k)
    (out / "new" / f.name).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
print("完成", len(list((out / "new").glob("*.json"))), "份；固定欄位與品項逐字相同")
