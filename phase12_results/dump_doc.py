"""印出一張單據每個欄位的 key / 型別 / 組 / E1 / 某方法的值與旗標。python dump_doc.py <run_dir> <doc> [method] [關鍵字...]"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
run, doc = Path(sys.argv[1]), sys.argv[2]
m = sys.argv[3] if len(sys.argv) > 3 else "E4"
kw = sys.argv[4:]
p = run / f"{doc}.json"
if not p.exists():
    p = run / f"{doc}.phase1.json"
pages = json.loads(p.read_text(encoding="utf-8"))
for pi, res in enumerate(pages):
    print(f"--- page {pi}  n_rows={res['summary']['n_rows']}  mode={res['summary'].get('layout_mode')}")
    for f in res["fields"]:
        if f["group"] == "vlm":
            continue
        v = f["values"].get(m)
        fl = ((f.get("flags") or {}).get(m) or {})
        fl = {k: x for k, x in fl.items() if x not in (None, False)}
        blob = f"{f['key']} {f.get('e1', '')} {v}"
        if kw and not any(k in blob for k in kw):
            continue
        nb = [t for t, _ in (f.get("tracks") or [{}])[0].get("nbest", [])][:3] if f.get("tracks") else []
        print(f"{f['key']:<16} {f['type']:<6} {f['group']:<7} E1={f.get('e1', '')[:26]!r:<30} {m}={v!r:<28} {fl} nb={nb}")
