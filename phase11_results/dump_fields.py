"""印出某張單據的欄位（key / 型別 / 組 / ROI / 直書 / E4 / E6 / VLM 讀值與決定）。python dump_fields.py <e6_dir> <doc> [關鍵字...]"""
import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
pages = json.loads((Path(sys.argv[1]) / f"{sys.argv[2]}.json").read_text(encoding="utf-8"))
kw = sys.argv[3:]
for res in pages:
    for f in res["fields"]:
        v = f["values"]
        blob = f"{f['key']} {v.get('E4')} {v.get('E6')} {(f.get('vlm') or {}).get('text')}"
        if kw and not any(k in blob for k in kw):
            continue
        vl = f.get("vlm") or {}
        print(f"{f['id']:>3} {f['key']:<14} {f['type']:<6} {f['group']:<7} roi={f['roi']} vert={f.get('vertical')} "
              f"E4={v.get('E4')!r} E6={v.get('E6')!r} | vlm={vl.get('text')!r} ({vl.get('conf')}, {vl.get('why')}) "
              f"conf={ {k: c for k, c in (f.get('conf') or {}).items() if k in ('E4', 'E6')} }")
