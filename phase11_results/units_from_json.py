"""從存好的結果 JSON（n01.json 或 n01.phase1.json）取某個方法的欄位值當 units。
python units_from_json.py <src_dir> <suffix（.json 或 .phase1.json）> <method> <out_dir>"""
import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
src, suf, m, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
for p in sorted(src.glob(f"n[0-9][0-9]{suf}")):
    d = p.name[:3]
    pages = json.loads(p.read_text(encoding="utf-8"))
    units = [f["values"][m] for r in pages for f in r["fields"] if f["values"].get(m)]
    (out / f"{d}.units.json").write_text(json.dumps(units, ensure_ascii=False, indent=0), encoding="utf-8")
