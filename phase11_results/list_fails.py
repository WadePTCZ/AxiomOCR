"""列出某系統沒對到的確定欄位（含最接近的輸出與字元準確率）。python list_fails.py score.json"""
import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["rows"]
for r in rows:
    if not r["flags"] and not r["exact"]:
        print(f"{r['doc']} {r['src']} {r['k']:<20} char {r['char']:.2f}  GT={r['v']:<20} best={r['best'][:40]!r}")
