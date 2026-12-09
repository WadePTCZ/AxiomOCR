"""列出一份結果的固定欄位候選（除錯用）：python dump_cands.py <webapp_dir> <nXX.json> <系統> [關鍵字 regex]"""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
W = Path(sys.argv[1]); sys.path.insert(0, str(W))
from schema import collect, extract_schema   # noqa: E402

pages = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
S = sys.argv[3]
rx = re.compile(sys.argv[4]) if len(sys.argv) > 4 else None
for pi, res in enumerate(pages):
    print(f"=== page {pi}  {res['width']}x{res['height']}")
    for c in collect(res, S):
        if rx and not rx.search(c["n"] + " " + c["key"]):
            continue
        b = c["box"] or [0, 0, 0, 0]
        print(f"  {c['key']:<18} {c['group']:<6} {c['type']:<6} red={c['red']:.2f} kb={str(c['kb'] or ''):<14} y={b[1]:>5} x={b[0]:>5}  {c['text'][:60]}")
    sc = extract_schema(res, S)
    print(sc["text"])
