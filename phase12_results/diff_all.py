"""兩次評分逐欄位比較（確定欄位 + 不確定欄位 u），列出退步與進步。python diff_all.py A.json B.json"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
load = lambda p: [r for r in json.loads(Path(p).read_text(encoding="utf-8"))["rows"] if "n" not in r["flags"]]
A, B = load(sys.argv[1]), load(sys.argv[2])
for title, cond in (("退步（A 對、B 錯）", lambda a, b: a["exact"] and not b["exact"]),
                    ("進步（A 錯、B 對）", lambda a, b: not a["exact"] and b["exact"])):
    rows = [(a, b) for a, b in zip(A, B) if cond(a, b)]
    print(f"== {title}：{len(rows)}")
    for a, b in rows:
        print(f"  {a['doc']} {a['src']}{'(u)' if a['flags'] else '   '} {a['k']:<20} GT={a['v']:<18} A={a['best'][:28]!r:<32} B={b['best'][:28]!r}")
