"""兩次評分（score_ntnu.py 的 detail JSON）逐欄位比較：A 對 B 錯（退步）、A 錯 B 對（進步）、兩者都錯。
python diff_runs.py A.json B.json"""
import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
A = [r for r in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["rows"] if not r["flags"]]
B = [r for r in json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["rows"] if not r["flags"]]
for title, cond in (("退步（A 對、B 錯）", lambda a, b: a["exact"] and not b["exact"]),
                    ("進步（A 錯、B 對）", lambda a, b: not a["exact"] and b["exact"]),
                    ("都錯", lambda a, b: not a["exact"] and not b["exact"])):
    rows = [(a, b) for a, b in zip(A, B) if cond(a, b)]
    print(f"== {title}：{len(rows)}")
    for a, b in rows:
        print(f"  {a['doc']} {a['src']} {a['k']:<20} GT={a['v']:<18} A={a['best'][:30]!r:<34} B={b['best'][:30]!r}")
