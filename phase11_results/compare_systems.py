"""比較多個系統的逐欄位結果（score_ntnu.py 的 detail JSON）：各自 exact、兩兩聯集（融合的上限）、全部都錯的欄位。
python compare_systems.py name1=score1.json name2=score2.json ..."""
import json, sys
from itertools import combinations
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")

sysm = {}
for a in sys.argv[1:]:
    name, p = a.split("=", 1)
    rows = json.loads(Path(p).read_text(encoding="utf-8"))["rows"]
    sysm[name] = [r for r in rows if not r["flags"]]
names = list(sysm)
n = len(sysm[names[0]])
ex = {k: [r["exact"] for r in v] for k, v in sysm.items()}
for k in names:
    print(f"{k:<18} exact {sum(ex[k]) / n:.1%}")
for a, b in combinations(names, 2):
    u = sum(x or y for x, y in zip(ex[a], ex[b]))
    print(f"聯集 {a} ∪ {b}: {u / n:.1%}")
if len(names) > 2:
    print(f"全部聯集: {sum(any(ex[k][i] for k in names) for i in range(n)) / n:.1%}")
print("\n全部都錯的欄位：")
base = sysm[names[0]]
for i in range(n):
    if not any(ex[k][i] for k in names):
        r = base[i]
        print(f"  {r['doc']} {r['k']:<20} GT={r['v']:<22} " + " | ".join(f"{k}: {sysm[k][i]['best'][:28]!r}" for k in names))
