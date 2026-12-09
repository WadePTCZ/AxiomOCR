"""mem_sampler.ps1 的 CSV → 每個程序的記憶體高峰、所有 python 程序合計的高峰與時間線摘要。python mem_report.py <csv>"""
import csv
import sys
from collections import defaultdict

sys.stdout.reconfigure(encoding="utf-8")
rows = list(csv.DictReader(open(sys.argv[1], encoding="ascii", errors="replace")))
peak, name, tot = defaultdict(int), {}, {}
for r in rows:
    pid, mb = r["pid"], int(r["mb"])
    peak[pid] = max(peak[pid], mb)
    name[pid] = r["cmd"][-60:]
    tot[float(r["t"])] = int(r["total_mb"])
for pid in sorted(peak, key=lambda p: -peak[p]):
    print(f"PID {pid:>6}  高峰 {peak[pid] / 1024:5.2f} GB  {name[pid]}")
ts = sorted(tot)
print(f"所有 python 程序合計的高峰：{max(tot.values()) / 1024:.2f} GB（取樣 {len(ts)} 次，{ts[0]:.0f}–{ts[-1]:.0f} 秒）")
step = max(1, len(ts) // 25)
print("時間線（秒：合計 GB）：" + "  ".join(f"{t:.0f}:{tot[t] / 1024:.1f}" for t in ts[::step]))
