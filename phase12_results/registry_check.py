"""查師大 10 張單據上的統編是否在財政部「全國營業（稅籍）登記資料集」（BGMOPEN1.csv，政府資料開放授權）裡。
python -I registry_check.py <BGMOPEN1.csv> <gt_ntnu.json>"""
import csv
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
gt = json.load(open(sys.argv[2], encoding="utf-8"))
want = {}
for did, d in gt["docs"].items():
    fs = {f["k"]: f["v"] for f in d["fields"]}
    for f in d["fields"]:
        if "tax_id" in f["k"]:
            name = fs.get("seller") if "seller" in f["k"] else fs.get("buyer")
            addr = fs.get("seller_addr") if "seller" in f["k"] else None
            want.setdefault(f["v"], []).append((did, f["k"], name, addr))
found = {}
n = 0
with open(sys.argv[1], encoding="utf-8", newline="") as fh:
    for row in csv.DictReader(fh):
        n += 1
        if row["統一編號"] in want:
            found[row["統一編號"]] = row
print(f"rows {n:,}")
for tid, uses in want.items():
    r = found.get(tid)
    print(f"{tid}  GT: {uses[0][2]!r} / {uses[0][3]!r}  ({', '.join(u[0] + ':' + u[1] for u in uses)})")
    print(f"          registry: {(r['營業人名稱'], r['營業地址'], r['設立日期'], r['組織別名稱']) if r else 'NOT FOUND'}")
