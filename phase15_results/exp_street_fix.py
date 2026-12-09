"""[Phase 15] K9 街道表（knowledge.fix_street）對環狀章地址讀值的效果：合成 60 個章的下弧讀值套用前 / 後的完整正確率；
另外對 NTNU n06 的讀值與 NTNU GT 的地址（真值不應被改）檢查。
python exp_street_fix.py <webapp_dir> <ring_stamp.json> <gt_ntnu.json> <out.json>"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, sys.argv[1])
import knowledge as K
from exp_ring_stamp import score

d = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
rows, changed = d["rows"], []
before = after = 0
for r in rows:
    b = r["ring_bottom"]
    fx = K.fix_street(b)
    a = fx[0] if fx else b
    sb, sa = score(r["addr"], b)["exact"], score(r["addr"], a)["exact"]
    before += sb; after += sa
    if fx:
        changed.append({"i": r["i"], "gt": r["addr"], "read": b, "fixed": a, "before": sb, "after": sa})
n06 = [x["bottom"] for x in d["summary"].get("ntnu_n06", [])]
n06_fix = [K.fix_street(x) for x in n06]
gt = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
gt_addr = [f["v"] for doc in gt["docs"].values() for f in doc["fields"] if "addr" in f["k"]]
gt_changed = [(a, K.fix_street(a)) for a in gt_addr if K.fix_street(a)]
out = {"n": len(rows), "addr_exact_before": before / len(rows), "addr_exact_after": after / len(rows),
       "n_changed": len(changed), "changed": changed, "ntnu_n06": [{"read": a, "fix": f} for a, f in zip(n06, n06_fix)],
       "gt_addresses": len(gt_addr), "gt_wrongly_changed": gt_changed}
Path(sys.argv[4]).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "changed"}, ensure_ascii=False, indent=1))
for c in changed:
    print(c)
