"""事後分析（測試集評分之後）：放大有沒有觸發、字高、key 容錯 / 勾選框有沒有作用、配對錯誤的類型。"""
import json, sys, re
from statistics import median
from collections import Counter, defaultdict
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
P = Path(sys.argv[1])
E = json.loads((P / "eval_test.json").read_text(encoding="utf-8"))
GT = json.loads((P / "commons_test" / "gt.json").read_text(encoding="utf-8"))["docs"]
out = {}
# (a) upscale + text height + checkbox + key_fuzzy signals
rows = []
for f in sorted((P / "test_runs" / "p21").glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    for pg in d["pages"]:
        hs = [ln["box"][3] - ln["box"][1] for ln in pg.get("lines") or [] if ln.get("box")]
        cb = pg.get("checkboxes") or []
        rows.append({"doc": f.stem, "w": pg.get("width"), "h": pg.get("height"), "upscale": pg.get("upscale"),
                     "med_h": round(median(hs), 1) if hs else None, "n_lines": len(hs),
                     "cb_groups": len(cb) if isinstance(cb, list) else cb,
                     "how": Counter(p.get("how") for p in (pg.get("schema") or {}).get("pairs") or []),
                     "sec": d.get("sec")})
print("pages", len(rows), "upscaled", sum(1 for r in rows if r["upscale"]))
for s in ("s1", "s2", "s3", "s4"):
    rr = [r for r in rows if r["doc"].startswith(s)]
    print(s, "widths", sorted(r["w"] for r in rr), "med_h", sorted(r["med_h"] for r in rr if r["med_h"]))
print("checkbox groups per page", [(r["doc"], r["cb_groups"]) for r in rows if r["cb_groups"]])
print("pair how counts", sum((r["how"] for r in rows), Counter()))
# (b) which items differ P20 vs P21
A, B = E["test_p20"]["items"], E["test_p21"]["items"]
print("changed items", [(k, A[k], B[k]) for k in A if A[k] != B[k]])
# (c) pair error types for P21: key not found vs found but wrong value; per stratum
pd = E["test_p21"]["per_doc"]
agg = defaultdict(lambda: Counter())
for did, r in pd.items():
    s = did[:2] if did[:2] in ("s1", "s2", "s3", "s4") else GT[did].get("stratum", "?")
    st = GT[did].get("stratum") or s
    for k in ("pairs", "pair_ok", "pair_key", "pair_read", "fields", "field_ok", "field_read"):
        agg[st][k] += r.get(k, 0)
for st, c in sorted(agg.items()):
    print(st, dict(c))
print("dev TW15 (tw15_cb) for comparison:")
dev = json.loads((P / "eval_tw21.json").read_text(encoding="utf-8")).get("tw15_cb", {})
print({k: dev.get(k) for k in ("pairs", "pair_ok", "pair_key_found", "pair_value_readable", "fields", "field_ok", "field_readable")})
print({k: E["test_p21"].get(k) for k in ("pairs", "pair_ok", "pair_key_found", "pair_value_readable", "fields", "field_ok", "field_readable")})
json.dump({"pages": [{**r, "how": dict(r["how"])} for r in rows]}, open(Path(sys.argv[2]), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
