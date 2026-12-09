"""對已存的結果（job JSON 或 result JSON）依使用者轉錄的 GT 計分。python score_inv3.py <gt.json> <result.json>"""
import json, sys
sys.stdout.reconfigure(encoding="utf-8")
gt = json.load(open(sys.argv[1], encoding="utf-8"))
res = json.load(open(sys.argv[2], encoding="utf-8"))
res = res["pages"][0] if "pages" in res else res
print({k: res["summary"].get(k) for k in ("n_fields", "n_rows", "header_found", "timing", "gt")})
by_key = {f["key"]: f for f in res["fields"]}
systems = [s for s in ("E1", "E1b", "E2", "E3", "E4", "E5") if any(f["canon"].get(s) is not None for f in res["fields"])]
digits = lambda x: "".join(ch for ch in (x or "") if ch.isdigit())
score = {s: 0 for s in systems}
for k, (ty, g) in gt["keyed"].items():
    f = by_key.get(k)
    if f is None:
        print(f"  {k:<10} 沒有這個欄位  GT={g}"); continue
    marks = []
    for s in systems:
        v = f["canon"].get(s)
        ok = v is not None and (v.replace(" ", "") == g if ty == "text" else digits(v) == digits(g))
        score[s] += ok; marks.append(f"{s}{'✓' if ok else '✗'}")
    gate = {s: ("自動" if x["accept"] else "人工") for s, x in f.get("gate", {}).items()}
    print(f"  {k:<10} GT={g:<14} {' '.join(marks)}  E5={f['values'].get('E5')}  閘門={gate}")
print("  正確數：", {s: f"{c}/{len(gt['keyed'])}" for s, c in score.items()})
print("  欄位順序：", " | ".join(f"{f['label']}={f['values'].get('E4')}" for f in res["fields"]))
