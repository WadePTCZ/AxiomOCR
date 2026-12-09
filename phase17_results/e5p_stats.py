"""E5p（知識層優先的決策模型）的行為統計：每個資料集問了幾個欄位、換了幾個、不換的理由。
python e5p_stats.py <runs_dir> → phase17_results/e5p_stats.json"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
runs = Path(sys.argv[1])
out = {}
for ds in sorted(p.name for p in runs.iterdir() if p.is_dir()):
    asked, changed, docs, reasons, why_ok = 0, 0, 0, Counter(), Counter()
    classic, flips, flips_acc = 0, 0, 0
    for p in sorted((runs / ds).glob("*.e5p.json")):
        docs += 1
        ov = json.loads(p.read_text(encoding="utf-8"))
        for pg in ov["log"]:
            for x in pg:
                asked += 1
                am = lambda v: max(range(len(v)), key=lambda i: v[i])
                if len(x["probs"]) > 1 and am(x["probs"]) != am(x["first"]):     # 只看第一種排列會選不同答案（選項順序偏差）
                    flips += 1; flips_acc += int(x["accepted"])
                if x["accepted"]:
                    changed += 1; why_ok[x.get("why", "")] += 1
                else:
                    w = x.get("why") or "選了目前的值"
                    w = re.sub(r"[\d.]+", "#", w.split("（")[0]) if w.startswith("不換") else w
                    reasons[w] += 1
        d = json.loads(p.with_name(p.name.replace(".e5p.json", ".json")).read_text(encoding="utf-8"))
        classic += sum(f["values"].get("E4") != f["values"].get("E5") for pg in d["pages"] for f in pg["fields"])
    out[ds] = {"docs": docs, "asked": asked, "changed": changed, "classic_changed": classic, "order_flips": flips, "order_flips_accepted": flips_acc,
               "accept_why": dict(why_ok), "reject_why": dict(reasons.most_common(8))}
    print(f"{ds}: {docs} 份；問 {asked}、換 {changed}（Phase 11 版改了 {classic}）；換的理由 {dict(why_ok)}；不換 {dict(reasons.most_common(5))}")
(Path(__file__).resolve().parent / "e5p_stats.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
