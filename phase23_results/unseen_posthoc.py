"""Phase 23 未見測試的事後分析（評分之後才寫的分析，不改結果）。
python -I unseen_posthoc.py xfund_ja xfund_fr xfund_it xfund_pt [b3]
- 每個集合：P23 把幾份切成好幾頁（一圖多張切分）、切了的與沒切的文件各自的配對（嚴格）改好 / 改壞
  → 看 Phase 23 的差異是不是來自切分（表單裡重複的區塊被當成好幾份單據）。"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
U = HERE / "unseen"
out = {}
for name in sys.argv[1:]:
    a = json.loads((U / "eval" / f"strict_{name}_p22.json").read_text(encoding="utf-8"))["items"]
    b = json.loads((U / "eval" / f"strict_{name}_p23.json").read_text(encoding="utf-8"))["items"]
    split = {}
    for f in (U / "runs" / f"{name}_p23").glob("*.json"):
        split[f.stem] = len(json.loads(f.read_text(encoding="utf-8"))["pages"])
    grp = defaultdict(lambda: {"docs": set(), "n": 0, "fixed": 0, "broken": 0, "p22": 0, "p23": 0})
    for k in a:
        if "|pair|" not in k or k not in b:
            continue
        doc = k.split("|")[0]
        g = grp["切成好幾份" if split.get(doc, 1) > 1 else "沒切"]
        g["docs"].add(doc); g["n"] += 1; g["p22"] += a[k]; g["p23"] += b[k]
        g["fixed"] += (not a[k]) and b[k]; g["broken"] += a[k] and (not b[k])
    res = {k: {**v, "docs": len(v["docs"])} for k, v in grp.items()}
    out[name] = res
    for k, v in res.items():
        print(f"{name} {k}：{v['docs']} 份、{v['n']} 組；P22 {v['p22']} → P23 {v['p23']}（+{v['fixed']} / −{v['broken']}）")
(U / "eval" / "posthoc.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
