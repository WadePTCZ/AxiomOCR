"""Phase 22 第二批測試集的評分（PROTOCOL2.md §9：跑之前寫定）。
python -I t2_eval.py
- P21：WEBAPP = phase21_results/frozen/p21_webapp；P22：phase22_results/frozen/p22_webapp（各自用自己的程式重算 schema）
- strict_eval.py（寬鬆 ＋ 嚴格）→ commons_test2/eval/strict_p21.json、strict_p22.json
- 成對：配對（嚴格）與核銷欄位（嚴格）的 McNemar 精確檢定（雙尾）；文件層級 bootstrap（10,000 次、種子 20261217）求 Δ 的 95% 區間
- 分層：每層的配對召回（嚴格）
輸出 commons_test2/eval/compare.json（含簡報用的句子）。"""
import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
T2 = HERE / "commons_test2"
OUT = T2 / "eval"
OUT.mkdir(exist_ok=True)
GT = T2 / "gt.json"
W = {"p21": PROJ / "phase21_results" / "frozen" / "p21_webapp", "p22": HERE / "frozen" / "p22_webapp"}
res = {}
for v, w in W.items():
    o = OUT / f"strict_{v}.json"
    env = dict(os.environ, WEBAPP=str(w), PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-I", str(HERE / "strict_eval.py"), f"test2_{v}", "--gt", str(GT), "--runs", str(T2 / "runs" / v),
                        "--out", str(o)], env=env, capture_output=True, text=True, encoding="utf-8")
    print(r.stdout.strip())
    res[v] = json.loads(o.read_text(encoding="utf-8"))
a, b = res["p21"]["items"], res["p22"]["items"]


def mc(kind):
    ks = [k for k in a if k in b and f"|{kind}|" in k]
    B = sum(a[k] and not b[k] for k in ks)
    C = sum(b[k] and not a[k] for k in ks)
    n = B + C
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(B, C) + 1)) / 2 ** n) if n else 1.0
    docs = defaultdict(lambda: [0, 0, 0])               # 文件 → [項數, P21 對, P22 對]
    for k in ks:
        d = docs[k.split("|")[0]]
        d[0] += 1; d[1] += a[k]; d[2] += b[k]
    ids = sorted(docs)
    tot = sum(docs[i][0] for i in ids)
    delta = (sum(docs[i][2] for i in ids) - sum(docs[i][1] for i in ids)) / max(1, tot)
    rng = random.Random(20261217)
    boot = []
    for _ in range(10000):
        smp = [ids[rng.randrange(len(ids))] for _ in ids]
        nn = sum(docs[i][0] for i in smp)
        boot.append((sum(docs[i][2] for i in smp) - sum(docs[i][1] for i in smp)) / max(1, nn))
    boot.sort()
    return {"n": len(ks), "base": sum(a[k] for k in ks), "new": sum(b[k] for k in ks), "broken": B, "fixed": C, "p": p,
            "delta": delta, "lo": boot[249], "hi": boot[9749]}


cmp_ = {"pair": mc("pair"), "field": mc("field")}
gt = json.loads(GT.read_text(encoding="utf-8"))["docs"]
strata = defaultdict(lambda: {"n": 0, "p21": 0, "p22": 0, "docs": 0})
for k in a:
    if "|pair|" not in k or k not in b:
        continue
    st = gt[k.split("|")[0]]["stratum"].split("_")[0]
    strata[st]["n"] += 1; strata[st]["p21"] += a[k]; strata[st]["p22"] += b[k]
for did, g in gt.items():
    strata[g["stratum"].split("_")[0]]["docs"] += 1
cmp_["strata"] = dict(strata)
pr, fr = cmp_["pair"], cmp_["field"]
r1, r2 = res["p21"], res["p22"]
sig = pr["p"] < 0.05 and pr["fixed"] > pr["broken"]
cmp_["verdict"] = "✓" if sig else ("✗（沒有顯著差別）" if pr["p"] >= 0.05 else "✗")
cmp_["bullets"] = [
    f"配對（嚴格）：{r1['pair_recall_strict'] * 100:.1f}% → {r2['pair_recall_strict'] * 100:.1f}%（+{pr['fixed']} / −{pr['broken']}，McNemar p = {pr['p']:.2g}；"
    f"Δ {pr['delta'] * 100:+.1f} 點，95% 區間 [{pr['lo'] * 100:+.1f}, {pr['hi'] * 100:+.1f}]）",
    f"精確率（嚴格）{r1['pair_precision_strict'] * 100:.1f}% → {r2['pair_precision_strict'] * 100:.1f}%；核銷欄位（嚴格）{r1['field_strict'] * 100:.1f}% → {r2['field_strict'] * 100:.1f}%"
    f"（+{fr['fixed']} / −{fr['broken']}，p = {fr['p']:.2g}）",
    "分層（嚴格配對）：" + "、".join(f"{s} {v['p21']}/{v['n']} → {v['p22']}/{v['n']}" for s, v in sorted(strata.items())),
    f"整份配對全對（嚴格）：{r1['docs_pairs_all_strict'] * 100:.0f}% → {r2['docs_pairs_all_strict'] * 100:.0f}%；寬鬆算法的配對 {r1['pair_recall_lenient'] * 100:.1f}% → {r2['pair_recall_lenient'] * 100:.1f}%"]
cmp_["conclusion"] = (f"沒看過的第二批 37 張（凍結、只跑一次）：配對（嚴格）{r1['pair_recall_strict'] * 100:.1f}% → {r2['pair_recall_strict'] * 100:.1f}%"
                      f"（p = {pr['p']:.2g}）、精確率 {r2['pair_precision_strict'] * 100:.1f}%、整份全對 {r2['docs_pairs_all_strict'] * 100:.0f}%"
                      f"；核銷欄位 {r2['field_strict'] * 100:.1f}%。" + ("Phase 22 的修正在未知單據上有顯著效果，" if sig else "Phase 22 的修正在未知單據上沒有顯著效果，")
                      + "但離「整份可以直接用」還很遠。")
(OUT / "compare.json").write_text(json.dumps(cmp_, ensure_ascii=False, indent=1), encoding="utf-8")
for x in cmp_["bullets"]:
    print(" -", x)
