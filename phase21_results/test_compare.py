"""Phase 21 測試集（Commons 台灣單據 40 張）：Phase 20 版 vs Phase 21 版的成對比較（評分前寫定，eval_tw21.py 的逐項結果）。
python -I test_compare.py <eval_test.json> <Phase 20 標籤> <Phase 21 標籤> <GT.json> [輸出.json]
- 每一項（GT 的一組配對 / 一個核銷欄位）兩版各一個對錯 → McNemar 精確檢定（雙尾）：b = 20 對 21 錯、c = 20 錯 21 對，
  p = min(1, 2·Σ_{i ≤ min(b,c)} C(b+c, i) / 2^{b+c})。
- 文件層級 bootstrap（同一張單據的項目不獨立 → 以單據為單位重抽 10,000 次，種子 20261209）：
  Δ = (Σ 21 對 − Σ 20 對) / Σ 項數，取 2.5 / 97.5 百分位數當 95% 信賴區間。
- 分層（S1 電子發票、S2 統一發票、S3 收據、S4 車票）各自的正確率。"""
import json
import random
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
R = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
T0, T1 = sys.argv[2], sys.argv[3]
GT = json.loads(Path(sys.argv[4]).read_text(encoding="utf-8"))["docs"]
OUT = Path(sys.argv[5]) if len(sys.argv) > 5 else None
A, B = R[T0]["items"], R[T1]["items"]


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


rep = {}
for kind in ("pair", "field"):
    keys = sorted(k for k in set(A) & set(B) if k.split("|")[1] == kind)
    b = sum(A[k] and not B[k] for k in keys)
    c = sum(B[k] and not A[k] for k in keys)
    per = defaultdict(lambda: [0, 0, 0])                 # 單據 → [項數, 20 對, 21 對]
    for k in keys:
        d = k.split("|")[0]
        per[d][0] += 1; per[d][1] += A[k]; per[d][2] += B[k]
    docs = sorted(per)
    rng = random.Random(20261209)
    deltas = []
    for _ in range(10000):
        s = [per[docs[rng.randrange(len(docs))]] for _ in docs]
        n = sum(x[0] for x in s)
        deltas.append((sum(x[2] for x in s) - sum(x[1] for x in s)) / n if n else 0.0)
    deltas.sort()
    strata = defaultdict(lambda: [0, 0, 0])
    for d, x in per.items():
        st = (GT.get(d) or {}).get("stratum", "?")
        for i in range(3):
            strata[st][i] += x[i]
    n = len(keys)
    rep[kind] = {"n": n, "ok_p20": sum(A[k] for k in keys), "ok_p21": sum(B[k] for k in keys), "worse": b, "better": c,
                 "p_mcnemar": mcnemar(b, c), "delta": (sum(B[k] for k in keys) - sum(A[k] for k in keys)) / max(1, n),
                 "ci95": [deltas[249], deltas[9749]], "docs": len(docs),
                 "strata": {s: {"n": v[0], "ok_p20": v[1], "ok_p21": v[2]} for s, v in sorted(strata.items())},
                 "changed": [[k, B[k]] for k in keys if A[k] != B[k]]}
    r = rep[kind]
    print(f"{'配對' if kind == 'pair' else '核銷欄位'}：{r['docs']} 份、{n} 項  Phase 20 {r['ok_p20']}（{r['ok_p20'] / max(1, n):.1%}）→ "
          f"Phase 21 {r['ok_p21']}（{r['ok_p21'] / max(1, n):.1%}）；變好 {c} / 變壞 {b}，McNemar p = {r['p_mcnemar']:.3g}；"
          f"Δ = {r['delta'] * 100:+.1f} 個百分點（文件 bootstrap 95% CI {r['ci95'][0] * 100:+.1f} ～ {r['ci95'][1] * 100:+.1f}）")
    for s, v in r["strata"].items():
        print(f"    {s}: {v['ok_p20']} → {v['ok_p21']} / {v['n']}")
if OUT:
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
