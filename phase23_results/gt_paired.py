"""Phase 23：兩次執行在使用者 GT 上的成對比較（gt_eval.py --out 的 per_field）。
python -I gt_paired.py <A.json> <B.json> [--list]
每個指標（kv 欄位的配對對 寬鬆 / 嚴格、讀得到；全部非推論值的字元召回）：
  b = A 錯 B 對（進步）、c = A 對 B 錯（退步）；McNemar 精確檢定 p = min(1, 2 · Σ_{i ≤ min(b,c)} C(b+c, i) / 2^(b+c))；
  Δ 的 95% 信賴區間 = 以「文件」為單位重抽 10,000 次（同一份文件的欄位彼此相關），種子 20261217。"""
import argparse
import json
import random
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--list", action="store_true")
ap.add_argument("--json", help="結果另存成 JSON（簡報用）")
A = ap.parse_args()


def load(p):
    return {(f["doc"], f["i"]): f for f in json.loads(Path(p).read_text(encoding="utf-8"))["per_field"]}


fa, fb = load(A.a), load(A.b)
da = json.loads(Path(A.a).read_text(encoding="utf-8"))["per_doc"]
db = json.loads(Path(A.b).read_text(encoding="utf-8"))["per_doc"]
keys = sorted(set(fa) & set(fb))
if len(keys) != len(fa) or len(keys) != len(fb):
    print(f"警告：兩邊的欄位不同（A {len(fa)}、B {len(fb)}、共同 {len(keys)}）")


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def boot(per_doc, n_boot=10000, seed=20261217):
    """per_doc：{doc: (Σ差, 欄位數)} → Δ（平均每欄）的 2.5% / 97.5% 分位。"""
    rng = random.Random(seed)
    docs = list(per_doc)
    vals = []
    for _ in range(n_boot):
        s = n = 0
        for _ in docs:
            d, m = per_doc[rng.choice(docs)]
            s += d
            n += m
        vals.append(s / max(1, n))
    vals.sort()
    return vals[int(0.025 * n_boot)], vals[int(0.975 * n_boot) - 1]


OUTJ = {}


def report(name, sel, get, tag=None):
    ks = [k for k in keys if sel(fa[k])]
    a = [bool(get(fa[k])) for k in ks]
    b = [bool(get(fb[k])) for k in ks]
    up = sum((not x) and y for x, y in zip(a, b))
    dn = sum(x and (not y) for x, y in zip(a, b))
    per_doc = defaultdict(lambda: [0, 0])
    for k, x, y in zip(ks, a, b):
        per_doc[k[0]][0] += int(y) - int(x)
        per_doc[k[0]][1] += 1
    lo, hi = boot({d: tuple(v) for d, v in per_doc.items()})
    n = max(1, len(ks))
    print(f"{name}：{sum(a) / n:.1%} → {sum(b) / n:.1%}（{len(ks)} 個；+{up} / −{dn}，McNemar p = {mcnemar(up, dn):.3g}；"
          f"Δ {100 * (sum(b) - sum(a)) / n:+.1f} 點 [{100 * lo:+.1f}, {100 * hi:+.1f}]）")
    if tag:
        OUTJ[tag] = {"n": len(ks), "a": sum(a) / n, "b": sum(b) / n, "fixed": up, "broken": dn, "p": mcnemar(up, dn),
                     "delta": (sum(b) - sum(a)) / n, "lo": lo, "hi": hi}
    if A.list:
        for k, x, y in zip(ks, a, b):
            if x != y:
                f = fa[k]
                print(f"    {'+' if y else '−'} {k[0]} | {f['path']}")


kv = lambda f: f["kind"] == "kv"                       # noqa: E731
report("key → value 對（寬鬆）", kv, lambda f: f.get("ok"), "kv")
report("key → value 對（嚴格）", kv, lambda f: f.get("ok_s"), "kv_s")
report("值被抽成某個欄位（不管 key）", kv, lambda f: f.get("any"), "any")
report("讀得到（kv）", kv, lambda f: f.get("read"), "read_kv")
report("讀得到（全部非推論值）", lambda f: True, lambda f: f.get("read"), "read")
cs = [k for k in keys if fa[k].get("cr") is not None and fb[k].get("cr") is not None]
per_doc = defaultdict(lambda: [0.0, 0])
for k in cs:
    per_doc[k[0]][0] += fb[k]["cr"] - fa[k]["cr"]
    per_doc[k[0]][1] += 1
lo, hi = boot({d: tuple(v) for d, v in per_doc.items()})
ma = sum(fa[k]["cr"] for k in cs) / max(1, len(cs))
mb = sum(fb[k]["cr"] for k in cs) / max(1, len(cs))
print(f"字元召回：{ma:.2%} → {mb:.2%}（{len(cs)} 個值；Δ {100 * (mb - ma):+.2f} 點 [{100 * lo:+.2f}, {100 * hi:+.2f}]）")
# 配對精確率（兩邊的配對集合不同 → 不做 McNemar；Δ 以文件為單位重抽）
docs = sorted(set(da) & set(db))
pa = sum(da[d].get("pp_ok", 0) for d in docs) / max(1, sum(da[d].get("pp_n", 0) for d in docs))
pb = sum(db[d].get("pp_ok", 0) for d in docs) / max(1, sum(db[d].get("pp_n", 0) for d in docs))
rng = random.Random(20261217)
vals = []
for _ in range(10000):
    smp = [rng.choice(docs) for _ in docs]
    a1 = sum(da[d].get("pp_ok", 0) for d in smp) / max(1, sum(da[d].get("pp_n", 0) for d in smp))
    b1 = sum(db[d].get("pp_ok", 0) for d in smp) / max(1, sum(db[d].get("pp_n", 0) for d in smp))
    vals.append(b1 - a1)
vals.sort()
print(f"配對精確率（下界）：{pa:.1%} → {pb:.1%}（A {sum(da[d].get('pp_n', 0) for d in docs)} 組、B {sum(db[d].get('pp_n', 0) for d in docs)} 組；"
      f"Δ {100 * (pb - pa):+.1f} 點 [{100 * vals[250]:+.1f}, {100 * vals[9749]:+.1f}]）")
if A.json:
    OUTJ["cr"] = {"a": ma, "b": mb, "lo": lo, "hi": hi}
    OUTJ["pp"] = {"a": pa, "b": pb, "lo": vals[250], "hi": vals[9749]}
    Path(A.json).write_text(json.dumps(OUTJ, ensure_ascii=False, indent=1), encoding="utf-8")
