"""Phase 30R：發票樣本 P22 vs P23 的成對比較（PROTOCOL5 §4）。python -I paired_inv.py A.json B.json [系統名 E4full]
每一個 GT 值在兩個系統各一個對錯（KV）→ McNemar 精確檢定；Δ 的 95% 區間 = 以文件為單位重抽 10,000 次（種子 20261218）；新 10 份 / 重疊 9 份 / 全部 分開報。"""
import json
import random
import sys
from math import comb

sys.stdout.reconfigure(encoding="utf-8")
a = json.load(open(sys.argv[1], encoding="utf-8"))
b = json.load(open(sys.argv[2], encoding="utf-8"))
name = sys.argv[3] if len(sys.argv) > 3 else "E4full"
OVERLAP = {"三聯式發票收執聯", "二聯式發票收執聯", "墊子三聯式發票收執聯", "店章(有統編)", "店章(無統編)", "收銀機三聯式發票", "手寫收據", "車票證明", "郵局票品證明"}
out = {}
for grp, sel in (("全部 19", lambda d: True), ("新的 10", lambda d: d not in OVERLAP), ("重疊 9（Phase 23 的開發資料）", lambda d: d in OVERLAP)):
    for idx, metric in ((1, "KV"), (0, "V")):
        ks = [k for k in a["items"] if k.endswith("|" + name) and k in b["items"] and sel(k.split("|")[0])]
        x = [a["items"][k][idx] for k in ks]
        y = [b["items"][k][idx] for k in ks]
        up = sum((not p) and q for p, q in zip(x, y)); dn = sum(p and (not q) for p, q in zip(x, y))
        n = up + dn
        pv = min(1.0, 2 * sum(comb(n, i) for i in range(min(up, dn) + 1)) / 2 ** n) if n else 1.0
        docs = {}
        for k, p, q in zip(ks, x, y):
            d = docs.setdefault(k.split("|")[0], [0, 0, 0]); d[0] += 1; d[1] += p; d[2] += q
        ids = sorted(docs); rng = random.Random(20261218); boot = []
        for _ in range(10000):
            smp = [ids[rng.randrange(len(ids))] for _ in ids]
            nn = sum(docs[i][0] for i in smp)
            boot.append((sum(docs[i][2] for i in smp) - sum(docs[i][1] for i in smp)) / max(1, nn))
        boot.sort()
        better = sum(docs[i][2] > docs[i][1] for i in ids); worse = sum(docs[i][2] < docs[i][1] for i in ids)
        r = {"n": len(ks), "a": sum(x) / max(1, len(ks)), "b": sum(y) / max(1, len(ks)), "fixed": up, "broken": dn, "p": pv,
             "lo": boot[249], "hi": boot[9749], "docs": len(ids), "better": better, "worse": worse}
        out[f"{grp}|{metric}"] = r
        print(f"{grp} {name} {metric}：{r['a']:.1%} → {r['b']:.1%}（{r['n']} 個值、{len(ids)} 份；+{up} / −{dn}，McNemar p = {pv:.3g}；"
              f"Δ {100 * (r['b'] - r['a']):+.1f} 點 [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]；較好 / 較差 {better} / {worse} 份）")
if len(sys.argv) > 4:
    json.dump(out, open(sys.argv[4], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
