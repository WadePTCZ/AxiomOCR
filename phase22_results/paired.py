"""兩個 strict_eval 結果（同一份 GT）的逐項成對比較：b = 舊對新錯、c = 舊錯新對；McNemar 精確檢定（雙尾）。
python -I paired.py 舊.json 新.json [pair|field]"""
import json
import sys
from math import comb
sys.stdout.reconfigure(encoding="utf-8")
a = json.load(open(sys.argv[1], encoding="utf-8"))["items"]
b = json.load(open(sys.argv[2], encoding="utf-8"))["items"]
kind = sys.argv[3] if len(sys.argv) > 3 else None
ks = [k for k in a if k in b and (kind is None or f"|{kind}|" in k)]
B = sum(a[k] and not b[k] for k in ks)
C = sum(b[k] and not a[k] for k in ks)
n = B + C
p = min(1.0, 2 * sum(comb(n, i) for i in range(min(B, C) + 1)) / 2 ** n) if n else 1.0
print(f"{kind or 'all'}: n = {len(ks)}；舊 {sum(a[k] for k in ks)} → 新 {sum(b[k] for k in ks)}；改壞 b = {B}、改好 c = {C}、McNemar p = {p:.3g}")
for k in ks:
    if a[k] and not b[k]:
        print("   改壞：", k)
