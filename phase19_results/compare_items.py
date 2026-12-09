"""兩次 slot_errors.py 的結果（同一批 GT 欄位）做成對比較：McNemar 精確檢定 ＋ 變好 / 變壞的例子。
python -I compare_items.py <標籤 A，例 E4|KV=off> <標籤 B，例 E4|KV=conf> [資料集,…]
McNemar：b = A 對 B 錯、c = A 錯 B 對；H0：兩者機率相同 → p = min(1, 2·P(Bin(b + c, 0.5) ≤ min(b, c)))。"""
import json
import sys
from math import comb
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
J = json.loads(Path(__file__).with_name("slot_errors.json").read_text(encoding="utf-8"))
A, B = sys.argv[1], sys.argv[2]
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else ["SROIE", "CORD", "VAT", "WildReceipt", "FATURA"]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


out = {}
for ds in ONLY:
    ia, ib = J.get(f"{ds}|{A}", {}).get("items"), J.get(f"{ds}|{B}", {}).get("items")
    if not ia or not ib:
        continue
    ma = {(d, s, k): ok for k, (d, s, ok) in enumerate(ia)}
    mb = {(d, s, k): ok for k, (d, s, ok) in enumerate(ib)}
    keys = [k for k in ma if k in mb]
    b = sum(ma[k] and not mb[k] for k in keys)
    c = sum(mb[k] and not ma[k] for k in keys)
    n = len(keys)
    acc_a, acc_b = sum(ma[k] for k in keys) / n, sum(mb[k] for k in keys) / n
    by = {}
    for k in keys:
        if ma[k] != mb[k]:
            by.setdefault(k[1], [0, 0])[0 if ma[k] else 1] += 1
    # bootstrap 95% 信賴區間：以文件為單位重抽（同一份文件的欄位彼此相關）；FATURA 另外以版型（10 個）為單位
    import random
    rng = random.Random(0)
    def boot(unit):
        groups = {}
        for k in keys:
            groups.setdefault(unit(k[0]), []).append(k)
        g = list(groups.values())
        diffs = []
        for _ in range(2000):
            sample = [k for _ in g for k in g[rng.randrange(len(g))]]
            diffs.append((sum(mb[k] for k in sample) - sum(ma[k] for k in sample)) / max(1, len(sample)))
        diffs.sort()
        return [round(diffs[50], 4), round(diffs[1949], 4)]
    ci = {"doc": boot(lambda d: d)}
    if ds == "FATURA":
        ci["template"] = boot(lambda d: d.split("_")[0])
    out[ds] = {"n": n, "acc_A": acc_a, "acc_B": acc_b, "A_only": b, "B_only": c, "p": mcnemar(b, c), "ci95": ci, "by_slot(壞,好)": by}
    print(f"{ds}: {acc_a:.2%} → {acc_b:.2%}（{acc_b - acc_a:+.2%}）；變壞 {b}、變好 {c}；McNemar p = {mcnemar(b, c):.2g}；"
          f"95% CI {ci}；各欄位（壞, 好）{by}")
Path(__file__).with_name(f"compare_{A.replace('|', '_').replace('=', '')}_vs_{B.replace('|', '_').replace('=', '')}.json").write_text(
    json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
