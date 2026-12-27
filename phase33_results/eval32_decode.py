"""eval32.decode 的複本（eval32.py 匯入時會解析命令列，不能直接 import）。"""


def decode(cands, role_src, ser=True, tau=0.5):
    if len(cands) == 1:
        P = dict(cands[0])
    else:
        P = {k: (cands[0].get(k, 0.05) + cands[1].get(k, 0.05)) / 2 for k in set(cands[0]) | set(cands[1])}
    if ser:
        lab = [max(range(4), key=lambda c: row[c]) for row in [[round(float(x), 4) for x in r] for r in role_src]]
        P = {(i, j): p for (i, j), p in P.items() if lab[i] == 2 and lab[j] == 3}
    best = {}
    for (i, j), p in sorted(P.items()):
        if i != j and p > best.get(j, (-1.0, -1))[0]:
            best[j] = (p, i)
    return [(i, j, p) for j, (p, i) in sorted(best.items()) if p >= tau]
