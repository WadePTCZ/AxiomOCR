"""Phase 33（193）：只用 val 的機率檔（ens33 decode --raw / kvllm33 predict --raw）調解碼的幾個全域參數（全部資料集共用）。
配對的分數 = 連結機率（key 組各段相加、值組各段平均） × P(key)^a × P(value)^a；同一個值只留分數最高的 key，分數 ≥ τ 才輸出。
  t2：同一個值的第二個 key 分數 ≥ t2 也輸出（FUNSD 有 11.5% 的值屬於兩個 key）；1.1 = 不輸出
  merge：先用 prev（機率 ≥ t_prev）把段落併成組，角色 = 組內平均（不是先各自取 argmax）；kb / vb = 角色機率的倍率（>1 = 比較容易當成 key / 值）
python -I tune33.py --raw a.pt [--grid] [--pred out.json --set tau=0.4,a=0.5,…]"""
import argparse
import itertools
import json
import sys
import unicodedata
import re
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
DEF = {"tau": 0.5, "a": 0.0, "tp": 0.5, "kb": 1.0, "vb": 1.0, "hard": 1, "t2": 1.1}
KEY, VAL = 2, 3


def cw(c):
    return 2.0 if unicodedata.east_asian_width(c) in "WF" else 1.0


def xs_of(text, box):
    w = [cw(c) for c in text]
    tot, out, a = sum(w) or 1.0, [box[0]], 0.0
    for v in w:
        a += v
        out.append(box[0] + (box[2] - box[0]) * a / tot)
    return out


def decode(r, o, p):
    """o = numpy 的機率；p = 參數 → 配對清單（metric33 的格式）"""
    import numpy as np
    segs, N = o["segs"], len(o["segs"])
    ro = o["role"] * np.array([1.0, 1.0, p["kb"], p["vb"]])
    ro = ro / ro.sum(1, keepdims=True)
    lab = ro.argmax(1)
    par = list(range(N))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    pv, pm = o["prev"].argmax(1), o["prev"].max(1)
    taken = set()
    for j in np.argsort(-pm):
        i = int(pv[j])
        if i < N and i != j and pm[j] >= p["tp"] and i not in taken and (lab[i] == lab[j] or not p["hard"]):
            a, b = find(i), find(int(j))
            if a != b:
                par[b] = a; taken.add(i)
    grp = defaultdict(list)
    for j in range(N):
        grp[find(j)].append(j)
    G = [sorted(v) for v in grp.values()]
    R = np.stack([ro[v].mean(0) for v in G]) if G else np.zeros((0, 4))
    gl = R.argmax(1) if len(G) else []
    ks = [i for i in range(len(G)) if (gl[i] == KEY if p["hard"] else R[i, KEY] >= 0.1)]
    vs = [i for i in range(len(G)) if (gl[i] == VAL if p["hard"] else R[i, VAL] >= 0.1)]
    L, out, seg_text = o["link"], [], {}

    def ent(v):
        tx, bx = [], []
        for i in v:
            li, a, b = segs[i]
            ln = r["lines"][li]
            tx.append(ln["text"][a:b].strip())
            xs = xs_of(ln["text"], ln["box"])
            bx.append([xs[a], ln["box"][1], xs[b], ln["box"][3]])
        j = "".join(tx)
        cjk = sum(1 for c in j if unicodedata.east_asian_width(c) in "WF") > 0.3 * len(j)
        return ("" if cjk else " ").join(tx), bx
    used_v, second = {}, []
    for v in vs:
        best, all_ = None, []
        for k in ks:
            if k == v:
                continue
            l = float(L[np.ix_(G[v], G[k])].sum(1).mean())
            s = l * (R[k, KEY] * R[v, VAL]) ** p["a"]
            all_.append((s, k))
            if best is None or s > best[0]:
                best = (s, k)
        second += [(v, x) for x in all_ if x[0] >= p["t2"] and x[1] != best[1]]
        if best and best[0] >= p["tau"]:
            used_v[v] = best
    if not p["hard"]:                                      # 同一組不能同時是 key 又是值：分數高的留下
        role = {}
        for v, (s, k) in sorted(used_v.items(), key=lambda x: -x[1][0]):
            if role.get(v, VAL) != VAL or role.get(k, KEY) != KEY:
                used_v.pop(v); continue
            role[v], role[k] = VAL, KEY
    for v, (s, k) in [*used_v.items(), *(x for x in second if x[0] in used_v)]:
        for x in (k, v):
            if x not in seg_text:
                seg_text[x] = ent(G[x])
        (kt, kb), (vt, vb) = seg_text[k], seg_text[v]
        out.append({"key": re.sub(r"[\s:：]+$", "", kt).strip(), "value": vt, "kb": kb, "vb": vb, "page": r["page"], "p": round(float(s), 4)})
    return out


_S = {}


def _init(raw, split, data):
    import torch
    import eval33 as E
    import metric33 as M
    R = torch.load(raw, weights_only=False)
    recs = []
    import ens33
    for r in ens33.records(split, data, None):
        o = R.get(f"{r['ds']}|{r['id']}")
        if o is not None:
            recs.append((r, {k: (v.float().numpy() if hasattr(v, "numpy") else v) for k, v in o.items()}))
    gt = {}
    for k, it in E.items(split).items():
        if it["ds"] in E.FULL:
            gt[k] = M.gt_doc(it.get("g") or E.gt32.load(it))
    _S.update(recs=recs, gt=gt, M=M)


def run(p):
    M, pr = _S["M"], defaultdict(list)
    for r, o in _S["recs"]:
        k = f"{r['ds']}|{r['doc']}"
        if k in _S["gt"]:
            pr[k] += decode(r, o, p)
    t = defaultdict(lambda: [0, 0, 0])
    for k, g in _S["gt"].items():
        for i, v in enumerate(M.score_content(g, pr.get(k, []))):
            t[k.split("|")[0]][i] += v
    f = {d: 100 * M.prf(*v)[2] for d, v in t.items()}
    return sum(f.values()) / len(f), p, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--split", default="val"); ap.add_argument("--data", default="D:/p33/aligned")
    ap.add_argument("--pred", default=""); ap.add_argument("--set", default=""); ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    sys.argv = sys.argv[:1]
    if a.pred:
        import torch
        import ens33
        p = {**DEF, **{k: float(v) for k, v in (x.split("=") for x in a.set.split(",") if x)}}
        R, out = torch.load(a.raw, weights_only=False), defaultdict(list)
        for r in ens33.records(a.split, a.data, None):
            o = R.get(f"{r['ds']}|{r['id']}")
            if o is not None:
                out[f"{r['ds']}|{r['doc']}"] += decode(r, {k: (v.float().numpy() if hasattr(v, "numpy") else v) for k, v in o.items()}, p)
        Path(a.pred).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        return print(a.pred, sum(map(len, out.values())), "對", p)
    P = [dict(DEF, tau=t, kb=k, vb=v) for t, k, v in itertools.product((0.3, 0.4, 0.5, 0.6), (1.0, 1.5), (1.0, 1.5))]
    P += [dict(DEF, hard=0, a=x, tau=t) for x, t in itertools.product((0.25, 0.5, 1.0), (0.1, 0.2, 0.3, 0.4, 0.5))]
    P += [dict(DEF, tp=0.3), dict(DEF, tp=0.7)] + [dict(DEF, t2=x) for x in (0.2, 0.3, 0.4)]
    with Pool(a.jobs, initializer=_init, initargs=(a.raw, a.split, a.data)) as pool:
        res = sorted(pool.imap_unordered(run, P), key=lambda x: -x[0])
    base = next(x for x in res if x[1] == DEF)
    print(f"目前的解碼 {base[0]:.2f}")
    for m, p, f in res[:8]:
        print(f"{m:.2f}", {k: v for k, v in p.items() if v != DEF[k]}, " ".join(f"{d.replace('xfund_', '')} {v:.1f}" for d, v in sorted(f.items())))


if __name__ == "__main__":
    main()
