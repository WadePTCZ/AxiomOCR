"""Phase 33（200）：合併兩套系統的配對 —— A = kvllm33（輸出一定是 OCR 行裡的字元段，有機率 p）、B = vlm33（大模型看圖抄寫，沒有機率、會自己讀字）。
規則（門檻只在驗證集選，寫在 CFG）：
  1. A、B 逐字相同（嚴格正規化後）→ 收。
  2. A 的一組與 B 的一組「同一組但文字差一點」（key 與值的相似度都 ≥ sim，而且至少一邊相同或很像）→ 只留一組；
     不同的那個欄位用影像證據選字：Δ = ln P_CTC(換成 B 的寫法的那一行) − ln P_CTC(原本那一行)，Δ ≥ −t_txt 用 B 的寫法，否則用 A 的（A 的文字已經過字典 ＋ 第二讀者仲裁）。
  3. 只有 A 有 → p ≥ t_a 才收。
  4. 只有 B 有 → key 與值都有影像證據（OCR 行裡一字不差，或 Δ ≥ −t_b）才收。
python -I merge_vlm33.py --a <kvllm33 pred.json> --b <vlm33 pred.json> --set <pages_f（可用完整路徑，去掉 .jsonl）>=<ctc 夾>,… [--grid 1]      --a 也可以是 kvllm33 的 raw .pt"""
import argparse
import itertools
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
import numpy as np                                        # noqa: E402
from rapidfuzz import fuzz                                # noqa: E402
import lexfix33 as lf                                      # noqa: E402
from accept33 import doc, exact, score                    # noqa: E402
from metric33 import nk, nv, prf                          # noqa: E402

CFG = {"t_a": 0.5, "t_txt": 3.0, "t_b": 6.0, "sim": 70}
TW = Path("D:/p33/tw")


class Evidence:
    """一頁的影像證據：每一行的文字 ＋ CTC 機率。"""
    def __init__(s, lines, ctc):
        s.L, s.C = lines, ctc
        s.N = [(nv(l["text"]), l["box"]) for l in lines]
        s.mem = {}

    def delta(s, q):
        """字串 q 的證據：0 = OCR 行裡一字不差；否則找最像的一段換成 q，回傳整行 CTC 對數機率的變化（越負越不像）；找不到像的 → −99"""
        q = nv(q)
        if q in s.mem:
            return s.mem[q]
        d = 0.0 if q and exact(q, s.N) else -99.0
        if d and q:
            for i, (t, _) in enumerate(s.N):
                if not t or not len(s.C[i][1]) or fuzz.partial_ratio(q, t) < 60:      # 接回來的行沒有機率 → 沒有證據
                    continue
                a = fuzz.partial_ratio_alignment(q, t)
                x, y = (a.dest_start, a.dest_end) if len(q) <= len(t) else (0, len(t))
                best = max((s._lp(i, t[:u] + q + t[v:]) for u in {max(0, x - 1), x, x + 1} for v in {y - 1, y, min(len(t), y + 1)} if u <= v), default=-99.0)
                d = max(d, best - s._lp(i, t))
        s.mem[q] = d
        return d

    def _lp(s, i, t):
        names, M = s.C[i]
        ix = {c: k + 1 for k, c in enumerate(names)}
        P = np.concatenate([M.astype(np.float64), np.full((len(M), 1), 1e-6)], 1)      # 簡繁 / 全形正規化後的字可能不在候選裡 → 很小的機率
        ids = [ix.get(c, P.shape[1] - 1) for c in t]
        return lf.logp(P, ids) if ids and 2 * len(ids) + 1 <= 2 * len(M) + 1 else -99.0


def merge(A, B, ev, c):
    """→ [(key, 值, 來源)]"""
    ka = [(nk(p["key"]), nv(p["value"])) for p in A]; kb = [(nk(p["key"]), nv(p["value"])) for p in B]
    out, ua, ub = [], set(), set()
    for i, x in enumerate(ka):
        if x in kb:
            j = kb.index(x)
            if i not in ua:
                out.append((*x, "both")); ua.add(i); ub |= {j for j, y in enumerate(kb) if y == x}
    cand = []
    for i, x in enumerate(ka):
        for j, y in enumerate(kb):
            if i in ua or j in ub:
                continue
            sk, sv = fuzz.ratio(x[0], y[0]), fuzz.ratio(x[1], y[1])
            if sk >= c["sim"] and sv >= c["sim"] and max(sk, sv) >= 85:
                cand.append((sk + sv, i, j))
    for _, i, j in sorted(cand, reverse=True):
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j)
        out.append((*(b if a != b and ev.delta(b) >= -c["t_txt"] else a for a, b in zip(ka[i], kb[j])), "text"))
    out += [(*x, "A") for i, x in enumerate(ka) if i not in ua and A[i].get("p", 1.0) * A[i].get("pr", 1.0) >= c["t_a"]]
    out += [(*y, "B") for j, y in enumerate(kb) if j not in ub and ev.delta(y[0]) >= -c["t_b"] and ev.delta(y[1]) >= -c["t_b"]]
    return out


def load(sets, A, B):
    from vlm33 import answers
    from post33 import decode, labels
    G, D, lab = answers(), [], labels()
    for s, cp in sets.items():
        for l in open(TW / f"{s}.jsonl", encoding="utf-8"):
            r = json.loads(l); i = re.sub(r"#p\d+$", "", r["id"])
            a = A.get(f"{r['ds']}|{r['doc']}") if not hasattr(A, "raw") else decode(r, A[f"{r['ds']}|{r['id']}"], L=lab) if f"{r['ds']}|{r['id']}" in A else None
            b = next((B[k] for k in (f"{r['ds']}|{r['id']}", f"{r['ds']}|{r['doc']}") if k in B), None)
            if a is None or b is None:
                continue
            D.append((s, i, doc([{"key": k, "value": v} for k, v in G[i]], r["lines"]), a, b, Evidence(r["lines"], lf.load_probs(TW / cp, r["id"]))))
    return D


def total(D, f):
    z = {}
    for s, i, d, a, b, ev in D:
        q = score(d, [{"key": k, "value": v} for k, v, *_ in f(a, b, ev)])
        z[s] = [x + y for x, y in zip(z.get(s, [0] * 5), q[:5])]
    return z


def line(name, z):
    t = []
    for s, x in z.items():
        p, r, f = (100 * v for v in prf(*x[:3]))
        t.append(f"{s}：召回 {r:.1f} 精確 {p:.1f} F1 {f:.1f} 配對 {100 * x[4] / max(1, x[3]):.1f}")
    print(f"{name:34s}", "　".join(t), flush=True)
    return sum(100 * prf(*x[:3])[2] for x in z.values()) / max(1, len(z))


def main(a):
    sets = dict(x.split("=") for x in a.set.split(","))
    if a.a.endswith(".pt"):                                # kvllm33 的機率 → 現場套 post33 的規則
        import torch
        A = type("Raw", (dict,), {"raw": True})(torch.load(a.a, weights_only=False))
    else:
        A = json.loads(Path(a.a).read_text(encoding="utf-8"))
    B = json.loads(Path(a.b).read_text(encoding="utf-8"))
    D = load(sets, A, B)
    print({s: sum(x[0] == s for x in D) for s in sets}, "份")
    raw = lambda P: [(p["key"], p["value"]) for p in P]    # noqa: E731
    line("A（kvllm33）", total(D, lambda a, b, e: raw(a))); line("B（vlm33）", total(D, lambda a, b, e: raw(b)))
    line("交集", total(D, lambda a, b, e: [x for x in merge(a, b, e, CFG) if x[2] == "both"]))
    line(f"合併 {CFG}", total(D, lambda a, b, e: merge(a, b, e, CFG)))
    if a.grid:
        R = []
        for ta, tt, tb, sm in itertools.product((0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.01), (0, 3, 6), (0, 3, 6, 12, 25, 98), (70,)):
            c = {"t_a": ta, "t_txt": tt, "t_b": tb, "sim": sm}
            z = total(D, lambda a, b, e: merge(a, b, e, c))
            R.append((sum(100 * prf(*x[:3])[2] for x in z.values()) / len(z), c, z))
        for f, c, z in sorted(R, key=lambda x: -x[0])[:8]:
            line(json.dumps(c), z)
    if a.src:                                              # 各來源的精確率
        from collections import Counter
        n, ok = Counter(), Counter()
        for s, i, d, x, y, ev in D:
            for k, v, w in merge(x, y, ev, CFG):
                n[s, w] += 1; ok[s, w] += (k, v) in d["gt"]
        print({f"{s} {w}": f"{ok[s, w]}/{n[s, w]}" for s, w in sorted(n)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--set", required=True); ap.add_argument("--grid", type=int, default=0); ap.add_argument("--src", type=int, default=1)
    a = ap.parse_args(_a[1:])
    main(a)
