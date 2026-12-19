"""Phase 23 未見測試的評分（PROTOCOL3.md / PROTOCOL4.md：跑之前寫定）。
python -I unseen_eval.py xfund_ja xfund_fr xfund_it xfund_pt [b3]
- P22：WEBAPP = phase23_results/frozen/p22head/webapp；P23：phase23_results/frozen/p23_webapp（各自用自己的程式重算 schema）
- strict_eval.py（寬鬆 ＋ 嚴格）→ unseen/eval/strict_<集合>_<系統>.json
- 成對：配對（嚴格）與核銷欄位（嚴格，只有第三批有）的 McNemar 精確檢定（雙尾）；文件層級 bootstrap（10,000 次、種子 20261217）求 Δ 的 95% 區間
- XFUND 四種語言另外合併成一組（xfund_all）
輸出 unseen/eval/compare.json（每個集合與合計，含簡報用的句子）。"""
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
U = HERE / "unseen"
OUT = U / "eval"
OUT.mkdir(exist_ok=True)
W = {"p22": HERE / "frozen" / "p22head" / "webapp", "p23": HERE / "frozen" / "p23_webapp"}
SETS = sys.argv[1:] or ["xfund_ja", "xfund_fr", "xfund_it", "xfund_pt"]


def gt_of(name):
    return U / "commons3" / "gt.json" if name == "b3" else U / f"{name}_gt.json"


res = {}
for name in SETS:
    for v, w in W.items():
        o = OUT / f"strict_{name}_{v}.json"
        env = dict(os.environ, WEBAPP=str(w), PYTHONIOENCODING="utf-8")
        r = subprocess.run([sys.executable, "-I", str(PROJ / "phase22_results" / "strict_eval.py"), f"{name}_{v}", "--gt", str(gt_of(name)),
                            "--runs", str(U / "runs" / f"{name}_{v}"), "--out", str(o)], env=env, capture_output=True, text=True, encoding="utf-8")
        print(r.stdout.strip() or r.stderr[-800:])
        res[(name, v)] = json.loads(o.read_text(encoding="utf-8"))


def mc(items_a, items_b, kind):
    ks = [k for k in items_a if k in items_b and f"|{kind}|" in k]
    B = sum(items_a[k] and not items_b[k] for k in ks)
    C = sum(items_b[k] and not items_a[k] for k in ks)
    n = B + C
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(B, C) + 1)) / 2 ** n) if n else 1.0
    docs = defaultdict(lambda: [0, 0, 0])
    for k in ks:
        d = docs[k.split("|")[0]]
        d[0] += 1; d[1] += items_a[k]; d[2] += items_b[k]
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
    return {"n": len(ks), "base": sum(items_a[k] for k in ks), "new": sum(items_b[k] for k in ks), "broken": B, "fixed": C, "p": p,
            "delta": delta, "lo": boot[249], "hi": boot[9749]}


def summ(r):
    keys = ("n_docs", "pairs", "sys_pairs", "fields", "pair_recall_lenient", "pair_recall_strict", "pair_precision_strict",
            "pair_precision_lenient", "docs_pairs_all_strict", "field_strict", "field_lenient")
    return {k: r.get(k) for k in keys}


cmp_ = {}
for name in SETS:
    a, b = res[(name, "p22")], res[(name, "p23")]
    c = {"p22": summ(a), "p23": summ(b), "pair": mc(a["items"], b["items"], "pair")}
    if name == "b3":
        c["field"] = mc(a["items"], b["items"], "field")
        # PROTOCOL4 §4：各層分開報（S1 電子發票、S2 統一發票、S3 收據、S4 車票）
        gt = json.loads(gt_of(name).read_text(encoding="utf-8"))["docs"]
        st = {}
        for k in a["items"]:
            if "|pair|" not in k or k not in b["items"]:
                continue
            sname = gt[k.split("|")[0]]["stratum"].split("_")[0]
            d = st.setdefault(sname, {"n": 0, "p22": 0, "p23": 0, "fixed": 0, "broken": 0, "docs": set()})
            d["n"] += 1; d["p22"] += a["items"][k]; d["p23"] += b["items"][k]; d["docs"].add(k.split("|")[0])
            d["fixed"] += (not a["items"][k]) and b["items"][k]; d["broken"] += a["items"][k] and (not b["items"][k])
        for sname, d in st.items():
            nn = d["fixed"] + d["broken"]
            d["p"] = min(1.0, 2 * sum(comb(nn, i) for i in range(min(d["fixed"], d["broken"]) + 1)) / 2 ** nn) if nn else 1.0
            d["docs"] = len(d["docs"])
        c["strata"] = dict(sorted(st.items()))
    cmp_[name] = c
xs = [n for n in SETS if n.startswith("xfund_")]
if len(xs) > 1:                                          # 四種語言合併（文件 id 已經帶語言前綴，不會重複）
    ia = {k: v for n in xs for k, v in res[(n, "p22")]["items"].items()}
    ib = {k: v for n in xs for k, v in res[(n, "p23")]["items"].items()}
    tot = lambda v, f: sum(res[(n, v)][f] for n in xs)               # noqa: E731
    def pooled(v):
        P = tot(v, "pairs")
        S = tot(v, "sys_pairs")
        ok_s = sum(res[(n, v)]["pair_recall_strict"] * res[(n, v)]["pairs"] for n in xs)
        ok_l = sum(res[(n, v)]["pair_recall_lenient"] * res[(n, v)]["pairs"] for n in xs)
        tp_s = sum(res[(n, v)]["pair_precision_strict"] * res[(n, v)]["sys_pairs"] for n in xs)
        return {"n_docs": tot(v, "n_docs"), "pairs": P, "sys_pairs": S, "pair_recall_strict": ok_s / max(1, P),
                "pair_recall_lenient": ok_l / max(1, P), "pair_precision_strict": tp_s / max(1, S)}
    cmp_["xfund_all"] = {"p22": pooled("p22"), "p23": pooled("p23"), "pair": mc(ia, ib, "pair")}
for name, c in cmp_.items():
    pr = c["pair"]
    a, b = c["p22"], c["p23"]
    c["bullet"] = (f"{name}：配對（嚴格）{a['pair_recall_strict'] * 100:.1f}% → {b['pair_recall_strict'] * 100:.1f}%"
                   f"（+{pr['fixed']} / −{pr['broken']}，McNemar p = {pr['p']:.2g}；Δ {pr['delta'] * 100:+.1f} 點 [{pr['lo'] * 100:+.1f}, {pr['hi'] * 100:+.1f}]）；"
                   f"寬鬆 {a['pair_recall_lenient'] * 100:.1f} → {b['pair_recall_lenient'] * 100:.1f}%；精確率（嚴格）{a['pair_precision_strict'] * 100:.1f} → "
                   f"{b['pair_precision_strict'] * 100:.1f}%；系統配對 {a['sys_pairs']} → {b['sys_pairs']} 組")
    if "field" in c:
        fr = c["field"]
        c["bullet"] += (f"；核銷欄位（嚴格）{a['field_strict'] * 100:.1f} → {b['field_strict'] * 100:.1f}%（+{fr['fixed']} / −{fr['broken']}，p = {fr['p']:.2g}）")
    print(" -", c["bullet"])
    for sname, d in (c.get("strata") or {}).items():
        print(f"     {sname}：{d['docs']} 份、{d['n']} 組；嚴格 {d['p22']} → {d['p23']}（+{d['fixed']} / −{d['broken']}，p = {d['p']:.2g}）")
old = json.loads((OUT / "compare.json").read_text(encoding="utf-8")) if (OUT / "compare.json").exists() else {}
old.update(cmp_)
(OUT / "compare.json").write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
