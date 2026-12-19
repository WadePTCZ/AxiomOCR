"""Phase 30R 統計（指南 §6.7、§7.1、§7.4、§9）。
python -I stats30r.py gold [--runs D:/p30r/runs] [--out gold_stats.json]
    gold 段落（XFUND-zh val 50 份）：每個模型的 no_label / pred_label / gold_label、集成 D（(P_C ＋ P_B1) / 2，段落類型用 C 的預測）、
    「B1 的配對 ＋ C 的類型」；F1 的文件層級 bootstrap 95% 區間；成對比較的 ΔF1 [95% 區間] 與 McNemar（每組 GT 連結的對錯）。
python -I stats30r.py xfund score_all.json "<系統 A>" "<系統 B>" [嚴格|寬鬆] [--first20]     端到端 XFUND：F1 差的 bootstrap
python -I stats30r.py inv   score_all.json "<系統 A>" "<系統 B>"                            發票樣本：KV micro 差的 bootstrap、較好 / 較差的份數
bootstrap：以文件為單位重抽 10,000 次（種子 20261218），取 2.5 / 97.5 百分位。McNemar：精確、雙尾。"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
B, SEED = 10000, 20261218


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # 對數空間加總（n 很大時避免溢位）
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(logs)
    return min(1.0, 2 * math.exp(m) * sum(math.exp(x - m) for x in logs))


def f1(tp, npred, ngold):
    p, r = tp / max(1, npred), tp / max(1, ngold)
    return 2 * p * r / (p + r) if p + r else 0.0


def boot_f1(per_doc_a, per_doc_b=None):
    """per_doc = [(tp, pred, gold)]（同順序的文件）。回傳 (點估計, 2.5%, 97.5%)；給兩組時是 A − B。"""
    rng = random.Random(SEED)
    n = len(per_doc_a)
    tot = lambda pd, idx: f1(sum(pd[i][0] for i in idx), sum(pd[i][1] for i in idx), sum(pd[i][2] for i in idx))   # noqa: E731
    full = list(range(n))
    point = tot(per_doc_a, full) - (tot(per_doc_b, full) if per_doc_b else 0)
    vals = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        vals.append(tot(per_doc_a, idx) - (tot(per_doc_b, idx) if per_doc_b else 0))
    vals.sort()
    return point, vals[int(0.025 * B)], vals[int(0.975 * B) - 1]


# ------------------------------------------------------------------ gold 段落
def gold(args):
    import torch
    from p30r_lilt import LAB, decode, load_xfund
    from trad import to_trad
    runs = Path(args.runs)
    docs = load_xfund(Path(args.xfund), to_trad)
    docs = [d for d in docs if len(d["segs"]) >= 2]
    probs = {}
    for f in sorted(runs.glob("*/probs_val.pt")):
        probs[f.parent.name] = torch.load(f, map_location="cpu", weights_only=True)
    print("模型：", ", ".join(probs))
    gold_lab = {d["id"]: torch.tensor([LAB.get(s["label"], 0) for s in d["segs"]]) for d in docs}

    def allow_of(ser):
        y = ser.argmax(-1)
        return (y == LAB["question"]).float()[:, None] * (y == LAB["answer"]).float()[None, :]

    def system(Pf, allowf, tau=0.5):
        """Pf(doc) → P、allowf(doc) → 遮罩或 None。回傳每份 (tp, pred, gold) 與每組 GT 連結的對錯。"""
        per_doc, link_ok = [], []
        for d in docs:
            P, al = Pf(d), allowf(d)
            pred = {(i, j) for i, j, _ in decode(P.float(), tau, al)}
            g = [tuple(x) for x in d["links"]]
            per_doc.append((len(pred & set(g)), len(pred), len(g)))
            link_ok += [x in pred for x in g]
        return per_doc, link_ok

    S = {}
    for m, pr in probs.items():
        S[f"{m}"] = system(lambda d, m=m: probs[m][d["id"]]["P"], lambda d: None)
        S[f"{m}+pred"] = system(lambda d, m=m: probs[m][d["id"]]["P"], lambda d, m=m: allow_of(probs[m][d["id"]]["ser"]))
        q = lambda d: gold_lab[d["id"]]                                            # noqa: E731
        S[f"{m}+gold"] = system(lambda d, m=m: probs[m][d["id"]]["P"],
                                lambda d: (q(d) == LAB["question"]).float()[:, None] * (q(d) == LAB["answer"]).float()[None, :])
    for b in ("B1", "B2"):
        for c in ("C1", "C2", "C3", "C2nc", "C4"):
            if c in probs and b in probs:
                tag = c if b == "B1" else f"{c},{b}"                    # D(C2) = ENS(C2+B1)（指南的 D）；D(C2nc,B2) = 延伸的 D2
                ens = lambda d, c=c, b=b: (probs[c][d["id"]]["P"].float() + probs[b][d["id"]]["P"].float()) / 2   # noqa: E731
                S[f"{b}+types({c})"] = system(lambda d, b=b: probs[b][d["id"]]["P"], lambda d, c=c: allow_of(probs[c][d["id"]]["ser"]))
                S[f"D({tag})"] = system(ens, lambda d, c=c: allow_of(probs[c][d["id"]]["ser"]))
                S[f"D({tag})+nolabel"] = system(ens, lambda d: None)
    out = {"systems": {}, "pairs": {}}
    for name, (pd, lk) in S.items():
        tp, npred, ngold = (sum(x[k] for x in pd) for k in range(3))
        pt, lo, hi = boot_f1(pd)
        out["systems"][name] = {"P": tp / max(1, npred), "R": tp / max(1, ngold), "F1": pt, "ci": [lo, hi], "tp": tp, "pred": npred, "gold": ngold}
    print(f"{'系統':18s} {'P':>6s} {'R':>6s} {'F1':>6s}  95% 區間")
    for name, r in out["systems"].items():
        print(f"{name:18s} {100 * r['P']:6.1f} {100 * r['R']:6.1f} {100 * r['F1']:6.1f}  [{100 * r['ci'][0]:.1f}, {100 * r['ci'][1]:.1f}]")
    comps = [("C1", "A1"), ("A2", "C1"), ("C2", "A2"), ("C2", "C1"), ("C2", "C3"), ("D(C2)", "C2"), ("D(C2)", "C2+pred"),
             ("D(C1)", "C1"), ("D(C1)", "C1+pred"), ("C1", "B0"), ("C1", "B1"), ("D(C3)", "C3"), ("D(C2)", "D(C3)"),
             # PROTOCOL6 的主要比較（1）＋ 描述性
             ("C2nc", "C2"), ("B2+gold", "B1+gold"), ("D(C2nc,B2)", "D(C2)"), ("B2", "B1"), ("B2", "C2"), ("D(C2,B2)", "D(C2)"),
             ("D(C4,B2)", "D(C3)"), ("C4", "C3"), ("D(C3,B2)", "D(C3)")]
    print("成對比較（ΔF1 [95% 區間]，McNemar 用 GT 連結）")
    for a, b in comps:
        if a in S and b in S:
            pt, lo, hi = boot_f1(S[a][0], S[b][0])
            la, lb = S[a][1], S[b][1]
            bb = sum(x and not y for x, y in zip(la, lb)); cc = sum(y and not x for x, y in zip(la, lb))
            p = mcnemar(bb, cc)
            out["pairs"][f"{a} - {b}"] = {"dF1": pt, "ci": [lo, hi], "b": bb, "c": cc, "p": p}
            print(f"  {a:9s} − {b:9s} {100 * pt:+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]  b={bb} c={cc} p={p:.2g}")
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ 端到端
def xfund(args):
    r = json.loads(Path(args.score).read_text(encoding="utf-8"))["xfund_val"]
    ids = r["first20"] if args.first20 else sorted(r["per_doc"])
    ids = [i for i in ids if args.a in r["per_doc"][i] and args.b in r["per_doc"][i]]
    m = "strict" if args.mode in ("嚴格", "strict") else "lenient"
    pa = [(r["per_doc"][i][args.a][f"tp_{m}"], r["per_doc"][i][args.a]["pred"], r["per_doc"][i]["n"]) for i in ids]
    pb = [(r["per_doc"][i][args.b][f"tp_{m}"], r["per_doc"][i][args.b]["pred"], r["per_doc"][i]["n"]) for i in ids]
    pt, lo, hi = boot_f1(pa, pb)
    res = {"a": args.a, "b": args.b, "mode": m, "docs": len(ids), "dF1": pt, "ci": [lo, hi]}
    print(json.dumps(res, ensure_ascii=False))
    return res


def inv(args):
    r = json.loads(Path(args.score).read_text(encoding="utf-8"))["invoices"]
    ids = [i for i in sorted(r["per_doc"]) if args.a in r["per_doc"][i] and args.b in r["per_doc"][i]]
    rng = random.Random(SEED)
    kv = lambda name, idx: sum(r["per_doc"][ids[i]][name]["KV"] for i in idx) / max(1, sum(r["per_doc"][ids[i]]["n"] for i in idx))   # noqa: E731
    full = list(range(len(ids)))
    point = kv(args.a, full) - kv(args.b, full)
    vals = []
    for _ in range(B):
        idx = [rng.randrange(len(ids)) for _ in ids]
        vals.append(kv(args.a, idx) - kv(args.b, idx))
    vals.sort()
    better = sum(r["per_doc"][i][args.a]["KV"] > r["per_doc"][i][args.b]["KV"] for i in ids)
    worse = sum(r["per_doc"][i][args.a]["KV"] < r["per_doc"][i][args.b]["KV"] for i in ids)
    la = [x for i in ids for x in r["per_doc"][i][args.a]["kv_items"]]
    lb = [x for i in ids for x in r["per_doc"][i][args.b]["kv_items"]]
    bb = sum(x and not y for x, y in zip(la, lb)); cc = sum(y and not x for x, y in zip(la, lb))
    res = {"a": args.a, "b": args.b, "docs": len(ids), "dKV": point, "ci": [vals[int(0.025 * B)], vals[int(0.975 * B) - 1]],
           "better": better, "worse": worse, "mcnemar_b": bb, "mcnemar_c": cc, "p": mcnemar(bb, cc)}
    print(json.dumps(res, ensure_ascii=False))
    return res


def batch(args):
    """指南 §9.2–9.4 的成對比較一次算完 → e2e_stats.json（VLM 有結果才算 VLM 的比較）。"""
    sc = json.loads(Path(args.score).read_text(encoding="utf-8"))
    D, Dp, cur = "ENS(C2+B1)+ser@0.5", "ENS(C3+B1)+ser@0.5", "rules+GBDT"
    out = {"xfund": [], "xfund20": [], "inv": []}
    ns = lambda **k: argparse.Namespace(score=args.score, **k)   # noqa: E731
    xs = sc.get("xfund_val", {}).get("systems", [])
    for a, b in [(D, cur), ("C2+ser@0.5", cur), (D, "C2+ser@0.5"), ("C2+ser@0.5", "A2+ser@0.5"), (D, Dp)]:
        if a in xs and b in xs:
            for mode in ("嚴格", "寬鬆"):
                out["xfund"].append(xfund(ns(a=a, b=b, mode=mode, first20=False)))
    D2, D4 = "ENS(C2nc+B2)+ser@0.5", "ENS(C4+B2)+ser@0.5"
    for a, b in [(D2, D), (D4, Dp), ("ENS(C2+B2)+ser@0.5", D), (D, "VLM16"), (D2, "VLM16"), (cur, "VLM16")]:   # PROTOCOL6（50 份）
        if a in xs and b in xs:
            for mode in ("嚴格", "寬鬆"):
                out["xfund"].append(xfund(ns(a=a, b=b, mode=mode, first20=False)))
    for vn in ("VLM4", "VLM16"):                                   # 指南 §9.3：檔名排序的前 20 份
        if vn in xs:
            for a in (cur, "C2+ser@0.5", D, Dp, D2):
                if a in xs:
                    for mode in ("嚴格", "寬鬆"):
                        out["xfund20"].append(xfund(ns(a=a, b=vn, mode=mode, first20=True)))
    iv = sc.get("invoices", {}).get("systems", [])
    E = lambda x: f"E4full[rules+{x}]"                           # noqa: E731
    pairs = [(E(Dp), "E4full[rules+GBDT]"), (E(D), "E4full[rules+GBDT]"), (E("C3+ser@0.5"), "E4full[rules+GBDT]"),
             (E("C2+ser@0.5"), "E4full[rules+GBDT]"), (E(Dp), E(D))]
    pairs += [(E("ENS(C4+B2)+ser@0.5"), E(Dp)), (E("ENS(C2nc+B2)+ser@0.5"), E(D)), (E("ENS(C3+B2)+ser@0.5"), E(Dp))]   # PROTOCOL6
    for vn in ("VLM4", "VLM16"):
        if vn in iv:
            pairs += [("E4full[rules+GBDT]", vn), (E(D), vn), (E(Dp), vn), (E("ENS(C4+B2)+ser@0.5"), vn)]
    for a, b in pairs:
        if a in iv and b in iv:
            out["inv"].append(inv(ns(a=a, b=b)))
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gold")
    g.add_argument("--runs", default="D:/p30r/runs")
    g.add_argument("--xfund", default="D:/p30r/data/XFUND/zh.val.json")
    g.add_argument("--out", default=str(HERE / "gold_stats.json"))
    for name in ("xfund", "inv"):
        s = sub.add_parser(name)
        s.add_argument("score")
        s.add_argument("a")
        s.add_argument("b")
        if name == "xfund":
            s.add_argument("mode", nargs="?", default="嚴格")
            s.add_argument("--first20", action="store_true")
    bt = sub.add_parser("batch")
    bt.add_argument("score")
    bt.add_argument("--out", default=str(HERE / "e2e_stats.json"))
    a = ap.parse_args()
    {"gold": gold, "xfund": xfund, "inv": inv, "batch": batch}[a.cmd](a)
