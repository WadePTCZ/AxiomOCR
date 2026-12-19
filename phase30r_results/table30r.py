"""Phase 30R 結果表（指南 §9 的格式）：讀 score_all.json（＋ gold_stats.json、e2e_stats.json），印 Markdown 表，並寫 summary30r.json（簡報用）。
python -I table30r.py [--score score_all.json] [--sys 逗號分隔的系統] [--docs 逐份表的系統] [--err 錯誤拆解的系統]
發票的文件名稱是單據種類（不是個資）；GT 的值與影像不輸出。"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
D, Dp = "ENS(C2+B1)+ser@0.5", "ENS(C3+B1)+ser@0.5"
ap = argparse.ArgumentParser()
ap.add_argument("--score", default=str(HERE / "score_all.json"))
ap.add_argument("--xf", default=",".join(["rules", "rules+GBDT", "A1@0.5", "A2+ser@0.5", "C1@0.5", "C1+ser@0.5", "C2+ser@0.5", "C3+ser@0.5",
                                          "B0@0.5", "B1@0.5", "B1+ser@0.5", "ENS(C1+B0)+ser@0.5", "ENS(C1+B1)+ser@0.5", D, Dp,
                                          f"rules+C2+ser@0.5", f"rules+{D}", "B2@0.5", "B2+ser@0.5", "C2nc+ser@0.5", "C4+ser@0.5",
                                          "ENS(C2+B2)+ser@0.5", "ENS(C3+B2)+ser@0.5", "ENS(C2nc+B2)+ser@0.5", "ENS(C4+B2)+ser@0.5",
                                          "VLM4", "VLM16"]))
ap.add_argument("--inv", default=",".join(["rules", "rules+GBDT", "C2+ser@0.5", "C3+ser@0.5", D, Dp, f"rules+{D}", "E4full[rules+GBDT]",
                                           "E4full[rules+A2+ser@0.5]", "E4full[rules+C2+ser@0.5]", "E4full[rules+C3+ser@0.5]", "E4full[rules+B0@0.5]",
                                           f"E4full[rules+{D}]", f"E4full[rules+{Dp}]", "E4full[rules+ENS(C2+B2)+ser@0.5]",
                                           "E4full[rules+ENS(C3+B2)+ser@0.5]", "E4full[rules+ENS(C2nc+B2)+ser@0.5]",
                                           "E4full[rules+ENS(C4+B2)+ser@0.5]", "VLM4", "VLM16"]))
ap.add_argument("--docs", default=f"E4full[rules+GBDT],E4full[rules+{D}],E4full[rules+{Dp}],E4full[rules+ENS(C4+B2)+ser@0.5],VLM4,VLM16")
ap.add_argument("--out", default=str(HERE / "summary30r.json"))
A = ap.parse_args()
S = json.loads(Path(A.score).read_text(encoding="utf-8"))
pc = lambda x: f"{100 * x:.1f}"                          # noqa: E731
summary = {"xfund": {}, "xfund20": {}, "inv": {}, "inv_docs": {}, "inv_err": {}}

xf = S.get("xfund_val")
if xf:
    print(f"## XFUND-zh val 端到端（{len(xf['per_doc'])} 份、GT {xf['n_gt']} 組、OCR 上限 {pc(xf['ocr_upper'])}%）\n")
    print("| 系統 | 嚴格 P | 嚴格 R | 嚴格 F1 | 寬鬆 F1 | 配對數 | 前 20 份嚴格 F1 |\n|---|---|---|---|---|---|---|")
    for name in A.xf.split(","):
        if name in xf["agg"]:
            a, b = xf["agg"][name], xf["agg20"][name]
            st = a["strict"]
            print(f"| {name} | {pc(st['P'])} | {pc(st['R'])} | {pc(st['F1'])} | {pc(a['lenient']['F1'])} | {a['pred']:,} | {pc(b['strict']['F1'])}（{b['docs']} 份） |")
            summary["xfund"][name] = {"P": st["P"], "R": st["R"], "F1": st["F1"], "lenF1": a["lenient"]["F1"], "pred": a["pred"], "docs": a["docs"]}
            summary["xfund20"][name] = {"F1": b["strict"]["F1"], "lenF1": b["lenient"]["F1"], "P": b["strict"]["P"], "R": b["strict"]["R"], "docs": b["docs"]}
    print()

iv = S.get("invoices")
if iv:
    print(f"## 發票樣本（{len(iv['per_doc'])} 份、{iv['n_values']} 個值；OCR 上限 {pc(iv['ocr_upper'])}%）\n")
    print("| 系統 | V | KV micro | KV macro | 不含大型報告 | 配對數 | 精確率 |\n|---|---|---|---|---|---|---|")
    for name in A.inv.split(","):
        if name in iv["agg"]:
            a, b = iv["agg"][name]["all"], iv["agg"][name]["no_big"]
            print(f"| {name} | {pc(a['V'])} | {pc(a['KV'])} | {pc(a['KV_macro'])} | {pc(b['KV'])} | {a['pairs']} | {pc(a['prec'])} |")
            summary["inv"][name] = {"V": a["V"], "KV": a["KV"], "KV_macro": a["KV_macro"], "KV_nobig": b["KV"], "pairs": a["pairs"], "prec": a["prec"]}
    cols = [c for c in A.docs.split(",") if c in iv["systems"]]
    print("\n### 逐份（KV 命中數）\n")
    print("| 文件 | GT 值 | " + " | ".join(cols) + " |\n|---|---|" + "---|" * len(cols))
    for d in sorted(iv["per_doc"], key=lambda k: -iv["per_doc"][k]["n"]):
        r = iv["per_doc"][d]
        cells = [f"{r[c]['KV']}（{100 * r[c]['KV'] / r['n']:.0f}%）" for c in cols]
        print(f"| {d} | {r['n']} | " + " | ".join(cells) + " |")
        summary["inv_docs"][d] = {"n": r["n"], **{c: r[c]["KV"] for c in cols}}
    print("\n### 錯誤拆解（整份輸出；每個值歸到第一個成立的類別）\n")
    print("| 系統 | 正確 | 值配到但 key 不對 | 讀到但沒有配對 | OCR 沒讀到 |\n|---|---|---|---|---|")
    n = iv["n_values"]
    for c in cols:
        e = {k: sum(iv["per_doc"][d][c]["err"][k] for d in iv["per_doc"]) for k in ("ok", "key_wrong", "not_paired", "ocr_miss")}
        print(f"| {c} | {pc(e['ok'] / n)}% | {pc(e['key_wrong'] / n)}% | {pc(e['not_paired'] / n)}% | {pc(e['ocr_miss'] / n)}% |")
        summary["inv_err"][c] = {k: v / n for k, v in e.items()}
RUNS = Path("D:/p30r/runs")
summary["gold_eval"], summary["train"] = {}, {}
for m in ("A1", "A2", "C1", "C2", "C3", "B0", "B1", "B2", "C2nc", "C4"):
    ev = RUNS / m / "eval_val.json"
    if ev.exists():
        e = json.loads(ev.read_text(encoding="utf-8"))
        summary["gold_eval"][m] = {k: e[k]["0.5"] for k in ("no_label", "pred_label", "gold_label")} | {"ser_acc": e.get("ser_acc")}
    lg = RUNS / f"{m}.log"
    if lg.exists():
        done = [ln for ln in lg.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.startswith('{"done"')]
        if done:
            summary["train"][m] = json.loads(done[-1])
fj = RUNS / "B0" / "funsd_test.json"
if fj.exists():
    summary["funsd"] = {k: v for k, v in json.loads(fj.read_text(encoding="utf-8")).items() if k != "per_doc"}
for f, k in (("gold_stats.json", "gold"), ("e2e_stats.json", "e2e")):
    p = HERE / f
    if p.exists():
        summary[k] = json.loads(p.read_text(encoding="utf-8"))
Path(A.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
