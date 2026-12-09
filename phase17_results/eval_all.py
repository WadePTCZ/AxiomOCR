"""Phase 17 評分：run_all.py 的結果 → 每個資料集、每個系統的兩種分數 ＋ 成對檢定。
python eval_all.py <runs_dir> <out.json> [系統,… 預設 E4,E5,E5p] [資料集,…]
  values（值有沒有讀出來；score_ntnu 的 exact）：所有資料集；師大只算 GT 的「確定」欄位（與以前的 96.2% 同一個算法）。
  slots（固定欄位 KIE；eval_foreign 的 match）：國外 4 個 ＋ 增值税发票。
  E5p = 知識層優先的決策模型（e5plus.py 存的 <doc>.e5p.json 疊加在 E4K 上）；沒有疊加檔的文件 E5p = E4K。
成對檢定（每一對系統 A → B）：
  McNemar 精確檢定：b = A 對 B 錯、c = A 錯 B 對；H0：b、c 機率相同 → p = 2·P(Bin(b + c, 0.5) ≤ min(b, c))。
  bootstrap 95% CI（文件層級重抽 2000 次）：每次重抽文件、算 B − A 的正確率差；FATURA 另做版型層級（10 個叢集）。"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "webapp")); sys.path.insert(0, str(PROJ / "phase11_results")); sys.path.insert(0, str(PROJ / "phase14_results"))
from schema import extract_schema                     # noqa: E402
import score_ntnu as SN                               # noqa: E402

RUNS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
SYS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["E4", "E5", "E5p"]
ONLY = sys.argv[4].split(",") if len(sys.argv) > 4 else None
DOT_THOUSANDS = re.compile(r"(?<![\d.])(\d{1,3})((?:\.\d{3})+)(?![\d.])")
dots = lambda s: DOT_THOUSANDS.sub(lambda m: m.group(1) + m.group(2).replace(".", ""), s or "")


def _match():
    """eval_foreign.match（那支程式在 import 時會跑評分 → 這裡只取函式本體，避免重跑）。"""
    src = (PROJ / "phase14_results" / "eval_foreign.py").read_text(encoding="utf-8")
    ns = {}
    head = src.split("report = {}")[0].replace("W = Path(sys.argv[1]); sys.path.insert(0, str(W))", "")
    head = head.replace("root = Path(sys.argv[2]); S = sys.argv[3] if len(sys.argv) > 3 else \"E4\"", "")
    head = head.replace("out_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None", "")
    exec(compile(head, "eval_foreign_head", "exec"), ns)
    return ns["match"]


match = _match()


def overlay(page, ov, s):
    """E5p：E4K 的值 ＋ 決策模型改過的欄位。"""
    for f in page["fields"]:
        f["values"][s] = f["values"].get("E4"); f["canon"][s] = f["canon"].get("E4")
        if (f.get("kb_info") or {}).get("E4") is not None:
            f.setdefault("kb_info", {})[s] = f["kb_info"]["E4"]
    for fid, ch in (ov or {}).items():
        f = page["fields"][int(fid)]
        f["values"][s] = ch["value"]; f["canon"][s] = ch.get("canon", ch["value"])
        if f.get("kb_info"):
            f["kb_info"].pop(s, None)


def load(ds_dir):
    for p in sorted(ds_dir.glob("*.json")):
        if p.name.endswith(".e5p.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        op = p.with_name(p.stem + ".e5p.json")
        ov = json.loads(op.read_text(encoding="utf-8")) if op.exists() else None
        d["has_e5p"] = ov is not None
        if "E5p" in SYS:
            for i, pg in enumerate(d["pages"]):
                overlay(pg, (ov or {}).get("pages", [{}] * len(d["pages"]))[i] if ov else {}, "E5p")
        d["id"] = p.stem
        yield d


def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())     # A 對 B 錯、A 錯 B 對
    from scipy.stats import binom
    n = n01 + n10
    p = 1.0 if n == 0 else min(1.0, 2 * binom.cdf(min(n01, n10), n, 0.5))
    return n01, n10, p


def boot(doc_items, A, B, clusters=None, R=2000, seed=0):
    """doc_items[d] = [(A 對?, B 對?)…]；文件（或叢集）層級重抽 → B − A 正確率差的 95% CI。"""
    rng = np.random.default_rng(seed)
    keys = sorted(doc_items)
    units = defaultdict(list)
    for k in keys:
        units[clusters[k] if clusters else k].append(k)
    ul = sorted(units)
    tot = {u: (sum(len(doc_items[k]) for k in units[u]),
               sum(x[A] for k in units[u] for x in doc_items[k]), sum(x[B] for k in units[u] for x in doc_items[k])) for u in ul}
    arr = np.array([tot[u] for u in ul], float)
    diffs = []
    for _ in range(R):
        s = arr[rng.integers(0, len(ul), len(ul))].sum(0)
        diffs.append((s[2] - s[1]) / max(1, s[0]))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


report = {}
for ds_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
    ds = ds_dir.name
    if ONLY and ds not in ONLY:
        continue
    vals_items, slot_items, clusters = {}, {}, {}
    n_docs, n_e5p, secs, nfw, errs = 0, 0, [], [], []
    by_slot = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for d in load(ds_dir):
        n_docs += 1; n_e5p += d["has_e5p"]; secs.append(d["sec"]); nfw.append(d.get("n_forward", 0))
        clusters[d["id"]] = d["cluster"]
        pages = d["pages"]
        # ---- values
        units = {s: [f["values"][s] for pg in pages for f in pg["fields"] if f["values"].get(s)] for s in SYS}
        if ds == "NTNU":
            gt = d["values"]
            rows = {s: SN.score_doc(gt, units[s]) for s in SYS}
            keep = [i for i, g in enumerate(gt) if not g.get("flags")]
        else:
            gt = [{"k": k, "v": dots(v), "src": "P"} for k, v in d["values"]]
            rows = {s: SN.score_doc(gt, [dots(u) for u in units[s]]) for s in SYS}
            keep = list(range(len(gt)))
        vals_items[d["id"]] = [{s: bool(rows[s][i]["exact"]) for s in SYS} | {"k": gt[i]["k"], "v": gt[i]["v"]} for i in keep]
        # ---- slots（第一頁；國外單據都是單頁）
        if d["slots"] and pages:
            sc = {s: {x["key"]: x.get("value") for x in extract_schema(pages[0], s)["slots"]} for s in SYS}
            items = []
            for slot, vs in d["slots"].items():
                vs = [v for v in vs if v]
                if not vs:
                    continue
                key = slot
                if slot == "invoice_no" and all(sc[s].get("invoice_no") is None for s in SYS):
                    key = "doc_no"
                r = {s: any(match(slot if slot != "invoice_no" else "doc_no", sc[s].get(key), v)[0] for v in vs) for s in SYS}
                for s in SYS:
                    by_slot[slot][s][0] += 1; by_slot[slot][s][1] += r[s]
                items.append(r | {"k": slot, "v": vs[0]})
            slot_items[d["id"]] = items
    rep = {"n_docs": n_docs, "n_with_e5p": n_e5p, "sec_per_doc": round(float(np.mean(secs)), 2) if secs else None,
           "decider_forward_per_doc": round(float(np.mean(nfw)), 2) if nfw else None}
    for metric, items in (("values", vals_items), ("slots", slot_items)):
        flat = [x for k in sorted(items) for x in items[k]]
        if not flat:
            continue
        m = {"n": len(flat), "acc": {s: sum(x[s] for x in flat) / len(flat) for s in SYS}, "pairs": {}}
        for i, A in enumerate(SYS):
            for B in SYS[i + 1:]:
                n01, n10, p = mcnemar([x[A] for x in flat], [x[B] for x in flat])
                ci = boot(items, A, B)
                pr = {"A_only": n01, "B_only": n10, "p_mcnemar": p, "diff": m["acc"][B] - m["acc"][A], "ci95_doc": ci}
                if ds == "FATURA":
                    pr["ci95_template"] = boot(items, A, B, clusters)
                m["pairs"][f"{A}->{B}"] = pr
                # 差異的例子（看決策模型改了什麼）
                ex = [(k, x["k"], str(x["v"])[:40]) for k in sorted(items) for x in items[k] if x[A] != x[B]][:12]
                pr["examples"] = [{"doc": a, "key": b, "gt": c, "better": B if [y for y in items[a] if y["k"] == b and y[B]] else A}
                                  for a, b, c in ex]
        rep[metric] = m
    if by_slot:
        rep["by_slot"] = {k: {s: {"n": v[s][0], "acc": v[s][1] / max(1, v[s][0])} for s in SYS} for k, v in by_slot.items()}
    report[ds] = rep
    line = f"== {ds}（{n_docs} 份，E5p 疊加 {n_e5p}；{rep['sec_per_doc']} s / 份；決策模型前向 {rep['decider_forward_per_doc']} 次 / 份）"
    print(line)
    for metric in ("values", "slots"):
        if metric in rep:
            m = rep[metric]
            print(f"   {metric:<6} n={m['n']:<5} " + "  ".join(f"{s} {m['acc'][s]:.2%}" for s in SYS))
            for k, pr in m["pairs"].items():
                print(f"      {k:<9} A 對 B 錯 {pr['A_only']:<4} A 錯 B 對 {pr['B_only']:<4} McNemar p = {pr['p_mcnemar']:.3g}"
                      f"  差 {pr['diff']:+.2%}  95% CI [{pr['ci95_doc'][0]:+.2%}, {pr['ci95_doc'][1]:+.2%}]"
                      + (f"（版型叢集 [{pr['ci95_template'][0]:+.2%}, {pr['ci95_template'][1]:+.2%}]）" if "ci95_template" in pr else ""))
OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
