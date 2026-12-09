"""Phase 19 基準：固定欄位（slots）的錯誤拆解 —— 錯在「沒讀到」還是「讀到了但沒放對欄位」。
用 Phase 17 快取（phase17_results/runs/<資料集>/），與 eval_all.py 相同的 schema 抽取（extract_schema）與比對（eval_foreign.match / anywhere）。
每個 GT 欄位分成：
  correct   ：放對欄位且值正確
  misplaced ：值在整頁 OCR 的某一行裡讀得到（anywhere），但欄位放了別的值
  empty     ：值讀得到，但欄位是空的（沒有選任何值）
  absent    ：整頁 OCR 都沒有這個值（偵測 / 辨識的問題，指派救不回）
python -I slot_errors.py [系統 E4] [資料集,…] → phase19_results/slot_errors.json"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
RUNS = PROJ / "phase17_results" / "runs"
sys.path.insert(0, str(PROJ / "webapp")); sys.path.insert(0, str(PROJ / "phase14_results"))
from schema import extract_schema                     # noqa: E402

src = (PROJ / "phase14_results" / "eval_foreign.py").read_text(encoding="utf-8")
head = src.split("report = {}")[0].replace("W = Path(sys.argv[1]); sys.path.insert(0, str(W))", "")
head = head.replace("root = Path(sys.argv[2]); S = sys.argv[3] if len(sys.argv) > 3 else \"E4\"", "")
head = head.replace("out_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None", "")
ns = {}
exec(compile(head, "eval_foreign_head", "exec"), ns)
match, anywhere = ns["match"], ns["anywhere"]

import os                                             # noqa: E402
S = sys.argv[1] if len(sys.argv) > 1 else "E4"
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else ["SROIE", "CORD", "WildReceipt", "FATURA", "VAT"]
TAG = f"{S}|KV={os.environ.get('KV_MODE', 'conf')}" + ("" if os.environ.get("SELLER_MODE", "ranker") == "off" else "|SELLER") + \
    os.environ.get("TAGX", "")                         # 額外標籤（同一設定的程式改版時，舊結果不會被覆蓋）
report = {}
for ds in ONLY:
    tab = defaultdict(lambda: defaultdict(int))
    examples = defaultdict(list)
    items = []                                         # 每個 GT 欄位對不對（成對檢定用）
    for p in sorted((RUNS / ds).glob("*.json")):
        if p.name.endswith(".e5p.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if not d["slots"] or not d["pages"]:
            continue
        pg = d["pages"][0]
        sc = {x["key"]: x.get("value") for x in extract_schema(pg, S)["slots"]}
        cands = [{"n": ln.get("text") or ""} for ln in pg.get("lines") or []]
        for slot, vs in d["slots"].items():
            vs = [v for v in vs if v]
            if ds == "FATURA" and slot == "seller_tax_id":   # 快取裡的 GT 是舊的解析：「GSTIN 37LT…」沒有冒號時把 GSTIN 留下了（datasets17 已修）
                import re
                vs = [re.sub(r"^\s*(?:[^:]*:|GST\s*IN|GSTIN)\s*", "", v, flags=re.I).strip() for v in vs]
            if not vs:
                continue
            key = "doc_no" if slot == "invoice_no" and sc.get("invoice_no") is None else slot
            mslot = "doc_no" if slot == "invoice_no" else slot
            pred = sc.get(key)
            if any(match(mslot, pred, v)[0] for v in vs):
                c = "correct"
            elif any(anywhere(mslot, v, cands) for v in vs):
                c = "empty" if pred is None else "misplaced"
            else:
                c = "absent"
            tab[slot][c] += 1
            tab[slot]["n"] += 1
            items.append([p.stem, slot, c == "correct"])
            if c in ("misplaced", "empty") and len(examples[slot]) < 6:
                examples[slot].append({"doc": p.stem, "gt": str(vs[0])[:50], "pred": str(pred)[:50]})
    rep = {}
    for slot, t in tab.items():
        n = t["n"]
        rep[slot] = {"n": n} | {c: round(t[c] / n, 3) for c in ("correct", "misplaced", "empty", "absent")}
    tot = {c: sum(t[c] for t in tab.values()) for c in ("n", "correct", "misplaced", "empty", "absent")}
    rep["全部"] = {"n": tot["n"]} | {c: round(tot[c] / max(1, tot["n"]), 3) for c in ("correct", "misplaced", "empty", "absent")}
    report[ds] = {"by_slot": rep, "examples": examples, "items": items}
    print(f"== {ds}（{TAG}）")
    if os.environ.get("BRIEF"):
        r = rep["全部"]
        print(f"  全部 n={r['n']}  正確 {r['correct']:.1%}  放錯 {r['misplaced']:.1%}  空白 {r['empty']:.1%}  沒讀到 {r['absent']:.1%}  |  " +
              "  ".join(f"{k} {v['correct']:.0%}" for k, v in sorted(rep.items(), key=lambda kv: -kv[1]["n"]) if k != "全部"))
        continue
    for slot, r in sorted(rep.items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {slot:<14} n={r['n']:5d}  正確 {r['correct']:6.1%}  讀到但放錯 {r['misplaced']:6.1%}  讀到但空白 {r['empty']:6.1%}  沒讀到 {r['absent']:6.1%}")
out = Path(__file__).with_name("slot_errors.json")
old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
old.update({f"{k}|{TAG}": v for k, v in report.items()})
out.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
