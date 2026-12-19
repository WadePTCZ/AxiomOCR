"""Phase 32（173b）：部署後的系統在 Phase 30 的 19 份發票上 —— 直接用網頁自己輸出的 schema（固定欄位 ＋ 明細 ＋ pairs）算 E4full，
比對函式取自凍結的 score_inv.py（先核對 sha256；同 score30r.py）。
python -I score_sys_inv.py <run 資料夾>... [--names off,on] → 每份 / 合計的 V、KV、配對數、精確率；兩個 run 之間的成對比較（McNemar 精確、文件 bootstrap）；
另外與 Phase 30R 的 E4full[rules+ENS(C4+B2)+ser@0.5]（score_all.json 的逐項結果）逐項比對。只印統計（發票含個資）。"""
import argparse
import ast
import hashlib
import json
import random
import re
import sys
import unicodedata
from math import comb
from pathlib import Path

from rapidfuzz import fuzz

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
R30 = PROJ / "phase30r_results"
sys.path.insert(0, str(PROJ / "webapp"))
from trad import to_trad                                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--names", default="")
ap.add_argument("--gt", default=str(PROJ / "參考資料" / "20261218" / "發票樣本" / "GT"))
ap.add_argument("--ref", default="E4full[rules+ENS(C4+B2)+ser@0.5]")
ap.add_argument("--out", default=str(HERE / "score_sys_inv.json"))
A = ap.parse_args()
names = A.names.split(",") if A.names else [Path(r).name for r in A.runs]

SRC = (R30 / "score_inv.py").read_bytes()
assert hashlib.sha256(SRC).hexdigest() == "a5e92306bbe18b713c53ea00f5a8b92704850a75f5fc9bcf449e9c020c1efd09", "score_inv.py 與凍結版不同"
_ns = {"re": re, "unicodedata": unicodedata, "fuzz": fuzz, "to_trad": to_trad}
_tree = ast.parse(SRC.decode("utf-8"))
exec(compile(ast.Module(body=[n for n in _tree.body if isinstance(n, ast.FunctionDef) and n.name in
                              {"nfc", "leaves", "nz", "amt", "same", "kn", "key_ok", "match"}], type_ignores=[]),
             str(R30 / "score_inv.py"), "exec"), _ns)
nfc, leaves, nz, same, key_ok, match = (_ns[k] for k in ("nfc", "leaves", "nz", "same", "key_ok", "match"))
ITEM_ZH = {"desc": "品名", "qty": "數量", "price": "單價", "amount": "金額", "spec": "規格", "part": "料號"}
BIG = "S01&S02_P022-濃度比測-20251217"


def e4full(sc):
    out = []
    for s in sc.get("slots") or []:
        if s.get("value") is not None:
            out.append((s.get("label") or s["key"], s["value"]))
    for it in sc.get("items") or []:
        for k, zh in ITEM_ZH.items():
            if it.get(k) not in (None, ""):
                out.append((zh, it[k]))
    pairs = [(p["key"], p["value"]) for p in sc.get("pairs") or [] if p.get("value") not in (None, "")]
    hows = [p.get("how") for p in sc.get("pairs") or [] if p.get("value") not in (None, "")]
    return out + pairs, hows


res = {"per_doc": {}, "systems": names}
for gf in sorted(Path(A.gt).glob("*.json")):
    stem = nfc(gf.stem)
    gvals = list(leaves(json.loads(gf.read_text(encoding="utf-8"))))
    d = {"n": len(gvals)}
    for name, run in zip(names, A.runs):
        rf = next((f for f in Path(run).glob("*.json") if nfc(f.stem) == stem), None)
        if rf is None:
            continue
        sp, hows = [], []
        for pg in json.loads(rf.read_text(encoding="utf-8"))["pages"]:
            a, h = e4full(pg.get("schema") or {})
            sp += a
            hows += h
        kv = match(gvals, sp, True)
        d[name] = {"V": sum(match(gvals, sp, False)), "KV": sum(kv), "pairs": len(sp), "kv_items": [bool(x) for x in kv],
                   "prec_ok": sum(any(same(v, g) for _, g in gvals) for _, v in sp), "how": {h: hows.count(h) for h in set(hows)}}
    if all(n in d for n in names):
        res["per_doc"][stem] = d
docs = sorted(res["per_doc"])
N = sum(res["per_doc"][s]["n"] for s in docs)
summ = {}
for name in names:
    kv = sum(res["per_doc"][s][name]["KV"] for s in docs)
    pr = sum(res["per_doc"][s][name]["pairs"] for s in docs)
    ok = sum(res["per_doc"][s][name]["prec_ok"] for s in docs)
    small = [s for s in docs if s != BIG]
    summ[name] = {"docs": len(docs), "N": N, "V": sum(res["per_doc"][s][name]["V"] for s in docs) / N, "KV": kv / N,
                  "KV_macro": sum(res["per_doc"][s][name]["KV"] / res["per_doc"][s]["n"] for s in docs) / len(docs),
                  "KV_nobig": sum(res["per_doc"][s][name]["KV"] for s in small) / sum(res["per_doc"][s]["n"] for s in small),
                  "pairs": pr, "prec": ok / max(1, pr),
                  "how": {h: sum(res["per_doc"][s][name]["how"].get(h, 0) for s in docs) for h in ("neural", "learned")}}
    print(f"{name:6s} V {100 * summ[name]['V']:.1f}  KV {100 * summ[name]['KV']:.1f}  macro {100 * summ[name]['KV_macro']:.1f}  "
          f"不含大型 {100 * summ[name]['KV_nobig']:.1f}  配對 {pr}  精確率 {100 * summ[name]['prec']:.1f}  how {summ[name]['how']}")
res["summary"] = summ


def paired(a_items, b_items, docs_items):
    b = sum(1 for x, y in zip(a_items, b_items) if y and not x)          # b 對、a 錯
    c = sum(1 for x, y in zip(a_items, b_items) if x and not y)
    n = b + c
    p = min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n) if n else 1.0
    rng = random.Random(20261218)
    deltas = []
    for _ in range(10000):
        s = [docs_items[rng.randrange(len(docs_items))] for _ in docs_items]
        na = sum(sum(x) for x, _ in s); nb = sum(sum(y) for _, y in s); nn = sum(len(x) for x, _ in s)
        deltas.append((nb - na) / nn)
    deltas.sort()
    return {"better": b, "worse": c, "p_mcnemar": p, "ci95": [deltas[249], deltas[9749]]}


if len(names) >= 2:
    a, b = names[0], names[-1]
    items = [(res["per_doc"][s][a]["kv_items"], res["per_doc"][s][b]["kv_items"]) for s in docs]
    flat_a = [x for ia, _ in items for x in ia]; flat_b = [y for _, ib in items for y in ib]
    res["paired"] = {f"{b} − {a}": {"delta": summ[b]["KV"] - summ[a]["KV"], **paired(flat_a, flat_b, items)}}
    dd = [s for s in docs if sum(res["per_doc"][s][b]["kv_items"]) != sum(res["per_doc"][s][a]["kv_items"])]
    res["paired"][f"{b} − {a}"]["docs_better"] = sum(sum(res["per_doc"][s][b]["kv_items"]) > sum(res["per_doc"][s][a]["kv_items"]) for s in dd)
    res["paired"][f"{b} − {a}"]["docs_worse"] = sum(sum(res["per_doc"][s][b]["kv_items"]) < sum(res["per_doc"][s][a]["kv_items"]) for s in dd)
    print(json.dumps(res["paired"], ensure_ascii=False))
ref = json.loads((R30 / "score_all.json").read_text(encoding="utf-8"))["invoices"]["per_doc"] if (R30 / "score_all.json").exists() else {}
if ref:
    for name in names:
        same_items = diff_items = 0
        for s in docs:
            r = ref.get(s, {}).get(A.ref)
            if r:
                for x, y in zip(r["kv_items"], res["per_doc"][s][name]["kv_items"]):
                    same_items += x == y
                    diff_items += x != y
        res.setdefault("vs_30r", {})[name] = {"ref": A.ref, "items_same": same_items, "items_diff": diff_items}
    print("與 30R 的", A.ref, "逐項：", json.dumps(res["vs_30r"], ensure_ascii=False))
Path(A.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
