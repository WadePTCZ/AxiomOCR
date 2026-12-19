"""Phase 32（179）：PROTOCOL7 主要比較 2、3 —— 使用者的 19 份發票（Phase 30R 的同一份 OCR 快取 ＋ 頁面影像 ＋ 凍結的 P22 schema 規則）：
  E4full[rules+D4]、E4full[rules+NEW]、E4full[rules+NEW+typed]（＋ 描述：E4full[rules+D4+typed]）。
rules+X 的定義同 score30r.py（規則配對先放，X 只補規則沒用到的 key / 值；框重疊 ≥ 0.5 = 用過）；比對函式取自凍結的 score_inv.py。
typed（PROTOCOL7 §3）：M1 判成 value、欄位不是 none / *.other / doc.title / amount.paid / change / discount、欄位機率 ≥ 0.5，
  而且規則（key 或值）與 X 的配對都沒用到這一段 → 輸出（標準欄位名稱, 值）。
python -I score_typed.py → phase32_results/score_typed.json；只印統計（發票含個資）。"""
import ast
import hashlib
import json
import os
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
P22 = PROJ / "phase23_results" / "frozen" / "p22head" / "webapp"
os.environ.setdefault("KV_MODE", "conf")
sys.path.insert(0, str(P22))
from schema import extract_schema, LABEL                  # noqa: E402（凍結的 P22 = 30R 的「現行」）
from trad import to_trad                                  # noqa: E402
sys.path.insert(0, str(HERE))
import gt32                                               # noqa: E402

SRC = (R30 / "score_inv.py").read_bytes()
assert hashlib.sha256(SRC).hexdigest() == "a5e92306bbe18b713c53ea00f5a8b92704850a75f5fc9bcf449e9c020c1efd09"
_ns = {"re": re, "unicodedata": unicodedata, "fuzz": fuzz, "to_trad": to_trad}
_t = ast.parse(SRC.decode("utf-8"))
exec(compile(ast.Module(body=[n for n in _t.body if isinstance(n, ast.FunctionDef) and n.name in
                              {"nfc", "leaves", "nz", "amt", "same", "kn", "key_ok", "match"}], type_ignores=[]), "score_inv", "exec"), _ns)
nfc, leaves, nz, same, match = (_ns[k] for k in ("nfc", "leaves", "nz", "same", "match"))
ITEM_ZH = {"desc": "品名", "qty": "數量", "price": "單價", "amount": "金額", "spec": "規格", "part": "料號"}
TYPED = {"seller.name": "賣方名稱", "seller.address": "賣方地址", "seller.phone": "賣方電話", "seller.tax_id": "賣方統一編號",
         "buyer.name": "買受人名稱", "buyer.tax_id": "買受人統一編號", "doc.number": "單據號碼", "doc.date": "開立日期", "doc.time": "時間",
         "doc.due_date": "付款期限", "amount.subtotal": "銷售額（未稅）", "amount.tax": "營業稅", "amount.total": "總計",
         "amount.total_words": "總計（中文大寫）", "item.name": "品名", "item.qty": "數量", "item.unit_price": "單價", "item.amount": "金額"}
PRED = Path(os.environ.get("P32_PRED", "D:/p30r/pred"))
preds = {m: json.loads((PRED / f"{m}_invoices.json").read_text(encoding="utf-8"))["docs"] for m in ("C4", "B2", "M1", "M2")}


def _ov(a, b):
    if not a or not b:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def decode(ca, cb, ser, tau=0.5):
    P = {k: (ca.get(k, 0.05) + cb.get(k, 0.05)) / 2 for k in set(ca) | set(cb)}
    lab = [max(range(4), key=lambda c: row[c]) for row in ser]
    P = {(i, j): p for (i, j), p in P.items() if lab[i] == 2 and lab[j] == 3}
    best = {}
    for (i, j), p in sorted(P.items()):
        if i != j and p > best.get(j, (-1.0, -1))[0]:
            best[j] = (p, i)
    return [(i, j, p) for j, (p, i) in sorted(best.items()) if p >= tau]


def fill(segs, dec, rules):
    used_k = [p["key_box"] for p in rules if p.get("key_box")]
    used_v = [p["value_box"] for p in rules if p.get("value_box")]
    taken = lambda b, used: any(_ov(b, x) >= 0.5 for x in used)   # noqa: E731
    out, idx = [], []
    for i, j, _ in dec:
        if taken(segs[i]["box"], used_k) or taken(segs[j]["box"], used_v) or taken(segs[j]["box"], used_k):
            continue
        out.append((re.sub(r"[\s:：]+$", "", segs[i]["text"]).strip(), segs[j]["text"].strip()))
        idx += [i, j]
    return out, idx


def typed(segs, m1, rules, used_idx):
    boxes = [p["key_box"] for p in rules if p.get("key_box")] + [p["value_box"] for p in rules if p.get("value_box")]
    out = []
    for j, s in enumerate(segs):
        if j in used_idx or any(_ov(s["box"], b) >= 0.5 for b in boxes):
            continue
        role = max(range(4), key=lambda c: m1["ser"][j][c])
        frow = m1["field"][j]
        f = max(range(len(frow)), key=lambda c: frow[c])
        name = gt32.FIELDS[f]
        if role == 3 and name in TYPED and frow[f] >= 0.5:
            out.append((TYPED[name], s["text"].strip()))
    return out


def e4_base(sc):
    full = [(LABEL.get(s["key"], s["key"]), s["value"]) for s in sc["slots"] if s.get("value") is not None]
    for it in sc.get("items") or []:
        full += [(zh, it[k]) for k, zh in ITEM_ZH.items() if it.get(k) not in (None, "")]
    return full


per = {}
gt_dir = PROJ / "參考資料" / "20261218" / "發票樣本" / "GT"
for gf in sorted(gt_dir.glob("*.json")):
    stem = nfc(gf.stem)
    rf = next((f for f in (R30 / "runs_inv" / "p22").glob("*.json") if nfc(f.stem) == stem), None)
    if rf is None:
        continue
    gvals = list(leaves(json.loads(gf.read_text(encoding="utf-8"))))
    pages = json.loads(rf.read_text(encoding="utf-8"))["pages"]
    sysp = {k: [] for k in ("rules+D4", "rules+NEW", "rules+NEW+typed", "rules+D4+typed")}
    for k, pg in enumerate(pages):
        sc = extract_schema(pg, "E4")
        rules = [p for p in sc.get("pairs") or [] if p.get("value") not in (None, "") and p.get("how") != "learned"]
        base = e4_base(sc) + [(p["key"], p["value"]) for p in rules]
        r = {m: preds[m][rf.stem]["pages"][k] for m in preds}
        segs = r["M1"]["segs"]
        assert [s["text"] for s in segs] == [s["text"] for s in r["C4"]["segs"]], "段落不同"
        cand = {m: {(i, j): p for i, j, p in r[m]["cand"]} for m in r}
        d4, d4i = fill(segs, decode(cand["C4"], cand["B2"], r["C4"]["ser"]) if r["C4"]["ser"] else [], rules)
        nw, nwi = fill(segs, decode(cand["M1"], cand["M2"], r["M1"]["ser"]) if r["M1"]["ser"] else [], rules)
        ty_n = typed(segs, r["M1"], rules, set(nwi)) if r["M1"].get("field") else []
        ty_d = typed(segs, r["M1"], rules, set(d4i)) if r["M1"].get("field") else []
        sysp["rules+D4"] += base + d4
        sysp["rules+NEW"] += base + nw
        sysp["rules+NEW+typed"] += base + nw + ty_n
        sysp["rules+D4+typed"] += base + d4 + ty_d
    d = {"n": len(gvals)}
    for name, sp in sysp.items():
        kv = match(gvals, sp, True)
        d[name] = {"KV": sum(kv), "V": sum(match(gvals, sp, False)), "pairs": len(sp), "kv_items": [bool(x) for x in kv],
                   "prec_ok": sum(any(same(v, g) for _, g in gvals) for _, v in sp)}
    per[stem] = d
docs = sorted(per)
N = sum(per[s]["n"] for s in docs)
res = {"docs": len(docs), "N": N, "systems": {}}
for name in ("rules+D4", "rules+NEW", "rules+NEW+typed", "rules+D4+typed"):
    kv = sum(per[s][name]["KV"] for s in docs); pr = sum(per[s][name]["pairs"] for s in docs); ok = sum(per[s][name]["prec_ok"] for s in docs)
    res["systems"][name] = {"KV": kv / N, "V": sum(per[s][name]["V"] for s in docs) / N, "pairs": pr, "prec": ok / max(1, pr)}
    print(f"{name:17s} KV {100 * kv / N:.1f}%  V {100 * res['systems'][name]['V']:.1f}%  配對 {pr}  精確率 {100 * ok / max(1, pr):.1f}%")


def paired(a, b):
    items = [(per[s][a]["kv_items"], per[s][b]["kv_items"]) for s in docs]
    fa = [x for ia, _ in items for x in ia]; fb = [y for _, ib in items for y in ib]
    x = sum(1 for p, q in zip(fa, fb) if q and not p); y = sum(1 for p, q in zip(fa, fb) if p and not q)
    n = x + y
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    rng = random.Random(20261219)
    ds = []
    for _ in range(10000):
        smp = [items[rng.randrange(len(items))] for _ in items]
        nn = sum(len(u) for u, _ in smp)
        ds.append((sum(sum(v) for _, v in smp) - sum(sum(u) for u, _ in smp)) / nn)
    ds.sort()
    return {"delta": (sum(fb) - sum(fa)) / len(fa), "better": x, "worse": y, "p_mcnemar": p, "ci95": [ds[249], ds[9749]],
            "docs_better": sum(sum(v) > sum(u) for u, v in items), "docs_worse": sum(sum(v) < sum(u) for u, v in items)}


res["primary2"] = paired("rules+D4", "rules+NEW")
res["primary3"] = paired("rules+NEW", "rules+NEW+typed")
res["primary3"]["prec_drop"] = res["systems"]["rules+NEW"]["prec"] - res["systems"]["rules+NEW+typed"]["prec"]
res["desc_D4_typed"] = paired("rules+D4", "rules+D4+typed")
print("主要比較 2（rules+NEW − rules+D4）：", json.dumps(res["primary2"], ensure_ascii=False))
print("主要比較 3（＋typed）：", json.dumps(res["primary3"], ensure_ascii=False))
(HERE / "score_typed.json").write_text(json.dumps(res | {"per_doc": per}, ensure_ascii=False, indent=1), encoding="utf-8")
