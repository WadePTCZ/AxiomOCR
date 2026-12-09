"""國外資料集的固定欄位評分（離線，用 run_foreign.py 存下的結果）：python eval_foreign.py <webapp_dir> <foreign_dir> [系統 E4] [out.json]
每個欄位：exact = 值對而且放在對的欄位；soft = 名稱 / 地址的正規化相似度 ≥ 0.8；anywhere = GT 值出現在頁面任何讀值（分辨「讀錯」與「放錯欄位」）。
比對：文字 = key_text（全半形、大小寫、空白標點）；日期 = ISO；金額 = 數值；電話 = 數字結尾 ≥ 7 碼；時間 = 時:分。"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
W = Path(sys.argv[1]); sys.path.insert(0, str(W))
from schema import extract_schema, parse_date, amount_of, collect   # noqa: E402
from fusion import key_text, sellers_dist                          # noqa: E402

root = Path(sys.argv[2]); S = sys.argv[3] if len(sys.argv) > 3 else "E4"
out_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None
digits = lambda s: re.sub(r"\D", "", str(s or ""))


def sim(a, b):
    a, b = key_text(a or ""), key_text(b or "")
    if not a or not b:
        return 0.0
    return max(0.0, 1 - (sellers_dist(b, a) if len(a) >= len(b) else sellers_dist(a, b)) / max(len(a), len(b)))


def match(slot, out, gt):
    """回傳 (exact, soft)。"""
    if out is None:
        return False, False
    if slot in ("date", "due_date"):                   # 日 / 月 順序不明（05/06/16）時兩種讀法都算
        ps = {p[0] for p in (parse_date(gt, "DMY"), parse_date(gt, "MDY")) if p}
        return out in ps, out in ps
    if slot in ("subtotal", "tax", "total"):
        a, b = amount_of(str(out)), amount_of(gt)
        ok = a is not None and b is not None and a == b
        return ok, ok
    if slot == "seller_phone":
        a, b = digits(out), digits(gt)
        ok = min(len(a), len(b)) >= 7 and (a.endswith(b) or b.endswith(a))
        return ok, ok
    if slot == "time":
        ok = digits(out)[:4] == digits(gt)[:4] and len(digits(gt)) >= 3
        return ok, ok
    ex = key_text(out) == key_text(gt)
    return ex, ex or sim(out, gt) >= 0.8


def anywhere(slot, gt, cands):
    if slot in ("subtotal", "tax", "total"):
        b = amount_of(gt)
        return b is not None and any(amount_of(c["n"]) == b or (str(b) in c["n"].replace(",", "")) for c in cands)
    if slot in ("date", "due_date"):
        ps = {p[0] for p in (parse_date(gt, "DMY"), parse_date(gt, "MDY")) if p}
        return bool(ps) and any({q[0] for q in (parse_date(c["n"], "DMY"), parse_date(c["n"], "MDY")) if q} & ps for c in cands)
    k = key_text(gt)
    allk = key_text(" ".join(c["n"] for c in cands))
    return bool(k) and (k in allk or (len(k) >= 6 and sellers_dist(k, allk) <= 0.2 * len(k)))


report = {}
for ds in sorted(p for p in root.iterdir() if p.is_dir()):
    st = defaultdict(lambda: {"n": 0, "exact": 0, "soft": 0, "anywhere": 0, "pred": 0})
    errs = defaultdict(list)
    cats = defaultdict(int)
    n_docs, n_cons_fail = 0, 0                          # P06：一致性檢查失敗率（輸出的 小計 ＋ 稅 ≠ 總計）
    for gp in sorted(ds.glob("*.gt.json")):
        rp = gp.with_name(gp.name.replace(".gt.json", ".json"))
        if not rp.exists():
            continue
        res = json.loads(rp.read_text(encoding="utf-8"))[0]
        gt = json.loads(gp.read_text(encoding="utf-8"))["gt"]
        sc = extract_schema(res, S)
        cats[sc["category"]] += 1
        cands = collect(res, S)
        slots = {s["key"]: s.get("value") for s in sc["slots"]}
        n_docs += 1
        n_cons_fail += int(any(c["ok"] is False and "＝" in c["check"] for c in sc["checks"]))
        for slot, vals in gt.items():
            vals = [v for v in vals if v]
            if not vals:
                continue
            out = slots.get(slot)
            ex = any(match(slot, out, v)[0] for v in vals)
            so = any(match(slot, out, v)[1] for v in vals)
            an = any(anywhere(slot, v, cands) for v in vals)
            s = st[slot]; s["n"] += 1; s["exact"] += ex; s["soft"] += so; s["anywhere"] += an; s["pred"] += int(out is not None)
            if not ex and len(errs[slot]) < 6:
                errs[slot].append((gp.name[:-8], vals[0][:40], str(out)[:40], "讀到但放錯/沒放" if an else "頁面上沒讀到"))
    tot = {k: sum(s[k] for s in st.values()) for k in ("n", "exact", "soft", "anywhere", "pred")}
    print(f"== {ds.name}（{sum(cats.values())} 張；分類 {dict(cats)}）：exact {tot['exact']}/{tot['n']} = {tot['exact'] / max(1, tot['n']):.1%}"
          f"　soft {tot['soft'] / max(1, tot['n']):.1%}　頁面上讀得到 {tot['anywhere'] / max(1, tot['n']):.1%}"
          f"　precision {tot['exact'] / max(1, tot['pred']):.1%}　一致性檢查失敗 {n_cons_fail}/{n_docs}")
    for slot, s in sorted(st.items(), key=lambda kv: -kv[1]["n"]):
        print(f"   {slot:<13} n={s['n']:<3} exact {s['exact'] / s['n']:.0%}  soft {s['soft'] / s['n']:.0%}  讀得到 {s['anywhere'] / s['n']:.0%}"
              f"  precision {s['exact'] / max(1, s['pred']):.0%}")
    for slot, es in errs.items():
        for e in es[:3]:
            print(f"      ✗ {slot:<12} {e[0]:<22} GT={e[1]:<40} 輸出={e[2]:<40} {e[3]}")
    report[ds.name] = {"total": tot, "by_slot": st, "categories": cats, "consistency_fail": n_cons_fail, "n_docs": n_docs}
if out_path:
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
