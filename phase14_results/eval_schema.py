"""固定欄位（核銷用）評測：師大 10 張的 GT 鍵對應到固定欄位，量「值對、而且放在對的欄位」。
python eval_schema.py <webapp_dir> <結果資料夾（nXX.json）> <gt_ntnu.json> <系統 E4|E6> [輸出.json]
每份文件重新呼叫 schema.extract_schema（用目前的程式），不必重跑 OCR。
比對：文字 = key_text 相同；地址 = 互相包含且較短者 ≥ 較長者 60%；數字 = 數值相同；統編 = 8 碼相同；電話 = 數字結尾相同（≥ 7 碼）；
日期 = 轉成 ISO 後相同；文件類型 = GT 標題與輸出互相包含。"""
import json
import re
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
W = Path(sys.argv[1]); sys.path.insert(0, str(W))
from schema import extract_schema, parse_date, amount_of   # noqa: E402
from fusion import key_text                               # noqa: E402

rdir, gt_path, S = Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
out_path = Path(sys.argv[5]) if len(sys.argv) > 5 else None
GT = json.loads(gt_path.read_text(encoding="utf-8"))["docs"]
MAP = {"title": "doc_type", "invoice_no": "invoice_no", "date": "date", "period": "period", "buyer": "buyer",
       "buyer_tax_id": "buyer_tax_id", "seller": "seller", "seller_tax_id": "seller_tax_id", "stamp.seller_tax_id": "seller_tax_id",
       "seller_addr": "seller_addr", "stamp.addr": "seller_addr", "seller_phone": "seller_phone", "stamp.phone": "seller_phone",
       "seller_tel": "seller_phone", "subtotal": "subtotal", "tax": "tax", "total": "total", "grand_total": "total",
       "total_words": "total_words", "tax_type": "tax_type", "doc_copy": "doc_copy", "doc_no": "doc_no", "time": "time"}
digits = lambda s: re.sub(r"\D", "", str(s or ""))


def same(slot, gv, sl):
    v = sl.get("value") if sl else None
    if v is None:
        return None
    if slot == "doc_type":
        a, b = key_text(gv), key_text(str(v))
        return a in b or b in a
    if slot in ("seller_tax_id", "buyer_tax_id"):
        return digits(v) == digits(gv)
    if slot == "seller_phone":
        a, b = digits(v), digits(gv)
        return len(b) >= 7 and (a.endswith(b) or b.endswith(a)) and min(len(a), len(b)) >= 7
    if slot == "date":
        p = parse_date(gv)
        return p is not None and p[0] == v
    if slot in ("subtotal", "tax", "total"):
        a, b = amount_of(str(v)), amount_of(gv)
        return a is not None and b is not None and a == b
    if slot == "total_words":
        wv = sl.get("words_value")
        return wv is not None and Decimal(str(wv)) == amount_of(gv)
    if slot == "seller_addr":
        a, b = key_text(str(v)), key_text(gv)
        return (a in b or b in a) and min(len(a), len(b)) >= 0.6 * max(len(a), len(b))
    if slot == "time":
        return digits(v)[:4] == digits(gv)[:4]
    return key_text(str(v)) == key_text(gv)


def item_ok(part, gv, it):
    v = it.get(part)
    if v is None:
        return None
    if part in ("qty", "price", "amount"):
        a, b = amount_of(str(v)), amount_of(gv)
        return a is not None and a == b
    return key_text(v) == key_text(gv)


stats = defaultdict(lambda: {"ok": 0, "wrong": 0, "missing": 0})
rows = []
for did, doc in GT.items():
    p = rdir / f"{did}.json"
    if not p.exists():
        continue
    pages = json.loads(p.read_text(encoding="utf-8"))
    schemas = [extract_schema(r, S) for r in pages]
    for f in doc["fields"]:
        if "n" in f.get("flags", ""):
            continue
        k, gv = f["k"], f["v"]
        page = 0
        if k.startswith("copy2."):
            k, page = k[6:], 1
        if page >= len(schemas):
            continue
        sc = schemas[page]
        m = re.match(r"^r(\d+)\.(desc|qty|price|amount)$", k)
        if m:
            i, part = int(m.group(1)), m.group(2)
            it = sc["items"][i] if i < len(sc["items"]) else {}
            ok = item_ok(part, gv, it)
            slot, got = f"items.{part}", it.get(part)
        elif k in MAP:
            slot = MAP[k]
            sl = next((x for x in sc["slots"] if x["key"] == slot), None)
            if sl is None:                                     # 這類文件沒有這個固定欄位
                stats[slot]["missing"] += 1
                rows.append([did, k, slot, gv, None, "n/a"]); continue
            ok, got = same(slot, gv, sl), sl.get("value")
            if ok is None and sl.get("na") and slot in ("subtotal", "tax"):   # 二聯式 / 收銀機二聯：銷售額與稅額不分列（GT 的「小計」= 含稅總計）
                rows.append([did, k, slot, gv, None, "n/a"]); continue
        else:
            continue
        r = "ok" if ok else ("missing" if ok is None else "wrong")
        stats[slot][r] += 1
        rows.append([did, k, slot, gv, got, r])

tot = {r: sum(s[r] for s in stats.values()) for r in ("ok", "wrong", "missing")}
n = sum(tot.values())
print(f"[{rdir.name} / {S}] 固定欄位 {n} 個 GT 值：正確 {tot['ok']}（{tot['ok'] / max(1, n):.1%}）錯 {tot['wrong']} 缺 {tot['missing']}")
for slot, s in sorted(stats.items(), key=lambda kv: -(kv[1]["ok"] + kv[1]["wrong"] + kv[1]["missing"])):
    m = s["ok"] + s["wrong"] + s["missing"]
    print(f"  {slot:<16} {s['ok']:>2}/{m:<2}  錯 {s['wrong']}  缺 {s['missing']}")
print("-- 錯 / 缺")
for r in rows:
    if r[5] != "ok":
        print(f"  {r[0]} {r[1]:<20} GT={str(r[3])[:24]:<24} 輸出={str(r[4])[:30]:<30} {r[5]}")
if out_path:
    out_path.write_text(json.dumps({"total": tot, "by_slot": stats, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
