"""Phase 20（113 / 114）：台灣發票收據 15 張的評分（GT：phase20_results/tw_gt.json；管線快取：phase20_results/tw_runs）。
每份文件重新呼叫 schema.extract_schema（用目前的程式），不必重跑 OCR。
指標：
  pairs：GT 的每一組「印出來的 key → value」（value 不是 null 的）→ 我們的配對裡有沒有 key 相似（rapidfuzz ratio ≥ 70，去空白 / 冒號）
         而且 value 相同（正規化後相同、互相包含且長度差 ≤ 20%、或金額數值相同）的一組
  fields：核銷欄位（日期、總計、賣方、統編、發票號碼、單號、時間、買受人…）與 schema 的欄位比
  讀得到：GT 的值有沒有出現在整頁 OCR 的某一行（區分「沒讀到」與「讀到但沒配對 / 放錯」）
python -I eval_tw.py [標籤] → phase20_results/eval_tw.json
[2026-12-09] 比對時「臺 = 台」、「(股) = 股份有限」（同一個字 / 公司名的法定簡寫，不算錯）；
環境變數 WEBAPP=程式資料夾（預設 webapp；output\\webapp 是 Phase 19 的程式 = 基準）。"""
import json
import os
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from rapidfuzz import fuzz

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / os.environ.get("WEBAPP", "webapp")))
from schema import extract_schema                        # noqa: E402
from trad import to_trad                                 # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "base"
os.environ.setdefault("KV_MODE", "conf")
GT = json.loads((PROJ / "phase20_results" / "tw_gt.json").read_text(encoding="utf-8"))["docs"]
RUNS = PROJ / "phase20_results" / "tw_runs"


def nz(t):
    t = unicodedata.normalize("NFKC", to_trad(str(t or ""))).replace("臺", "台")
    t = re.sub(r"[(（]\s*股\s*[)）]", "股份有限", t)
    return re.sub(r"[\s:：,，.。()（）\-－/]", "", t).lower()


def amt(t):
    m = re.findall(r"\d[\d,]*(?:\.\d+)?", unicodedata.normalize("NFKC", str(t or "")))
    try:
        return float(m[-1].replace(",", "")) if m else None
    except ValueError:
        return None


def same(p, g):
    a, b = nz(p), nz(g)
    if not a or not b:
        return False
    if a == b or ((a in b or b in a) and abs(len(a) - len(b)) <= max(1, 0.2 * len(b))):
        return True
    x, y = amt(p), amt(g)
    return x is not None and y is not None and x == y and re.fullmatch(r"[\d,.\s元$NT＄]*", unicodedata.normalize("NFKC", str(g)).strip()) is not None


FIELD = {"date_iso": "date", "total": "total", "subtotal": "subtotal", "tax": "tax", "seller": "seller", "seller_tax_id": "seller_tax_id",
         "seller_addr": "seller_addr", "seller_phone": "seller_phone", "buyer": "buyer", "buyer_tax_id": "buyer_tax_id",
         "invoice_no": "invoice_no", "doc_no": "doc_no", "time": "time", "period": "period",
         "from": "from", "to": "to", "vehicle_no": "vehicle_no", "seat": "seat"}
agg = defaultdict(int)
per_doc, examples = {}, []
for did, g in GT.items():
    f = RUNS / f"{did}.json"
    if not f.exists():
        continue
    d = json.loads(f.read_text(encoding="utf-8"))
    pages = d["pages"]
    scs = [extract_schema(pg, "E4") for pg in pages]
    pairs = [p for sc in scs for p in sc.get("pairs") or []]
    slots = {}
    for sc in scs:
        for s in sc["slots"]:
            if s.get("value") is not None and s["key"] not in slots:
                slots[s["key"]] = s
    alltext = " ".join(ln["text"] for pg in pages for ln in pg.get("lines") or [])
    r = defaultdict(int)
    for gp in g.get("pairs") or []:
        # 不算：沒有填值的 key、GT 看不清的字（□）、超過 40 字的長文（注意事項 / 說明，不是欄位）
        if gp.get("value") in (None, "") or "□" in str(gp["value"]) or len(str(gp["value"])) > 40:
            continue
        r["pairs"] += 1
        r["pair_read"] += nz(gp["value"]) in nz(alltext)
        hit = [p for p in pairs if p.get("value") and fuzz.ratio(nz(p["key"]), nz(gp["key"])) >= 70]
        ok = any(same(p["value"], gp["value"]) for p in hit)
        r["pair_key"] += bool(hit)
        r["pair_ok"] += ok
        if not ok and len(examples) < 40:
            examples.append({"doc": did, "key": gp["key"], "gt": gp["value"], "pred": [(p["key"], p["value"]) for p in hit][:2]})
    for gk, sk in FIELD.items():
        gv = (g.get("fields") or {}).get(gk)
        if gv in (None, "") or "□" in str(gv):
            continue
        r["fields"] += 1
        sv = (slots.get(sk) or {}).get("value")
        ok = sv is not None and (str(sv) == str(gv) if gk == "date_iso" else same(str(sv), str(gv)))
        r["field_ok"] += ok
        r["field_read"] += nz(gv) in nz(alltext) or gk == "date_iso"
        if not ok and len(examples) < 80:
            examples.append({"doc": did, "field": gk, "gt": gv, "pred": sv})
    per_doc[did] = dict(r)
    for k, v in r.items():
        agg[k] += v
res = {"pairs": agg["pairs"], "pair_ok": agg["pair_ok"] / max(1, agg["pairs"]), "pair_key_found": agg["pair_key"] / max(1, agg["pairs"]),
       "pair_value_readable": agg["pair_read"] / max(1, agg["pairs"]), "fields": agg["fields"], "field_ok": agg["field_ok"] / max(1, agg["fields"]),
       "field_readable": agg["field_read"] / max(1, agg["fields"])}
print(f"台灣 15 張（{TAG}）：key → value {agg['pair_ok']}/{agg['pairs']} = {res['pair_ok']:.1%}（key 找到 {res['pair_key_found']:.1%}；"
      f"值在 OCR 裡讀得到 {res['pair_value_readable']:.1%}）｜核銷欄位 {agg['field_ok']}/{agg['fields']} = {res['field_ok']:.1%}（讀得到 {res['field_readable']:.1%}）")
for did, r in per_doc.items():
    print(f"   {did:<14} 配對 {r.get('pair_ok', 0)}/{r.get('pairs', 0)}  欄位 {r.get('field_ok', 0)}/{r.get('fields', 0)}")
out = Path(__file__).with_name("eval_tw.json")
old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
old[TAG] = res | {"per_doc": per_doc, "examples": examples}
out.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
