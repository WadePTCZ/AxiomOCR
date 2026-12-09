"""Phase 21：台灣單據的評分（與 phase20_results/eval_tw.py 相同的規則，數字可以直接比），另外存每一項的對錯（成對 McNemar 用）。
python -I eval_tw21.py <標籤> [--gt GT.json] [--runs 快取資料夾] [--out 結果.json]
  預設：GT = phase20_results/tw_gt.json（台灣 15 張，開發集）、快取 = phase20_results/tw_runs、結果 = phase21_results/eval_tw21.json
指標：pairs（GT 的每一組「印出來的 key → value」）、fields（核銷欄位），規則見 eval_tw.py；環境變數 WEBAPP=程式資料夾。
[Phase 21 ④] 勾選框的等價規則（測試集評分前加上）：GT「選項 → V/✓」＝ 系統「群組標籤 → 該選項」（how = checkbox）。"""
import argparse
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
ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("--gt", default=str(PROJ / "phase20_results" / "tw_gt.json"))
ap.add_argument("--runs", default=str(PROJ / "phase20_results" / "tw_runs"))
ap.add_argument("--out", default=str(Path(__file__).with_name("eval_tw21.json")))
A = ap.parse_args()
_wp = os.environ.get("WEBAPP", "webapp")
sys.path.insert(0, _wp if os.path.isabs(_wp) else str(PROJ / _wp))
os.environ.setdefault("KV_MODE", "conf")
from schema import extract_schema                        # noqa: E402
from trad import to_trad                                 # noqa: E402

GT = json.loads(Path(A.gt).read_text(encoding="utf-8"))["docs"]
RUNS = Path(A.runs)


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


CHECK = re.compile(r"[Vv✓✔√☑]")
FIELD = {"date_iso": "date", "total": "total", "subtotal": "subtotal", "tax": "tax", "seller": "seller", "seller_tax_id": "seller_tax_id",
         "seller_addr": "seller_addr", "seller_phone": "seller_phone", "buyer": "buyer", "buyer_tax_id": "buyer_tax_id",
         "invoice_no": "invoice_no", "doc_no": "doc_no", "time": "time", "period": "period",
         "from": "from", "to": "to", "vehicle_no": "vehicle_no", "seat": "seat"}
agg = defaultdict(int)
per_doc, items, examples = {}, {}, []
for did, g in GT.items():
    f = RUNS / f"{Path(g.get('file', did)).stem}.json"
    if not f.exists():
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
    for j, gp in enumerate(g.get("pairs") or []):
        if gp.get("value") in (None, "") or "□" in str(gp["value"]) or len(str(gp["value"])) > 40:
            continue
        r["pairs"] += 1
        r["pair_read"] += nz(gp["value"]) in nz(alltext)
        hit = [p for p in pairs if p.get("value") and fuzz.ratio(nz(p["key"]), nz(gp["key"])) >= 70]
        ok = any(same(p["value"], gp["value"]) for p in hit)
        if not ok and CHECK.fullmatch(unicodedata.normalize("NFKC", str(gp["value"])).strip()):
            # [Phase 21 ④，測試集評分前寫定] GT 記成「選項 → V」（PROTOCOL §5 允許的寫法）：系統記成「群組標籤 → 勾選的選項」
            # （how = checkbox，好幾個選項用「、」連接）時，選項與 GT 的 key 相同也算對
            cb = [p for p in pairs if p.get("how") == "checkbox" and p.get("value")
                  and any(same(v, gp["key"]) for v in str(p["value"]).split("、"))]
            ok, hit = bool(cb), hit or cb
        r["pair_key"] += bool(hit)
        r["pair_ok"] += ok
        items[f"{did}|pair|{j}|{gp['key']}"] = bool(ok)
        if not ok and len(examples) < 60:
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
        items[f"{did}|field|{gk}"] = bool(ok)
        if not ok and len(examples) < 120:
            examples.append({"doc": did, "field": gk, "gt": gv, "pred": sv})
    per_doc[did] = dict(r)
    for k, v in r.items():
        agg[k] += v
res = {"pairs": agg["pairs"], "pair_ok": agg["pair_ok"] / max(1, agg["pairs"]), "pair_key_found": agg["pair_key"] / max(1, agg["pairs"]),
       "pair_value_readable": agg["pair_read"] / max(1, agg["pairs"]), "fields": agg["fields"], "field_ok": agg["field_ok"] / max(1, agg["fields"]),
       "field_readable": agg["field_read"] / max(1, agg["fields"]), "n_docs": len(per_doc)}
print(f"[{A.tag}] {len(per_doc)} 份：key → value {agg['pair_ok']}/{agg['pairs']} = {res['pair_ok']:.1%}（key 找到 {res['pair_key_found']:.1%}；"
      f"值在 OCR 裡讀得到 {res['pair_value_readable']:.1%}）｜核銷欄位 {agg['field_ok']}/{agg['fields']} = {res['field_ok']:.1%}（讀得到 {res['field_readable']:.1%}）")
out = Path(A.out)
old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
old[A.tag] = res | {"per_doc": per_doc, "items": items, "examples": examples}
out.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
