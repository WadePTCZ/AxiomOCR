"""Phase 22 計分稽核：同一批預測，用「原本的寬鬆規則」與「嚴格規則」各算一次（差別只在計分）。
python -I strict_eval.py <標籤> --gt GT.json --runs 快取資料夾 [--sys E4] [--out 結果.json]
環境變數 WEBAPP = 產生 schema 的程式資料夾（測試集用凍結的 phase21_results/frozen/p21_webapp，與原本的評分相同）。

寬鬆（= phase21_results/eval_tw21.py，原本報告的數字）：
  值：NFKC、轉繁體、臺→台、去空白與標點 :：,，.。()（）-－/、小寫；相等，或互相包含且長度差 ≤ max(1, 20%)，或金額數值相等。
  key：系統配對的 key 與 GT key 的 fuzz.ratio ≥ 70；好幾組配對中任何一組的值對就算對；多出來的配對不扣分。
嚴格（這次加的）：
  值：只做 NFKC 與去空白（標點、括號、~、至 都要對）。
  key：NFKC、去空白與冒號之後完全相同（「單位」≠「受驗單位」）。
  精確率：系統的每一組配對一對一配到 GT（先嚴格、再寬鬆）；沒有配到的 = 多出來的（FP）。GT 沒列出的合理配對也會算成 FP → 精確率是下界。
  文件層級：整份的配對全對；整份全對而且沒有多出來的配對；核銷欄位全對。
"""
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
ap.add_argument("--gt", required=True)
ap.add_argument("--runs", required=True)
ap.add_argument("--sys", default="E4")
ap.add_argument("--out", default=None)
A = ap.parse_args()
_wp = os.environ.get("WEBAPP", str(PROJ / "webapp"))
sys.path.insert(0, _wp if os.path.isabs(_wp) else str(PROJ / _wp))
os.environ.setdefault("KV_MODE", "conf")
from schema import extract_schema                        # noqa: E402
from trad import to_trad                                 # noqa: E402

GT = json.loads(Path(A.gt).read_text(encoding="utf-8"))["docs"]
RUNS = Path(A.runs)
CHECK = re.compile(r"[Vv✓✔√☑]")
FIELD = {"date_iso": "date", "total": "total", "subtotal": "subtotal", "tax": "tax", "seller": "seller", "seller_tax_id": "seller_tax_id",
         "seller_addr": "seller_addr", "seller_phone": "seller_phone", "buyer": "buyer", "buyer_tax_id": "buyer_tax_id",
         "invoice_no": "invoice_no", "doc_no": "doc_no", "time": "time", "period": "period",
         "from": "from", "to": "to", "vehicle_no": "vehicle_no", "seat": "seat"}


# ---- 寬鬆：與 eval_tw21.py 完全相同 ----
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


def key_lenient(pk, gk):
    return fuzz.ratio(nz(pk), nz(gk)) >= 70


# ---- 嚴格 ----
def ns(t):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(t or "")))


def nk(t):
    return re.sub(r"[\s:：]", "", unicodedata.normalize("NFKC", str(t or "")))


def same_strict(p, g):
    return bool(ns(p)) and ns(p) == ns(g)


def key_strict(pk, gk):
    return nk(pk) == nk(gk)


def match(sys_pairs, gt_pairs, kfn, vfn):
    """一對一配對（貪婪：GT 依序找第一個還沒用過、key 與值都符合的系統配對）。回傳 GT 每一項有沒有配到、用掉的系統配對。"""
    used, ok = set(), []
    for g in gt_pairs:
        hit = None
        for j, p in enumerate(sys_pairs):
            if j not in used and kfn(p["key"], g["key"]) and vfn(p["value"], g["value"]):
                hit = j
                break
        if hit is not None:
            used.add(hit)
        ok.append(hit is not None)
    return ok, used


agg = defaultdict(float)
per_doc = {}
ITEMS = {}
for did, g in GT.items():
    f = RUNS / f"{Path(g.get('file', did)).stem}.json"
    if not f.exists():
        f = RUNS / f"{did}.json"
    if not f.exists():
        continue
    d = json.loads(f.read_text(encoding="utf-8"))
    pages = d["pages"]
    scs = [extract_schema(pg, A.sys) for pg in pages]
    pairs = [p for sc in scs for p in sc.get("pairs") or [] if p.get("value") not in (None, "")]
    slots = {}
    for sc in scs:
        for s in sc["slots"]:
            if s.get("value") is not None and s["key"] not in slots:
                slots[s["key"]] = s
    gpairs = [gp for gp in g.get("pairs") or [] if gp.get("value") not in (None, "") and "□" not in str(gp["value"])
              and len(str(gp["value"])) <= 40 and not gp.get("signature")]
    r = defaultdict(int)
    # 寬鬆（原本）：任何一組 key 相近的配對值對就算對；勾選框的等價規則照舊
    for gp in gpairs:
        hit = [p for p in pairs if key_lenient(p["key"], gp["key"])]
        ok = any(same(p["value"], gp["value"]) for p in hit)
        if not ok and CHECK.fullmatch(unicodedata.normalize("NFKC", str(gp["value"])).strip()):
            ok = any(p.get("how") == "checkbox" and any(same(v, gp["key"]) for v in str(p["value"]).split("、")) for p in pairs)
        r["pair_ok_lenient"] += ok
    r["pairs"] = len(gpairs)
    r["sys_pairs"] = len(pairs)
    ok_s, used_s = match(pairs, gpairs, key_strict, same_strict)
    for j, (gp, o) in enumerate(zip(gpairs, ok_s)):
        ITEMS[f"{did}|pair|{j}|{gp['key']}"] = bool(o)
    ok_m, _ = match(pairs, gpairs, key_lenient, same_strict)
    ok_l, used_l = match(pairs, gpairs, key_lenient, same)
    r["pair_ok_strict"] = sum(ok_s)
    r["pair_ok_keylenient_valstrict"] = sum(ok_m)
    r["pair_ok_onetoone_lenient"] = sum(ok_l)
    r["fp_lenient"] = len(pairs) - len(used_l)
    r["fp_strict"] = len(pairs) - len(used_s)
    for gk, sk in FIELD.items():
        gv = (g.get("fields") or {}).get(gk)
        if gv in (None, "") or "□" in str(gv):
            continue
        r["fields"] += 1
        sv = (slots.get(sk) or {}).get("value")
        r["field_ok_lenient"] += sv is not None and (str(sv) == str(gv) if gk == "date_iso" else same(str(sv), str(gv)))
        fs = sv is not None and (str(sv) == str(gv) if gk == "date_iso" else same_strict(str(sv), str(gv)))
        r["field_ok_strict"] += fs
        ITEMS[f"{did}|field|{gk}"] = bool(fs)
    r["doc_pairs_all_lenient"] = int(r["pairs"] > 0 and r["pair_ok_lenient"] == r["pairs"])
    r["doc_pairs_all_strict"] = int(r["pairs"] > 0 and r["pair_ok_strict"] == r["pairs"])
    r["doc_clean_strict"] = int(r["doc_pairs_all_strict"] and r["fp_strict"] == 0)
    r["doc_fields_all_strict"] = int(r["fields"] > 0 and r["field_ok_strict"] == r["fields"])
    r["doc_fields_all_lenient"] = int(r["fields"] > 0 and r["field_ok_lenient"] == r["fields"])
    per_doc[did] = dict(r)
    for k, v in r.items():
        agg[k] += v
n = len(per_doc)
P = max(1, agg["pairs"])
F = max(1, agg["fields"])
S = max(1, agg["sys_pairs"])
res = {"tag": A.tag, "sys": A.sys, "n_docs": n, "pairs": int(agg["pairs"]), "sys_pairs": int(agg["sys_pairs"]), "fields": int(agg["fields"]),
       "pair_recall_lenient": agg["pair_ok_lenient"] / P, "pair_recall_onetoone_lenient": agg["pair_ok_onetoone_lenient"] / P,
       "pair_recall_keylenient_valstrict": agg["pair_ok_keylenient_valstrict"] / P, "pair_recall_strict": agg["pair_ok_strict"] / P,
       "pair_precision_lenient": (agg["sys_pairs"] - agg["fp_lenient"]) / S, "pair_precision_strict": (agg["sys_pairs"] - agg["fp_strict"]) / S,
       "field_lenient": agg["field_ok_lenient"] / F, "field_strict": agg["field_ok_strict"] / F,
       "docs_pairs_all_lenient": agg["doc_pairs_all_lenient"] / max(1, n), "docs_pairs_all_strict": agg["doc_pairs_all_strict"] / max(1, n),
       "docs_clean_strict": agg["doc_clean_strict"] / max(1, n), "docs_fields_all_lenient": agg["doc_fields_all_lenient"] / max(1, n),
       "docs_fields_all_strict": agg["doc_fields_all_strict"] / max(1, n), "per_doc": per_doc, "items": ITEMS}
rl, rs = res["pair_recall_lenient"], res["pair_recall_strict"]
print(f"[{A.tag} {A.sys}] {n} 份、GT 配對 {res['pairs']}、系統配對 {res['sys_pairs']}、核銷欄位 {res['fields']}")
print(f"  配對召回：寬鬆（原本）{rl:.1%} → 一對一寬鬆 {res['pair_recall_onetoone_lenient']:.1%} → key 寬鬆＋值嚴格 {res['pair_recall_keylenient_valstrict']:.1%} → 嚴格 {rs:.1%}")
print(f"  配對精確率：寬鬆 {res['pair_precision_lenient']:.1%}、嚴格 {res['pair_precision_strict']:.1%}（GT 沒列出的合理配對也算多出來 → 下界）")
print(f"  核銷欄位：寬鬆 {res['field_lenient']:.1%}、嚴格 {res['field_strict']:.1%}")
print(f"  文件層級：配對全對 寬鬆 {res['docs_pairs_all_lenient']:.1%} / 嚴格 {res['docs_pairs_all_strict']:.1%}；全對且沒有多出來的配對 {res['docs_clean_strict']:.1%}；"
      f"核銷欄位全對 寬鬆 {res['docs_fields_all_lenient']:.1%} / 嚴格 {res['docs_fields_all_strict']:.1%}")
if A.out:
    Path(A.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
