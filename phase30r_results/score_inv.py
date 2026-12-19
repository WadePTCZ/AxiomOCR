"""Phase 30R：發票樣本（參考資料/20261218/發票樣本，19 份）的計分——依 Phase 30 指南 §7.3 重寫（原本的 score30.py 不在本機）。
python -I score_inv.py <快取資料夾（run_unseen.py 的輸出）> [--gt GT 資料夾] [--out 結果.json] [--slot_value display|value] [--show]
環境變數 WEBAPP = 用哪一版的程式重算 schema（每個系統用自己的程式）。

GT：每份一個巢狀 JSON；葉節點（路徑, 值）；值為 null 或空字串的不算；浮點整數寫成整數。沒有影像的 GT（出差報告…）略過。
系統的配對（三種，與指南 §2.1 同名）：
  rules        schema 的配對裡 how ≠ learned 的
  rules+GBDT   schema 的全部配對（現行部署：規則 ＋ kv_linker，learned 只用在「其他」類）
  E4full       E4 的固定欄位（schema.LABEL 的中文名稱當 key）＋ 明細（desc / qty / price / amount / spec / part → 品名 / 數量 / 單價 / 金額 / 規格 / 料號）＋ 全部配對
指標（§7.3）：
  V        值出現在系統配對的值裡（不管 key；一對一）
  KV       值對、而且系統的 key 與 GT 路徑中任何一層的 key 寬鬆相符（互相包含或 fuzz.ratio ≥ 70；「總計」對得上「總計.數字」）；一對一
  一對一    GT 依序找第一個還沒用過、符合的系統配對
  精確率    系統配對的值對得上這份 GT 的某個值的比例（GT 沒列出的合理配對也算錯 → 下界）
  micro / macro（每份平均）/ 不含大型報告（S01&S02 濃度比測，238 個值）；OCR 上限 = 值出現在 E1 全文的比例
值的比對（寬鬆，沿用 Phase 22 strict_eval.py）：NFKC ＋ 簡轉繁 ＋ 臺→台 ＋ 去空白與標點後相等，或互相包含且長度差 ≤ max(1, 20%)，或金額數值相等。
指南沒有寫明、要用 Phase 22 版（= Phase 30 的現行）校準的細節：固定欄位用 value 還是 display（--slot_value）。"""
import argparse
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
ap = argparse.ArgumentParser()
ap.add_argument("runs")
ap.add_argument("--gt", default=str(PROJ / "參考資料" / "20261218" / "發票樣本" / "GT"))
ap.add_argument("--out")
ap.add_argument("--slot_value", default="value", choices=["display", "value"])
ap.add_argument("--doc_type", type=int, default=1, help="E4full 是否包含「文件類型」固定欄位（校準用）")
ap.add_argument("--show", action="store_true")
A = ap.parse_args()
sys.path.insert(0, os.environ.get("WEBAPP", str(PROJ / "webapp")))
os.environ.setdefault("KV_MODE", "conf")
from schema import extract_schema, LABEL                 # noqa: E402
from trad import to_trad                                 # noqa: E402

BIG = "S01&S02_P022-濃度比測-20251217"
ITEM_ZH = {"desc": "品名", "qty": "數量", "price": "單價", "amount": "金額", "spec": "規格", "part": "料號"}


def nfc(s):
    return unicodedata.normalize("NFC", s)


def leaves(x, p=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{p}.{k}" if p else k)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{p}[{i}]")
    elif x is not None and not isinstance(x, bool) and not (isinstance(x, str) and x.strip() == ""):   # 布林旗標不是印出來的字（校準：618 個值）
        if isinstance(x, float) and x.is_integer():
            x = int(x)
        yield p, x


def nz(t):
    """與 Phase 22 strict_eval.py 的 nz 完全相同。"""
    t = unicodedata.normalize("NFKC", to_trad(str(t if t is not None else ""))).replace("臺", "台")
    t = re.sub(r"[(（]\s*股\s*[)）]", "股份有限", t)
    return re.sub(r"[\s:：,，.。()（）\-－/]", "", t).lower()


def amt(t):
    m = re.findall(r"\d[\d,]*(?:\.\d+)?", unicodedata.normalize("NFKC", str(t if t is not None else "")))
    try:
        return float(m[-1].replace(",", "")) if m else None
    except ValueError:
        return None


def same(p, g):
    """寬鬆比對：與 Phase 22 strict_eval.py 的 same 完全相同。"""
    a, b = nz(p), nz(g)
    if not a or not b:
        return False
    if a == b or ((a in b or b in a) and abs(len(a) - len(b)) <= max(1, 0.2 * len(b))):
        return True
    x, y = amt(p), amt(g)
    return x is not None and y is not None and x == y and re.fullmatch(r"[\d,.\s元$NT＄]*", unicodedata.normalize("NFKC", str(g)).strip()) is not None


def kn(t):
    return nz(t)


def key_ok(sys_key, path):
    """系統的 key 與 GT 路徑的任何一層寬鬆相符（互相包含或 fuzz.ratio ≥ 70）。"""
    a = kn(sys_key)
    if not a:
        return False
    for lvl in path.split("."):
        b = kn(re.sub(r"\[\d+\]", "", lvl))
        if b and (a in b or b in a or fuzz.ratio(a, b) >= 70):
            return True
    return False


def match(gvals, sys_pairs, need_key):
    used = set()
    ok = []
    for path, g in gvals:
        hit = None
        for j, (k, v) in enumerate(sys_pairs):
            if j in used or not same(v, g):
                continue
            if need_key and not key_ok(k, path):
                continue
            hit = j
            break
        if hit is not None:
            used.add(hit)
        ok.append(hit is not None)
    return ok


def systems(pages):
    scs = [extract_schema(pg, "E4") for pg in pages]
    pairs = [(p["key"], p["value"], p.get("how")) for sc in scs for p in sc.get("pairs") or [] if p.get("value") not in (None, "")]
    rules = [(k, v) for k, v, how in pairs if how != "learned"]
    allp = [(k, v) for k, v, _ in pairs]
    full = []
    for sc in scs:
        for s in sc["slots"]:
            v = s.get(A.slot_value) if s.get(A.slot_value) is not None else s.get("value")
            if v is not None and (A.doc_type or s["key"] != "doc_type"):
                full.append((LABEL.get(s["key"], s["key"]), v))
        for it in sc.get("items") or []:
            for k, zh in ITEM_ZH.items():
                if it.get(k) not in (None, ""):
                    full.append((zh, it[k]))
    return {"rules": rules, "rules+GBDT": allp, "E4full": full + allp}


res = {"per_doc": {}, "items": {}, "slot_value": A.slot_value}
runs = Path(A.runs)
for gf in sorted(Path(A.gt).glob("*.json")):
    stem = nfc(gf.stem)
    rf = next((f for f in runs.glob("*.json") if nfc(f.stem) == stem), None)
    if rf is None:
        continue
    gvals = list(leaves(json.loads(gf.read_text(encoding="utf-8"))))
    pages = json.loads(rf.read_text(encoding="utf-8"))["pages"]
    ocr = nz(" ".join(ln["text"] for pg in pages for ln in pg.get("lines") or []))
    d = {"n": len(gvals), "ocr": sum(bool(nz(g)) and nz(g) in ocr for _, g in gvals)}
    for name, sp in systems(pages).items():
        v = match(gvals, sp, False)
        kv = match(gvals, sp, True)
        prec = sum(any(same(val, g) for _, g in gvals) for _, val in sp)
        d[name] = {"V": sum(v), "KV": sum(kv), "pairs": len(sp), "prec_ok": prec}
        for i, (x, y) in enumerate(zip(v, kv)):
            res["items"][f"{stem}|{i}|{name}"] = [bool(x), bool(y)]
    res["per_doc"][stem] = d


def agg(docs, name):
    n = sum(res["per_doc"][d]["n"] for d in docs)
    r = {k: sum(res["per_doc"][d][name][k] for d in docs) for k in ("V", "KV", "pairs", "prec_ok")}
    macro = sum(res["per_doc"][d][name]["KV"] / res["per_doc"][d]["n"] for d in docs) / max(1, len(docs))
    return {"n": n, "V": r["V"] / n, "KV": r["KV"] / n, "KV_macro": macro, "pairs": r["pairs"], "prec": r["prec_ok"] / max(1, r["pairs"])}


docs = sorted(res["per_doc"])
small = [d for d in docs if d != BIG]
res["agg"] = {}
n_all = sum(res["per_doc"][d]["n"] for d in docs)
res["ocr_upper"] = sum(res["per_doc"][d]["ocr"] for d in docs) / max(1, n_all)
print(f"{len(docs)} 份、{n_all} 個值；OCR 上限 {res['ocr_upper']:.1%}（固定欄位用 {A.slot_value}）")
for name in ("rules", "rules+GBDT", "E4full"):
    a, b = agg(docs, name), agg(small, name)
    res["agg"][name] = {"all": a, "no_big": b}
    print(f"  {name:11s} V {a['V']:.1%}｜KV micro {a['KV']:.1%}、macro {a['KV_macro']:.1%}、不含大型報告 {b['KV']:.1%}｜配對 {a['pairs']}、精確率 {a['prec']:.1%}")
if A.show:
    for d in docs:
        x = res["per_doc"][d]
        print(f"    {d[:28]:30s} {x['n']:4d}  E4full KV {x['E4full']['KV']:3d}（{x['E4full']['KV'] / x['n']:.0%}）  配對 KV {x['rules+GBDT']['KV']:3d}")
if A.out:
    Path(A.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
