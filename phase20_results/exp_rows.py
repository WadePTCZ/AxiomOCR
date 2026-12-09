"""Phase 20（124）：論文〈自然場景下繁體中文營養標示之強健性 OCR 後處理演算法研究〉（文化大學資工碩論，2026）的
「動態中心點行聚類」（cy = (ymin + ymax) / 2；T = α × 全圖平均字高；依 cy 由上而下，與目前這一列的平均 cy 差 ≤ T 就併入；列內依 xmin 排序）
接進我們管線裡三個「分列」的地方，做成對比較（每個 GT 項目的對錯 → 對基準做 McNemar 精確檢定，雙尾二項）：
 A. kv_link 的「同一列」判斷（key → value 配對）
    pair（基準：兩兩判斷，垂直重疊 ≥ 0.5 或中心差 ≤ 0.6 × 中位字高 ＋ 0.05 × 水平距離）
    paper（同一個聚類列）/ or（兩者其一）/ and（兩者都要）；α ∈ {0.2, 0.3, 0.4, 0.5, 0.6, 0.8}（論文 4.6.2 掃 0.2–0.8）
    資料：VAT / WildReceipt / CORD test（Phase 17 OCR 快取，值的區域對）、CORD dev（GT 框）、台灣 15 張（key → value、固定欄位）
 B. items_anchor 的分列（CORD test 明細：品名找到、品名 ＋ 金額都對）
    cur（基準：0.6 × 中位字高、跟所有列比）/ paper（α × 平均字高、只跟目前這一列比）
 C. 交通票證的閱讀順序（台灣 15 張固定欄位）：rows（論文，α = 0.4，基準）/ naive（框的 (y0, x0) 排序）/ rows α 掃描
注意：VAT / WildReceipt / CORD / 台灣 15 張都是開發集（規則是看著它們調的）；這裡比的是「換分列方法」本身。
python -I exp_rows.py → phase20_results/exp_rows.json"""
import glob
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

from rapidfuzz import fuzz
from scipy.stats import binomtest

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
os.environ["KV_MODE"] = "conf"
for k in ("KV_ROWS", "KV_ALPHA", "ITEMS_ROWS", "ITEMS_ALPHA", "TRANSPORT_ORDER", "TRANSPORT_ALPHA"):
    os.environ.pop(k, None)


def part(path, marker, argv):
    """執行評分腳本到 marker 為止（只要函式與 GT 讀取器，不跑它的評分迴圈）。"""
    src = path.read_text(encoding="utf-8").split(marker)[0]
    m = type(sys)(path.stem + "_part")
    m.__file__ = str(path)
    old = sys.argv
    sys.argv = [str(path)] + argv
    exec(compile(src, str(path), "exec"), m.__dict__)
    sys.argv = old
    return m


EK = part(PROJ / "phase19_results" / "eval_kv.py", "report = {}\nfor ds in ONLY:", ["ocr"])
ET = part(PROJ / "phase20_results" / "eval_tw.py", "agg = defaultdict(int)", ["_exp"])
kv_link = EK.kv_link
from PIL import Image                                       # noqa: E402
from schema import extract_schema                           # noqa: E402  （eval_tw 已把 webapp 放進 sys.path）

# ---------------------------------------------------------------- 資料（只讀一次）
KV = {}
for ds, mode in (("VAT", "ocr"), ("WildReceipt", "ocr"), ("CORD", "ocr"), ("CORDdev", "gt")):
    docs = []
    for did, img, glines, gprs in EK.GT[ds]():
        if not gprs:
            continue
        if mode == "gt":
            docs.append((glines, gprs))
            continue
        cache = EK.RUNS / ds / f"{did}.json"
        if not cache.exists():
            continue
        r = json.loads(cache.read_text(encoding="utf-8"))
        if len(r["pages"]) != 1:
            continue
        pg = r["pages"][0]
        if ds == "CORD":
            j = json.loads(Path(glob.glob(str(EK.DS / "CORD A Consolidated Receipt Dataset for Post-OCR Parsing" / "CORD-1k-001" / "CORD" / "test"
                                               / "json" / f"{did}.json"))[0]).read_text(encoding="utf-8"))
            s = pg["width"] / j["meta"]["image_size"]["width"]
        else:
            s = pg["width"] / Image.open(EK.local(r["image"])).size[0]
        docs.append(([{"box": [v / s for v in ln["box"]], "text": ln["text"] or ""} for ln in pg["lines"] if ln.get("box")], gprs))
    KV[ds] = docs
TW = {did: (g, json.loads((ET.RUNS / f"{did}.json").read_text(encoding="utf-8"))["pages"]) for did, g in ET.GT.items()
      if (ET.RUNS / f"{did}.json").exists()}
CORD_GT = {Path(j).stem: j for j in glob.glob(str(PROJ / "dataset" / "CORD A Consolidated Receipt Dataset for Post-OCR Parsing" / "CORD-1k-00*" /
                                                    "CORD" / "test" / "json" / "*.json"))}
CORD_PAGES = []
for p in sorted((PROJ / "phase17_results" / "runs" / "CORD").glob("*.json")):
    if p.name.endswith(".e5p.json") or p.stem not in CORD_GT:
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    if d["pages"]:
        CORD_PAGES.append((p.stem, d["pages"][0], json.loads(Path(CORD_GT[p.stem]).read_text(encoding="utf-8"))))


# ---------------------------------------------------------------- 每個 GT 項目的對錯
def kv_flags(ds):
    out = []
    for lines, gprs in KV[ds]:
        pred = kv_link.pairs(lines)
        for g in gprs:
            withv = [p for p in pred if EK.hit(p["key_box"], g["key_box"]) and p["value"] is not None]
            out.append(any(any(EK.hit(p["value_box"], vb) for vb in g["value_boxes"]) for p in withv))
    return out


def tw_flags():
    pf, ff = [], []
    for did, (g, pages) in TW.items():
        scs = [extract_schema(pg, "E4") for pg in pages]
        prs = [p for sc in scs for p in sc.get("pairs") or []]
        slots = {}
        for sc in scs:
            for s in sc["slots"]:
                if s.get("value") is not None and s["key"] not in slots:
                    slots[s["key"]] = s
        for gp in g.get("pairs") or []:
            if gp.get("value") in (None, "") or "□" in str(gp["value"]) or len(str(gp["value"])) > 40:
                continue
            hit = [p for p in prs if p.get("value") and fuzz.ratio(ET.nz(p["key"]), ET.nz(gp["key"])) >= 70]
            pf.append(any(ET.same(p["value"], gp["value"]) for p in hit))
        for gk, sk in ET.FIELD.items():
            gv = (g.get("fields") or {}).get(gk)
            if gv in (None, "") or "□" in str(gv):
                continue
            sv = (slots.get(sk) or {}).get("value")
            ff.append(sv is not None and (str(sv) == str(gv) if gk == "date_iso" else ET.same(str(sv), str(gv))))
    return pf, ff


def items_flags():
    import re
    nzi = lambda t: re.sub(r"[^0-9a-z]", "", (t or "").lower())     # noqa: E731

    def num(t):
        t = re.sub(r"[^\d.,]", "", str(t or ""))
        if not t:
            return None
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", t):
            return float(re.sub(r"[.,]", "", t))
        try:
            return float(t.replace(",", ""))
        except ValueError:
            return None
    name, both = [], []
    for stem, page, g in CORD_PAGES:
        groups = defaultdict(dict)
        for ln in g["valid_line"]:
            if ln["category"] in ("menu.nm", "menu.cnt", "menu.price"):
                k = ln["category"].split(".")[1]
                groups[ln["group_id"]][k] = (groups[ln["group_id"]].get(k, "") + " " + " ".join(w["text"] for w in ln["words"])).strip()
        gts = [x for x in groups.values() if x.get("nm")]
        items = extract_schema(page, "E4").get("items") or []
        preds = [{"nm": " ".join(str(x) for x in (it.get("part"), it.get("desc"), it.get("spec")) if x), "amt": it.get("amount") or it.get("price")}
                 for it in items]
        used = set()
        for gi in gts:
            best = max(((fuzz.ratio(nzi(gi["nm"]), nzi(pi["nm"])), j) for j, pi in enumerate(preds) if j not in used), default=(0, -1))
            ok = best[0] >= 80
            if ok:
                used.add(best[1])
            name.append(ok)
            both.append(ok and num(gi.get("price")) is not None and num(gi.get("price")) == num(preds[best[1]]["amt"]))
    return name, both


def mcnemar(base, var):
    b = sum(x and not y for x, y in zip(base, var))
    c = sum(y and not x for x, y in zip(base, var))
    return {"worse": b, "better": c, "p": round(binomtest(min(b, c), b + c, 0.5).pvalue, 4) if b + c else 1.0}


def summarize(flags):
    return {k: round(sum(v) / max(1, len(v)), 4) for k, v in flags.items()}


# ---------------------------------------------------------------- A. KV 配對的同一列判斷
def run_kv(env):
    for k in ("KV_ROWS", "KV_ALPHA"):
        os.environ.pop(k, None)
    os.environ.update(env)
    f = {ds: kv_flags(ds) for ds in KV}
    f["TW_pairs"], f["TW_fields"] = tw_flags()
    return f


results = {"A_kv_rows": {}, "B_items_rows": {}, "C_transport_order": {}}
t0 = time.time()
base = run_kv({})
results["A_kv_rows"]["pair（基準）"] = {"acc": summarize(base), "n": {k: len(v) for k, v in base.items()}}
print(f"A 基準 pair：{summarize(base)}（{time.time() - t0:.0f}s）", flush=True)
for mode in ("paper", "or", "and"):
    for a in ("0.2", "0.3", "0.4", "0.5", "0.6", "0.8"):
        f = run_kv({"KV_ROWS": mode, "KV_ALPHA": a})
        r = {"acc": summarize(f), "mcnemar": {k: mcnemar(base[k], f[k]) for k in f}}
        pooled = [x for k in KV for x in base[k]], [x for k in KV for x in f[k]]
        r["mcnemar"]["KV 合併"] = mcnemar(*pooled)
        results["A_kv_rows"][f"{mode} α={a}"] = r
        print(f"A {mode} α={a}：{r['acc']}；KV 合併 {r['mcnemar']['KV 合併']}；台灣配對 {r['mcnemar']['TW_pairs']}", flush=True)
for k in ("KV_ROWS", "KV_ALPHA"):
    os.environ.pop(k, None)

# ---------------------------------------------------------------- B. 明細的分列
ib = items_flags()
results["B_items_rows"]["cur（基準）"] = {"name": round(sum(ib[0]) / len(ib[0]), 4), "name_amount": round(sum(ib[1]) / len(ib[1]), 4), "n": len(ib[0])}
print(f"B 基準：{results['B_items_rows']['cur（基準）']}", flush=True)
for a in ("0.2", "0.3", "0.4", "0.5", "0.6", "0.8"):
    os.environ.update({"ITEMS_ROWS": "paper", "ITEMS_ALPHA": a})
    iv = items_flags()
    results["B_items_rows"][f"paper α={a}"] = {"name": round(sum(iv[0]) / len(iv[0]), 4), "name_amount": round(sum(iv[1]) / len(iv[1]), 4),
                                               "mcnemar_name": mcnemar(ib[0], iv[0]), "mcnemar_name_amount": mcnemar(ib[1], iv[1])}
    print(f"B paper α={a}：{results['B_items_rows'][f'paper α={a}']}", flush=True)
for k in ("ITEMS_ROWS", "ITEMS_ALPHA"):
    os.environ.pop(k, None)

# ---------------------------------------------------------------- C. 交通票證的閱讀順序
cb = base["TW_fields"]
results["C_transport_order"]["rows α=0.4（基準）"] = {"fields": round(sum(cb) / len(cb), 4), "n": len(cb)}
for name, env in [("naive (y0, x0)", {"TRANSPORT_ORDER": "naive"})] + [(f"rows α={a}", {"TRANSPORT_ALPHA": a}) for a in ("0.2", "0.6", "0.8")]:
    os.environ.update(env)
    cv = tw_flags()[1]
    results["C_transport_order"][name] = {"fields": round(sum(cv) / len(cv), 4), "mcnemar": mcnemar(cb, cv)}
    print(f"C {name}：{results['C_transport_order'][name]}", flush=True)
    for k in env:
        os.environ.pop(k, None)
results["elapsed_s"] = round(time.time() - t0)
out = Path(__file__).with_name("exp_rows.json")
out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
print("→", out)
