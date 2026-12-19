"""Phase 30R 總計分（依 Phase 30 指南 §2.1、§6.7、§7.2–7.4 重寫；原本的 score30.py 不在本機）。
python -I score30r.py [--pred D:/p30r/pred] [--models A1,A2,C1,C2,C3,B0,B1] [--ens C1+B0,C1+B1,C2+B1,C3+B1] [--thrs 0.5]
                      [--vlm_inv VLM_invoices.json] [--vlm_xf VLM_xfund_val.json] [--out score_all.json]
系統名稱（§13.9）：<代號>@τ、<代號>+ser@τ、ENS(<X>+<Y>)+ser@τ、rules、rules+GBDT、rules+<…>、E4full[rules+<…>]、VLM。
  X           每個 value 段 j 取 i* = argmax p_ij，p ≥ τ 才輸出（一個 value 一個 key）。
  +ser        只留「預測 question → 預測 answer」（模型自己的段落類型；ENS 用第一個模型的）。
  ENS(X+Y)    p = (p_X + p_Y) / 2；候選只存 p ≥ 0.1，另一個模型沒列出的配對當 0.05。
  rules+S     規則配對（schema 的 how ≠ learned）先放，S 只補規則沒用到的 key / 值（框重疊 ≥ 0.5 = 用過；判斷同 kv_learned：
              key 段不能和規則的 key 重疊、value 段不能和規則的 key 或 value 重疊）。
  E4full[…]   E4 的固定欄位（中文名稱、用 value、含文件類型）＋ 明細 ＋ 括號內的配對（同凍結的 score_inv.py）。
XFUND（§7.2）：GT = question → answer 的文字配對（轉繁體、每份去重）；嚴格 = NFKC ＋ 繁體 ＋ 去空白後相同（key 再去冒號）；
  寬鬆 = 值用 Phase 22 的 same、key 互相包含或 fuzz.ratio ≥ 70；一對一（GT 依序找第一個沒用過的）。rules / rules+GBDT = E1 模式的 schema。
發票（§7.3）：V / KV / 精確率 / macro / 不含大型報告，比對函式直接取自凍結的 score_inv.py（先核對 sha256）。
統計（§7.4）：文件層級 bootstrap 10,000 次（種子 20261218）由 stats30r.py 讀本檔的逐份結果計算。"""
import argparse
import ast
import hashlib
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
P22 = PROJ / "phase23_results" / "frozen" / "p22head" / "webapp"
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--pred", default="D:/p30r/pred")
ap.add_argument("--models", default="A1,A2,C1,C2,C3,B0,B1")
ap.add_argument("--ens", default="C1+B0,C1+B1,C2+B1,C3+B1")
ap.add_argument("--thrs", default="0.5")
ap.add_argument("--inv_runs", default=str(HERE / "runs_inv" / "p22"))
ap.add_argument("--inv_gt", default=str(PROJ / "參考資料" / "20261218" / "發票樣本" / "GT"))
ap.add_argument("--xf_ocr", default="D:/p30r/ocr/xfund_val")
ap.add_argument("--xf_gt", default="D:/p30r/data/XFUND/zh.val.json")
ap.add_argument("--vlm", default="VLM4,VLM16", help="VLM 的代號；讀 <pred>/<代號>_invoices.json、<代號>_xfund_val.json（存在才算）")
ap.add_argument("--ds", default="invoices,xfund_val")
ap.add_argument("--out", default=str(HERE / "score_all.json"))
A = ap.parse_args()
os.environ.setdefault("KV_MODE", "conf")                 # 同凍結的 score_inv.py
sys.path.insert(0, str(P22))                             # schema 用凍結的 P22（= Phase 30 的現行）
from schema import extract_schema, LABEL                 # noqa: E402
from trad import to_trad                                 # noqa: E402
sys.path.insert(0, str(HERE))
from p30r_lilt import load_xfund                         # noqa: E402

FROZEN_SHA = "a5e92306bbe18b713c53ea00f5a8b92704850a75f5fc9bcf449e9c020c1efd09"
SRC = (HERE / "score_inv.py").read_bytes()
assert hashlib.sha256(SRC).hexdigest() == FROZEN_SHA, "score_inv.py 與凍結版不同"
_ns = {"re": re, "unicodedata": unicodedata, "fuzz": fuzz, "to_trad": to_trad}
_tree = ast.parse(SRC.decode("utf-8"))
exec(compile(ast.Module(body=[n for n in _tree.body if isinstance(n, ast.FunctionDef) and n.name in
                              {"nfc", "leaves", "nz", "amt", "same", "kn", "key_ok", "match"}], type_ignores=[]),
             str(HERE / "score_inv.py"), "exec"), _ns)
nfc, leaves, nz, same, kn, key_ok, match = (_ns[k] for k in ("nfc", "leaves", "nz", "same", "kn", "key_ok", "match"))
BIG = "S01&S02_P022-濃度比測-20251217"
ITEM_ZH = {"desc": "品名", "qty": "數量", "price": "單價", "amount": "金額", "spec": "規格", "part": "料號"}
SER = ["other", "header", "question", "answer"]
MODELS = [m for m in A.models.split(",") if m]
ENS = [e for e in A.ens.split(",") if e]
THRS = [float(t) for t in A.thrs.split(",")]


# ------------------------------------------------------------------ 模型的配對
def load_preds(ds):
    out = {}
    for m in MODELS:
        f = Path(A.pred) / f"{m}_{ds}.json"
        if f.exists():
            out[m] = json.loads(f.read_text(encoding="utf-8"))["docs"]
    return out


def _ov(a, b):
    """kv_learned._ov（凍結的 P22）：交集 / 較小的面積。"""
    if not a or not b:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def parse(spec):
    """'C2+ser' → (['C2'], True)；'ENS(C2+B1)+ser' → (['C2', 'B1'], True)；'B1' → (['B1'], False)。"""
    ser = spec.endswith("+ser")
    core = spec[:-4] if ser else spec
    if core.startswith("ENS(") and core.endswith(")"):
        return core[4:-1].split("+"), ser
    return [core], ser


def decode_page(recs, spec, tau):
    """recs = {模型: 該頁的 {segs, cand, ser}} → [(i, j, p)]。"""
    ms, use_ser = parse(spec)
    if len(ms) == 1:
        P = {(i, j): p for i, j, p in recs[ms[0]]["cand"]}
    else:
        da = {(i, j): p for i, j, p in recs[ms[0]]["cand"]}
        db = {(i, j): p for i, j, p in recs[ms[1]]["cand"]}
        P = {k: (da.get(k, 0.05) + db.get(k, 0.05)) / 2 for k in set(da) | set(db)}
    ser = recs[ms[0]]["ser"]
    if use_ser:
        lab = [max(range(4), key=lambda c: row[c]) for row in ser]
        P = {(i, j): p for (i, j), p in P.items() if lab[i] == 2 and lab[j] == 3}
    best = {}
    for (i, j), p in sorted(P.items()):                  # 同分取較小的 i（同 argmax）
        if i != j and p > best.get(j, (-1.0, -1))[0]:
            best[j] = (p, i)
    return [(i, j, p) for j, (p, i) in sorted(best.items()) if p >= tau]


def model_pairs(recs, spec, tau, rule_pairs=None):
    """→ [(key 文字, value 文字)]；rule_pairs 不是 None 時只補規則沒用到的 key / 值。"""
    segs = next(iter(recs.values()))["segs"]
    out = []
    used_k = [p["key_box"] for p in rule_pairs or [] if p.get("key_box")]
    used_v = [p["value_box"] for p in rule_pairs or [] if p.get("value_box")]
    taken = lambda b, used: any(_ov(b, x) >= 0.5 for x in used)   # noqa: E731
    for i, j, _ in decode_page(recs, spec, tau):
        if rule_pairs is not None and (taken(segs[i]["box"], used_k) or taken(segs[j]["box"], used_v) or taken(segs[j]["box"], used_k)):
            continue
        out.append((re.sub(r"[\s:：]+$", "", segs[i]["text"]).strip(), segs[j]["text"].strip()))
    return out


def page_recs(preds, stem, k, ms):
    recs = {m: preds[m][stem]["pages"][k] for m in ms}
    segs0 = [s["text"] for s in next(iter(recs.values()))["segs"]]
    for m, r in recs.items():
        assert [s["text"] for s in r["segs"]] == segs0, f"{m} 的段落與其他模型不同：{stem} 第 {k} 頁"
    return recs


def spec_models(spec):
    return parse(spec.split("@")[0])[0]


def system_specs():
    base = []
    for m in MODELS:
        base += [m, m + "+ser"]
    base += [f"ENS({e})+ser" for e in ENS]
    return [f"{b}@{t}" for b in base for t in THRS]


# ------------------------------------------------------------------ VLM 的輸出（寬鬆解析，§6.8）
def vlm_pairs(raw, parsed=None):
    """任何 JSON 形狀（陣列 / 物件 / 巢狀；巢狀的 key 用「上層 下層」）；截斷時逐組抓 {"key","value"} 或 "欄位": "值"。"""
    out = []

    def walk(o, pre=""):
        if isinstance(o, dict):
            if "key" in o and "value" in o and not isinstance(o["value"], (dict, list)):
                if o["value"] not in (None, ""):
                    out.append(((pre + " " if pre else "") + str(o["key"]), str(o["value"])))
                return
            for k, v in o.items():
                if isinstance(v, (dict, list)):
                    walk(v, (pre + " " if pre else "") + str(k))
                elif v not in (None, ""):
                    out.append(((pre + " " if pre else "") + str(k), str(v)))
        elif isinstance(o, list):
            for v in o:
                walk(v, pre)
    txt = (raw or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)(?:```|$)", txt, re.S)
    if m:
        txt = m.group(1).strip()
    try:
        walk(json.loads(txt))
        return out
    except Exception:                                    # noqa: BLE001
        pass
    for mm in re.finditer(r'\{\s*"key"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"value"\s*:\s*(?:"((?:[^"\\]|\\.)*)"|null|(-?[\d.]+))', txt):
        v = mm.group(2) if mm.group(2) is not None else mm.group(3)
        if v not in (None, ""):
            out.append((json.loads(f'"{mm.group(1)}"'), json.loads(f'"{v}"') if mm.group(2) is not None else v))
    if not out:
        for mm in re.finditer(r'"((?:[^"\\]|\\.)+)"\s*:\s*"((?:[^"\\]|\\.)*)"', txt):
            if mm.group(1) not in ("key", "value") and mm.group(2):
                out.append((json.loads(f'"{mm.group(1)}"'), json.loads(f'"{mm.group(2)}"')))
    return out


def load_vlm(ds):
    out = {}
    for vn in [v for v in A.vlm.split(",") if v]:
        f = Path(A.pred) / f"{vn}_{ds}.json"
        if f.exists():
            out[vn] = json.loads(f.read_text(encoding="utf-8"))["docs"]
    return out


# ------------------------------------------------------------------ 發票樣本（§7.3）
def e4_full_base(sc):
    full = []
    for s in sc["slots"]:
        v = s.get("value")
        if v is not None:
            full.append((LABEL.get(s["key"], s["key"]), v))
    for it in sc.get("items") or []:
        for k, zh in ITEM_ZH.items():
            if it.get(k) not in (None, ""):
                full.append((zh, it[k]))
    return full


def err_cats(gvals, sp, ocr):
    """錯誤拆解（§7.3 的 errors30）：每個 GT 值歸到第一個成立的類別——正確（不要求一對一）→ OCR 沒讀到 → 讀到但沒有配對 → 值配到但 key 不對。"""
    c = {"ok": 0, "ocr_miss": 0, "not_paired": 0, "key_wrong": 0}
    for path, g in gvals:
        if any(same(v, g) and key_ok(k, path) for k, v in sp):
            c["ok"] += 1
        elif not (nz(g) and nz(g) in ocr):
            c["ocr_miss"] += 1
        elif not any(same(v, g) for _, v in sp):
            c["not_paired"] += 1
        else:
            c["key_wrong"] += 1
    return c


def score_invoices():
    preds = load_preds("invoices")
    specs = [s for s in system_specs() if all(m in preds for m in spec_models(s))]
    vlm = load_vlm("invoices")
    res = {"per_doc": {}, "systems": [], "specs": specs}
    runs = Path(A.inv_runs)
    for gf in sorted(Path(A.inv_gt).glob("*.json")):
        stem = nfc(gf.stem)
        rf = next((f for f in runs.glob("*.json") if nfc(f.stem) == stem), None)
        if rf is None:
            continue
        gvals = list(leaves(json.loads(gf.read_text(encoding="utf-8"))))
        pages = json.loads(rf.read_text(encoding="utf-8"))["pages"]
        ocr = nz(" ".join(ln["text"] for pg in pages for ln in pg.get("lines") or []))
        scs = [extract_schema(pg, "E4") for pg in pages]
        pred_stem = rf.stem
        sysp = {}
        allp = [[p for p in sc.get("pairs") or [] if p.get("value") not in (None, "")] for sc in scs]
        rules = [[p for p in ps if p.get("how") != "learned"] for ps in allp]
        sysp["rules"] = [(p["key"], p["value"]) for ps in rules for p in ps]
        sysp["rules+GBDT"] = [(p["key"], p["value"]) for ps in allp for p in ps]
        base = [x for sc in scs for x in e4_full_base(sc)]
        sysp["E4full[rules+GBDT]"] = base + sysp["rules+GBDT"]
        for spec in specs:
            name, tau = spec.split("@")[0], float(spec.split("@")[1])
            ms = spec_models(spec)
            mp, fill = [], []
            for k in range(len(pages)):
                recs = page_recs(preds, pred_stem, k, ms)
                mp += model_pairs(recs, name, tau)
                fill += model_pairs(recs, name, tau, rule_pairs=rules[k])
            sysp[spec] = mp
            sysp[f"rules+{spec}"] = sysp["rules"] + fill
            sysp[f"E4full[rules+{spec}]"] = base + sysp["rules"] + fill
        for vn, vd in vlm.items():
            v = vd.get(stem) or vd.get(pred_stem)
            if v:
                sysp[vn] = [x for pg in v["pages"] for x in vlm_pairs(pg.get("raw"))]
        d = {"n": len(gvals), "ocr": sum(bool(nz(g)) and nz(g) in ocr for _, g in gvals)}
        for name, sp in sysp.items():
            vv = match(gvals, sp, False)
            kv = match(gvals, sp, True)
            prec = sum(any(same(val, g) for _, g in gvals) for _, val in sp)
            d[name] = {"V": sum(vv), "KV": sum(kv), "pairs": len(sp), "prec_ok": prec, "kv_items": [bool(x) for x in kv],
                       "err": err_cats(gvals, sp, ocr)}
        res["per_doc"][stem] = d
        res["systems"] = list(sysp)
    docs = sorted(res["per_doc"])
    small = [d for d in docs if d != BIG]

    def agg(ds, name):
        ds = [d for d in ds if name in res["per_doc"][d]]
        n = sum(res["per_doc"][d]["n"] for d in ds)
        r = {k: sum(res["per_doc"][d][name][k] for d in ds) for k in ("V", "KV", "pairs", "prec_ok")}
        macro = sum(res["per_doc"][d][name]["KV"] / res["per_doc"][d]["n"] for d in ds) / max(1, len(ds))
        return {"docs": len(ds), "n": n, "V": r["V"] / max(1, n), "KV": r["KV"] / max(1, n), "KV_macro": macro, "pairs": r["pairs"],
                "prec": r["prec_ok"] / max(1, r["pairs"])}
    res["agg"] = {name: {"all": agg(docs, name), "no_big": agg(small, name)} for name in res["systems"]}
    n_all = sum(res["per_doc"][d]["n"] for d in docs)
    res["ocr_upper"] = sum(res["per_doc"][d]["ocr"] for d in docs) / max(1, n_all)
    res["n_values"] = n_all
    return res


# ------------------------------------------------------------------ XFUND（§7.2）
def st_v(t):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", to_trad(str(t))))


def st_k(t):
    return re.sub(r"[:：]", "", st_v(t))


def key_len(a, b):
    a, b = kn(a), kn(b)
    return bool(a) and bool(b) and (a in b or b in a or fuzz.ratio(a, b) >= 70)


def match_xf(gt, sp):
    used_s, used_l = set(), set()
    tp_s = tp_l = 0
    for gk, gv in gt:
        for j, (k, v) in enumerate(sp):
            if j not in used_s and st_v(v) == st_v(gv) and st_k(k) == st_k(gk):
                used_s.add(j); tp_s += 1
                break
        for j, (k, v) in enumerate(sp):
            if j not in used_l and same(v, gv) and key_len(k, gk):
                used_l.add(j); tp_l += 1
                break
    return tp_s, tp_l


def score_xfund():
    preds = load_preds("xfund_val")
    specs = [s for s in system_specs() if all(m in preds for m in spec_models(s))]
    vlm = load_vlm("xfund_val")
    gt_docs = load_xfund(Path(A.xf_gt), to_trad)
    res = {"per_doc": {}, "specs": specs}
    n_gt = n_ocr = 0
    for d in gt_docs:
        seen, gt = set(), []
        for q, a in d["links"]:
            k, v = d["segs"][q]["text"].strip(), d["segs"][a]["text"].strip()
            if (k, v) not in seen:
                seen.add((k, v)); gt.append((k, v))
        cf = Path(A.xf_ocr) / f"{d['id']}.json"
        if not cf.exists():
            continue
        pages = json.loads(cf.read_text(encoding="utf-8"))["pages"]
        ocr = nz(" ".join(ln["text"] for pg in pages for ln in pg.get("lines") or []))
        n_gt += len(gt); n_ocr += sum(bool(nz(v)) and nz(v) in ocr for _, v in gt)
        scs = [extract_schema(pg, "E1") for pg in pages]
        allp = [[p for p in sc.get("pairs") or [] if p.get("value") not in (None, "")] for sc in scs]
        rules = [[p for p in ps if p.get("how") != "learned"] for ps in allp]
        sysp = {"rules": [(p["key"], p["value"]) for ps in rules for p in ps], "rules+GBDT": [(p["key"], p["value"]) for ps in allp for p in ps]}
        for spec in specs:
            name, tau = spec.split("@")[0], float(spec.split("@")[1])
            ms = spec_models(spec)
            mp, fill = [], []
            for k in range(len(pages)):
                recs = page_recs(preds, d["id"], k, ms)
                mp += model_pairs(recs, name, tau)
                fill += model_pairs(recs, name, tau, rule_pairs=rules[k])
            sysp[spec] = mp
            sysp[f"rules+{spec}"] = sysp["rules"] + fill
        for vn, vd in vlm.items():
            if d["id"] in vd:
                sysp[vn] = [x for pg in vd[d["id"]]["pages"] for x in vlm_pairs(pg.get("raw"))]
        rec = {"n": len(gt)}
        for name, sp in sysp.items():
            tp_s, tp_l = match_xf(gt, sp)
            rec[name] = {"tp_strict": tp_s, "tp_lenient": tp_l, "pred": len(sp)}
        res["per_doc"][d["id"]] = rec
    res["systems"] = sorted({k for r in res["per_doc"].values() for k in r if k != "n"})
    res["n_gt"], res["ocr_upper"] = n_gt, n_ocr / max(1, n_gt)

    def agg(name, ids=None):
        ds = [i for i in (ids or res["per_doc"]) if name in res["per_doc"][i]]
        g = sum(res["per_doc"][i]["n"] for i in ds)
        npred = sum(res["per_doc"][i][name]["pred"] for i in ds)
        out = {"docs": len(ds), "gt": g, "pred": npred}
        for m in ("strict", "lenient"):
            tp = sum(res["per_doc"][i][name][f"tp_{m}"] for i in ds)
            p, r = tp / max(1, npred), tp / max(1, g)
            out[m] = {"P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp}
        return out
    res["agg"] = {name: agg(name) for name in res["systems"]}
    first20 = sorted(res["per_doc"], key=lambda s: s)[:20]           # 檔名排序的前 20 份（§9.3；VLM 只跑這些）
    res["first20"] = first20
    res["agg20"] = {name: agg(name, first20) for name in res["systems"]}
    return res


if __name__ == "__main__":
    out = {}
    if "invoices" in A.ds:
        out["invoices"] = score_invoices()
        r = out["invoices"]
        print(f"發票 {len(r['per_doc'])} 份、{r['n_values']} 個值；OCR 上限 {r['ocr_upper']:.1%}")
        for name in r["systems"]:
            if name.startswith(("rules+GBDT", "E4full", "VLM")) or "+ser@" in name or name in ("rules",):
                a, b = r["agg"][name]["all"], r["agg"][name]["no_big"]
                print(f"  {name:38s} V {a['V']:.1%}｜KV {a['KV']:.1%}｜macro {a['KV_macro']:.1%}｜不含大型 {b['KV']:.1%}｜配對 {a['pairs']}｜精確率 {a['prec']:.1%}")
    if "xfund_val" in A.ds and Path(A.xf_ocr).exists():
        out["xfund_val"] = r = score_xfund()
        print(f"XFUND {len(r['per_doc'])} 份、GT {r['n_gt']} 組；OCR 上限 {r['ocr_upper']:.1%}")
        for name in r["systems"]:
            a = r["agg"][name]
            print(f"  {name:38s} 嚴格 P {a['strict']['P']:.1%} R {a['strict']['R']:.1%} F1 {a['strict']['F1']:.1%}｜寬鬆 F1 {a['lenient']['F1']:.1%}｜配對 {a['pred']}")
    Path(A.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
