"""Phase 21 ③ 的回歸：放大規則（runner.upscale_factor：E1 行高中位數 < 14 px → 2 倍）在開發 / 回歸資料集上會觸發的文件
（依快取的 E1 行高判斷：WildReceipt test 30 頁、FATURA 32 頁；其他資料集 0 頁）→ 用目前的程式各跑一次 UPSCALE=0 / 1（同一份程式、成對）
→ 固定欄位（slot_errors.py 的對錯規則：phase14 eval_foreign.match）逐項比較、McNemar 精確檢定、每份秒數。
python -I reg_upscale.py run   → reg_upscale/<資料集>_<0|1>/<doc>.json（快取格式同 phase17_results/runs，含 GT slots）
python -I reg_upscale.py eval  → 印出結果、寫 reg_upscale.json"""
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
RUNS = PROJ / "phase17_results" / "runs"
OUT = HERE / "reg_upscale"
sys.path.insert(0, str(PROJ / "webapp"))
from runner import upscale_factor                        # noqa: E402

DSETS = ("WildReceipt", "FATURA")


def local(p):
    p = Path(p)
    if p.exists():
        return p
    parts = p.parts
    k = next((i for i, x in enumerate(parts) if x == "OCR experiment"), None)
    return PROJ.joinpath(*parts[k + 1:]) if k is not None else p


def triggered(pg):
    polys = [([[l["box"][0], l["box"][1]], [l["box"][2], l["box"][1]], [l["box"][2], l["box"][3]], [l["box"][0], l["box"][3]]], "", 1.0)
             for l in pg.get("lines") or [] if l.get("box")]
    os.environ["UPSCALE"] = "1"
    return upscale_factor(polys, (pg.get("height") or 1000, pg.get("width") or 1000)) > 1


def run():
    from runner import Pipeline, load_document
    pipe = Pipeline()
    for ds in DSETS:
        fs = [f for f in sorted((RUNS / ds).glob("*.json")) if not f.name.endswith(".e5p.json")]
        todo = []
        for f in fs:
            d = json.loads(f.read_text(encoding="utf-8"))
            if d.get("slots") and d.get("pages") and any(triggered(pg) for pg in d["pages"]):
                todo.append((f, d))
        print(f"{ds}: 觸發 {len(todo)} 份", flush=True)
        for f, d in todo:
            imgs = load_document(local(d["image"]))
            if len(imgs) != len(d["pages"]):
                print(f"  ✗ {f.stem}: 頁數不符", flush=True)
                continue
            for mode in ("0", "1"):
                out = OUT / f"{ds}_{mode}" / f.name
                if out.exists():
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                os.environ["UPSCALE"] = mode
                t = time.perf_counter()
                pages = [pipe.process_page(img, False, lambda m: None)[0] for img in imgs]
                out.write_text(json.dumps({"image": d["image"], "slots": d["slots"], "pages": pages, "sec": round(time.perf_counter() - t, 2)},
                                          ensure_ascii=False, default=str), encoding="utf-8")
            print(f"  {f.stem}", flush=True)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def evaluate():
    sys.path.insert(0, str(PROJ / "phase14_results"))
    from schema import extract_schema
    src = (PROJ / "phase14_results" / "eval_foreign.py").read_text(encoding="utf-8")
    head = src.split("report = {}")[0].replace("W = Path(sys.argv[1]); sys.path.insert(0, str(W))", "")
    head = head.replace("root = Path(sys.argv[2]); S = sys.argv[3] if len(sys.argv) > 3 else \"E4\"", "")
    head = head.replace("out_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None", "")
    ns = {}
    exec(compile(head, "eval_foreign_head", "exec"), ns)
    match = ns["match"]
    import re
    os.environ.pop("UPSCALE", None)
    rep = {}
    for ds in DSETS:
        A, B, sec = {}, {}, {"0": [], "1": []}
        for mode, tab in (("0", A), ("1", B)):
            for f in sorted((OUT / f"{ds}_{mode}").glob("*.json")):
                d = json.loads(f.read_text(encoding="utf-8"))
                sec[mode].append(d["sec"])
                sc = {x["key"]: x.get("value") for x in extract_schema(d["pages"][0], "E4")["slots"]}
                for slot, vs in d["slots"].items():
                    vs = [v for v in vs if v]
                    if ds == "FATURA" and slot == "seller_tax_id":
                        vs = [re.sub(r"^\s*(?:[^:]*:|GST\s*IN|GSTIN)\s*", "", v, flags=re.I).strip() for v in vs]
                    if not vs:
                        continue
                    key = "doc_no" if slot == "invoice_no" and sc.get("invoice_no") is None else slot
                    mslot = "doc_no" if slot == "invoice_no" else slot
                    tab[(f.stem, slot)] = any(match(mslot, sc.get(key), v)[0] for v in vs)
        common = sorted(set(A) & set(B))
        b = sum(A[k] and not B[k] for k in common)
        c = sum(B[k] and not A[k] for k in common)
        up = sum(1 for f in (OUT / f"{ds}_1").glob("*.json") if json.loads(f.read_text(encoding="utf-8"))["pages"][0].get("upscale"))
        rep[ds] = {"docs": len(sec["1"]), "upscaled_docs": up, "items": len(common), "ok_off": sum(A[k] for k in common),
                   "ok_on": sum(B[k] for k in common), "worse": b, "better": c, "p": mcnemar(b, c),
                   "sec_off": round(sum(sec["0"]) / max(1, len(sec["0"])), 2), "sec_on": round(sum(sec["1"]) / max(1, len(sec["1"])), 2),
                   "changed": [[k[0], k[1], B[k]] for k in common if A[k] != B[k]]}
        r = rep[ds]
        print(f"{ds}: {r['docs']} 份（實際放大 {up}）、{r['items']} 項：UPSCALE=0 {r['ok_off']} → 1 {r['ok_on']}（變好 {c} / 變壞 {b}，p = {r['p']:.3g}）；"
              f"每份 {r['sec_off']} → {r['sec_on']} s")
    (HERE / "reg_upscale.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    run() if sys.argv[1] == "run" else evaluate()
