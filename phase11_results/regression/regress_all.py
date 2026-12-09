"""Phase 11 回歸：webapp 範例（po_047 / po_105 / po_131 / cell5 / cell11）＋ 3INVOICE，E4（規則修正）與 E6（雙讀者融合）。
python regress_all.py <webapp_dir> <out_dir> [--no-vlm]
有 GT 的範例：依 ROI 對到 GT 欄位的準確率（E6 在融合後重算）；3INVOICE：使用者轉錄的 10 個關鍵欄位。"""
import json, os, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
W, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
use_vlm = "--no-vlm" not in sys.argv
sys.path.insert(0, str(W))
from runner import Pipeline, load_document
from ocr_core import canon

HERE = Path(__file__).parent
meta = json.loads((W / "samples" / "samples.json").read_text(encoding="utf-8"))
meta = {m["name"]: m for m in meta} if isinstance(meta, list) else meta
jobs = [(n, W / "samples" / m["file"]) for n, m in meta.items() if not m["file"].endswith(".pdf")]
jobs.append(("3INVOICE", HERE / "inv3.jpg"))
pipe = Pipeline()
results = {}
for n, p in jobs:
    gt_path = p.with_suffix(".json")
    gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() and n != "3INVOICE" else None
    img = load_document(p)[0]
    t = time.perf_counter()
    res, _ = pipe.process_page(img, False, lambda s: None, gt=gt)
    results[n] = (img, res, gt, time.perf_counter() - t)
    print(f"{n}: E1–E4 {results[n][3]:.0f}s", flush=True)
if use_vlm:
    for n, (img, res, gt, _) in results.items():
        t = time.perf_counter()
        pipe.fuse_page(img, res, False, lambda s: None)
        if gt:
            res["summary"]["gt"] = Pipeline._score_against_gt(res["fields"], gt)
        print(f"{n}: E6 {time.perf_counter() - t:.0f}s", flush=True)

gt3 = json.loads((HERE / "gt_inv3.json").read_text(encoding="utf-8"))
digits = lambda x: "".join(ch for ch in (x or "") if ch.isdigit())
systems = ["E1b", "E4"] + (["E6"] if use_vlm else [])
print("\n== 範例（GT 依 ROI 對應）")
for n, (img, res, gt, dt) in results.items():
    (OUT / f"reg_{n}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    if gt:
        g = res["summary"]["gt"]
        print(f"  {n:<16} 對到 {g['n_matched']}/{g['n_gt']}  " +
              "  ".join(f"{s} {g['accuracy'][s] * 100:.2f}%" for s in systems if g["accuracy"].get(s) is not None))
    elif n == "3INVOICE":
        by_key = {f["key"]: f for f in res["fields"]}
        sc = {s: 0 for s in systems}
        for k, (ty, gv) in gt3["keyed"].items():
            f = by_key.get(k)
            for s in systems:
                v = f["canon"].get(s) if f else None
                sc[s] += v is not None and (v.replace(" ", "") == gv if ty == "text" else digits(v) == digits(gv))
        print(f"  3INVOICE         關鍵欄位 " + "  ".join(f"{s} {c}/{len(gt3['keyed'])}" for s, c in sc.items()))
    else:
        roles = [(f["key"], f["values"].get("E4"), f["values"].get("E6")) for f in res["fields"] if f["group"] in ("header", "totals", "table")]
        print(f"  {n:<16} 角色欄位：" + "；".join(f"{k}={a}" + (f"→{b}" if use_vlm and b != a else "") for k, a, b in roles))
