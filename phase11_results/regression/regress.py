"""回歸：webapp 範例全部跑一次（不含決策模型），有 GT 的印準確率，其餘印有角色的欄位。
python regress.py <webapp_dir> <out_dir> [names...]"""
import json, os, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
W = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(W))
from runner import Pipeline, load_document

meta = json.loads((W / "samples" / "samples.json").read_text(encoding="utf-8"))
meta = {m["name"]: m for m in meta} if isinstance(meta, list) else meta
names = sys.argv[3:] or list(meta)
pipe = Pipeline()
for n in names:
    m = meta[n]
    img_path = W / "samples" / m["file"]
    gt_path = img_path.with_suffix(".json")
    gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else None
    t = time.perf_counter()
    res, _ = pipe.process_page(load_document(img_path)[0], False, lambda s: None, gt=gt)
    (OUT / f"reg_{n}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    s = res["summary"]
    print(f"== {n}: {s['n_fields']} fields, rows {s['n_rows']}, header {s['header_found']}, {time.perf_counter() - t:.0f}s")
    if s.get("gt"):
        g = s["gt"]
        print("   GT", g["n_matched"], "/", g["n_gt"], {k: round(v * 100, 2) for k, v in g["accuracy"].items() if v is not None and k != "E5"})
        for f in res["fields"]:
            if f.get("correct") and not f["correct"]["E4"]:
                print(f"   ✗ {f['key']} E1b={f['values']['E1b']} E4={f['values']['E4']} gt={f['gt']['value']}")
    for f in res["fields"]:
        if f["group"] != "text" and not f["key"].startswith("r"):
            print(f"   {f['key']:<10} E1b={f['values']['E1b']!s:<18} E4={f['values']['E4']!s:<18} gateE4={f['gate']['E4']['accept']}")
    print("   text:", [f["values"]["E2"] for f in res["fields"] if f["group"] == "text"])
