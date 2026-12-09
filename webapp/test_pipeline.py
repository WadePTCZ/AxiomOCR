"""離線測試：python test_pipeline.py <bench_dir> [--decider]"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).parent))
from runner import Pipeline, load_document

bench = Path(sys.argv[1]); use_dec = "--decider" in sys.argv
pipe = Pipeline()
log = lambda m: print("  ..", m, flush=True)
for name in ["po_047", "po_131"]:
    t = time.perf_counter()
    gt = json.loads((bench / f"{name}.json").read_text(encoding="utf-8"))
    img = load_document(bench / f"{name}.png")[0]
    res, crops = pipe.process_page(img, use_dec, log, gt=gt)
    s = res["summary"]
    print(f"\n== {name}: {s['n_fields']} fields, rows {s['n_rows']}, mode {s['layout_mode']}, cells {s['n_cells']}, "
          f"{time.perf_counter() - t:.0f}s, timing {s['timing']}")
    print("   GT matched", s["gt"]["n_matched"], "/", s["gt"]["n_gt"], "accuracy",
          {k: (round(v * 100, 2) if v is not None else None) for k, v in s["gt"]["accuracy"].items()})
    for f in res["fields"]:
        g = f.get("gt")
        mark = "" if not g else ("✓" if f["correct"]["E5" if use_dec else "E4"] else "✗") + f" gt={g['value']}"
        print(f"   {f['key']:<12} {f['label']:<10} E1b={f['values']['E1b']!s:<16} E4={f['values']['E4']!s:<16} "
              f"E5={f['values']['E5']!s:<14} {mark}")
    Path(f"test_{name}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
