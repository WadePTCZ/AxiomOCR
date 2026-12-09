"""3INVOICE.jpg：跑 webapp pipeline（不含決策模型），依使用者轉錄的 GT 逐欄計分。
python run_inv3.py <webapp_dir> <image> <gt.json> <out.json> [--decider]"""
import json, os, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, sys.argv[1])
from runner import Pipeline, load_document
from ocr_core import canon

img = load_document(Path(sys.argv[2]))[0]
gt = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
t = time.perf_counter()
res, _ = Pipeline().process_page(img, "--decider" in sys.argv, lambda m: print("  ..", m, flush=True))
Path(sys.argv[4]).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
s = res["summary"]
print(f"\n{s['n_fields']} fields, rows {s['n_rows']}, header {s['header_found']}, cells {s['n_cells']}, "
      f"{time.perf_counter() - t:.0f}s, timing {s['timing']}")
for f in res["fields"]:
    v = f["values"]
    print(f"{f['key']:<11} {f['label']:<9} {f['type']:<6} E1={v['E1']!s:<14} E1b={v['E1b']!s:<14} E2={v['E2']!s:<14} "
          f"E4={v['E4']!s:<14} E5={v['E5']!s}")

by_key = {f["key"]: f for f in res["fields"]}
systems = ["E1", "E1b", "E2", "E3", "E4"] + (["E5"] if "--decider" in sys.argv else [])
print("\n== GT 欄位（使用者轉錄）")
score = {s_: 0 for s_ in systems}
for k, (ty, g) in gt["keyed"].items():
    f = by_key.get(k)
    if f is None:
        print(f"  {k:<11} 沒有這個欄位（漏框 / 沒認出標籤）  GT={g}"); continue
    row = []
    for s_ in systems:
        ok = canon(ty, f["canon"][s_]) == canon(ty, g) if f["canon"][s_] is not None else False
        if ty == "text" and f["canon"][s_] is not None:
            ok = f["canon"][s_].replace(" ", "") == g
        score[s_] += ok; row.append(f"{s_}{'✓' if ok else '✗'}")
    print(f"  {k:<11} GT={g:<14} {' '.join(row)}   E4={f['values']['E4']}")
n = len(gt["keyed"])
print("  正確數：", {s_: f"{c}/{n}" for s_, c in score.items()})
texts = [f["values"]["E2"] or "" for f in res["fields"] if f["group"] == "text"]
norm = lambda x: x.replace(" ", "").replace("√", "V")
print("== 其他文字（E2 是否有一模一樣的欄位）")
for g in gt["texts"]:
    print(f"  {'✓' if any(norm(t_) == norm(g) for t_ in texts) else '✗'} {g}")
