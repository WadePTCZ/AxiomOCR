"""測試非基準集文件與 PDF：python test_misc.py <figs_dir> <bench_dir>"""
import os, sys, time
from pathlib import Path
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).parent))
from PIL import Image
from runner import Pipeline, load_document

figs, bench = Path(sys.argv[1]), Path(sys.argv[2])
pdf = Path("test_po_131.pdf")
Image.open(bench / "po_131.png").convert("RGB").save(pdf, resolution=150)
pipe = Pipeline()
for p in [figs / "D3_cell11_stamped_po.png", figs / "D1_cell5_invoice.png", pdf]:
    t = time.perf_counter()
    pages = load_document(p)
    res, _ = pipe.process_page(pages[0], True, lambda m: None)
    s = res["summary"]
    print(f"\n== {p.name}: pages {len(pages)}, size {res['width']}x{res['height']}, {s['n_fields']} fields, rows {s['n_rows']}, "
          f"mode {s['layout_mode']}, cells {s['n_cells']}, {time.perf_counter() - t:.0f}s")
    for f in res["fields"][:40]:
        d = f["decider"]
        dd = "" if not d else (f" [選擇 {[round(x, 2) for x in d['probs']]}]" if d["kind"] == "choice" else f" [驗證 p_yes={d['p_yes']:.2f}]")
        print(f"   {f['key']:<10} {f['label']:<8} E1={f['values']['E1']!s:<22} E4={f['values']['E4']!s:<20} E5={f['values']['E5']!s}{dd}")
