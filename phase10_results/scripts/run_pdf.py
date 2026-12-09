"""PDF 全部頁面跑 webapp pipeline（不含決策模型），存每頁結果 JSON 與欄位框疊圖。
python run_pdf.py <webapp_dir> <pdf> <out_dir> [dpi]"""
import json, os, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, sys.argv[1])
import cv2
import numpy as np
from runner import Pipeline, load_document

pdf_path, out = Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
COL = {"header": (214, 107, 43), "table": (123, 122, 44), "totals": (31, 121, 183), "text": (180, 174, 160),
       "stamp": (48, 48, 197)}
pipe = Pipeline()
images = load_document(pdf_path)          # 與網頁相同：150 dpi、一頁多張單據會切開
print("pages after split:", len(images), flush=True)
for pi, img in enumerate(images):
    cv2.imwrite(str(out / f"p{pi + 1}.png"), img)
    t = time.perf_counter()
    res, _ = pipe.process_page(img, False, lambda m: None)
    (out / f"p{pi + 1}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    vis = img.copy()
    for f in res["fields"]:
        x0, y0, x1, y1 = f["roi"]
        cv2.rectangle(vis, (x0, y0), (x1, y1), COL[f["group"]], 2 if f["group"] != "text" else 1)
    for c in res["cells"]:
        cv2.rectangle(vis, (c[0], c[1]), (c[2], c[3]), (0, 200, 0), 1)
    cv2.imwrite(str(out / f"p{pi + 1}_fields.png"), vis)
    sm = res["summary"]
    print(f"== page {pi + 1}: {sm['n_fields']} fields, rows {sm['n_rows']}, cells {sm['n_cells']}, header {sm['header_found']}, "
          f"lines {len(res['lines'])}, {time.perf_counter() - t:.0f}s", flush=True)
    for f in res["fields"]:
        v = f["values"]
        print(f"   {f['key']:<11} {f['label']:<9} E1={v['E1']!s:<20} E4={v['E4']!s}", flush=True)
