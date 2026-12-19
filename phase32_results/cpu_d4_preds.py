"""Phase 32（173）：沒有 GPU 的電腦上，部署的 D4（kv_neural、CPU fp32）在 19 份發票上的分數 —— 把 CPU 上的 C4 / B2 候選存成 30R 的格式
（D:/p30r/pred/C4cpu_invoices.json、B2cpu_invoices.json），再用 score30r.py 算 E4full[rules+ENS(C4cpu+B2cpu)+ser@0.5]（同一份 OCR、同一份頁面影像）。
python -I cpu_d4_preds.py"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
os.environ["KV_NEURAL_DEVICE"] = "cpu"
sys.path.insert(0, str(PROJ / "webapp"))
import kv_neural as K                                     # noqa: E402

pred = K.Predictor(K.model_dir())
CACHE = PROJ / "phase30r_results" / "runs_inv" / "p22"
PAGES = Path("D:/p30r/pages/invoices")
meta = json.loads((PAGES / "pages.json").read_text(encoding="utf-8"))
out = {m: {"model": m, "ds": "invoices", "info": {"device": "cpu", "fp32": True}, "pmin": 0.1, "docs": {}} for m in ("C4cpu", "B2cpu")}
t0 = time.time()
for cf in sorted(CACHE.glob("*.json")):
    c = json.loads(cf.read_text(encoding="utf-8"))
    pages = {"C4cpu": [], "B2cpu": []}
    for k, pg in enumerate(c["pages"]):
        segs = K.page_segments(pg.get("lines") or [])
        base = {"segs": [{"text": s["text"], "box": [round(v, 1) for v in s["box"]], **({"inline": True} if s.get("inline") else {}),
                          **({"inline_value": True} if s.get("inline_value") else {})} for s in segs]}
        if len(segs) < 2:
            for m in pages:
                pages[m].append(base | {"cand": [], "ser": []})
            continue
        im = cv2.imdecode(np.fromfile(str(PAGES / meta[f"{cf.stem}|{k}"]["png"]), np.uint8), cv2.IMREAD_COLOR)
        Pc, sc = pred.c4.probs(segs, pg["width"], pg["height"])
        Pb, sb = pred.b2.probs(segs, pg["width"], pg["height"], cv2.resize(im, (K.IMG, K.IMG)))
        for m, P, ser in (("C4cpu", Pc, sc), ("B2cpu", Pb, sb)):
            cd = K._cands(P)
            pages[m].append(base | {"cand": [[i, j, p] for (i, j), p in sorted(cd.items())], "ser": [[round(float(x), 4) for x in r] for r in ser]})
    for m in pages:
        out[m]["docs"][cf.stem] = {"pages": pages[m]}
for m, o in out.items():
    o["sec"] = round(time.time() - t0, 1)
    Path(f"D:/p30r/pred/{m}_invoices.json").write_text(json.dumps(o, ensure_ascii=False), encoding="utf-8")
print(json.dumps({"sec": round(time.time() - t0, 1), "docs": len(out["C4cpu"]["docs"])}), flush=True)
