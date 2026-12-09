"""用 Phase 5b 的 140 頁快取（E1–E5 結果）擬合選擇性閘門，存成 data/gate.json。
做法與 cell_07 相同：偶數頁 = 校準集，StandardScaler + LogisticRegression；SGR（Clopper–Pearson，δ = 0.05）定門檻。
用法：python fit_gate.py <run_dir>（裡面有 pages/po_*.json）"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from ocr_core import feats, sgr_threshold

run = Path(sys.argv[1])
pages = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run / "pages").glob("po_*.json"))]
cal = [f for pg in pages[0::2] for f in pg["fields"]]
tst = [f for pg in pages[1::2] for f in pg["fields"]]
out = {"source": str(run), "n_cal_fields": len(cal), "delta": 0.05, "systems": {}}
for s in ("E1b", "E4", "E5"):
    yc = np.array([int(f["pred"].get(s) is not None and f["pred"][s] == f["gt"]) for f in cal])
    yt = np.array([int(f["pred"].get(s) is not None and f["pred"][s] == f["gt"]) for f in tst])
    Xc = np.array([feats(f, s) for f in cal], float); Xt = np.array([feats(f, s) for f in tst], float)
    entry = {"n_features": Xc.shape[1]}
    if Xc.shape[1] == 1:
        sc, st = Xc[:, 0], Xt[:, 0]
        entry["kind"] = "raw"
    else:
        lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xc, yc)
        sc, st = lr.predict_proba(Xc)[:, 1], lr.predict_proba(Xt)[:, 1]
        scaler, clf = lr[0], lr[1]
        entry.update(kind="logistic", mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                     coef=clf.coef_[0].tolist(), intercept=float(clf.intercept_[0]))
    entry["thresholds"] = {}
    for a in (0.01, 0.02):
        thr, cov = sgr_threshold(sc, yc, a, 0.05)
        acc = st >= thr
        entry["thresholds"][str(a)] = {"theta": None if not np.isfinite(thr) else float(thr), "cal_coverage": cov,
                                       "test_coverage": float(acc.mean()),
                                       "test_risk": float((1 - yt[acc]).sum() / max(1, acc.sum()))}
    out["systems"][s] = entry
    print(s, json.dumps(entry["thresholds"]))
dst = Path(__file__).parent / "data" / "gate.json"
dst.parent.mkdir(exist_ok=True)
dst.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", dst)
