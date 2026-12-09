"""Phase 20 / 118: GBDT v2 (= train_lines.py's seller model: same training docs as LiLT) retrained in memory with train_lines.py's
recipe (seller part only; nothing is written to webapp/), evaluated per document, and compared paired with LiLT (exact McNemar).
v2's pickle was deleted after Phase 20, so this is the only way to get per-document v2 results.
python -I gbdt_v2_paired.py  -> adds eval.<ds>.gbdt_v2_retrained / mcnemar_lilt_vs_v2 to lilt_seller.json, v2 columns to lilt_seller_docs.json"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lilt_seller as L  # noqa: E402


def fit(rows):                                        # verbatim from train_lines.py
    X = np.vstack([r[1] for r in rows]); y = np.concatenate([r[2] for r in rows])
    per = defaultdict(int)
    for ds, _, yy in rows:
        per[ds] += len(yy)
    w = np.concatenate([np.full(len(yy), 1.0 / per[ds]) for ds, _, yy in rows]) * len(y) / len(per)
    w *= np.where(y == 1, (len(y) - y.sum()) / max(1, y.sum()), 1.0)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, l2_regularization=1.0, max_leaf_nodes=15, random_state=0)
    return m.fit(X, y, sample_weight=w)


def main():
    t0 = time.time()
    tr = L.train_docs()
    rows = [(x["ds"], L.SR.features(x["page"], x["cands"], L.kv_link.pairs(L.lines_of(x["page"]))),
             np.array([int(i == x["k"]) for i in range(len(x["cands"]))])) for x in tr]
    model = fit(rows)
    print(f"v2 retrained on {len(rows)} docs ({time.time() - t0:.0f}s)")
    ev = L.eval_docs()
    res_path, docs_path = HERE / "lilt_seller.json", HERE / "lilt_seller_docs.json"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    docs = json.loads(docs_path.read_text(encoding="utf-8"))
    assert [(d["ds"], d["doc"]) for d in docs] == [(e["ds"], e["doc"]) for e in ev]
    for d, e in zip(docs, ev):
        txt = None
        if e["cands"]:
            p = model.predict_proba(L.SR.features(e["page"], e["cands"], L.kv_link.pairs(L.lines_of(e["page"]))))[:, 1]
            txt = e["cands"][int(np.argmax(p))]["text"]           # thr 0.0 as in seller_ranker_v2.pkl
        d["v2_retrained"], d["v2_retrained_ok"] = txt, bool(L.is_ok(txt, e["gt"]))
    for ds in L.DSETS + ("ALL",):
        sel = [d for d in docs if ds == "ALL" or d["ds"] == ds]
        r = res["eval"][ds]
        r["gbdt_v2_retrained"] = round(float(np.mean([d["v2_retrained_ok"] for d in sel])), 4)
        r["mcnemar_lilt_vs_v2_retrained"] = L.mcnemar([d["lilt_ok"] for d in sel], [d["v2_retrained_ok"] for d in sel])
        r["mcnemar_lilt_vs_v2_retrained"] = {k.replace("v1", "v2"): v for k, v in r["mcnemar_lilt_vs_v2_retrained"].items()}
        print(f"{ds:<12} v2 retrained {r['gbdt_v2_retrained']:.4f} (train_lines.json {r['gbdt_v2_train_lines_json']}) | "
              f"LiLT {r['lilt']:.4f} | McNemar vs v2 {r['mcnemar_lilt_vs_v2_retrained']}")
    res["gbdt_v2_retrained_note"] = "train_lines.py seller recipe re-run in memory (sklearn " + __import__("sklearn").__version__ + \
        "); per-document predictions in lilt_seller_docs.json (v2_retrained*)"
    res_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    docs_path.write_text(json.dumps(docs, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
