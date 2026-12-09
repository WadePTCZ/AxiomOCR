"""[Phase 15] 環狀章偵測的誤報檢查：國外 4 個資料集的評測樣本（run_foreign.py 的 *.gt.json 記的影像路徑）逐張跑 find_rings。
python -I ring_false_pos.py <webapp_dir> <foreign 結果資料夾> <out.json>"""
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, sys.argv[1])
import ring_stamp as RS

out = {}
for ds in ("SROIE", "CORD", "WildReceipt", "FATURA"):
    hits, n = [], 0
    for g in sorted((Path(sys.argv[2]) / ds).glob("*.gt.json")):
        img = cv2.imread(json.loads(g.read_text(encoding="utf-8"))["image"])
        if img is None:
            continue
        n += 1
        r = RS.find_rings(img)
        if r:
            hits.append({"doc": g.name[:-8], "rings": [[round(v, 1) for v in e] for e in r]})
    out[ds] = {"n": n, "n_with_ring": len(hits), "hits": hits}
    print(ds, n, "張；偵測到環狀章：", len(hits), [h["doc"] for h in hits])
Path(sys.argv[3]).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
