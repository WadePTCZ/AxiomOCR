"""Phase 33（199）：同一個辨識模型看同一行的幾種不同裁切（多留邊、切緊、拉寬、壓窄、加強對比），把 CTC 機率存下來 → second33.polish 逐段裁決（每一種裁切當一個「讀者」）。
只做沒把握的行（最不確定的字元 1 − p ≥ gate，同 reread33.unsure）；不用其他模型。
python -I tta33.py --data <pages.jsonl> --ctc <dir> --out <工作夾> [--gate 0.05] [--shard k/n]  → <工作夾>/t1 … t6/<id>.npz（格式同 lexfix33；其他行是空的）
之後 second33.py tune --sets <工作夾>=ctc:t1:t2:t3:t4:t5:t6 --grid …"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--ctc", required=True); ap.add_argument("--out", required=True); ap.add_argument("--gate", type=float, default=0.05); ap.add_argument("--shard", default="0/1")
A = ap.parse_args(); sys.argv = sys.argv[:1]
if os.environ.get("OV_THREADS"):
    import openvino as ov
    _Core = ov.Core

    class _ThreadCore(_Core):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.set_property("CPU", {"INFERENCE_NUM_THREADS": int(os.environ["OV_THREADS"])})
    ov.Core = _ThreadCore
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
import cv2                                                # noqa: E402
import numpy as np                                        # noqa: E402
import runner                                             # noqa: E402
runner.torch_before_paddle()
from lexfix33 import compact, load_probs                  # noqa: E402
from reread33 import unsure                               # noqa: E402
from rerec33 import page_image                            # noqa: E402
from runner import Pipeline                               # noqa: E402
from second33 import crop                                 # noqa: E402
from trad import to_trad                                  # noqa: E402

NV = 6


def grow(l, px, py):
    """四角往外（負 = 往內）移 px、py 個字高"""
    q = np.array(l["poly"], np.float32); (cx, cy), (w, h), ang = cv2.minAreaRect(q)
    k = min(w, h); (dw, dh) = (px * k, py * k) if w >= h else (py * k, px * k)
    return dict(l, poly=cv2.boxPoints(((cx, cy), (max(2, w + 2 * dw), max(2, h + 2 * dh)), ang)).tolist())


def views(im, l):
    c = crop(im, l); g = cv2.cvtColor(c, cv2.COLOR_BGR2LAB); g[..., 0] = cv2.createCLAHE(2.0, (2, 4)).apply(g[..., 0]); g = cv2.cvtColor(g, cv2.COLOR_LAB2BGR)
    sharp = cv2.addWeighted(g, 1.6, cv2.GaussianBlur(g, (0, 0), max(1.0, min(c.shape[:2]) / 24)), -0.6, 0)
    return [crop(im, grow(l, .15, .06)), crop(im, grow(l, .3, .14)), crop(im, grow(l, .0, -.05)), cv2.resize(c, None, fx=1.14, fy=1, interpolation=cv2.INTER_CUBIC), cv2.resize(c, None, fx=.88, fy=1, interpolation=cv2.INTER_AREA), sharp]


pipe = Pipeline(); pipe.ensure_engine(lambda m: None); eng = pipe.engine
R = [json.loads(l) for l in open(A.data, encoding="utf-8")]; k, n = map(int, A.shard.split("/")); t0 = time.time(); N = 0
for r in R[k::n]:
    f = r["id"].replace("#", "_") + ".npz"
    if (Path(A.out) / f"t{NV}" / f).exists() or not r["lines"]:
        continue
    im, C = page_image(r), load_probs(A.ctc, r["id"])
    J = []
    for i, (l, c) in enumerate(zip(r["lines"], C)):
        if l.get("poly") and not l.get("src") and len(c[1]) and unsure(c[1]) >= A.gate:
            V = views(im, l)
            if all(v.size and min(v.shape[:2]) >= 4 for v in V):
                J += [(i, v, x) for v, x in enumerate(V)]
    D = [{} for _ in range(NV)]
    for v in range(NV):
        for i in range(len(r["lines"])):
            D[v][f"c{i}"], D[v][f"p{i}"] = np.array([], dtype="<U1"), np.zeros((0, 1), np.float16)
    J.sort(key=lambda q: q[2].shape[1] / q[2].shape[0])
    for b in range(0, len(J), 24):                         # 一次 24 張，馬上壓縮（整頁的完整機率要好幾 GB）
        for (i, v, _), o in zip(J[b:b + 24], eng.rec_only([q[2] for q in J[b:b + 24]])):
            names, M = compact(o["probs"], eng.chars, to_trad); D[v][f"c{i}"], D[v][f"p{i}"] = np.array(list(names)), M.astype(np.float16)
    for v in range(NV):
        p = Path(A.out) / f"t{v + 1}"; p.mkdir(parents=True, exist_ok=True); np.savez_compressed(str(p / f), **D[v])
    N += len(J) // NV
print(f"完成 {len(R[k::n])} 頁、{N} 行、{time.time() - t0:.0f} s", flush=True)
