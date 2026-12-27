"""Phase 33（199）：讀字步驟（取代 ocr32.py lines ＋ lexfix33.py probs）—— 部署的 OCR 照跑，順便把每一行的四角座標與「第一次讀字時」的 CTC 機率存下來。
為什麼：原本的字典修正 / 第二讀者用外接矩形重新裁切再讀一次；歪斜的行裁得比較差，連同一個模型都會讀錯 → 證據不可靠。這裡的機率就是輸出那一行文字的機率。
python -I ocr33.py --list <清單 json：[{"id","image"}…]> --out <資料夾> [--shard k/n]      環境變數同 ocr32：OV_THREADS、OCR_DET_BOX_THRESH、OCR_DET_THRESH、OCR_DEVICE
  <out>/<id>.json：同 ocr32，行多了 "poly"（四角）；<out>/<id>.p<頁>.npz：c<i> / p<i> = 第 i 行的候選字與機率（lexfix33.compact；重組過的行是空的）"""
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
ap.add_argument("--list", required=True); ap.add_argument("--out", required=True); ap.add_argument("--shard", default="0/1")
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
from lexfix33 import compact                              # noqa: E402
from ocr_core import _softmax_if_needed, ctc_greedy       # noqa: E402
from runner import Pipeline, load_document, reform_lines, upscale_factor, upscale_image   # noqa: E402
from trad import to_trad                                  # noqa: E402

pipe = Pipeline(); pipe.ensure_engine(lambda m: None); eng = pipe.engine


class Buf(list):
    """辨識器每解碼一批就呼叫 append(P)：馬上壓成候選字 ＋ 機率（整頁的完整機率要好幾 GB）"""
    def append(s, P):
        for p in P if P.ndim == 3 else P[None]:
            p = _softmax_if_needed(p); super().append((ctc_greedy(p, eng.chars)[0], *compact(p, eng.chars, to_trad)))


def read(img):
    """→ [(poly, 文字, 信心)], {poly: (候選字, 機率)}"""
    b = eng.post_op._p5_buffer = Buf()
    try:
        L = eng.page_ocr(img)
    finally:
        eng.post_op._p5_buffer = None
    by = {}
    for t, names, M in b:
        by.setdefault(t, []).append((names, M))
    ev = {}
    for poly, t, _ in L:
        if by.get(t):
            ev[json.dumps(poly)] = by[t].pop(0) if len(by[t]) > 1 else by[t][0]
    return [(p, to_trad(t), s) for p, t, s in L], ev


def height(L):
    """橫向行（寬 ≥ 高）的行高中位數；< 3 行 → 0"""
    b = [(max(q[0] for q in p) - min(q[0] for q in p), max(q[1] for q in p) - min(q[1] for q in p)) for p, _, _ in L]; h = sorted(y for x, y in b if x >= y > 0)
    return h[len(h) // 2] if len(h) >= 3 else 0


def shrink(img, L, ev):
    """字太大（行高中位數 > SHRINK_T）→ 整頁縮小到行高約 SHRINK_H 再讀一次，座標換回原圖。
    為什麼：偵測模型看大字會切碎、切掉頭尾；高解析度的點陣字，筆畫是一顆一顆分開的點，縮小才連得起來（V1 國外 32 頁，還沒做任何修正：265 → 288 / 346 組）"""
    T, H = float(os.environ.get("SHRINK_T", "0")), float(os.environ.get("SHRINK_H", "32")); h = height(L)
    n = lambda L: sum(len(t.strip()) * s for _, t, s in L); c = lambda L: n(L) / max(1, sum(len(t.strip()) for _, t, _ in L)); bad = c(L) < 0.75      # noqa: E731（bad：點陣字碎成一堆小框時，平均信心只有 0.5）
    if not T or h <= T and not bad:
        return L, ev, None
    f = max(0.3, H / h) if h > T else 0.5; L2, e2 = read(cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
    if c(L2) <= c(L) if bad else n(L2) < 0.7 * n(L):       # 沒有變好 / 少讀到三成以上 → 不用
        return L, ev, None
    up = lambda p: [[int(round(v / f)) for v in q] for q in p]      # noqa: E731
    return [(up(p), t, s) for p, t, s in L2], {json.dumps(up(json.loads(q))): v for q, v in e2.items()}, round(f, 3)


def page(img):
    L, ev = read(img)
    k = upscale_factor(L, img.shape); L, ev, f = shrink(img, L, ev)
    if k > 1 and f is None:
        img = upscale_image(img, k); L, ev = read(img)
    n0 = len(L); L, _ = reform_lines(L)
    out, d = [], {}
    for i, (poly, t, s) in enumerate(L):
        q = [[int(v) for v in p] for p in poly]
        out.append({"box": [min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q)], "text": t, "score": round(float(s), 4), "poly": q})
        names, M = ev.get(json.dumps(poly), ([], np.zeros((0, 1), np.float32)))
        d[f"c{i}"], d[f"p{i}"] = np.array(list(names), dtype=None if len(names) else "<U1"), M.astype(np.float16)
    return {"width": img.shape[1], "height": img.shape[0], "upscale": k if k > 1 and f is None else None, "shrink": f, "lines": out}, d, n0


k, n = (int(x) for x in A.shard.split("/"))
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
t0, done = time.time(), 0
for it in json.loads(Path(A.list).read_text(encoding="utf-8"))[k::n]:
    dst = OUT / f"{it['id']}.json"
    if dst.exists():
        continue
    try:
        t, src = time.time(), Path(it["image"])
        im0 = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
        pages = []
        for i, im in enumerate(load_document(src)):
            pg, d, _ = page(im); pages.append(pg); np.savez_compressed(str(OUT / f"{it['id']}.p{i}.npz"), **d)
        dst.write_text(json.dumps({"image": str(src), "orig_wh": [int(im0.shape[1]), int(im0.shape[0])], "pages": pages, "sec": round(time.time() - t, 2)}, ensure_ascii=False), encoding="utf-8")
        done += 1
    except Exception as e:                                # noqa: BLE001
        print(f"{it['id']}: 失敗 {type(e).__name__}: {e}", flush=True)
print(f"完成 {done} 張、{time.time() - t0:.0f} s", flush=True)
