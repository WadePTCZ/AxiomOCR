"""Phase 33（223）：微歪 / 紙面捲曲的頁面 → 只把文字框的座標「攤平」（影像與文字不動），再照攤平後的座標重新排閱讀順序。
為什麼：tilt33 只處理整頁歪 ≥ 2° 的照片；歪 1° 時，寬 40 個字高的收據左右兩端就差 0.7 列 → 金額會配到上一列或下一列的標籤。訓練時的擾動也沒有這種偏移。
作法：每一行（寬 > 3 倍高）上下緣的斜率 s_i，中心 (x_i, y_i)，權重 w_i = 行寬；設斜率場 s(x, y) = t0 + t1·u + t2·v，u = (x − W/2)/W、v = (y − H/2)/H，
     用重新加權的最小平方（離群的行權重變小；t1、t2 加懲罰 → 行數少時退回整頁一個角度）求 t0、t1、t2；
     點 (x, y) 沿著斜率場走回頁面中線的高度：y' = y − ∫ s du = y − W·(t0·u + t1·u²/2 + t2·u·v)。
     行框 = [x0, 上緣兩角 y' 的平均, x1, 下緣兩角 y' 的平均]。
drift = 同一列左右兩端的高度差最大值（以行高為單位）；< MIN_DRIFT 的頁面完全不動；> MAX_DRIFT 或擬合不好（殘差 |s_i − s| 的加權中位數 > MAX_RES，多半是場景照或橫躺的頁面）也不動。
門檻只看訓練用的照片池決定。攤平過的頁多寫 flat_by = [t0, t1, t2, 上緣補的 m, 原本的 H]，要把框換回影像座標時用（webapp/kv33.py）。
python -I flat33.py --in a.jsonl --out b.jsonl [--stat 1]"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
MIN_DRIFT, MAX_DRIFT, MAX_RES = 0.25, 12.0, 0.02


def field(r):
    """→ (t0, t1, t2)、行高的中位數、殘差的加權中位數；行數不夠 → None"""
    X = []
    for l in r["lines"]:
        p = l.get("poly")
        if not p or len(p) != 4:
            continue
        w, h = math.dist(p[0], p[1]), math.dist(p[0], p[3])
        if w > max(20, 3 * h) and p[1][0] > p[0][0]:
            s = ((p[1][1] - p[0][1]) + (p[2][1] - p[3][1])) / max(1e-6, (p[1][0] - p[0][0]) + (p[2][0] - p[3][0]))
            X.append((sum(q[0] for q in p) / 4 / r["W"] - .5, sum(q[1] for q in p) / 4 / r["H"] - .5, s, w, h))
    if len(X) < 4:
        return None
    X = np.array(X); u, v, s, w, h = X.T; A = np.stack([np.ones_like(u), u, v], 1); w = w / w.sum()
    o = np.argsort(s); t = np.array([s[o][np.searchsorted(np.cumsum(w[o]), .5)], 0, 0])
    for _ in range(20):
        e = np.abs(s - A @ t); k = w / (1 + (e / max(.004, np.median(e) * 1.5)) ** 2)       # 柯西權重
        t = np.linalg.solve((A * k[:, None]).T @ A + np.diag([0, .02, .02]) * k.sum() * .5, (A * k[:, None]).T @ s)
    e = np.abs(s - A @ t); o = np.argsort(e)
    return t, float(np.median(h)), float(e[o][min(len(e) - 1, np.searchsorted(np.cumsum(w[o]), .5))])


def flat(r, thr=MIN_DRIFT):
    """→ (新的頁面, drift)；不用動的原樣傳回"""
    f = field(r)
    if f is None:
        return r, 0.0
    (t0, t1, t2), h, res = f; W, H = r["W"], r["H"]
    g = lambda x, y: y - W * (t0 * (x / W - .5) + t1 * (x / W - .5) ** 2 / 2 + t2 * (x / W - .5) * (y / H - .5))      # noqa: E731
    x0, x1 = min(l["box"][0] for l in r["lines"]), max(l["box"][2] for l in r["lines"])
    d = max(abs((g(x1, y) - y) - (g(x0, y) - y)) for y in (min(l["box"][1] for l in r["lines"]), max(l["box"][3] for l in r["lines"]))) / max(1, h)
    if d < thr or d > MAX_DRIFT or res > MAX_RES:
        return r, d
    from kv_neural import reading_order
    L = []
    for l in r["lines"]:
        b = l["box"]; p = l["poly"] if l.get("poly") and len(l["poly"]) == 4 else [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]
        a, c = (g(*p[0]) + g(*p[1])) / 2, (g(*p[3]) + g(*p[2])) / 2
        L.append(dict(l, box=[b[0], round(min(a, c - 1), 1), b[2], round(max(c, a + 1), 1)], box0=b))
    m = min(0, min(l["box"][1] for l in L))                 # 拉平後超出上緣 → 整頁往下移
    for l in L:
        l["box"][1] -= m; l["box"][3] -= m
    o = reading_order(L); return dict(r, lines=[L[i] for i in o], H=max(H, math.ceil(max(l["box"][3] for l in L))), flat=round(d, 2), flat_by=[float(t0), float(t1), float(t2), m, H], order=o), d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--in", dest="src", required=True); ap.add_argument("--out", default=""); ap.add_argument("--thr", type=float, default=MIN_DRIFT); a = ap.parse_args()
    D, n, fo = [], 0, open(a.out, "w", encoding="utf-8") if a.out else None
    for l in open(a.src, encoding="utf-8"):
        r, d = flat(json.loads(l), a.thr); D.append(d); n += "flat" in r
        if fo:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    q = np.array(D); print(f"{a.src.split('/')[-2]}：{len(q)} 頁，攤平 {n} 頁；左右高度差（列）中位數 {np.median(q):.2f}，≥ 0.25 {np.mean(q >= .25):.0%}、≥ 0.5 {np.mean(q >= .5):.0%}、≥ 1 {np.mean(q >= 1):.0%}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
