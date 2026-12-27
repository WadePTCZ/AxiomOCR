"""Phase 33（193）：影像裡的格線（傳統影像處理，不用模型）→ 「兩段文字之間隔了幾條線」「這一段的上 / 下 / 左 / 右多近有線」。
原因：P0 在表單上的錯很多是「值在哪一格」，格線只看得到影像、OCR 行裡沒有。
作法：LSD 線段偵測 → 近水平（長度 ≥ 2 倍字高）與近垂直（≥ 1.3 倍字高、不是某一行字自己的筆畫）的線段畫成線圖
      → h[y, x] = 這一點上面有幾條水平線、v[y, x] = 左邊有幾條垂直線（累計次數）→ 每 4 px 取一點存檔。
      兩點之間隔了幾條線 = 累計次數的差（沿著列走、再沿著欄走；兩條路取少的）。
python -I rules33.py <jsonl> [<jsonl>…]      → D:/p33/rules/<ds>/<id>.npz（讀 imgcache33 的影像）；已存在就跳過"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = Path("D:/p33/rules")
STEP = 4


def name(r):
    import imgcache33
    return ROOT / r["ds"] / (imgcache33.name(r).stem + ".npz")


def linemaps(im, boxes):
    """im = 灰階影像、boxes = 文字行的框（影像座標）→ (h, v)：uint8 的累計次數，每 STEP px 一點"""
    import cv2
    H, W = im.shape
    mh = float(np.median([b[3] - b[1] for b in boxes])) if boxes else 20.0
    seg = cv2.createLineSegmentDetector(0).detect(im)[0]
    hm, vm = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    if seg is not None:
        seg = seg.reshape(-1, 4)
        dx, dy = seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]
        n = np.hypot(dx, dy)
        hz = (np.abs(dy) < 0.2 * np.abs(dx)) & (n >= max(20, 2.0 * mh))
        vt = (np.abs(dx) < 0.2 * np.abs(dy)) & (n >= max(14, 1.3 * mh))
        if boxes and vt.any():                             # 大字自己的直筆畫（中心在某一行的框裡、長度不超過那一行的高）不算
            B = np.asarray(boxes, np.float32)
            idx = np.nonzero(vt)[0]
            cx, cy = (seg[idx, 0] + seg[idx, 2]) / 2, (seg[idx, 1] + seg[idx, 3]) / 2
            ins = (cx[:, None] > B[None, :, 0]) & (cx[:, None] < B[None, :, 2]) & (cy[:, None] > B[None, :, 1]) & (cy[:, None] < B[None, :, 3])
            vt[idx[(ins & (n[idx][:, None] <= 1.15 * (B[:, 3] - B[:, 1])[None])).any(1)]] = False
        for ok, m in ((hz, hm), (vt, vm)):
            for x0, y0, x1, y1, k in np.c_[seg[ok], n[ok]]:
                ex, ey = (x1 - x0) / k * 5, (y1 - y0) / k * 5  # 兩端各延長 5 px（交叉的地方常斷開）；粗 5 px → 同一條線的兩個邊緣併成一條
                cv2.line(m, (int(round(x0 - ex)), int(round(y0 - ey))), (int(round(x1 + ex)), int(round(y1 + ey))), 1, 5)
    # 形態學：連續的墨跡（交叉點不會斷開，補 LSD 在窄列距表格漏掉的細線）；先往垂直方向加粗 1 px 容忍微斜
    ink = cv2.adaptiveThreshold(im, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    lh, lv = int(max(24, 3.0 * mh)), int(max(18, 2.2 * mh))
    a = cv2.morphologyEx(cv2.dilate(ink, np.ones((3, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((1, lh), np.uint8))
    b = cv2.morphologyEx(cv2.dilate(ink, np.ones((1, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((lv, 1), np.uint8))
    for g, m, k in ((a, hm, 2), (b, vm, 3)):              # 太粗的（> 0.6 倍字高：色塊、照片陰影）不算線
        _, lab, st, _ = cv2.connectedComponentsWithStats(g, connectivity=8)      # st 的欄：左、上、寬、高、面積
        thin = st[:, 4] / np.maximum(1, st[:, k]) <= max(6, 0.6 * mh)      # 平均粗細 = 面積 ÷ 長度
        thin[0] = False
        m |= cv2.dilate(thin[lab].astype(np.uint8), np.ones((3, 3), np.uint8))
    h = np.zeros((H, W), np.int32); v = np.zeros((H, W), np.int32)
    h[1:] = np.cumsum((hm[1:] > hm[:-1]), 0)
    v[:, 1:] = np.cumsum((vm[:, 1:] > vm[:, :-1]), 1)
    s = STEP // 2
    return np.minimum(h[s::STEP, s::STEP], 255).astype(np.uint8), np.minimum(v[s::STEP, s::STEP], 255).astype(np.uint8)


def make(r):
    import cv2
    import imgcache33
    f = name(r)
    if f.exists():
        return 0
    im = cv2.imdecode(np.fromfile(str(imgcache33.name(r)), np.uint8), cv2.IMREAD_GRAYSCALE)
    s = im.shape[1] / r["W"]
    h, v = linemaps(im, [[c * s for c in b] for b in r["boxes"]])
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(f), h=h, v=v)
    return 1


def load(r, dev):
    """→ (h, v) 的張量；沒有影像 → None"""
    import torch
    f = name(r)
    if not r.get("image") or not f.exists():
        return None
    z = np.load(str(f))
    return tuple(torch.from_numpy(z[k].astype(np.int64)).to(dev) for k in ("h", "v"))


def feats(maps, sb, tf):
    """maps = (h, v)；sb = 段框 [N, 4]（擾動後的 0–1 座標）；tf = (W, H, H0, sx, sy, tx, ty, top) 把它轉回原頁座標。
    → 兩兩 [N, N, 4]（i → j：1 / (1 + 隔幾條垂直線)、1 / (1 + 隔幾條水平線)、完全沒隔線、這頁有線）、
      每段 [N, 5]（下 / 上 / 右 / 左最近的線有多近 = 1 / (1 + 距離 / 字高)、這頁有線）"""
    import torch
    N, dev = sb.size(0), sb.device
    if maps is None:
        return torch.zeros(N, N, 4, device=dev), torch.zeros(N, 5, device=dev)
    h, v = maps
    Hs, Ws = h.shape
    W, H, H0, sx, sy, tx, ty, top = tf
    X = lambda t: ((t * W - tx) / sx / W * Ws).clamp(0, Ws - 1)                  # noqa: E731
    Y = lambda t: (((t * H - ty) / sy + top) / H0 * Hs).clamp(0, Hs - 1)         # noqa: E731
    x0, y0, x1, y1 = X(sb[:, 0]), Y(sb[:, 1]), X(sb[:, 2]), Y(sb[:, 3])
    xf, yf = (x0 + x1) / 2, (y0 + y1) / 2
    x, y = xf.long(), yf.long()
    vr, hc = v[y][:, x], h[:, x][y]                        # vr[i, j] = v[y_i, x_j]；hc[i, j] = h[y_i, x_j]
    dv, dh = vr.diagonal(), hc.diagonal()
    nv1 = (vr - dv[:, None]).abs()                         # 沿 i 的那一列走到 j 的欄
    nv2 = (dv[None] - vr.T).abs()                          # 沿 j 的那一列
    nh1 = (hc.T - dh[:, None]).abs()                       # 沿 i 的那一欄走到 j 的列
    nh2 = (dh[None] - hc).abs()                            # 沿 j 的那一欄
    has = float(h.max() + v.max() > 0)
    cross = torch.minimum(nv1 + nh2, nh1 + nv2)
    p = torch.stack([1 / (1 + torch.minimum(nv1, nv2).float()), 1 / (1 + torch.minimum(nh1, nh2).float()), (cross == 0).float(), torch.ones_like(vr, dtype=torch.float32)], -1) * has
    u = (y1 - y0).median().clamp(min=1.0)
    ry, rx = torch.arange(Hs, device=dev)[:, None], torch.arange(Ws, device=dev)[:, None]
    cH, cV = h[:, x], v[y].T                               # [Hs, N]、[Ws, N]
    big = 1e6

    def near(c, r, k, d0, after):
        """沿一條線找最近的一條格線的距離（格）"""
        ok = (r > k[None]) & (c > d0[None]) if after else (r < k[None]) & (c < d0[None])
        d = torch.where(ok, (r - k[None]).abs().float(), torch.full_like(c, big, dtype=torch.float32)).amin(0)
        return d
    hy, hx = (y1 - y0) / 2, (x1 - x0) / 2
    e = [near(cH, ry, y, dh, True) - hy, near(cH, ry, y, dh, False) - hy, near(cV, rx, x, dv, True) - hx, near(cV, rx, x, dv, False) - hx]
    q = torch.stack([1 / (1 + t.clamp(min=0) / u) for t in e] + [torch.ones(N, device=dev)], -1) * has
    return p, q


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    R = []
    for f in sys.argv[1:]:
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if r.get("image") and r["lines"]:
                R.append({**{k: r.get(k) for k in ("ds", "id", "W", "H")}, "boxes": [x["box"] for x in r["lines"]]})
    with Pool(8) as p:
        n = sum(p.imap_unordered(make, R, chunksize=16))
    print(f"{len(R)} 頁，新存 {n}")
