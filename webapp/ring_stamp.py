"""[Phase 15] 環狀章（圓 / 橢圓章）沿弧排列的文字：橢圓偵測 → 橢圓極座標展開成直條 → 一般 OCR（det + rec）讀。零 VLM。
（簡報「下一步」#3）一般 OCR 的偵測框是直的四邊形，沿弧排列的店名（上弧）與地址（下弧）讀不出來：
師大 n06 的店名「阿溪水果專賣店」在 E4 完全沒讀到。

橢圓參數式（中心 (cx, cy)、半軸 A、B、旋轉 θ；ρ = 相對半徑，外框 = 1；φ = 參數角，影像 y 向下 → φ = 270° 在正上方）：
    P(ρ, φ) = (cx, cy) + R(θ) · (ρ·A·cos φ, ρ·B·sin φ)
上弧（店名）：φ 由左側的空隙 φ_L 往上繞到右側的空隙 φ_R + 360°，字頭朝外 → 展開圖第 0 列 = 外側 ρ_out
下弧（地址）：φ 由 φ_L 往下繞到 φ_R，字頭朝內 → 展開圖第 0 列 = 內側 ρ_in
文字帶 [ρ_in, ρ_out]：徑向墨跡覆蓋率（同一個 ρ 繞一圈有多少比例是墨）找外框線與內圈線（連續的線 ≥ 0.6，文字列約 0.1–0.4）。
展開時水平（弧長）與垂直（徑向）用同一個縮放 → 字的長寬比不變；字高放大到約 56 px 給辨識模型。"""
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

TWO_PI = 2 * np.pi


def _ink_mask(bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if bgr.ndim == 3:                                    # 淡紅 / 淡藍的章在灰階可能比 Otsu 門檻亮 → 有彩度的也算墨（紙的彩度 ≈ 0–10）
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        m |= ((hsv[..., 1] > 45) & (hsv[..., 2] < 245)).astype(np.uint8) * 255
    return m


def _pts(e, rho, phi):
    cx, cy, A, B, th = e
    xe, ye = rho * A * np.cos(phi), rho * B * np.sin(phi)
    c, s = np.cos(th), np.sin(th)
    return cx + xe * c - ye * s, cy + xe * s + ye * c


def _sample(mask, e, rho, phi):
    x, y = _pts(e, rho, phi)
    H, W = mask.shape
    xi, yi = np.clip(np.rint(x).astype(int), 0, W - 1), np.clip(np.rint(y).astype(int), 0, H - 1)
    return mask[yi, xi] > 0


def _norm(fit):
    (cx, cy), (w2, h2), ang = fit
    A, B = w2 / 2, h2 / 2
    th = (np.deg2rad(ang) + np.pi / 2) % np.pi - np.pi / 2         # θ ∈ [−90°, 90°)
    if abs(th) > np.pi / 4:                              # 讓 A 是接近水平的軸、θ ∈ (−45°, 45°]（φ = 270° 才會在正上方）
        A, B, th = B, A, th - np.sign(th) * np.pi / 2
    return (float(cx), float(cy), float(A), float(B), float(th))


def _rho_ang(pts, e):
    cx, cy, A, B, th = e
    c, s = np.cos(th), np.sin(th)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    u, v = (dx * c + dy * s) / A, (-dx * s + dy * c) / B
    return np.hypot(u, v), np.arctan2(v, u)


def _densify(poly, step=2.0):
    out = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        k = max(1, int(np.hypot(*(b - a)) / step))
        out.append(a + (b - a) * np.arange(k)[:, None] / k)
    return np.vstack(out)


def _long_lines(m):
    """表格線：水平 / 垂直開運算後，只留夠長的線段（≥ 150 px 且 ≥ 12% 頁寬 / 頁高）。
    彎曲的環線頂端也會被短的開運算核留下（曲率半徑 R、線寬 t 的弧裡最長的水平段 ≈ 2√(2Rt)，n06 約 105 px），所以要用長度過濾。"""
    H, W = m.shape
    L = max(40, int(0.03 * max(H, W)))
    out = np.zeros_like(m)
    for k, minlen, ax in (((L, 1), max(150, 0.12 * W), 2), ((1, L), max(150, 0.12 * H), 3)):
        op = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, k))
        n, lab, st, _ = cv2.connectedComponentsWithStats(op, connectivity=8)
        keep = np.zeros(n, np.uint8)
        keep[1:] = (st[1:, ax] >= minlen) * 255
        out |= keep[lab]
    return out


def find_rings(bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> List[Tuple[float, float, float, float, float]]:
    """頁面上的環狀章外框（橢圓）。章常碰到表格線（n06 的章碰到格子左邊線）→ 先去掉長的水平 / 垂直線，
    再對每個連通區塊取凸包（環 ＋ 裡面的字 → 凸包 = 外框）→ 凸包點擬合橢圓 → 檢查：凸包貼合橢圓、原圖沿外框有連續的環線、
    環內有字。回傳 (cx, cy, A, B, θ)，A 是接近水平的半軸。"""
    m = _ink_mask(bgr) if mask is None else mask
    H, W = m.shape
    # 去掉表格線後，線穿過的地方環線會斷 3–5 px → 7×7 閉運算接回
    m2 = cv2.morphologyEx(cv2.subtract(m, _long_lines(m)), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m2, connectivity=8)
    phis = np.linspace(0, TWO_PI, 720, endpoint=False)[None, :]
    out = []
    for i in range(1, n):
        x, y, w, h, _ = stats[i]
        if min(w, h) < max(40, 0.04 * min(H, W)) or max(w, h) > 0.7 * max(H, W) or min(w, h) / max(w, h) < 0.45:
            continue
        cnts, _ = cv2.findContours((lab[y:y + h, x:x + w] == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hull = cv2.convexHull(max(cnts, key=len))[:, 0, :].astype(np.float64) + (x, y)
        if len(hull) < 8:
            continue
        pts = _densify(hull)
        e = _norm(cv2.fitEllipse(pts.astype(np.float32)))
        if min(e[2], e[3]) < 20 or np.median(np.abs(_rho_ang(pts, e)[0] - 1)) > 0.03:
            continue
        ring = _sample(m, e, np.linspace(0.88, 1.0, 13)[:, None], phis).mean(axis=1).max()
        if ring < 0.7:                                   # 沒有連續的外框線（一團字、手寫圈圈）
            continue
        band = _sample(m, e, np.linspace(0.55, 0.92, 12)[:, None], np.linspace(0, TWO_PI, 360)[None, :]).mean()
        if band < 0.012 or band > 0.45:                  # 裡面沒有字（只是圓圈）；細明體的細字約 0.014。> 0.45 = 實心的圓形商標（FATURA）
            continue
        out.append(e)
    out.sort(key=lambda e: -e[2] * e[3])                 # 同心的（外框線的內緣、內圈線）只留最外面那個
    keep = []
    for e in out:
        if not any(np.hypot(e[0] - k[0], e[1] - k[1]) < 0.25 * min(k[2], k[3]) and e[2] <= k[2] * 1.05 for k in keep):
            keep.append(e)
    return keep


def text_band(mask, e) -> Tuple[float, float]:
    """徑向覆蓋率 → 文字帶 [ρ_in, ρ_out]。"""
    rhos = np.arange(0.30, 1.08, 0.01)
    cov = _sample(mask, e, rhos[:, None], np.linspace(0, TWO_PI, 1440, endpoint=False)[None, :]).mean(axis=1)
    line = cov >= 0.6
    i = len(rhos) - 1
    while i > 0 and not line[i]:                         # 由外往內：先碰到外框線
        i -= 1
    while i > 0 and line[i]:                             # 穿過外框線
        i -= 1
    r_out = rhos[i] if i > 0 else 0.95
    j = i - 8                                            # 至少隔一個字高（≈ 0.08）才找內圈線
    while j > 0 and not line[j] and rhos[j] > r_out - 0.6:
        j -= 1
    r_in = rhos[j] + 0.01 if j > 0 and line[j] and rhos[j] > r_out - 0.6 else max(0.3, r_out - 0.32)
    return float(r_in), float(r_out)


def _gaps(mask, e, r_in, r_out) -> Tuple[float, float]:
    """上弧與下弧文字之間左右兩個空隙的角度（φ_L 在 140°–220°，φ_R 在 −40°–40°：店名置中在上、地址置中在下）。"""
    n = 720
    phi = np.linspace(0, TWO_PI, n, endpoint=False)
    rr = np.linspace(r_in + 0.02, r_out - 0.02, 8)[:, None]
    prof = _sample(mask, e, rr, phi[None, :]).mean(axis=0).astype(np.float64)
    k = 7                                                # 約 3° 的環狀平滑
    sm = np.convolve(np.r_[prof[-k:], prof, prof[:k]], np.ones(k) / k, mode="same")[k:-k]
    deg = np.rad2deg(phi)
    empty = sm <= 0.3 * np.percentile(sm, 75)
    # 橢圓上等弧長排列的字在兩側佔的參數角比較大 → 「最深的空隙」會落在字與字之間；改取最靠近水平軸的空隙
    # （n06：「賣」與「店」之間 327°、「店」與右側圖示之間 355° → 取 355°）
    out = []
    for center, lo, hi in ((180.0, 140, 220), (0.0, -40, 40)):
        d = (deg - center + 180) % 360 - 180
        idx = np.where((d >= lo - center) & (d <= hi - center))[0]
        cand = idx[empty[idx]]
        j = cand[np.argmin(np.abs(d[cand]))] if len(cand) else idx[np.argmin(sm[idx])]
        out.append(float(phi[j]))
    return out[0], out[1]


def unwrap(bgr, e, rho0, rho1, phi0, phi1, target_h=56):
    """展開 φ0 → φ1、列由 rho0 → rho1 的一段弧；水平與垂直同一縮放。"""
    cx, cy, A, B, th = e
    ph = np.linspace(phi0, phi1, 721)
    rm = (rho0 + rho1) / 2
    xa, ya = rm * A * np.cos(ph), rm * B * np.sin(ph)
    L = float(np.sum(np.hypot(np.diff(xa), np.diff(ya))))
    radial = float(np.mean(np.hypot(A * np.cos(ph), B * np.sin(ph)))) * abs(rho1 - rho0)
    scale = max(1.0, target_h / max(radial, 1.0))
    Wo, Ho = max(16, int(L * scale)), max(16, int(radial * scale))
    PH, R = np.meshgrid(np.linspace(phi0, phi1, Wo), np.linspace(rho0, rho1, Ho))
    mx, my = _pts(e, R, PH)
    return cv2.remap(bgr, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))


def ring_strips(bgr: np.ndarray, e, mask=None) -> Dict[str, np.ndarray]:
    m = _ink_mask(bgr) if mask is None else mask
    r_in, r_out = text_band(m, e)
    pl, pr = _gaps(m, e, r_in, r_out)
    pad = (r_out - r_in) * 0.12                          # 上下各留一點，字的筆畫不會被切掉
    top = unwrap(bgr, e, r_out + pad, r_in - pad, pl, pr if pr > pl else pr + TWO_PI)     # 經過 270°（上）
    bot = unwrap(bgr, e, r_in - pad, r_out + pad, pl, pr if pr < pl else pr - TWO_PI)     # 經過 90°（下）
    return {"top": top, "bottom": bot, "band": (r_in, r_out), "gaps": (float(np.rad2deg(pl)), float(np.rad2deg(pr)))}


def paddle_ocr_fn(eng, post=lambda s: s):
    """整頁 OCR（det + rec）＋ 每一行的 CTC 機率（PaddleEngine 掛在 rec post_op 上的擷取）→ [(poly, text, score, char_prob)]。
    char_prob(i, ch) = 第 i 個輸出字的時間步 ±2 內，字 ch 的最大機率（K9 街道表在多條候選街道之間用它選）。
    post = 字串後處理（簡 → 繁，逐字對應，位置不變）。"""
    from ocr_core import ctc_greedy, _softmax_if_needed
    idx = {c: k for k, c in enumerate(eng.chars)}

    def run(img):
        eng.post_op._p5_buffer = []
        try:
            lines = eng.page_ocr(img)
        finally:
            buf, eng.post_op._p5_buffer = eng.post_op._p5_buffer, None
        dec = [(ctc_greedy(P, eng.chars), P) for b in buf for P in (_softmax_if_needed(x) for x in (b if b.ndim == 3 else b[None]))]
        out = []
        for poly, t, sc in lines:
            cp = None
            for (txt, steps), P in dec:
                if txt == t and len(steps) == len(t):
                    ts = [st for st, _ in steps]
                    cp = (lambda P, ts: lambda i, ch: float(P[max(0, ts[i] - 2):ts[i] + 3, idx[ch]].max())
                          if 0 <= i < len(ts) and ch in idx else 0.0)(P, ts)
                    break
            out.append((poly, post(t), sc, cp))
        return out
    return run


def read_rings(bgr: np.ndarray, ocr_fn, min_score: float = 0.5, fix_fn=None) -> List[Dict[str, Any]]:
    """ocr_fn(img) → [(poly, text, score[, char_prob])]（PaddleEngine.page_ocr 或 paddle_ocr_fn）。
    fix_fn(text, char_prob) → 修正後的字串、(字串, 說明) 或 None（例：K9 街道表）；有修正時原讀值留在 <part>_raw、說明在 <part>_fix_note。
    回傳每個章的上弧 / 下弧讀值與外框 box。"""
    m = _ink_mask(bgr)
    out = []
    for e in find_rings(bgr, m):
        s = ring_strips(bgr, e, m)
        item = {"ellipse": [round(float(v), 3) for v in e], "band": s["band"], "gaps": s["gaps"]}
        for part in ("top", "bottom"):
            strip = cv2.copyMakeBorder(s[part], 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            got = sorted(((min(p[0] for p in ln[0]), ln[1], ln[2], ln[3] if len(ln) > 3 else None)
                          for ln in ocr_fn(strip) if ln[2] >= min_score and ln[1].strip()), key=lambda g: g[0])
            text = "".join(g[1] for g in got)
            if fix_fn and text:
                offs = np.cumsum([0] + [len(g[1]) for g in got])

                def char_prob(i, ch):
                    k = int(np.searchsorted(offs, i, side="right")) - 1
                    cp = got[k][3] if 0 <= k < len(got) else None
                    return cp(i - int(offs[k]), ch) if cp else 0.0
                res = fix_fn(text, char_prob)
                fixed, note = res if isinstance(res, tuple) else (res, None)
                if fixed and fixed != text:
                    item[part + "_raw"], text = text, fixed
                    if note:
                        item[part + "_fix_note"] = note
            item[part] = text
            item[part + "_score"] = round(float(np.mean([g[2] for g in got])), 4) if got else 0.0
        cx, cy, A, B, th = e
        R = max(A, B)
        H, W = bgr.shape[:2]
        item["box"] = [int(max(0, cx - R)), int(max(0, cy - R)), int(min(W, cx + R)), int(min(H, cy + R))]
        out.append(item)
    return out
