"""Phase 33（245）：合成「褪色的點陣 / 熱感收據字」的文字行影像，用來微調辨識模型（recft33.py）。
真實樣子（國內收銀機統一發票）：16 列的點陣字形、點和點分開、每一根針的墨色不同、整段褪色、0 中間有斜線、背面的字透過來、底下有淡色底紋。
做法：字形 → 點陣 B（新細明體內建的 16 / 24 點陣字形，或等寬字型縮到小尺寸再二值化）→ 每一點畫成一個小圓 → 墨色 I(x, y) = 點的深淺 × 每列針的增益 × 平滑的褪色場
      影像 = 紙 · (1 − a · I) ＋ 墨水顏色 · a · I（a = 整體濃度，0.12–0.9）→ 透印、底紋、上下行的殘邊 → 微歪 → 縮到相機解析度（字高 16–64 像素）→ 模糊、雜訊、JPEG
python -I dotgen33.py <輸出 png>      畫一張樣本總覽"""
import random
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WF = "C:/Windows/Fonts/"
CJK = [("mingliu.ttc", 0), ("mingliu.ttc", 1), ("simsun.ttc", 0), ("kaiu.ttf", 0), ("msjh.ttc", 0)]            # 新細明體 / 細明體（等寬）、標楷、正黑
MONO = ["consola.ttf", "cour.ttf", "courbd.ttf", "lucon.ttf", "consolab.ttf"]
_F = {}


def font(name, size, idx=0):
    if (name, size, idx) not in _F:
        _F[name, size, idx] = ImageFont.truetype(WF + name, size, index=idx)
    return _F[name, size, idx]


def bitmap(t, f, size, rng):
    """→ 0/1 點陣 [列, 行]"""
    w = int(f.getlength(t)) + 4; im = Image.new("1", (max(8, w), size + 6), 0); d = ImageDraw.Draw(im); d.fontmode = "1"; d.text((1, 2), t, font=f, fill=1)
    b = np.array(im, np.uint8); r = np.flatnonzero(b.any(1)); c = np.flatnonzero(b.any(0))
    return b[r[0]:r[-1] + 1, c[0]:c[-1] + 1] if len(r) and len(c) else None


def slashed(t, f, size):
    """0 中間加斜線：把字形裡的 0 換成 Ø 太不像 → 直接在每個 0 的格子裡畫一條斜線"""
    out = []
    x = 1.0
    for ch in t:
        w = f.getlength(ch)
        if ch == "0":
            out.append((x, w))
        x += w
    return out


def smooth(h, w, n, rng):
    a = rng.random((max(2, n // 4), max(2, n))).astype(np.float32); return cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def ink(t, style, rng, py):
    """文字 → 墨色圖 [0, 1]（高解析度）"""
    if style in ("dot16", "dot24"):
        size = 16 if style == "dot16" else 24; name, idx = CJK[py.choice([0, 0, 0, 1, 2])] if size == 16 else CJK[py.choice([0, 1, 2, 3, 4])]; f = font(name, size, idx)
    elif style == "dot9":
        size = py.choice([10, 11, 12, 13]); f = font(py.choice(MONO), size)
    else:                                                  # 熱感：24–32 點，點連在一起
        size = py.choice([24, 28, 32]); f = font(*((CJK[py.choice([0, 3, 4])][0], size, 0) if re.search("[㐀-鿿]", t) else (py.choice(MONO), size)))
    b = bitmap(t, f, size, py)
    if b is None:
        return None
    if style != "thermal" and py.random() < 0.45 and re.search("0", t):
        b = b.copy(); c0 = np.flatnonzero(np.ones(b.shape[1]))
        for x, w in slashed(t, f, size):
            x0, x1 = int(x + 0.2 * w), int(x + 0.8 * w); h = b.shape[0]
            for k in range(int(0.5 * h)):
                r, c = int(h * 0.72 - k), int(x0 + (x1 - x0) * k / max(1, 0.5 * h))
                if 0 <= r < h and 0 <= c < b.shape[1]:
                    b[r, c] = 1
    sx, sy = (py.uniform(3.6, 6.5), py.uniform(4.5, 7.5)) if style != "thermal" else (py.uniform(2.5, 3.5),) * 2
    H, W = int(b.shape[0] * sy) + 8, int(b.shape[1] * sx) + 8; I = np.zeros((H, W), np.float32)
    if style == "thermal":
        I = cv2.resize(b.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        g = 1 - py.uniform(0, 0.5) * (rng.random(H)[:, None] < 0.12)            # 印字頭壞掉的橫線
        return I * g.astype(np.float32)
    rx, ry = py.uniform(0.32, 0.62) * sx, py.uniform(0.28, 0.5) * sy; rows = rng.uniform(0.45, 1.0, b.shape[0]) if py.random() < 0.6 else np.ones(b.shape[0]); off = py.uniform(-0.35, 0.35) * sx * (py.random() < 0.5)
    miss = py.choice([0, 0, 0, 1, 2]); rows[rng.integers(0, b.shape[0], miss)] *= py.uniform(0, 0.4)
    R, C = np.nonzero(b); amp = rows[R] * rng.uniform(py.choice([0.3, 0.6, 0.85]), 1.0, len(R)); cx = (C + 0.5) * sx + 4 + off * (R % 2) + rng.normal(0, 0.06 * sx, len(R)); cy = (R + 0.5) * sy + 4 + rng.normal(0, 0.05 * sy, len(R))
    kx, ky = int(rx + 1.5), int(ry + 1.5); gy, gx = np.mgrid[-ky:ky + 1, -kx:kx + 1]
    for x, y, a in zip(cx, cy, amp):
        xi, yi = int(x), int(y); m = np.clip(1.4 - np.sqrt(((gx - (x - xi)) / rx) ** 2 + ((gy - (y - yi)) / ry) ** 2), 0, 1) * a
        y0, y1, x0, x1 = yi - ky, yi + ky + 1, xi - kx, xi + kx + 1
        if y0 >= 0 and x0 >= 0 and y1 <= H and x1 <= W:
            I[y0:y1, x0:x1] = np.maximum(I[y0:y1, x0:x1], m)
    return I


INKS = [(150, 80, 110), (160, 90, 90), (170, 100, 130), (120, 60, 60), (60, 60, 60), (40, 40, 40), (90, 80, 80), (140, 60, 150), (110, 70, 40), (150, 110, 60)]            # BGR：紫、藍紫、藍、灰黑、紫紅…


def line(t, style, rng, py, others=()):
    """一行文字 → BGR 影像（還沒縮到 48 高），失敗 → None"""
    I = ink(t, style, rng, py)
    if I is None or I.shape[1] < 10:
        return None
    h = I.shape[0]; mt, mb, ml, mr = (int(py.uniform(a, b) * h) for a, b in ((0, 0.16), (0, 0.16), (0.02, 0.35), (0.02, 0.35))); H, W = h + mt + mb, I.shape[1] + ml + mr
    J = np.zeros((H, W), np.float32); J[mt:mt + h, ml:ml + I.shape[1]] = I
    fade = 1 - py.choice([0, 0.3, 0.5, 0.75]) * smooth(H, W, max(3, W // (2 * H) + 2), rng); a = py.uniform(0.22, 0.95) if style == "thermal" else py.uniform(0.45, 1.0)
    base = py.choice([py.uniform(170, 215), py.uniform(215, 253), py.uniform(235, 254)]); tint = np.array([py.uniform(-12, 14), py.uniform(-8, 6), py.uniform(-14, 10)], np.float32); paper = (base + tint)[None, None] * (1 - 0.18 * py.random() * smooth(H, W, 4, rng))[..., None]
    paper = paper + cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), py.uniform(0.8, 3))[..., None] * py.uniform(1, 6)
    if others and py.random() < 0.4:                       # 背面透過來的字（左右相反、模糊、很淡）
        g = ink(py.choice(others), "thermal", rng, py)
        if g is not None:
            g = cv2.GaussianBlur(cv2.resize(g[:, ::-1], None, fx=py.uniform(0.8, 1.3), fy=py.uniform(0.8, 1.3)), (0, 0), 2.5); G = np.zeros((H, W), np.float32); y, x = py.randint(-h // 2, h // 2), py.randint(-W // 4, W // 2)
            ys, xs = max(0, y), max(0, x); q = g[ys - y:ys - y + H - ys, xs - x:xs - x + W - xs]; G[ys:ys + q.shape[0], xs:xs + q.shape[1]] = q; paper = paper * (1 - py.uniform(0.03, 0.16) * a * G)[..., None]
    if py.random() < 0.18:                                 # 底紋、格線、印章的弧線
        P = np.zeros((H, W), np.uint8); th = max(1, int(h / 30))
        for _ in range(py.randint(1, 9)):
            cv2.ellipse(P, (py.randint(-W // 4, W), py.randint(-H, 2 * H)), (py.randint(h // 2, 3 * h), py.randint(h // 2, 3 * h)), 0, 0, 360, 255, th) if py.random() < 0.7 else cv2.line(P, (0, y := py.randint(0, H)), (W, y), 255, th)
        k = py.uniform(0.08, 0.4) * (P[..., None] / 255.0); paper = paper * (1 - k) + np.array(py.choice([(190, 120, 170), (150, 130, 210), (150, 190, 140), (170, 150, 150)]), np.float32) * k
    col = np.array(py.choice(INKS), np.float32) + rng.normal(0, 14, 3); k = (J * fade * a)[..., None].clip(0, 1); im = paper * (1 - k) + col * k
    c = float(np.percentile((paper - im).mean(2)[J > 0.3], 50)) if (J > 0.3).any() else 0        # 墨色比紙深多少（灰階）
    if others and py.random() < 0.3:                       # 上一行 / 下一行的殘邊
        o = ink(py.choice(others), style, rng, py)
        if o is not None:
            e = py.randint(2, max(3, int(0.14 * h))); q = o[-e - 4:-4] if py.random() < 0.5 else o[4:e + 4]; y = 0 if q is not None and py.random() < 0.5 else H - q.shape[0]; w = min(W, q.shape[1]); k = (q[:, :w] * a)[..., None]; im[y:y + q.shape[0], :w] = im[y:y + q.shape[0], :w] * (1 - k) + col * k
    if py.random() < 0.5:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), py.uniform(-1.3, 1.3) * min(1, 12 * H / W), 1.0); im = cv2.warpAffine(im.astype(np.float32), M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    hc = py.uniform(17, 66); k = hc / H; im = cv2.resize(im.astype(np.float32), (max(6, int(W * k * py.uniform(0.9, 1.12))), int(hc)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    if py.random() < 0.6:
        im = cv2.GaussianBlur(im, (0, 0), py.uniform(0.3, 1.0) * hc / 36)
    sd = py.uniform(0, 4.5)
    if c < max(20 if style == "thermal" else 38, 5.0 * sd):                              # 淡到人也看不出來的不要
        return None
    im = (im + rng.normal(0, sd, im.shape)).clip(0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, py.randint(35, 96)])[1], 1) if py.random() < 0.8 else im


def amt(py):
    n = py.choice([py.randint(1, 99), py.randint(1, 999), py.randint(1, 9999), py.randint(100, 99999)]); return py.choice([str(n), f"{n:,}", f"{n}.0", f"{n}.00", f"{n:,}"])


def receipt(py):
    """國內收銀機發票常見的一行"""
    d = lambda n: "".join(py.choice("0123456789") for _ in range(n)); D = lambda: f"{py.randint(2009, 2026)}{(s := py.choice('/-.'))}{py.randint(1, 12):02d}{s}{py.randint(1, 28):02d}"; c = py.choice(["", ":", "："]); m = py.choice(["$", "$", "", "NT$", "$ "])      # noqa: E731
    return py.choice([
        lambda: f"{py.choice(['合計', '小計', '總計', '應收', '實收', '現金', '找零', '找錢', '找款', '折扣', '折價', '稅額', '銷售額', '銷售金額', '未稅金額', '免稅', '應稅', '零稅', '信用卡', '刷卡', '悠遊卡', '禮券', '餘額', '發票金額', '計', '共計', '收現', '現金免找', '總金額', '營業稅'])}{c}{py.choice(['', ' ', '  '])}{m}{amt(py)}",
        lambda: f"{py.choice(['合計', '共', '小計', '總計'])}{py.choice(['', ' '])}{py.randint(1, 30)}{py.choice(['項', '件', '個', '筆'])}{c}{m}{amt(py)}", lambda: f"{py.choice(['合計', '共', '計'])} {py.randint(1, 30)}{py.choice(['項', '件', '個'])}",
        lambda: f"{py.choice(['TEL', 'Tel', '電話', 'T'])}{py.choice([':', '：', ''])}{py.choice(['(0' + d(1) + ')', '0' + d(1) + '-', '(0' + d(1) + ') '])}{d(4)}{py.choice(['', '-'])}{d(4)}", lambda: f"{py.choice(['NO', 'NO.', '統編', '統一編號', '賣方', '買方', '買受人', '賣'])}{c}{d(8)}",
        lambda: f"{D()} {py.randint(0, 23):02d}:{d(1) if False else py.randint(0, 59):02d}{py.choice(['', ':' + f'{py.randint(0, 59):02d}'])}{py.choice(['', ' ' + d(4), ' ' + d(6), ' TX' + d(5)])}",
        lambda: f"{py.choice(['班', '店', '站', '櫃', '機', '桌'])}{c}{d(py.randint(1, 3))} {py.choice(['序', '單號', '交易'])}{c}{d(py.randint(4, 8))} {py.choice(['員', '收銀員', '服務員', '機'])}{c}{d(py.randint(2, 4))}{py.choice(['', ' 機' + d(2), ' 頁:1', ' 頁:1/1'])}",
        lambda: f"{py.choice(['頁', '頁數', '頁次'])}{c}{py.choice(['1', '01', '1/1', '1/2'])}{py.choice(['', '   小計    ' + amt(py)])}", lambda: f"{py.choice(['機', '員', '序', '店', '班', '桌號', '人數', '數量', '單價', '金額', '序號', '機號', '收銀機', '收銀員', '服務員', '客數', '交易序號', '會員', '卡號', '備註', '營業人', '地址'])}{c}{d(py.randint(1, 8))}",
        lambda: f"{m}{amt(py)}{py.choice(['', '', 'TX', ' T', 'T', ' TX', '元'])}", lambda: f"{py.randint(1, 20)} {py.choice(['', 'x ', '* ', '@'])}{amt(py)}   {amt(py)}{py.choice(['', 'TX', ' T'])}"])()


def sheet(out, n=36, seed=1):
    py, rng = random.Random(seed), np.random.default_rng(seed); T = [receipt(py) for _ in range(n)] ; R = []
    for i in range(n):
        im = line(T[i], py.choice(["dot16", "dot16", "dot16", "dot24", "thermal", "dot9"]) if not re.search("[㐀-鿿]", T[i]) else py.choice(["dot16", "dot16", "dot16", "dot24", "thermal"]), rng, py, T)
        while im is None:
            im = line(T[i], "dot16", rng, py, T)
        k = 48 / im.shape[0]; R.append(cv2.resize(im, (min(690, int(im.shape[1] * k)), 48)))
    P = np.full((n // 2 * 54, 1400, 3), 255, np.uint8)
    for i, r in enumerate(R):
        P[i // 2 * 54:i // 2 * 54 + 48, i % 2 * 700:i % 2 * 700 + r.shape[1]] = r
    cv2.imencode(".png", P)[1].tofile(out); print("\n".join(T[:12]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); sheet(sys.argv[1])
