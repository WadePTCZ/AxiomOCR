"""[Phase 15] 環狀章展開（webapp/ring_stamp.py）的受控實驗 ＋ 師大 n06。
python exp_ring_stamp.py <webapp_dir> <registry.sqlite> <out_dir> [ntnu_n06.png]

合成：從財政部營業登記隨機抽 60 家（名稱 4–9 字、地址 9–14 字），畫成橢圓環狀章：店名沿上弧、地址沿下弧（字頭朝外 / 朝內）、
中間橫排負責人與電話；隨機長短軸比 0.6–1.0、旋轉 ±15°、外框線寬 4–8 px、有 / 無內圈線、紅 / 藍 / 黑墨、墨色不均、模糊、JPEG。
一半的章壓在表格線上（測試「章碰到格線」）。頁面上另有幾行印刷字當干擾。
比較：(a) 一般整頁 OCR（PP-OCRv6 det + rec）；(b) 環狀章展開後 det + rec；(c) 兩者合併。
指標：店名 / 地址完整出現（正規化後子字串）、字元準確率 1 − Sellers 距離 / 長度。"""
import json
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, sys.argv[1])
FONTS = [r"C:\Windows\Fonts\kaiu.ttf", r"C:\Windows\Fonts\mingliu.ttc", r"C:\Windows\Fonts\msjhbd.ttc"]
SURNAME = "陳林黃張李王吳劉蔡楊許鄭謝郭洪曾邱廖賴周"
GIVEN = "志明俊宏建國家豪美玲淑芬雅婷怡君冠宇承恩柏翰正忠龍溪"


def norm(s):
    s = unicodedata.normalize("NFKC", s or "").replace("臺", "台")
    return re.sub(r"[\s()\[\]（）、，,。．.:：;；!！?？\-_|·•*＊'\"「」]", "", s)


def sellers(p, t):
    m, n = len(p), len(t)
    if n == 0:
        return m
    tt = np.array([ord(c) for c in t])
    prev = np.zeros(n + 1, dtype=np.int32)
    ar = np.arange(n + 1, dtype=np.int32)
    for i in range(1, m + 1):
        cost = (tt != ord(p[i - 1])).astype(np.int32)
        x = np.empty(n + 1, dtype=np.int32)
        x[0] = i
        x[1:] = np.minimum(prev[1:] + 1, prev[:-1] + cost)
        prev = np.minimum.accumulate(x - ar) + ar
    return int(prev.min())


def score(gt, text):
    g, t = norm(gt), norm(text)
    return {"exact": bool(g) and g in t, "char": max(0.0, 1 - sellers(g, t) / max(1, len(g)))}


def sample_biz(db, n, rng):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    mx = con.execute("select max(rowid) from biz").fetchone()[0]
    out = []
    for rid in rng.integers(1, mx, 20000):
        r = con.execute("select name, addr from biz where rowid=?", (int(rid),)).fetchone()
        if not r or not r[0] or not r[1]:
            continue
        name, addr = r[0].strip(), re.sub(r"\s+", "", r[1])
        if 4 <= len(name) <= 9 and 9 <= len(addr) <= 14 and re.fullmatch(r"[\u4e00-\u9fff]+", name) and \
                re.search(r"[路街道]", addr) and re.search(r"號", addr):
            out.append((name, addr))
        if len(out) >= n:
            break
    return out


def glyph(ch, font, size):
    im = Image.new("L", (int(size * 1.5), int(size * 1.5)), 0)
    ImageDraw.Draw(im).text((im.width / 2, im.height / 2), ch, fill=255, font=font, anchor="mm")
    return im


def arc_table(A, B, rho, phi0, phi1):
    ph = np.linspace(phi0, phi1, 2001)
    x, y = rho * A * np.cos(ph), rho * B * np.sin(ph)
    s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    return ph, s


def place_arc(layer, text, font_path, A, B, rho, size, top, cx, cy):
    """沿弧排字：top → φ 180°→360°（經過上方），字頭朝外；bottom → φ 180°→0°（經過下方），字頭朝內。依弧長等距、置中。"""
    ph, s = arc_table(A, B, rho, np.pi, 2 * np.pi) if top else arc_table(A, B, rho, np.pi, 0.0)
    L = s[-1]
    adv = size * 1.12
    while len(text) * adv > 0.86 * L and size > 10:
        size *= 0.95
        adv = size * 1.05
    font = ImageFont.truetype(font_path, int(size))
    start = L / 2 - len(text) * adv / 2
    for i, ch in enumerate(text):
        si = start + (i + 0.5) * adv
        p = float(np.interp(si, s, ph))
        x, y = cx + rho * A * np.cos(p), cy + rho * B * np.sin(p)
        tx, ty = (-A * np.sin(p), B * np.cos(p)) if top else (A * np.sin(p), -B * np.cos(p))
        ang = np.degrees(np.arctan2(-ty, tx))
        g = glyph(ch, font, size).rotate(ang, resample=Image.BICUBIC, expand=True)
        layer.paste(255, (int(x - g.width / 2), int(y - g.height / 2)), g)


def make_stamp(name, addr, rng):
    A = rng.uniform(110, 170)
    B = A * rng.uniform(0.6, 1.0)
    w_out = int(rng.integers(4, 9))
    r_in = rng.uniform(0.6, 0.7)
    S = int(2 * max(A, B) + 60)
    layer = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(layer)
    cx = cy = S / 2
    d.ellipse([cx - A, cy - B, cx + A, cy + B], outline=255, width=w_out)
    inner = rng.random() < 0.7
    if inner:
        d.ellipse([cx - r_in * A, cy - r_in * B, cx + r_in * A, cy + r_in * B], outline=255, width=int(rng.integers(2, 4)))
    band = (1 - r_in) * B - w_out
    size = 0.7 * band
    rho = (r_in * B + (B - w_out)) / 2 / B
    fp = FONTS[int(rng.integers(0, len(FONTS)))]
    place_arc(layer, name, fp, A, B, rho, size, True, cx, cy)
    place_arc(layer, addr, fp, A, B, rho, size * 0.9, False, cx, cy)
    owner = SURNAME[int(rng.integers(0, len(SURNAME)))] + "".join(GIVEN[int(k)] for k in rng.integers(0, len(GIVEN), 2))
    tel = f"TEL:0{int(rng.integers(2, 9))}-{int(rng.integers(20000000, 99999999))}"
    f2 = ImageFont.truetype(fp, int(size * 0.75))
    d.text((cx, cy - size * 0.45), owner, fill=255, font=f2, anchor="mm")
    d.text((cx, cy + size * 0.45), tel, fill=255, font=ImageFont.truetype(fp, int(size * 0.55)), anchor="mm")
    rot = rng.uniform(-15, 15)
    layer = layer.rotate(rot, resample=Image.BICUBIC, expand=False)
    return np.asarray(layer, dtype=np.float32) / 255.0, {"A": A, "B": B, "rot": rot, "inner": inner, "font": Path(fp).name}


def make_page(name, addr, rng):
    H, W = 1000, 1400
    page = Image.new("RGB", (W, H), (250, 250, 247))
    d = ImageDraw.Draw(page)
    f = ImageFont.truetype(FONTS[2], 30)
    for k in range(5):                                   # 干擾：印刷字
        d.text((60, 60 + 70 * k), ["免用統一發票收據", "品名　數量　單價　金額", "合計新臺幣　　元整", "備註", "買受人："][k], fill=(20, 20, 20), font=f)
    alpha, meta = make_stamp(name, addr, rng)
    S = alpha.shape[0]
    x0, y0 = int(rng.integers(700, W - S - 10)), int(rng.integers(300, H - S - 10))
    grid = rng.random() < 0.5
    if grid:                                             # 章壓在表格線上：線穿過章 / 碰到章
        gy = y0 + int(rng.uniform(0.15, 0.85) * S)
        gx = x0 + int(rng.uniform(0.1, 0.3) * S)
        d.line([(600, gy), (W - 20, gy)], fill=(20, 20, 20), width=3)
        d.line([(gx, 250), (gx, H - 20)], fill=(20, 20, 20), width=3)
    img = np.asarray(page, dtype=np.float32)
    lowres = rng.uniform(0.55, 1.0, (8, 8)).astype(np.float32)       # 墨色不均
    fade = cv2.resize(lowres, (S, S), interpolation=cv2.INTER_CUBIC)
    a = np.clip(alpha * fade * rng.uniform(0.8, 1.0), 0, 1)[..., None]
    color = [(190, 35, 45), (40, 60, 170), (30, 30, 30)][int(rng.integers(0, 3))]
    roi = img[y0:y0 + S, x0:x0 + S]
    img[y0:y0 + S, x0:x0 + S] = roi * (1 - a) + np.array(color, np.float32) * a
    bgr = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    sig = rng.uniform(0, 1.0)
    if sig > 0.3:
        bgr = cv2.GaussianBlur(bgr, (0, 0), sig)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 92))])
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    meta.update(grid=bool(grid), color=color, x0=x0, y0=y0, S=S, blur=round(float(sig), 2))
    return bgr, meta


def main():
    import ring_stamp as RS
    from ocr_core import PaddleEngine
    from trad import to_trad                             # 與管線相同：OCR 讀值簡體 → 繁體
    db, out = sys.argv[2], Path(sys.argv[3])
    (out / "pages").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    biz = sample_biz(db, 60, rng)
    import knowledge as K
    eng = PaddleEngine()
    ocr = RS.paddle_ocr_fn(eng, to_trad)                 # det + rec ＋ 每行 CTC 機率
    fix = lambda t, cp: (K.fix_street(t, cp) or [None])[0]     # noqa: E731  K9 街道表
    rows, t_ring = [], []
    for i, (name, addr) in enumerate(biz):
        img, meta = make_page(name, addr, rng)
        cv2.imwrite(str(out / "pages" / f"s{i:02d}.jpg"), img)
        base = " ".join(ln[1] for ln in ocr(img))
        t = time.perf_counter()
        rings = RS.read_rings(img, ocr, fix_fn=fix)
        t_ring.append(time.perf_counter() - t)
        top = " ".join(r["top"] for r in rings)
        bot_k9 = " ".join(r["bottom"] for r in rings)
        bot = " ".join(r.get("bottom_raw", r["bottom"]) for r in rings)
        det = any(abs((r["box"][0] + r["box"][2]) / 2 - (meta["x0"] + meta["S"] / 2)) < 0.2 * meta["S"] and
                  abs((r["box"][1] + r["box"][3]) / 2 - (meta["y0"] + meta["S"] / 2)) < 0.2 * meta["S"] for r in rings)
        row = {"i": i, "name": name, "addr": addr, "meta": meta, "detected": det, "n_rings": len(rings),
               "base_text": base, "ring_top": top, "ring_bottom": bot, "ring_bottom_k9": bot_k9,
               "base": {"name": score(name, base), "addr": score(addr, base)},
               "ring": {"name": score(name, top), "addr": score(addr, bot)},
               "ring_k9": {"name": score(name, top), "addr": score(addr, bot_k9)},
               "union": {"name": score(name, base + " " + top), "addr": score(addr, base + " " + bot_k9)}}
        rows.append(row)
        print(f"s{i:02d} det={int(det)} grid={int(meta['grid'])} {name} | base={int(row['base']['name']['exact'])} "
              f"ring={int(row['ring']['name']['exact'])} top='{top}' | {addr} base={int(row['base']['addr']['exact'])} "
              f"ring={int(row['ring']['addr']['exact'])} bot='{bot}'", flush=True)

    def agg(rs):
        res = {"n": len(rs), "detected": float(np.mean([r["detected"] for r in rs]))}
        for m in ("base", "ring", "ring_k9", "union"):
            for k in ("name", "addr"):
                res[f"{m}_{k}_exact"] = float(np.mean([r[m][k]["exact"] for r in rs]))
                res[f"{m}_{k}_char"] = float(np.mean([r[m][k]["char"] for r in rs]))
        return res
    summary = {"all": agg(rows), "grid": agg([r for r in rows if r["meta"]["grid"]]),
               "no_grid": agg([r for r in rows if not r["meta"]["grid"]]),
               "ring_ms_mean": round(1000 * float(np.mean(t_ring)), 1)}
    if len(sys.argv) > 4:                                 # 師大 n06（真實的環狀章）
        img = cv2.imread(sys.argv[4])
        rings = RS.read_rings(img, ocr, fix_fn=fix)
        summary["ntnu_n06"] = [{k: r.get(k) for k in ("top", "bottom", "bottom_raw", "top_score", "bottom_score", "box", "band", "gaps")}
                               for r in rings]
        # 誤報：師大其他 9 張沒有環狀章
        fp = {}
        for p in sorted(Path(sys.argv[4]).parent.glob("n[0-9][0-9].png")):
            if p.stem != "n06":
                fp[p.stem] = len(RS.find_rings(cv2.imread(str(p))))
        summary["ntnu_false_rings"] = fp
    (out / "ring_stamp.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
