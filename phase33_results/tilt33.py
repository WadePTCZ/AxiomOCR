"""Phase 33（214）：歪的頁面先把影像轉正，再讀一次（之後裁圖、排行、配對都用轉正的影像；不歪的頁面完全不動）。
為什麼：行的排序與「同一列」的判斷都假設頁面是正的；歪 1.5° 時，一頁 40 個字高寬的左右兩端就差一整行。
角度 = 每一行上緣的斜率，用行寬加權取中位數（只看寬 > 3 倍高的行，至少 3 行）。
python -I tilt33.py --list <清單> --ocr <第一次的 OCR 夾> --out <工作夾>/up
  → 歪 MIN–MAX 度的影像轉正存成 <out>/<id>.jpg，並刪掉它們第一次的 OCR（讓 ocr33 重讀）；<out>/list.json = 完整清單，影像路徑已換掉、多寫 tilt = 轉了幾度；<out>/redo.json = 只有要重讀的"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

MIN, MAX = 2.0, 30.0


def angle(lines):
    v = []
    for l in lines:
        p = l.get("poly")
        if p:
            w, h = math.dist(p[0], p[1]), math.dist(p[0], p[3])
            if w > max(20, 3 * h):
                v.append((math.degrees(math.atan2(p[1][1] - p[0][1], p[1][0] - p[0][0])), w))
    if len(v) < 3:
        return 0.0
    v.sort(); c = np.cumsum([w for _, w in v])
    return v[int(np.searchsorted(c, c[-1] / 2))][0]


def upright(im, a):
    """整張轉 a 度（逆時針為正），畫布放大到四角都在裡面"""
    h, w = im.shape[:2]; M = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0); c, s = abs(M[0, 0]), abs(M[0, 1])
    W, H = int(h * s + w * c), int(h * c + w * s); M[0, 2] += (W - w) / 2; M[1, 2] += (H - h) / 2
    return cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(); ap.add_argument("--list", required=True); ap.add_argument("--ocr", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    O = Path(a.out); O.mkdir(parents=True, exist_ok=True); L, n = json.loads(Path(a.list).read_text(encoding="utf-8")), 0
    for it in L:
        f, up = Path(a.ocr) / f"{it['id']}.json", O / f"{it['id']}.jpg"
        if not up.exists() and f.exists():
            pg = max(json.loads(f.read_text(encoding="utf-8"))["pages"], key=lambda p: p["width"] * p["height"]); t = angle(pg["lines"])
            if MIN <= abs(t) <= MAX:
                im = cv2.imdecode(np.fromfile(it["image"], np.uint8), cv2.IMREAD_COLOR); cv2.imencode(".jpg", upright(im, t), [1, 95])[1].tofile(str(up))
                for g in Path(a.ocr).glob(f"{it['id']}.*"):
                    g.unlink()
                it["tilt"] = t; n += 1; print(it["id"], f"{t:+.1f}°", flush=True)
        if up.exists():
            it["image"] = up.as_posix()
    (O / "list.json").write_text(json.dumps(L, ensure_ascii=False), encoding="utf-8")
    redo = [it for it in L if (O / f"{it['id']}.jpg").exists() and not (Path(a.ocr) / f"{it['id']}.json").exists()]
    (O / "redo.json").write_text(json.dumps(redo, ensure_ascii=False), encoding="utf-8"); print(f"{len(L)} 張，轉正 {n} 張，要重讀 {len(redo)} 張")
