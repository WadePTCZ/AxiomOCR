"""簡報圖：師大 n06 的環狀章（擬合的橢圓、文字帶、左右切點）與展開後的上弧 / 下弧直條。
python make_ring_fig.py <webapp_dir> <n06.png> <out.png>"""
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, sys.argv[1])
import ring_stamp as RS

img = cv2.imread(sys.argv[2])
m = RS._ink_mask(img)
e = RS.find_rings(img, m)[0]
s = RS.ring_strips(img, e, m)
r_in, r_out = s["band"]
vis = img.copy()
phi = np.linspace(0, 2 * np.pi, 720)
for rho, col, w in ((1.0, (60, 160, 60), 3), (r_out, (230, 120, 40), 2), (r_in, (230, 120, 40), 2)):     # BGR：綠、藍
    x, y = RS._pts(e, rho, phi)
    cv2.polylines(vis, [np.stack([x, y], 1).astype(np.int32)], True, col, w)
for g in s["gaps"]:                                       # 左右切點
    a = np.deg2rad(g)
    x0, y0 = RS._pts(e, r_in - 0.05, a)
    x1, y1 = RS._pts(e, 1.08, a)
    cv2.line(vis, (int(x0), int(y0)), (int(x1), int(y1)), (30, 30, 200), 3)
cx, cy, A, B, th = e
R = int(max(A, B) * 1.12)
crop = vis[max(0, int(cy) - R):int(cy) + R, max(0, int(cx) - R):int(cx) + R]
crop = cv2.resize(crop, (int(crop.shape[1] * 560 / crop.shape[0]), 560))

font = ImageFont.truetype(r"C:\Windows\Fonts\msjhbd.ttc", 26)
small = ImageFont.truetype(r"C:\Windows\Fonts\msjh.ttc", 22)
W = crop.shape[1] + 40 + 900
canvas = Image.new("RGB", (W, 600), (255, 255, 255))
canvas.paste(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), (0, 20))
d = ImageDraw.Draw(canvas)
x0 = crop.shape[1] + 40
y = 30
for title, strip, read in (("上弧（φ：左切點 → 270° → 右切點，字頭朝外）", s["top"], "讀值：國阿漢水果專賣店園（GT 阿溪水果專賣店）"),
                           ("下弧（φ：左切點 → 90° → 右切點，字頭朝內）", s["bottom"], "讀值：台北市觀泉街81號對面 → K9 → 台北市龍泉街81號對面（= GT）")):
    d.text((x0, y), title, fill=(31, 42, 68), font=font)
    y += 44
    st = Image.fromarray(cv2.cvtColor(strip, cv2.COLOR_BGR2RGB))
    st = st.resize((880, int(st.height * 880 / st.width)))
    canvas.paste(st, (x0, y))
    y += st.height + 12
    d.text((x0, y), read, fill=(90, 90, 90), font=small)
    y += 70
d.text((x0, y), "綠：擬合的外框橢圓　藍：文字帶 [ρ_in, ρ_out]　紅：左右切點", fill=(90, 90, 90), font=small)
canvas.save(sys.argv[3])
print(sys.argv[3], canvas.size)
