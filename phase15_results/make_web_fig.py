"""簡報圖：網頁上 n06 的環狀章欄位（2× 截圖裁切合成）。
python make_web_fig.py <main 2x 截圖> <detail 2x 截圖> <out.png>
A = 頁面（滑鼠停在「環狀章（下弧）」，框出來源）；B = 核銷固定欄位卡片；C = 欄位詳情的「領域知識層」（K9 街道表的原讀值與理由）。"""
import sys

from PIL import Image, ImageDraw, ImageFont

main, det = Image.open(sys.argv[1]).convert("RGB"), Image.open(sys.argv[2]).convert("RGB")
A = main.crop((30, 410, 1680, 1460))
B = main.crop((1736, 680, 3180, 1440))
C = det.crop((1736, 796, 3180, 1200))
font = ImageFont.truetype(r"C:\Windows\Fonts\msjhbd.ttc", 34)
pad, cap = 36, 54
gap = cap + 16                                            # B 與 C 之間留一整列標題的高度
W = A.width + pad + B.width
H = max(A.height, B.height + gap + C.height) + cap
canvas = Image.new("RGB", (W, H), (255, 255, 255))
d = ImageDraw.Draw(canvas)
for (img, x, y, label) in ((A, 0, cap, "A 頁面：滑鼠停在「環狀章（下弧）」，框出來源"),
                           (B, A.width + pad, cap, "B 核銷固定欄位卡片：賣方地址來自環狀章"),
                           (C, A.width + pad, cap + B.height + gap, "C 欄位詳情：K9 街道表的原讀值與理由")):
    canvas.paste(img, (x, y))
    d.rectangle([x, y, x + img.width - 1, y + img.height - 1], outline=(200, 205, 215), width=3)
    ly = y - cap + 6
    d.text((x + 4, ly), label, fill=(31, 42, 68), font=font)
canvas.save(sys.argv[3])
print(sys.argv[3], canvas.size)
