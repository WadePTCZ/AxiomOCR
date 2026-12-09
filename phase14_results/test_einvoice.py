"""合成一張電子發票證明聯（熱感紙版面 ＋ 左右兩個 QR Code，內容依財政部規格 1.9）→ 跑網頁同一條零 VLM 管線 → 印出固定欄位。
python test_einvoice.py <project_dir> <out.png>
QR 的值（真值）：ZX12345678、民國 115/11/28、隨機碼 5821、銷售額 1,000、總計 1,050（稅 50）、買方 03735202、賣方 53125182、
品目 影印紙 A4:2:300、碳粉匣:1:400。頁面上的印刷字故意把總計印成「1,050」，讓 QR 與 OCR 一致。"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
P = Path(sys.argv[1]); sys.path.insert(0, str(P / "webapp"))
import cv2                                    # noqa: E402
import numpy as np                            # noqa: E402
from PIL import Image, ImageDraw, ImageFont   # noqa: E402

L = "ZX12345678" + "1151128" + "5821" + f"{1000:08X}" + f"{1050:08X}" + "03735202" + "53125182" + "Qk9HVVNfVEVTVF9PTkxZX18=" + \
    ":**********:2:2:1:影印紙 A4:2:300"
R = "**碳粉匣:1:400"
assert len(L.split(":")[0]) == 77, len(L.split(":")[0])
W, H = 720, 1500
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
font = lambda s: ImageFont.truetype(r"C:\Windows\Fonts\msjh.ttc", s)
y = 40
for text, size in (("經典數位印刷有限公司", 40), ("電子發票證明聯", 52), ("115年11-12月", 44), ("ZX-12345678", 48),
                   ("2026-11-28 10:20:30", 30), ("隨機碼 5821    總計 1,050", 30), ("賣方 53125182    買方 03735202", 30)):
    w = d.textlength(text, font=font(size))
    d.text(((W - w) / 2, y), text, fill="black", font=font(size)); y += size + 26
page = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
enc = cv2.QRCodeEncoder.create()
for k, s in enumerate((L, R)):
    q = cv2.resize(enc.encode(s), (260, 260), interpolation=cv2.INTER_NEAREST)
    x0 = 70 + 330 * k
    page[y + 20:y + 280, x0:x0 + 260] = cv2.cvtColor(q, cv2.COLOR_GRAY2BGR)
y += 320
img = Image.fromarray(cv2.cvtColor(page, cv2.COLOR_BGR2RGB)); d = ImageDraw.Draw(img)
for text in ("影印紙 A4        2 x 300      600", "碳粉匣            1 x 400      400", "銷售額  1,000", "稅  額     50", "總  計  1,050",
             "退貨憑電子發票證明聯正本辦理"):
    d.text((60, y), text, fill="black", font=font(30)); y += 56
img.save(sys.argv[2])
from runner import Pipeline, load_document    # noqa: E402
res, _ = Pipeline().process_page(load_document(Path(sys.argv[2]))[0], False, lambda m: None)
print("QR：", {k: res.get("einvoice_qr", {}).get(k) for k in ("invoice_no", "date", "random", "sales", "tax", "total", "buyer_tax_id", "seller_tax_id")})
print("時間：", res["summary"]["timing"])
print(res["schema"]["text"])
