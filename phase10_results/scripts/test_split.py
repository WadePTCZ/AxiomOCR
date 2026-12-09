"""測試 split_documents 與 match_label。python test_split.py <webapp_dir> <scratch_pdf7_dir>"""
import sys
sys.path.insert(0, sys.argv[1]); sys.stdout.reconfigure(encoding="utf-8")
import cv2
from layout import split_documents, match_label

w, d = sys.argv[1], sys.argv[2]
imgs = [f"{d}\\page{i}.png" for i in range(1, 8)] + [f"{w}\\samples\\{n}" for n in (
    "po_047.png", "po_131.png", "po_105.png", "cell11_stamped_po.png", "cell5_invoice.png")] + [
    r"c:\Users\gilbe\Desktop\OCR experiment\phase8_results\3INVOICE.jpg"]
for p in imgs:
    im = cv2.imread(p); H, W = im.shape[:2]
    print(f"{p.split(chr(92))[-1]:<24} {W}x{H} -> {split_documents(im)}")
for t in ["買受人註記欄之註記方法", "PO NO: PO-2026-8839", "Total Amount:$1927", "G. 營業税", "B.統一編號：", "銷售額合計",
          "合計新台幣萬壹仟壹百肆拾元角", "廠商统编", "A.買受人：金融源管理顧問程", "Order Qty:1,500 POSD", "總 計", "營業稅5%"]:
    print(repr(t), match_label(t))
