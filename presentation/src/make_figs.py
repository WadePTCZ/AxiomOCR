"""Data figures for the deck: benchmark samples, TTA tracks, E5 fix examples, Phase 1–4 test documents.
Usage: python make_figs.py <scratchpad run dir with bench/ and pages/>"""
import sys, json
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0, str(Path(__file__).parent))
from diag_lib import plt  # same fonts as the diagrams

RUN = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[1] / "figs"
PAPER = (247, 250, 250)


# --- the exact Phase 5 track functions (copied from cell_03_ocr.py) ---
def destamp(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 45, 40), (12, 255, 255)) | cv2.inRange(hsv, (165, 45, 40), (180, 255, 255))
    dark_ink = np.maximum(bgr[..., 1], bgr[..., 0]) < 75
    mask = (red > 0) & ~dark_ink
    if mask.mean() < 0.002:
        return bgr
    mask = (cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~dark_ink
    out = bgr.copy(); out[mask] = PAPER
    return out


def deline(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blk = max(3, (min(gray.shape) // 3) | 1)
    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blk, 10)
    h, w = inv.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(w * 0.5)), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, int(h * 0.9))))
    lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk) | cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk)
    if not lines.any():
        return bgr
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    out = bgr.copy(); out[lines > 0] = PAPER
    return out


def binarize(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)


def crop(img, roi, pad=0):
    x0, y0, x1, y1 = roi
    H, W = img.shape[:2]
    return img[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)].copy()


def load(pid):
    img = cv2.imread(str(RUN / "bench" / f"{pid}.png"))
    gt = json.loads((RUN / "bench" / f"{pid}.json").read_text(encoding="utf-8"))
    page = json.loads((RUN / "pages" / f"{pid}.json").read_text(encoding="utf-8"))
    return img, gt, {f["key"]: f for f in page["fields"]}


def page_overlay(pid, name, title):
    img, gt, _ = load(pid)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[:1100]          # 下半頁是空白，只保留內容區
    fig = plt.figure(figsize=(6.2, 6.0), dpi=160)
    ax = fig.add_axes([0, 0.04, 1, 0.9]); ax.imshow(rgb); ax.axis("off")
    for f in gt["fields"]:
        x0, y0, x1, y1 = f["roi"]
        c = "#B91C1C" if f["stamped"] else ("#2B6CB0" if f["handwritten"] else "#9AA5B1")
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=c, lw=1.6 if c != "#9AA5B1" else 0.8))
    ax.set_title(title, fontsize=11)
    fig.text(0.02, 0.01, "框線：紅 = 被章蓋到　藍 = 手寫　灰 = 其他欄位（ROI）", fontsize=9, color="#4A5568")
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig)


def tracks_figure(examples, name):
    fig, axes = plt.subplots(len(examples), 4, figsize=(11.5, 1.5 * len(examples) + 0.5), dpi=170)
    heads = ["T0 原圖", "T1 去紅章", "T2 去紅章＋去格線", "T3 Otsu 二值化"]
    for r, (pid, key) in enumerate(examples):
        img, gt, rec = load(pid)
        f = next(x for x in gt["fields"] if x["key"] == key)
        c0 = crop(img, f["roi"]); t1 = destamp(c0); t2 = deline(t1); t3 = binarize(t2)
        tr = rec[key]["tracks"]
        for j, im in enumerate((c0, t1, t2, t3)):
            ax = axes[r, j]; ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
            ok = "✓" if rec[key]["tracks"][j]["con"].replace(",", "") == f["gt"] else "✗"
            ax.set_xlabel(f"rec：{tr[j]['raw'] or '（空）'}\n限定字元集：{tr[j]['con'] or '（空）'} {ok}", fontsize=8.3)
            if r == 0:
                ax.set_title(heads[j], fontsize=10)
        axes[r, 0].set_ylabel(f"{pid}\n{key}\nGT = {f['gt']}", fontsize=8.5, rotation=0, ha="right", va="center")
    fig.tight_layout()
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig)


def fixes_figure(items, name, ncols=2):
    n = len(items); nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.5, 1.55 * nrows + 0.2), dpi=170)
    axes = np.atleast_2d(axes)
    for i, (pid, key, label) in enumerate(items):
        img, gt, rec = load(pid)
        f = next(x for x in gt["fields"] if x["key"] == key)
        c = crop(img, f["roi"], pad=6)
        ax = axes[i // ncols, i % ncols]
        ax.imshow(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
        tags = "、".join(t for t, on in (("蓋章", f["stamped"]), ("手寫", f["handwritten"])) if on)
        ax.set_title(f"{pid} {key}" + (f"（{tags}）" if tags else ""), fontsize=9.5, loc="left")
        ax.set_xlabel(label, fontsize=9)
    for j in range(n, nrows * ncols):
        axes[j // ncols, j % ncols].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig)


def mechanism_figure(name):
    """po_047 row 3: the quantity misread + compensating derived price, then fixed by E5."""
    img, gt, rec = load("po_047")
    keys = ["r3.qty", "r3.price", "r3.amount"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 1.6), dpi=170)
    for ax, k in zip(axes, keys):
        f = next(x for x in gt["fields"] if x["key"] == k)
        ax.imshow(cv2.cvtColor(crop(img, f["roi"], pad=6), cv2.COLOR_BGR2RGB)); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{k}（GT = {f['gt']}）", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / name, facecolor="white"); plt.close(fig)


# --- Phase 1–4 synthetic test documents, regenerated with the notebook's own code ---
def phase14_docs():
    font = ImageFont.load_default(size=24)
    img = Image.new("RGB", (1000, 560), color=(252, 252, 250)); d = ImageDraw.Draw(img)
    for t, p in [("INVOICE NO: INV-2026-8839", (60, 45)), ("Customer: Global Tech Corp.", (60, 120)),
                 ("Subtotal Amount: $18,880.00", (60, 195)), ("Tax Rate (8.5%): $1,604.80", (60, 270)),
                 ("Total Payable: $20,484.80", (60, 345)), ("Payment Status: [x] Paid  [ ] Pending", (60, 420))]:
        d.text(p, t, fill=(25, 25, 25), font=font)
    img.filter(ImageFilter.GaussianBlur(radius=0.6)).save(OUT / "D1_cell5_invoice.png")

    img = Image.new("RGB", (1050, 520), color=(248, 248, 245)); d = ImageDraw.Draw(img)
    d.rectangle([45, 45, 980, 440], outline=(40, 40, 40), width=3)
    for y in [120, 200, 280, 360]:
        d.line([45, y, 980, y], fill=(40, 40, 40), width=2)
    d.line([480, 45, 480, 440], fill=(40, 40, 40), width=3)
    for l, r, y in [("PO NO: PO-2026-0948", "Vendor: Hsinchu Precision Co.", 68), ("Item Code: IC-8820-B", "Order Qty: 500", 148),
                    ("Unit Price: $128.50", "Total Amount: $64,250.00", 228), ("Delivery Date: 2026/12/15", "Batch: B-308", 308),
                    ("Approved By: Wade Li", "Urgent: [x] Yes  [ ] No", 388)]:
        d.text((60, y), l, fill=(20, 20, 20), font=font); d.text((486, y), r, fill=(20, 20, 20), font=font)
    img.save(OUT / "D2_cell9_vendor_po.png")

    base = Image.new("RGB", (1060, 520), color=(250, 250, 247)); d = ImageDraw.Draw(base)
    sf = ImageFont.load_default(size=18)
    d.rectangle([45, 45, 995, 445], outline=(35, 35, 35), width=3)
    for y in [125, 205, 285, 365]:
        d.line([45, y, 995, y], fill=(35, 35, 35), width=2)
    d.line([490, 45, 490, 445], fill=(35, 35, 35), width=3)
    for l, r, y in [("PO NO: PO-2026-8839", "Vendor: Hsinchu Opto Co.", 72), ("Part No: LED-3030-W", "Order Qty: 1,500 PCS", 152),
                    ("Unit Price: $128.50", "Total Amount: $192,750.00", 232), ("Delivery: 2026/12/15", "Lot Batch: B-904", 312),
                    ("Approved By: Wade Li", "Urgent: [x] Yes  [ ] No", 392)]:
        d.text((62, y), l, fill=(22, 22, 22), font=font); d.text((496, y), r, fill=(22, 22, 22), font=font)
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0)); s = ImageDraw.Draw(layer)
    s.ellipse([610, 120, 745, 210], outline=(218, 28, 32, 175), width=5); s.ellipse([618, 127, 737, 203], outline=(218, 28, 32, 150), width=2)
    s.text((642, 154), "APPROVED", fill=(218, 28, 32, 165), font=sf)
    s.rectangle([655, 212, 835, 282], outline=(215, 25, 30, 180), width=5); s.line([655, 247, 835, 247], fill=(215, 25, 30, 165), width=3)
    s.text((682, 222), "2026.11.20", fill=(215, 25, 30, 175), font=sf); s.text((688, 254), "VERIFIED", fill=(215, 25, 30, 175), font=sf)
    Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB").filter(ImageFilter.GaussianBlur(radius=0.4)).save(OUT / "D3_cell11_stamped_po.png")


if __name__ == "__main__":
    page_overlay("po_047", "S1_page_normal.png", "一般頁 po_047（2 個章、1 列手寫、輕度退化）")
    page_overlay("po_131", "S2_page_stress.png", "壓力頁 po_131（多章、多手寫、重度退化）")
    tracks_figure([("po_047", "r3.price"), ("po_105", "r0.qty"), ("po_131", "r5.qty")], "S3_tta_tracks.png")
    fixes_figure([("po_047", "r3.qty", "E4 = 274 → E5 = 2743（選擇題 p = 0.05 / 0.90 / 0.05）"),
                  ("po_105", "r0.qty", "E4 = 1 → E5 = 51（選擇題 p = 0.12 / 0.10 / 0.78）"),
                  ("po_128", "r2.qty", "E4 = 110 → E5 = 1107（選擇題 p = 0.06 / 0.89 / 0.05）"),
                  ("po_131", "r5.qty", "E4 = 51 → E5 = 151（手寫；選擇題 p = 0.08 / 0.86 / 0.05）"),
                  ("po_100", "r0.amount", "E4 推導 38491 → 驗證 p_yes = 0.10 否決 → 38487 ✓"),
                  ("po_080", "r0.amount", "唯一改壞：手寫 557527，驗證 p_yes = 0.37 → 改成 557927 ✗")], "S4_e5_fixes.png")
    mechanism_figure("S5_mechanism_po047.png")
    phase14_docs()
    print("done")
