"""Phase 7–8 figures: O9 webapp / auto-layout architecture (original), S6 3INVOICE before/after field boxes."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from diag_lib import Fig, plt
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figs"
P8 = ROOT.parent / "phase8_results"
RED = "#B91C1C"


def flag(f, x, y, s, fs=8.2, ha="left"):
    f.text(x, y, s, fs=fs, ha=ha, color=RED, weight="bold")


# ---------------------------------------------------------------- O9  webapp: auto layout → E1–E5 → gate
def webapp_arch():
    f = Fig(15.0, 7.4)
    inp = f.box(0.15, 3.15, 1.75, 1.6, "Input\n上傳文件\njpg / png / pdf\n（PDF 150 dpi；\n長邊 ≤ 2400 px）", "io", fs=8.8)
    e1 = f.box(2.2, 5.55, 2.2, 1.05, "PaddleOCR 整頁\ndet + rec（E1，CPU）\n→ 文字行（框, 文字, 分數）", "conv", fs=8.4)
    gd = f.box(2.2, 3.55, 2.2, 1.55, "格線偵測（R 通道）\n自適應二值化 →\n水平 / 垂直開運算 →\n格線外的連通區域\n= 儲存格", "proc", fs=8.4)
    cb = f.box(2.2, 1.95, 2.2, 1.2, "數字小格合併\n一排 ≥ 4 個緊鄰、\n大小相近的近正方形格", "orig", fs=8.4)
    flag(f, 2.2, 1.75, "★ Phase 8（統編 8 格）")
    f.path([inp.right, (2.05, 3.95), (2.05, 6.07), (2.2, 6.07)])
    f.path([(2.05, 4.32), (2.2, 4.32)])
    f.arrow(gd.bottom, cb.top)

    f.group(4.7, 0.85, 5.75, 6.2, "自動版面分析（取代模板 ROI）", "orig", fs=10)
    c1 = f.box(4.85, 5.45, 2.6, 1.05, "文字行 → 儲存格\n中心點落在最小的格；\n橫帶：與帶首 |Δy| ≤ 0.5 × 行高", "orig", fs=8.2)
    c2 = f.box(4.85, 3.95, 2.6, 1.2, "★ 多行格 → 拆成各文字行\n（≥ 2 個橫帶；\n紅色比例 > 0.5 的章字行不計）", "orig", fs=8.2)
    c3 = f.box(4.85, 2.05, 2.6, 1.6, "★ 單行格：rec-only 讀整格\n（E1 可能把相鄰格併成一行）\n被章蓋住（紅 > 0.3）且\n分數 < 0.9 → 改讀去章圖", "orig", fs=8.2)
    c4 = f.box(7.7, 2.05, 2.6, 4.45,
               "角色指派\n\n① 表頭列：≥ 2 格含欄名\n（品名 / 數量 / 單價 / 金額…）\n→ 其下對齊的列 = 明細列\n\n② 標籤格 → 同列右側的值\n（數值欄位取有數字的格）\n\n③「標籤：」後面沒有值 →\n同一橫帶右側最近的格或行\n\n④ 民國日期 → 日期；\n其他 → 一般文字；\n墨水 > 75% 紅色 → 略過\n\n比對時 rec-only 與 E1 都試；\n異體字正規化（税 → 稅）",
               "orig", fs=8.0)
    flag(f, 7.7, 6.62, "★ Phase 8：②③④、雙讀法、異體字")
    c5 = f.box(4.85, 1.0, 5.45, 0.7, "★ 閱讀順序排序：橫帶（y 中心，容差 0.5 × 行高）→ x", "orig", fs=8.6)
    f.arrow(e1.right, (4.85, 6.07)); f.path([cb.right, (4.6, 2.55), (4.6, 5.7), (4.85, 5.7)])
    f.path([gd.right, (4.6, 4.32)], color="#2D3748")
    f.arrow(c1.bottom, c2.top); f.arrow(c2.bottom, c3.top)
    f.arrow(c3.right, (7.7, 2.85)); f.arrow((7.45, 4.55), (7.7, 4.55)); f.arrow((7.45, 5.97), (7.7, 5.97))
    f.path([(9.0, 2.05), (9.0, 1.7)])

    fl = f.box(10.75, 5.75, 2.0, 0.95, "欄位清單\n(key, 型別, ROI,\n標籤前綴)", "io", fs=8.6)
    f.path([c5.right, (10.55, 1.35), (10.55, 6.22), (10.75, 6.22)])
    tta = f.box(10.75, 4.05, 2.0, 1.4, "E1b–E3：4 條 TTA 軌道\n★ 逐張 rec-only（快取共用）\n冒號前、★ 單位 → CTC blank", "conv", fs=8.0)
    e4 = f.box(10.75, 3.05, 2.0, 0.7, "E4 約束 MAP 求解", "orig", fs=8.8)
    e5 = f.box(10.75, 2.05, 2.0, 0.7, "E5 決策模型（GPU）", "attn", fs=8.8)
    gt = f.box(10.75, 0.85, 2.0, 0.9, "閘門（α = 1%）\n★ 文字欄位：未校準\n→ 建議人工確認", "orig", fs=8.2)
    f.arrow(fl.bottom, tta.top); f.arrow(tta.bottom, e4.top); f.arrow(e4.bottom, e5.top); f.arrow(e5.bottom, gt.top)
    out = f.box(13.25, 2.3, 1.6, 3.4, "Output\nJSON：每個欄位\n的 ROI、各方法\n的值、旗標、\n閘門判定\n＋\nSVG 欄位框\n滑鼠雙向連動", "io", fs=8.6)
    f.path([gt.right, (13.05, 1.3), (13.05, 4.0), (13.25, 4.0)])
    f.legend(0.2, 7.15, [("conv", "PaddleOCR"), ("proc", "影像處理"), ("orig", "本研究方法"), ("attn", "決策模型"), ("io", "資料")], dx=2.05)
    f.text(14.85, 7.15, "★ = Phase 8 為了 3INVOICE 新增或修改", fs=8.6, ha="right", color=RED, weight="bold")
    f.save(OUT / "O9_webapp_layout.png")
    trim(OUT / "O9_webapp_layout.png")


def trim(path, pad=20):
    """裁掉圖片四周的白邊。"""
    from PIL import ImageChops
    im = Image.open(path).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    if bbox:
        x0, y0, x1, y1 = bbox
        im.crop((max(0, x0 - pad), max(0, y0 - pad), min(im.width, x1 + pad), min(im.height, y1 + pad))).save(path)


# ---------------------------------------------------------------- S6  3INVOICE before / after field boxes
GROUP_COL = {"header": "#2B6CB0", "table": "#2C7A7B", "totals": "#B7791F", "text": "#A0AEC0"}


def before_after():
    img = Image.open(P8 / "3INVOICE.jpg").convert("RGB")
    W, H = img.size
    panels = [("job_3INVOICE_before.json", "修正前：明細列 0、GT 欄位 0 / 10"),
              ("job_3INVOICE_after.json", "修正後：明細列 1、GT 欄位 9 / 10（E2–E5）")]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.9), dpi=200)
    for ax, (fn, title) in zip(axes, panels):
        page = json.loads((P8 / fn).read_text(encoding="utf-8"))["pages"][0]
        ax.imshow(img); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
        for fd in page["fields"]:
            x0, y0, x1, y1 = fd["roi"]
            col = GROUP_COL[fd["group"]]
            keyed = fd["group"] != "text"
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=col, lw=2.2 if keyed else 1.0,
                                   ls="-" if keyed else (0, (3, 2))))
            if keyed:
                ax.text(x0, y0 - 4, fd["label"], fontsize=7.5, color="white", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.15", fc=col, ec="none"))
        ax.set_title(title, fontsize=13, fontweight="bold", color="#1F2A44")
    handles = [Rectangle((0, 0), 1, 1, fc="none", ec=c, lw=2) for c in GROUP_COL.values()]
    fig.legend(handles, ["表頭欄位", "明細", "合計", "一般文字（虛線）"], loc="lower center", ncol=4, fontsize=10, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.08, wspace=0.03)
    fig.savefig(OUT / "S6_inv3_before_after.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    webapp_arch()
    before_after()
    print("ok")
