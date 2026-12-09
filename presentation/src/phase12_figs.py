"""Phase 12 資料圖：E4 ＋ 知識層（零 VLM）剩下 8 個錯的裁切圖庫（標出 E6 是否讀對）。python phase12_figs.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import diag_lib  # noqa: F401,E402  (字型設定)
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NTNU = ROOT.parent / "phase11_results" / "ntnu_images"
OUT = ROOT / "figs"

ERR = [  # (單據, 欄位, 裁切框 x0 y0 x1 y1, GT, E4K 輸出, 原因, E6 是否讀對)
    ("n01", "手寫日期", (660, 110, 1185, 185), "100年5月20日", "中華民國100年月0日", "月份「5」與日的「2」沒讀到", True),
    ("n01", "手寫買受人", (16, 132, 990, 252), "國立台灣師範大學", "受人：國立", "只讀到 2 字（< 4 字，K5 不校正）", False),
    ("n01", "手寫品名", (35, 345, 445, 462), "環保大提袋", "喂人保大學子", "潦草手寫，沒有約束可用", False),
    ("n02", "手寫日期", (740, 138, 1215, 218), "100年6月15日", "（沒有偵測到）", "手寫數字夾在印刷字中間", True),
    ("n03", "手寫日期", (740, 138, 1215, 218), "100年6月15日", "（沒有偵測到）", "同上（第三聯）", True),
    ("n02", "章內地址", (1105, 735, 1475, 840), "三民路3段528號1樓", "（沒有偵測到）", "環狀章字；登記地址沒有「1樓」", True),
    ("n06", "店章名稱", (845, 350, 1205, 630), "阿溪水果專賣店", "（沒有偵測到）", "環狀章、店章沒有統編可查", False),
    ("n07", "手寫日期", (750, 15, 1200, 130), "100年6月1日", "中華民國100年6月", "「1日」的單筆畫「1」漏掉", True),
]


def main():
    fig = plt.figure(figsize=(12.4, 5.6), dpi=220)
    fig.patch.set_facecolor("white")
    cw, ch = 12.4 / 4, 5.6 / 2
    for i, (doc, field, box, gt, out, why, e6) in enumerate(ERR):
        r, c = divmod(i, 4)
        x0, y0 = c * cw, (1 - r) * ch
        im = Image.open(NTNU / f"{doc}.png").convert("RGB").crop(box)
        iw, ih = im.size
        aw, ah = cw - 0.25, ch - 1.15                      # 影像區（英吋）
        s = min(aw / iw, ah / ih)
        w, h = iw * s, ih * s
        ax = fig.add_axes([(x0 + 0.12 + (aw - w) / 2) / 12.4, (y0 + 1.05 + (ah - h) / 2) / 5.6, w / 12.4, h / 5.6])
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#CBD5E0")
        fig.text((x0 + 0.12) / 12.4, (y0 + 0.86) / 5.6, f"{doc}｜{field}", fontsize=9.5, weight="bold", color="#1A202C")
        fig.text((x0 + 0.12) / 12.4, (y0 + 0.62) / 5.6, f"GT：{gt}", fontsize=8.6, color="#2F855A")
        fig.text((x0 + 0.12) / 12.4, (y0 + 0.40) / 5.6, f"E4＋知識層：{out}", fontsize=8.6, color="#B91C1C")
        fig.text((x0 + 0.12) / 12.4, (y0 + 0.18) / 5.6, why + ("｜E6 ✓" if e6 else "｜E6 ✗"), fontsize=8.2,
                 color="#4A5568")
    fig.savefig(OUT / "S7_e4k_errors.png", dpi=220, facecolor="white")
    print("ok S7_e4k_errors.png")


if __name__ == "__main__":
    main()
