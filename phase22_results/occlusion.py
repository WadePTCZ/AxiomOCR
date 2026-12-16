"""Phase 22 ②：遮蔽敏感度熱力圖（辨識模型「看哪裡」才把 傳 讀成 傅）。
python occlusion.py <page.png> <輸出.png>
對裁切圖滑動一個白色小方塊（紙的顏色），每個位置量 S = max_t log P(錯字) − max_t log P(對的字)；
Δ = S（遮住）− S（原圖）：紅 = 遮住這裡會更像錯字（這裡是對的字的證據）；藍 = 遮住這裡會更像對的字（這裡讓模型往錯字走）。
"""
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib import font_manager                      # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
import runner                                            # noqa: E402
runner.torch_before_paddle()
from ocr_core import PaddleEngine                        # noqa: E402

for f in ("C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/mingliu.ttc"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
page = cv2.imdecode(np.frombuffer(Path(sys.argv[1]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
out = Path(sys.argv[2])
eng = PaddleEngine()
ix = {c: i for i, c in enumerate(eng.chars)}
# （名稱、框、縮放、對的字、錯的字、方塊、步長）
CASES = [("「傳」單字（縮放 1.0）", (53, 273, 84, 304), 1.0, "傳", "傅", 5, 1),
         ("「傳」單字（縮放 0.6）", (53, 273, 84, 304), 0.6, "傳", "傅", 3, 1),
         ("「林○綉(GNI-09)」（縮放 1.0）", (598, 1013, 776, 1034), 1.0, "綉", "绣", 4, 2)]


def score(crops, good, bad):
    rs = []
    for i in range(0, len(crops), 64):
        rs += eng.rec_only(crops[i:i + 64])
    return np.array([float(np.log(r["probs"][:, ix[bad]].max() + 1e-9) - np.log(r["probs"][:, ix[good]].max() + 1e-9)) for r in rs]), rs


fig, axes = plt.subplots(len(CASES), 2, figsize=(11, 3.2 * len(CASES)), dpi=120,
                         gridspec_kw={"width_ratios": [1, 1]})
for row, (title, (x0, y0, x1, y1), s, good, bad, ps, st) in enumerate(CASES):
    c = page[y0:y1, x0:x1]
    c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    h, w = c.shape[:2]
    base, r0 = score([c], good, bad)
    pos = [(y, x) for y in range(0, h - ps + 1, st) for x in range(0, w - ps + 1, st)]
    crops = []
    for y, x in pos:
        o = c.copy()
        o[y:y + ps, x:x + ps] = 255
        crops.append(o)
    S, _ = score(crops, good, bad)
    D = np.zeros((h, w)); N = np.zeros((h, w))
    for (y, x), v in zip(pos, S - base[0]):
        D[y:y + ps, x:x + ps] += v
        N[y:y + ps, x:x + ps] += 1
    D = D / np.maximum(N, 1)
    P = r0[0]["probs"]
    pg, pb = float(P[:, ix[good]].max()), float(P[:, ix[bad]].max())
    rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
    axes[row, 0].imshow(rgb, interpolation="nearest")
    axes[row, 0].set_title(f"{title}：讀成「{r0[0]['text']}」\nP({good}) = {pg:.2f}、P({bad}) = {pb:.2f}", fontsize=10)
    m = max(1e-6, np.abs(D).max())
    axes[row, 1].imshow(rgb, interpolation="nearest")
    im = axes[row, 1].imshow(D, cmap="RdBu_r", vmin=-m, vmax=m, alpha=0.65, interpolation="nearest")
    axes[row, 1].set_title(f"遮蔽敏感度 Δ[log P({bad}) - log P({good})]\n紅 = 「{good}」的證據；藍 = 讓模型往「{bad}」走", fontsize=10)
    fig.colorbar(im, ax=axes[row, 1], fraction=0.035)
    for a in axes[row]:
        a.axis("off")
    print(f"{title}: 原圖 {r0[0]['text']!r} P({good})={pg:.3f} P({bad})={pb:.3f}；遮蔽 {len(pos)} 個位置，Δ 範圍 {D.min():.2f} … {D.max():.2f}")
fig.tight_layout()
fig.savefig(out, dpi=120)
