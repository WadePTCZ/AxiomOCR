"""Phase 22 ②：最差樣本的熱力圖（看模型怎麼錯）。
python heatmaps.py <名稱> <trace 資料夾（trace_page.py 的輸出）> <系統輸出 JSON（{"pages": [...]}）> <GT.json> <GT 的 doc id> <輸出.png>
左：偵測機率圖（DB）＋ 每一行的框依「最弱的字的辨識機率」上色（綠 ≥ 0.9、橘 0.6–0.9、紅 < 0.6）
右：key → value 配對的對錯（系統配對 = E4 的 schema.pairs）：
    綠 = 嚴格算對；黃 = 只有寬鬆算對；紅框 = GT 的值 OCR 讀到了，但沒有配對 / 配錯；紫 = 系統多出來 / 配錯的配對（key 框 → 值框）
    OCR 完全沒讀到的 GT 值列在下方。
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib import font_manager                      # noqa: E402
from matplotlib.patches import Patch, Rectangle         # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
from rapidfuzz import fuzz                               # noqa: E402
from trad import to_trad                                 # noqa: E402

for f in ("C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msjhl.ttc", "C:/Windows/Fonts/mingliu.ttc"):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

name, tdir, runf, gtf, did, outp = sys.argv[1:7]
tdir = Path(tdir)
img = cv2.cvtColor(cv2.imdecode(np.frombuffer((tdir / "page.png").read_bytes(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
prob = np.load(tdir / "det_prob.npy").astype(np.float32)
lines = json.loads((tdir / "lines.json").read_text(encoding="utf-8"))["lines"]
page = json.loads(Path(runf).read_text(encoding="utf-8"))["pages"][0]
k_up = float(page.get("upscale") or 1.0)
import os                                                # noqa: E402
if os.environ.get("WEBAPP"):                             # 與 strict_eval.py 相同：用指定版本的程式重算 schema（不用快取裡存的）
    sys.path.insert(0, os.environ["WEBAPP"])
    os.environ.setdefault("KV_MODE", "conf")
    from schema import extract_schema                    # noqa: E402
    page["schema"] = extract_schema(page, "E4")
spairs = [p for p in (page.get("schema") or {}).get("pairs") or [] if p.get("value") not in (None, "")]
g = json.loads(Path(gtf).read_text(encoding="utf-8"))["docs"][did]
gpairs = [gp for gp in g.get("pairs") or [] if gp.get("value") not in (None, "") and "□" not in str(gp["value"])
          and len(str(gp["value"])) <= 40]


def nz(t):                                               # 寬鬆（與 eval_tw21 相同）
    t = unicodedata.normalize("NFKC", to_trad(str(t or ""))).replace("臺", "台")
    return re.sub(r"[\s:：,，.。()（）\-－/]", "", t).lower()


def ns(t):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(t or "")))


def nk(t):
    return re.sub(r"[\s:：]", "", unicodedata.normalize("NFKC", str(t or "")))


def same(p, q):
    a, b = nz(p), nz(q)
    return bool(a and b) and (a == b or ((a in b or b in a) and abs(len(a) - len(b)) <= max(1, 0.2 * len(b))))


def box_of(b):
    return None if not b else [v / k_up for v in b]


used, status = set(), []
for gp in gpairs:                                         # 先嚴格、再寬鬆，一對一
    hit = next((j for j, p in enumerate(spairs) if j not in used and nk(p["key"]) == nk(gp["key"]) and ns(p["value"]) == ns(gp["value"])), None)
    kind = "strict"
    if hit is None:
        hit = next((j for j, p in enumerate(spairs) if j not in used and fuzz.ratio(nz(p["key"]), nz(gp["key"])) >= 70
                    and same(p["value"], gp["value"])), None)
        kind = "lenient"
    if hit is not None:
        used.add(hit)
        status.append((gp, kind, spairs[hit]))
    else:
        status.append((gp, "miss", None))


def line_box(r):
    xs = [p[0] for p in r["poly"]]; ys = [p[1] for p in r["poly"]]
    return [min(xs), min(ys), max(xs), max(ys)]


def locate(v):
    """GT 的值在 OCR 的哪一行（正規化後包含；挑最短的那一行）。"""
    t = nz(v)
    cands = [(len(nz(r["text"])), line_box(r)) for r in lines if t and t in nz(r["text"])]
    return min(cands)[1] if cands else None


H, W = img.shape[:2]
fig, axes = plt.subplots(1, 2, figsize=(16, 16 * H / W / 2 + 1.6), dpi=110)
heat = plt.get_cmap("jet")(np.clip(prob, 0, 1))[..., :3]
alpha = (0.75 * np.clip(prob / 0.5, 0, 1))[..., None]            # 機率越高越不透明；機率 ≈ 0 的地方保留原圖
axes[0].imshow(((1 - alpha) * img / 255.0 + alpha * heat).clip(0, 1))
for r in lines:
    b = line_box(r)
    mp = r.get("min_p") if r.get("min_p") is not None else 0.0
    col = "#1a9850" if mp >= 0.9 else ("#fd8d3c" if mp >= 0.6 else "#d7191c")
    axes[0].add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=col, lw=1.6))
axes[0].set_title("偵測機率圖（DB）＋ 行框：最弱的字的辨識機率", fontsize=12)
axes[0].legend(handles=[Patch(fc="none", ec="#1a9850", label="≥ 0.9"), Patch(fc="none", ec="#fd8d3c", label="0.6–0.9"),
                        Patch(fc="none", ec="#d7191c", label="< 0.6")], loc="lower right", fontsize=9)
axes[1].imshow(img)
missing_ocr = []
for gp, kind, sp in status:
    if kind in ("strict", "lenient"):
        b = box_of(sp.get("value_box"))
        col = "#1a9850" if kind == "strict" else "#fee08b"
        if b:
            axes[1].add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=True, fc=col, alpha=0.45, ec=col, lw=1.5))
    else:
        b = locate(gp["value"])
        if b:
            axes[1].add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="#d7191c", lw=2.2))
        else:
            missing_ocr.append(f"{gp['key']}→{gp['value']}")
for j, p in enumerate(spairs):
    if j in used:
        continue
    vb, kb = box_of(p.get("value_box")), box_of(p.get("key_box"))
    if vb:
        axes[1].add_patch(Rectangle((vb[0], vb[1]), vb[2] - vb[0], vb[3] - vb[1], fill=True, fc="#762a83", alpha=0.30, ec="#762a83", lw=1.2))
    if vb and kb:
        axes[1].plot([(kb[0] + kb[2]) / 2, (vb[0] + vb[2]) / 2], [(kb[1] + kb[3]) / 2, (vb[1] + vb[3]) / 2], color="#762a83", lw=1.0)
n_s = sum(k == "strict" for _, k, _ in status)
n_l = sum(k == "lenient" for _, k, _ in status)
axes[1].set_title(f"key → value：GT {len(gpairs)} 組｜嚴格對 {n_s}、只有寬鬆對 {n_l}、錯 / 沒配 {len(gpairs) - n_s - n_l}｜系統多出來的 {len(spairs) - len(used)} 組",
                  fontsize=12)
axes[1].legend(handles=[Patch(fc="#1a9850", alpha=0.45, label="嚴格對"), Patch(fc="#fee08b", alpha=0.6, label="只有寬鬆對"),
                        Patch(fc="none", ec="#d7191c", lw=2, label="值讀到了，但沒配對 / 配錯"),
                        Patch(fc="#762a83", alpha=0.3, label="系統多出來 / 配錯的配對")], loc="lower right", fontsize=9)
for a in axes:
    a.axis("off")
import textwrap                                          # noqa: E402
miss_txt = "；".join(missing_ocr)
sub = name + ("\n" + "\n".join(textwrap.wrap(f"OCR 的任何一行都找不到完整的 GT 值（跨行或沒讀到）：{miss_txt}", 90)[:2]) if missing_ocr else "")
fig.suptitle(sub, fontsize=13)
fig.tight_layout()
fig.savefig(outp, dpi=110)
summary = {"name": name, "gt_pairs": len(gpairs), "strict": n_s, "lenient_only": n_l, "sys_pairs": len(spairs),
           "extra": len(spairs) - len(used), "ocr_missing": missing_ocr,
           "misses": [{"key": gp["key"], "value": gp["value"], "located": locate(gp["value"]) is not None} for gp, k, _ in status if k == "miss"],
           "extras": [{"key": p["key"], "value": p["value"], "how": p.get("how")} for j, p in enumerate(spairs) if j not in used]}
Path(outp).with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{name}: GT {len(gpairs)}、嚴格對 {n_s}、只有寬鬆對 {n_l}、系統多出來 {len(spairs) - len(used)}、OCR 沒讀到 {len(missing_ocr)}")
