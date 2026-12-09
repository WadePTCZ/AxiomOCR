"""Phase 19 M5：減少漏框 —— 第二次偵測「只補新框」，再用辨識信心過濾。
基準的漏框集中在：單獨的短數字（WildReceipt 數量漏 12%）、直書 / 小字的 key（增值税发票 question 漏 10%）。
做法（每張圖）：
  default：管線的偵測（PP-OCRv6 medium det，預設參數）
  low    ：低門檻偵測（thresh 0.2、box_thresh 0.3、unclip 2.0；Phase 17 手寫日期補框用的設定）
  up2    ：放大 2 倍再偵測（小字），框縮回原尺寸
  新框 = low / up2 的框裡，和 default 的框幾乎不重疊（被蓋住 < 30%）的那些；再用 PP-OCRv6 rec 讀，信心 ≥ 門檻才留下
評估：GT 框（覆蓋率 ≥ 0.5 = 偵測到）的召回率變化；新框裡對不到任何 GT 的比例（多出來的假框）。
python -I det_complete.py <資料集 WildReceipt|VAT> <份數> [裝置 gpu:0]"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "webapp")); sys.path.insert(0, str(PROJ / "phase17_results")); sys.path.insert(0, str(PROJ / "phase19_results"))
import cv2                                               # noqa: E402
from paddleocr import TextDetection, TextRecognition    # noqa: E402
import datasets17                                        # noqa: E402
from runner import load_document                         # noqa: E402
from model_paths import paddle_dir                       # noqa: E402

DS, N = sys.argv[1], int(sys.argv[2])
DEV = sys.argv[3] if len(sys.argv) > 3 else "gpu:0"
g = {"__file__": str(PROJ / "phase19_results" / "det_recall.py"), "__name__": "dr"}
src = (PROJ / "phase19_results" / "det_recall.py").read_text(encoding="utf-8").split("names = sys.argv[1:]")[0]
exec(src, g)                                             # gt_boxes、inter、area、GT 索引
det_dir, rec_dir = paddle_dir("PP-OCRv6_medium_det"), paddle_dir("PP-OCRv6_medium_rec")
D0 = TextDetection(model_name="PP-OCRv6_medium_det", model_dir=det_dir, device=DEV)
DL = TextDetection(model_name="PP-OCRv6_medium_det", model_dir=det_dir, device=DEV, thresh=0.2, box_thresh=0.3, unclip_ratio=2.0)
REC = TextRecognition(model_name="PP-OCRv6_medium_rec", model_dir=rec_dir, device=DEV)


def boxes(det, img, scale=1.0):
    r = next(iter(det.predict(img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))))
    out = []
    for poly in r["dt_polys"]:
        p = np.asarray(poly) / scale
        out.append([float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())])
    return out


def cov(a, b):
    return g["inter"](a, b) / g["area"](a)


agg = {k: 0 for k in ("gt", "det0", "det_low", "det_up", "det_both", "new_low", "new_up", "new_low_fp", "new_up_fp",
                      "kept_low", "kept_low_fp", "kept_up", "kept_up_fp", "gain_low_kept", "gain_up_kept")}
t0 = time.time()
docs = list(datasets17.SETS[DS]())[:N]
for did, img_path, _, _, _ in docs:
    img = load_document(Path(img_path))[0]
    from PIL import Image
    W0 = Image.open(img_path).size[0]
    s = img.shape[1] / W0
    gts = [[v * s for v in b] for b, _, _ in g["gt_boxes"](DS, did, img_path)]
    b0, bl, bu = boxes(D0, img), boxes(DL, img), boxes(D0, img, 2.0)
    new_l = [b for b in bl if max((cov(b, x) for x in b0), default=0) < 0.3]
    new_u = [b for b in bu if max((cov(b, x) for x in b0), default=0) < 0.3]

    def keep(bs):
        crops = [img[int(max(0, b[1])):int(b[3]) + 1, int(max(0, b[0])):int(b[2]) + 1] for b in bs]
        crops = [c for c in crops if c.size]
        if not crops:
            return []
        rs = list(REC.predict(crops))
        return [b for b, r in zip(bs, rs) if float(r["rec_score"]) >= 0.6 and str(r["rec_text"]).strip()]
    kl, ku = keep(new_l), keep(new_u)
    hit = lambda gb, bs: max((cov(gb, x) for x in bs), default=0) >= 0.5
    fp = lambda bs: sum(1 for b in bs if max((cov(b, gb) for gb in gts), default=0) < 0.3)
    for gb in gts:
        agg["gt"] += 1
        d0 = hit(gb, b0)
        agg["det0"] += d0
        agg["det_low"] += d0 or hit(gb, new_l)
        agg["det_up"] += d0 or hit(gb, new_u)
        agg["det_both"] += d0 or hit(gb, new_l) or hit(gb, new_u)
        agg["gain_low_kept"] += (not d0) and hit(gb, kl)
        agg["gain_up_kept"] += (not d0) and hit(gb, ku)
    agg["new_low"] += len(new_l); agg["new_up"] += len(new_u)
    agg["new_low_fp"] += fp(new_l); agg["new_up_fp"] += fp(new_u)
    agg["kept_low"] += len(kl); agg["kept_up"] += len(ku)
    agg["kept_low_fp"] += fp(kl); agg["kept_up_fp"] += fp(ku)
n = agg["gt"]
print(f"{DS}：{len(docs)} 份、GT 框 {n}、{time.time() - t0:.0f} 秒")
print(f"  漏框：預設 {1 - agg['det0'] / n:.2%}｜＋低門檻新框 {1 - agg['det_low'] / n:.2%}｜＋放大 2 倍新框 {1 - agg['det_up'] / n:.2%}｜兩者 {1 - agg['det_both'] / n:.2%}")
print(f"  新框：低門檻 {agg['new_low']}（對不到 GT {agg['new_low_fp']}）→ 辨識信心 ≥ 0.6 留 {agg['kept_low']}（假框 {agg['kept_low_fp']}；補回 {agg['gain_low_kept']} 個 GT）")
print(f"        放大 2 倍 {agg['new_up']}（對不到 GT {agg['new_up_fp']}）→ 留 {agg['kept_up']}（假框 {agg['kept_up_fp']}；補回 {agg['gain_up_kept']} 個 GT）")
out = Path(__file__).with_name("det_complete.json")
old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
old[DS] = agg | {"docs": len(docs)}
out.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
