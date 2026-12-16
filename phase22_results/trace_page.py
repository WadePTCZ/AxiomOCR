"""Phase 22：一頁的逐階段傾印（找出「哪一個階段的輸出第一次出錯」）。
python trace_page.py <影像或 PDF> <輸出資料夾> [--dpi 150] [--no-pipeline]

輸出（輸出資料夾裡，不進版控）：
  page.png          管線看到的影像（PDF 依 --dpi 渲染；長邊上限 2400 px，與 runner.load_document 相同）
  det_prob.npy      DB 偵測的機率圖（與 page.png 同尺寸）
  lines.json        E1 整頁 OCR 的每一行：框、原始辨識文字（to_trad 之前）、to_trad 之後、分數；
                    每個字的機率與同一個 CTC 時間步的前 3 名候選（重新裁切同一個框再辨識一次）
  pipeline.json     E1–E4 全部（runner.Pipeline.process_page，與網頁相同的預設計畫；不含 E5 / E6）
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--dpi", type=float, default=150)
ap.add_argument("--no-pipeline", action="store_true")
A = ap.parse_args()
OUT = Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)


def load(path: Path, dpi: float) -> np.ndarray:
    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium
        pil = pdfium.PdfDocument(str(path))[0].render(scale=dpi / 72).to_pil().convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    else:
        img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = min(1.0, 2400 / max(h, w))
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img


def rotate_crop(img, pts):
    """PaddleOCR 的 get_rotate_crop_image（四點透視裁切；直的框轉 90°）。"""
    pts = np.asarray(pts, dtype=np.float32)
    w = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    h = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    M = cv2.getPerspectiveTransform(pts, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    dst = cv2.warpPerspective(img, M, (max(w, 1), max(h, 1)), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
    return np.rot90(dst) if h / max(w, 1) >= 1.5 else dst


def per_char(P: np.ndarray, chars, k: int = 3):
    """CTC 貪婪解碼，每個輸出字：機率（該字那一段時間步的最大值）與同一時間步的前 k 名。"""
    idx = P.argmax(1)
    out, t = [], 0
    while t < len(idx):
        c = idx[t]
        t1 = t
        while t1 + 1 < len(idx) and idx[t1 + 1] == c:
            t1 += 1
        if c != 0:
            tb = t + int(P[t:t1 + 1, c].argmax())
            top = np.argsort(-P[tb])[:k]
            out.append({"c": chars[c] if c < len(chars) else "?", "p": round(float(P[tb, c]), 4), "t": tb,
                        "alts": [[chars[j] if j < len(chars) else "?", round(float(P[tb, j]), 4)] for j in top if j != c][:k - 1]})
        t = t1 + 1
    return out


img = load(Path(A.src), A.dpi)
(OUT / "page.png").write_bytes(cv2.imencode(".png", img)[1].tobytes())   # 中文路徑：cv2.imwrite 在 Windows 讀寫不了
print("影像", img.shape[1], "×", img.shape[0], "（dpi", A.dpi, "）")

import runner                                           # noqa: E402
runner.torch_before_paddle()                            # 與網頁相同：torch（LiLT）要在 paddle 之前載入（Windows DLL）
from ocr_core import PaddleEngine                       # noqa: E402
from trad import to_trad                                # noqa: E402

eng = PaddleEngine()
pipe = getattr(eng.ocr, "paddlex_pipeline", None)
pipe = getattr(pipe, "_pipeline", pipe)
det = pipe.text_det_model
cap = {}
_orig = type(det.post_op).__call__


def _hook(op_self, preds, *a, **k):                    # DBPostProcess 收到的 preds[0] = 機率圖（批次 × 1 × H × W）
    cap["prob"] = np.asarray(preds[0], dtype=np.float32)
    return _orig(op_self, preds, *a, **k)


type(det.post_op).__call__ = _hook
t0 = time.perf_counter()
lines = eng.page_ocr(img)
type(det.post_op).__call__ = _orig
prob = cap["prob"]
prob = prob.reshape(prob.shape[-2], prob.shape[-1]) if prob.ndim >= 2 else prob
prob = cv2.resize(prob, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
np.save(OUT / "det_prob.npy", prob.astype(np.float16))
print(f"E1：{len(lines)} 行，{time.perf_counter() - t0:.1f} s；偵測參數 thresh={det.thresh} box_thresh={det.box_thresh} unclip={det.unclip_ratio}")

crops = [rotate_crop(img, poly) for poly, _, _ in lines]
recs = eng.rec_only(crops)
rows = []
for i, ((poly, text, sc), r) in enumerate(zip(lines, recs)):
    pc = per_char(r["probs"], eng.chars)
    rows.append({"i": i, "poly": [[round(float(x), 1), round(float(y), 1)] for x, y in poly], "text_raw": text,
                 "text": to_trad(text), "score": round(sc, 4), "recrop_text": r["text"], "recrop_score": round(r["score"], 4),
                 "chars": pc, "min_p": min((c["p"] for c in pc), default=None)})
(OUT / "lines.json").write_text(json.dumps({"dpi": A.dpi, "shape": img.shape[:2], "lines": rows}, ensure_ascii=False, indent=1),
                                encoding="utf-8")
print("重新裁切後文字不同的行：", sum(r["recrop_text"] != r["text_raw"] for r in rows), "/", len(rows))

if not A.no_pipeline:
    from runner import Pipeline                         # noqa: E402
    P = Pipeline()
    P.engine = eng                                       # 用同一個引擎（同樣的模型與設定）
    t0 = time.perf_counter()
    res, _ = P.process_page(img, False, lambda m: None)
    print(f"E1–E4：{time.perf_counter() - t0:.1f} s，欄位 {len(res.get('fields') or [])}")
    (OUT / "pipeline.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
