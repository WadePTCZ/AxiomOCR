"""Phase 32：用部署的 OCR（目前的 webapp：PP-OCRv6 medium，CPU 用 OpenVINO）讀資料集的影像 → 每張影像一個 json。
python -I ocr32.py --list <清單 json：[{"id", "image"}…]> --out <資料夾> [--shard k/n] [--mode lines|e1]
  lines（訓練資料用）：與 runner.process_page 的 E1 完全相同的步驟 —— 整頁 OCR → 轉繁體 → 字太小就整頁放大重跑 → 行重組（line_form）→ 外接矩形；
         不做 key 候選字、勾選框、固定欄位（模型只用文字 ＋ 框）。
  e1   （評估用）：runner.process_page(plan upto=E1) 的完整結果（含 schema 的規則配對；同 Phase 30R 的 ocr30r.py）。
輸出 {"image", "orig_wh", "pages": [{"width", "height", "upscale", "lines": [{"box", "text", "score"}], ["schema"…]}], "sec"}；
orig_wh = 原始影像的寬高（GT 座標的框架）；width / height = OCR 的框架（load_document 縮過 / 放大過）。已存在的跳過（可中斷續跑）。
OV_THREADS=n：每個程序的 OpenVINO CPU 執行緒數（多程序平行時用；不設 = OpenVINO 預設）。"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--list", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--mode", default="lines", choices=["lines", "e1"])
ap.add_argument("--webapp", default=str(PROJ / "webapp"))
A = ap.parse_args()

if os.environ.get("OV_THREADS"):                          # 每個 OpenVINO Core 都限制 CPU 執行緒數（OVRunner 自己建 Core）
    import openvino as ov
    _Core = ov.Core

    class _ThreadCore(_Core):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.set_property("CPU", {"INFERENCE_NUM_THREADS": int(os.environ["OV_THREADS"])})
    ov.Core = _ThreadCore

W = Path(A.webapp).resolve()
sys.path.insert(0, str(W))
import cv2                                                # noqa: E402
import numpy as np                                        # noqa: E402
import runner                                             # noqa: E402
runner.torch_before_paddle()
from runner import Pipeline, load_document, reform_lines, upscale_factor, upscale_image   # noqa: E402
from trad import to_trad                                  # noqa: E402

k, n = (int(x) for x in A.shard.split("/"))
items = json.loads(Path(A.list).read_text(encoding="utf-8"))[k::n]
OUT = Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)
pipe = Pipeline()
pipe.ensure_engine(lambda m: None)
eng = pipe.engine
print(f"程式 {W}；模式 {A.mode}；分片 {A.shard}：{len(items)} 張；裝置 {eng.device}；加速 {getattr(eng, 'accel', None)}", flush=True)


def lines_page(img):
    """runner.process_page 的 E1 部分（同樣的函式、同樣的順序），回傳 (OCR 框架的影像, 行)。"""
    lines = [(poly, to_trad(text), sc) for poly, text, sc in eng.page_ocr(img)]
    upk = upscale_factor(lines, img.shape)
    if upk > 1:
        img = upscale_image(img, upk)
        lines = [(poly, to_trad(text), sc) for poly, text, sc in eng.page_ocr(img)]
    lines, _ = reform_lines(lines)
    out = []
    for poly, text, sc in lines:
        box = [int(min(p[0] for p in poly)), int(min(p[1] for p in poly)), int(max(p[0] for p in poly)), int(max(p[1] for p in poly))]
        out.append({"box": box, "text": text, "score": round(float(sc), 4)})
    h, w = img.shape[:2]
    return {"width": w, "height": h, "upscale": upk if upk > 1 else None, "lines": out}


t_all, done = time.time(), 0
for it in items:
    dst = OUT / f"{it['id']}.json"
    if dst.exists():
        continue
    t = time.time()
    try:
        src = Path(it["image"])
        im0 = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
        orig_wh = [int(im0.shape[1]), int(im0.shape[0])] if im0 is not None else None
        pages = []
        for im in load_document(src):
            if A.mode == "lines":
                pages.append(lines_page(im))
            else:
                res = pipe.process_page(im, False, lambda m: None, plan={"upto": "E1"})[0]
                pages.append({kk: res.get(kk) for kk in ("width", "height", "upscale", "lines", "schema")})
        dst.write_text(json.dumps({"image": str(src), "orig_wh": orig_wh, "pages": pages, "sec": round(time.time() - t, 2)},
                                  ensure_ascii=False, default=str), encoding="utf-8")
        done += 1
        if done % 25 == 0:
            print(f"{done} 張、平均 {(time.time() - t_all) / done:.2f} s", flush=True)
    except Exception as e:                                # noqa: BLE001
        print(f"{it['id']}: 失敗 {type(e).__name__}: {e}", flush=True)
print(f"完成 {done} 張、{time.time() - t_all:.0f} s", flush=True)
