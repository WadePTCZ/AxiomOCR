"""Phase 18 NPU 原型：PaddleOCR 的 det / rec 推論換成 OpenVINO（CPU / Intel 內顯 / NPU），輸出與 Paddle 原本的比。
python ov_proto.py <onnx_dir> <影像>
做法：攔截 PaddleX 預測器的 runner（runner(x=[陣列]) → [輸出]），記下 Paddle 的輸入 / 輸出，再用 OpenVINO 跑同樣的輸入。
NPU 只能編譯固定尺寸 → 每個新尺寸 reshape 後重新編譯（記錄編譯時間）。"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ["OCR_DEVICE"] = "cpu"
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
import numpy as np                                  # noqa: E402
import openvino as ov                               # noqa: E402
from runner import load_document                    # noqa: E402
from ocr_core import PaddleEngine                   # noqa: E402

onnx_dir, img_path = Path(sys.argv[1]), Path(sys.argv[2])
eng = PaddleEngine("ch")
pipe = eng.ocr.paddlex_pipeline
pipe = getattr(pipe, "_pipeline", pipe)
det_pred, rec_pred = pipe.text_det_model, pipe.text_rec_model
cap = {"det": [], "rec": []}


def wrap(pred, name):
    orig = pred.runner

    def f(x=None, **kw):
        x = x if x is not None else kw["x"]
        t = time.perf_counter()
        out = orig(x=x)
        cap[name].append(([np.array(a) for a in (x if isinstance(x, (list, tuple)) else [x])], [np.array(o) for o in out],
                          time.perf_counter() - t))
        return out
    pred.runner = f


wrap(det_pred, "det"); wrap(rec_pred, "rec")
img = load_document(img_path)[0]
t = time.perf_counter()
lines = eng.page_ocr(img)
print(f"Paddle CPU page_ocr {time.perf_counter() - t:.2f} s；{len(lines)} 行；det 呼叫 {len(cap['det'])}、rec 呼叫 {len(cap['rec'])}")
print("det 輸入", [a.shape for a in cap["det"][0][0]], "輸出", [o.shape for o in cap["det"][0][1]], f"Paddle {cap['det'][0][2]:.2f} s")
print("rec 輸入例", [a.shape for a in cap["rec"][0][0]], "輸出", [o.shape for o in cap["rec"][0][1]],
      f"Paddle 合計 {sum(c[2] for c in cap['rec']):.2f} s")

core = ov.Core()
core.set_property({"CACHE_DIR": str(HERE / "ov_cache")})
for name in ("det", "rec"):
    model = core.read_model(str(onnx_dir / f"{name}.onnx"))
    print(f"== {name}: 輸入 {[i.get_partial_shape() for i in model.inputs]}")
    for dev in ("CPU", "GPU.0", "NPU"):
        try:
            diffs, t_inf, t_comp, compiled = [], 0.0, 0.0, {}
            calls = cap[name][:40]                         # rec 取前 40 次（不同寬度）
            for xs, outs, _ in calls:
                shape = tuple(xs[0].shape)
                key = shape if dev == "NPU" else "dyn"
                if key not in compiled:
                    tc = time.perf_counter()
                    m = core.read_model(str(onnx_dir / f"{name}.onnx"))
                    if dev == "NPU":
                        m.reshape({m.inputs[0].get_any_name(): ov.PartialShape(list(shape))})
                    compiled[key] = core.compile_model(m, dev)
                    t_comp += time.perf_counter() - tc
                req = compiled[key]
                ti = time.perf_counter()
                res = req(xs[0])
                t_inf += time.perf_counter() - ti
                o = res[req.outputs[0]]
                diffs.append(float(np.abs(o - outs[0]).max()))
            print(f"   {dev:<6} 編譯 {t_comp:6.2f} s（{len(compiled)} 個尺寸）推論 {t_inf:6.2f} s（{len(calls)} 次）"
                  f"最大誤差 {max(diffs):.2e}（中位數 {np.median(diffs):.2e}）")
        except Exception as e:                       # noqa: BLE001
            print(f"   {dev:<6} 失敗：{type(e).__name__}: {str(e)[:200]}")
