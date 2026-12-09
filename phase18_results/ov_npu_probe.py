"""NPU / 內顯再試幾種設定（ov_proto.py 之後）：
  NPU det：較小的固定尺寸能不能編譯、輸出與 CPU（FP32）差多少；NPU rec / rec2：輸出差多少；GPU.0：INFERENCE_PRECISION_HINT=f32。
python ov_npu_probe.py <onnx_dir>"""
import sys
import time
from pathlib import Path

import numpy as np
import openvino as ov

sys.stdout.reconfigure(encoding="utf-8")
onnx_dir = Path(sys.argv[1])
core = ov.Core()
rng = np.random.default_rng(0)


def run(name, dev, shape, cfg=None, x=None):
    m = core.read_model(str(onnx_dir / f"{name}.onnx"))
    m.reshape({m.inputs[0].get_any_name(): ov.PartialShape(list(shape))})
    t = time.perf_counter()
    c = core.compile_model(m, dev, cfg or {})
    tc = time.perf_counter() - t
    t = time.perf_counter()
    o = c(x)[c.outputs[0]]
    return o, tc, time.perf_counter() - t


for name, shape in (("det", (1, 3, 640, 640)), ("det", (1, 3, 960, 960)), ("rec", (1, 3, 48, 320)), ("rec2", (1, 3, 48, 320))):
    x = (rng.standard_normal(shape) * 0.5).astype(np.float32)
    ref, _, t_cpu = run(name, "CPU", shape, x=x)
    for dev, cfg in (("NPU", {}), ("GPU.0", {"INFERENCE_PRECISION_HINT": "f32"})):
        try:
            o, tc, ti = run(name, dev, shape, cfg, x=x)
            print(f"{name} {shape} {dev}{' f32' if cfg else ''}: 編譯 {tc:.1f} s、推論 {ti * 1000:.0f} ms（CPU {t_cpu * 1000:.0f} ms）、"
                  f"與 CPU 最大誤差 {np.abs(o - ref).max():.3e}、argmax 一致 {float((o.argmax(-1) == ref.argmax(-1)).mean()) if name != 'det' else float(((o > 0.3) == (ref > 0.3)).mean()):.3f}")
        except Exception as e:                       # noqa: BLE001
            print(f"{name} {shape} {dev}: 失敗 {type(e).__name__}: {str(e).splitlines()[-1][:160]}")
