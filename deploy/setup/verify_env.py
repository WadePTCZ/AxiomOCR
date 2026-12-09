"""環境驗證（setup.ps1 最後一步；也可以自己執行）。
python verify_env.py --env py312|py312gpu [--ocr]
檢查：Python 版本、主要套件版本、Paddle / torch 看不看得到 GPU、每個模型會從哪裡載入（部署包 output/E*/ 或快取）；
--ocr：真的載入 PaddleOCR 讀一張範例單據（CPU 約 30–90 秒、GPU 約 10 秒）。"""
import argparse
import importlib.metadata as md
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[1]                  # 部署包（output/）
WEB = ROOT / "webapp"
sys.path.insert(0, str(WEB))
ok = True


def line(name, val, good=True):
    global ok
    ok &= good
    print(f"  {'✓' if good else '✗'} {name:28s} {val}")


def ver(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


ap = argparse.ArgumentParser()
ap.add_argument("--env", default="py312")
ap.add_argument("--ocr", action="store_true")
a = ap.parse_args()
print(f"[{a.env}] {sys.executable}")
line("Python", sys.version.split()[0], sys.version_info[:2] == (3, 12))
paddle_pkg = "paddlepaddle-gpu" if a.env == "py312gpu" else "paddlepaddle"
for p in (paddle_pkg, "paddleocr", "paddlex", "fastapi", "uvicorn", "opencv-contrib-python", "scikit-learn"):
    v = ver(p)
    line(p, v or "沒有安裝", v is not None)
if a.env == "py312":
    for p in ("torch", "torchvision", "transformers"):
        v = ver(p)
        line(p, v or "沒有安裝", v is not None)
    for p in ("flash-linear-attention", "triton-windows"):            # 只有 GPU 機器會裝（OCRia-1 加速）
        print(f"    {p:28s} {ver(p) or '（沒有：CPU 機器不需要）'}")
else:
    line("torch（這個環境不能有）", ver("torch") or "沒有（正確）", ver("torch") is None)

import paddleocr  # noqa: E402,F401   先 import paddleocr 再 import paddle（PaddleX 的檢查）
import paddle  # noqa: E402
n = paddle.device.cuda.device_count() if paddle.device.is_compiled_with_cuda() else 0
line("Paddle 看得到的 GPU", f"{n} 個（CUDA 版：{paddle.device.is_compiled_with_cuda()}）", True)
if a.env == "py312":
    import torch  # noqa: E402
    cu = torch.cuda.is_available()
    print(f"    torch CUDA                   {cu}{'（' + torch.cuda.get_device_name(0) + '）' if cu else '（E5 / E6 會用 CPU，很慢；E6 在網頁上會停用）'}")

from model_paths import describe, onnx_path  # noqa: E402
print("  模型來源（部署包優先）：")
for k, v in describe().items():
    found = not v.startswith("（")
    need = k in ("PP-OCRv6_medium_det", "PP-OCRv6_medium_rec")
    line(k, v, found or not need)
# [Phase 18] 沒有 NVIDIA GPU 時的加速：OpenVINO（CPU；Intel 內顯 / NPU 可選）＋ 轉換好的 ONNX 模型
ovv = ver("openvino")
if ovv:
    import openvino  # noqa: E402
    print(f"    openvino                     {ovv}（看得到的裝置：{', '.join(openvino.Core().available_devices)}）")
else:
    print("    openvino                     沒有（沒有 NVIDIA GPU 時只能用 Paddle CPU，慢約 10 倍）")
for k in ("PP-OCRv6_medium_det", "PP-OCRv6_medium_rec", "ch_RepSVTR_rec"):
    print(f"    ONNX {k:23s} {onnx_path(k) or '沒有（不用 OpenVINO 加速）'}")

if a.ocr:
    import cv2  # noqa: E402
    from ocr_core import PaddleEngine  # noqa: E402
    img = next(iter(sorted((WEB / "samples").glob("*.png"))), None)
    t = time.perf_counter()
    eng = PaddleEngine("ch")
    lines = eng.page_ocr(cv2.imread(str(img)))
    line(f"OCR（{eng.device}，{getattr(eng, 'accel', 'paddle')}）", f"{img.name}：{len(lines)} 行，{time.perf_counter() - t:.1f} 秒（含載入）",
         len(lines) > 0)

print("結果：" + ("全部通過" if ok else "有項目沒通過（見上面的 ✗）"))
sys.exit(0 if ok else 1)
