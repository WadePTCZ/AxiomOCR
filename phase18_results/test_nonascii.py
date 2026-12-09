"""Phase 18：部署包放在中文路徑、使用者名稱是中文（%LOCALAPPDATA% 有中文）時，各個元件讀不讀得到檔案。
python -I test_nonascii.py <中文路徑的部署包> <中文的快取資料夾> <影像>
- Paddle（C++）：模型路徑有中文會讀不到 → model_paths.paddle_dir 複製到 ASCII 位置
- OpenVINO：ONNX 在中文路徑、編譯快取（CACHE_DIR）在中文資料夾
- pypdfium2：PDF 在中文路徑（webapp\\samples 的 po_131_scan.pdf）"""
import os
import sys
import time
from pathlib import Path

bundle, cache, img_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
os.environ.update(MODELS_DIR=str(bundle), OCR_ONNX_DIR=str(bundle / "onnx"), OCR_ENV_DIR=str(cache),
                  OCR_DEVICE="cpu", OCR_ACCEL="openvino", PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(bundle / "webapp"))                 # 用部署包裡的程式
import model_paths                                       # noqa: E402
from runner import load_document                         # noqa: E402
import ocr_core                                          # noqa: E402

ok = True
for n in ("PP-OCRv6_medium_det", "PP-OCRv6_medium_rec", "ch_RepSVTR_rec"):
    print(f"{n}: {model_paths.model_dir(n)}\n   → Paddle 用 {model_paths.paddle_dir(n)}")
print("ONNX:", model_paths.onnx_path("PP-OCRv6_medium_det"))
print("OpenVINO 編譯快取:", ocr_core.ov_cache_dir())
t = time.perf_counter()
eng = ocr_core.PaddleEngine("ch")
print(f"PaddleEngine：accel={eng.accel}（{time.perf_counter() - t:.1f} s）")
ok &= eng.accel == "openvino"
lines = eng.page_ocr(load_document(img_path)[0])
print(f"page_ocr：{len(lines)} 行")
ok &= len(lines) > 0
pdf = bundle / "webapp" / "samples" / "po_131_scan.pdf"
try:
    pages = load_document(pdf)
    print(f"PDF（中文路徑）：{len(pages)} 頁")
except Exception as e:                                   # noqa: BLE001
    print(f"PDF（中文路徑）失敗：{type(e).__name__}: {e}")
    ok = False
print("結果：" + ("全部通過" if ok else "有項目失敗"))
