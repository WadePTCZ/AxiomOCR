"""Phase 18：指定的加速裝置（OCR_ACCEL=npu / igpu）不能用時，PaddleEngine 要退回 OpenVINO CPU，結果與 OpenVINO CPU 相同。
模擬「沒有 NPU / 沒有驅動的電腦」：讓 OVRunner 在 CPU 以外的裝置上一建立就失敗。另外測真的 NPU 路徑（這台有 NPU）。
python -I test_accel_fallback.py <影像>"""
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
from runner import load_document                    # noqa: E402
import ocr_core                                     # noqa: E402

real_init = ocr_core.OVRunner.__init__


def only_cpu(self, onnx_path, device, kind):
    if device != "CPU":
        raise RuntimeError(f"模擬：這台電腦沒有 {device}")
    real_init(self, onnx_path, device, kind)


img = load_document(Path(sys.argv[1]))[0]
ref, ok = None, True
for acc, simulate_missing in (("openvino", False), ("npu", True), ("igpu", True), ("npu", False)):
    os.environ["OCR_ACCEL"] = acc
    ocr_core.OVRunner.__init__ = only_cpu if simulate_missing else real_init
    eng = ocr_core.PaddleEngine("ch")
    t = time.perf_counter()
    texts = [t_ for _, t_, _ in eng.page_ocr(img)]
    dt = time.perf_counter() - t
    if ref is None:
        ref = texts
    same = sum(a == b for a, b in zip(texts, ref))
    want = "openvino" if simulate_missing else acc
    good = eng.accel == want and (acc == "npu" and not simulate_missing or texts == ref)
    ok &= good
    print(f"OCR_ACCEL={acc:<8} {'（模擬裝置不存在）' if simulate_missing else '（真的裝置）':<10} → accel={eng.accel:<8} "
          f"{len(texts)} 行，與 OpenVINO CPU 相同 {same}/{len(ref)}，{dt:.1f} s  {'OK' if good else 'FAIL'}")
print("結果：" + ("全部通過" if ok else "有項目失敗"))
