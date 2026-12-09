# PaddleOCR 模型 → ONNX（OpenVINO 加速用，Phase 18）

OpenVINO 讀不了 Paddle 3 的新格式（`inference.json`，PIR），要先轉成 ONNX。轉換只在建置時做一次，執行環境只需要 `openvino`。

## 轉換環境（暫時的，不放進部署包）

版本組合是試出來的：
- paddle2onnx 2.1.0 ＋ paddlepaddle 3.3.1 / 3.2.2：原生模組載入失敗（`DLL load failed … 找不到指定的程序`）。
- paddle2onnx 1.3.1：讀不了 PIR 格式（`Failed to load program of PaddlePaddle model`）。
- **paddle2onnx 2.1.0 ＋ paddlepaddle 3.1.1：可以。**

```bat
uv venv conv_env --python 3.12
uv pip install --python conv_env\Scripts\python.exe paddlepaddle==3.1.1 paddle2onnx==2.1.0 onnx packaging
```

## 轉換

```bat
set M=output\E1_fullpage_ocr
conv_env\Scripts\paddle2onnx.exe --model_dir %M%\PP-OCRv6_medium_det --model_filename inference.json --params_filename inference.pdiparams --save_file onnx\PP-OCRv6_medium_det.onnx --opset_version 17
conv_env\Scripts\paddle2onnx.exe --model_dir %M%\PP-OCRv6_medium_rec --model_filename inference.json --params_filename inference.pdiparams --save_file onnx\PP-OCRv6_medium_rec.onnx --opset_version 17
conv_env\Scripts\paddle2onnx.exe --model_dir output\E2_tta_multitrack_vote\ch_RepSVTR_rec --model_filename inference.json --params_filename inference.pdiparams --save_file onnx\ch_RepSVTR_rec.onnx --opset_version 17
```

大小：det 59 MB、rec 73 MB、RepSVTR 24 MB。`deploy/make_bundle.py` 會把 `onnx\` 放進部署包，網頁從 `model_paths.onnx_path()` 找。

## 驗證（ov_proto.py、ov_npu_probe.py、師大 182 欄）

| 後端（OCR_ACCEL） | 與 Paddle 的輸出誤差 | 師大 182 欄 | 每份時間 |
|---|---|---|---|
| paddle（CPU，oneDNN 關閉） | — | 97.80% | 每頁 75–451 秒 |
| **openvino（CPU）** | det 7e-4、rec 3e-5 | **97.80%（553 欄只有 1 個值不同）** | **13.8 秒** |
| igpu（Intel Arc，FP32） | 1e-7 | 97.80% | 64.6 秒（每種新尺寸要編譯 kernel） |
| npu（Intel AI Boost；rec 放 NPU、det 放 CPU） | rec FP16 約 0.03–0.09 | 93.96%（−7 欄） | 22.9 秒（第一份含編譯 89 秒） |

- NPU 編譯不了 PP-OCRv6 的偵測模型：640×640、960×960、832×1312 都失敗（VfTiling pass）。
- 辨識模型在 NPU 只能固定寬度：要依寬度分桶，而 FP16 的機率差會讓 CTC 的 N-best、投票、約束求解的結果改變。
- 結論：沒有 NVIDIA GPU 時預設用 OpenVINO CPU。NPU 與 Intel 內顯保留成選項（`OCR_ACCEL=npu` / `igpu`），不建議用。
