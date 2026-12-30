#!/usr/bin/env bash
# [Phase 44] Ubuntu／Linux 的一次性安裝（Windows 用 setup.bat；做的事和 deploy/setup_source.ps1 一樣）
#   1) uv → Python 3.12 → webapp/.venv     2) requirements.txt ＋ torch（GTX 10 系列用 CUDA 12.6 版，其他 NVIDIA 顯示卡用 13.0 版，沒有顯示卡或給 cpu 用 CPU 版）
#   3) Hugging Face 公開模型庫：E4 一定下載；kv33 = 新的配對系統（連底模約 12 GB，e5 自動包含）；e5、e6 另外加     4) 檢查
# 用法：bash setup.sh [cpu] [kv33] [e5] [e6] [nomodels]        完成後：./start.sh
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"; ROOT=$PWD; VENV=$ROOT/webapp/.venv; PY=$VENV/bin/python
CPU=0 KV33=0 E5=0 E6=0 MODELS=1
for a in "$@"; do case "${a,,}" in cpu) CPU=1 ;; kv33) KV33=1 ;; e5) E5=1 KV33=1 ;; e6) E6=1 ;; nomodels) MODELS=0 ;; *) echo "不認識的選項：$a（可以用 cpu kv33 e5 e6 nomodels）"; exit 2 ;; esac; done
step() { printf '\n== %s\n' "$1"; }

step "1/4 系統函式庫、uv、Python 3.12（環境：$VENV）"
libs=$(ldconfig -p); need=()                              # OpenCV 要 libGL、glib；Paddle、OpenVINO 要 libgomp
grep -q 'libGL\.so\.1' <<< "$libs" || need+=(libgl1)
grep -q 'libgthread-2\.0\.so\.0' <<< "$libs" || need+=(libglib2.0-0)
grep -q 'libgomp\.so\.1' <<< "$libs" || need+=(libgomp1)
command -v curl > /dev/null || need+=(curl)
if [ ${#need[@]} -gt 0 ]; then echo "缺少系統套件，請先執行：sudo apt-get update && sudo apt-get install -y ${need[*]}"; exit 1; fi
UV=$(command -v uv || true); D=${OCR_ENV_DIR:-$HOME/.local/share/ocr-experiment}/uv
[ -n "$UV" ] || UV=$D/uv
if [ ! -x "$UV" ]; then echo "找不到 uv → 用官方安裝程式下載到 $D（不改 PATH）"; curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$D" UV_NO_MODIFY_PATH=1 sh; fi
echo "uv：$UV（$("$UV" --version)）"
"$UV" python install 3.12
[ -x "$PY" ] || "$UV" venv "$VENV" --python 3.12

step "2/4 套件（第一次約 2–6 GB 下載）"
cu=cpu
if [ $CPU = 0 ] && cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | head -1) && [ -n "$cap" ]; then
    cu=cu130
    if [[ $cap =~ ^(5\.|6\.|7\.0) ]]; then                # 例如 GTX 1070 Ti = 6.1：cu130 版只有 7.5 以上的核心；torch 2.14 是最後一個有 cu126 的版本
        cu=cu126; echo "這張顯示卡比較舊（GTX 10 系列）→ torch 用 CUDA 12.6 版；讀字用 CPU；E5 用 4 位元載入；E6 要約 10.5 GB 顯示記憶體"
    fi
fi
if [ $cu = cpu ]; then echo "沒有 NVIDIA 顯示卡（或指定 cpu）→ torch CPU 版（E5 很慢、E6 不能用）"; else echo "有 NVIDIA 顯示卡 → torch $cu 版"; fi
"$UV" pip install --python "$PY" "torch==2.14.1+$cu" "torchvision==0.29.1+$cu" --index-url "https://download.pytorch.org/whl/$cu"      # 先裝 torch：不然 accelerate、timm 會先從 PyPI 拉最新的 torch 和約 3 GB 的 CUDA 套件
"$UV" pip install --python "$PY" -r requirements.txt
if [ $E5 = 1 ] && [ $cu != cpu ]; then "$UV" pip install --python "$PY" --no-deps bitsandbytes==0.51.0 peft==0.22.0; fi      # E5 確認配對：4 位元 ＋ LoRA

if [ $MODELS = 1 ]; then
    step "3/4 模型（Hugging Face 公開模型庫 WadePTCZ/AxiomOCR-*）"
    HF=$VENV/bin/hf; E4=$ROOT/output/E4_constraint_solver
    "$HF" download WadePTCZ/AxiomOCR-E4-constraint-solver --exclude 'kv_phase33/*' --local-dir "$E4"
    if [ $E5 = 1 ]; then "$HF" download WadePTCZ/AxiomOCR-E5-decider-h2o-lightning-4b --local-dir output/E5_decider_h2o_lightning_4b; fi
    if [ $E6 = 1 ]; then "$HF" download WadePTCZ/AxiomOCR-E6-dual-reader-ocria1 --local-dir output/E6_dual_reader_ocria1; fi
    cp "$E4/knowledge/registry.sqlite" "$E4/kie_ranker.pkl" webapp/data/; cp -r "$E4/webapp_data/." webapp/data/
    if [ $KV33 = 1 ]; then
        export P33=$E4/kv_phase33; m=$P33/models          # 和 kv_phase33/MODEL_CARD.md 的步驟 1、2 相同
        "$HF" download WadePTCZ/AxiomOCR-E4-constraint-solver --include 'kv_phase33/*' --local-dir "$E4"
        "$HF" download jhu-clsp/mmBERT-base --local-dir "$m/mmBERT-base"
        "$HF" download EuroBERT/EuroBERT-2.1B --include config.json --include model.safetensors --include 'tokenizer*' --include special_tokens_map.json --local-dir "$m/EuroBERT-2.1B"      # 每個樣式都要自己的 --include
        "$HF" download Yesianrohn/OpenOCRv2 --include 'rec_ctc/*' --include modeling_openocrv2_rec_ctc.py --local-dir "$m/openocrv2"
        "$UV" pip install --python "$PY" wordfreq==3.1.1
        "$PY" -I -X utf8 phase33_results/lang33.py
    fi
else echo "略過模型下載（nomodels）"; fi

step "4/4 檢查"
"$PY" -X utf8 - "$ROOT/webapp" $((KV33 * MODELS)) $((E5 * MODELS)) <<'PY'
import sys; sys.path.insert(0, sys.argv[1])
import torch, paddleocr, openvino
from model_paths import paddle_dir, model_dir
print("torch", torch.__version__, "CUDA", torch.cuda.is_available()); print("PaddleOCR det:", paddle_dir("PP-OCRv6_medium_det"))
print("E5 決策模型:", model_dir("H2O-Lightning-4B")); print("E6 OCRia-1:", model_dir("OCRia-1"))
if int(sys.argv[2]): import kv33; print("新的配對系統:", kv33.missing() or "完整")
if int(sys.argv[3]): import kv33; print("E5 確認配對:", "可以用" if kv33.judge() else "不能用（要 NVIDIA 顯示卡）→ E5 的清單和 E4 相同")
PY
printf '\n完成。啟動網頁：./start.sh（只有這台能連）；給區網的人用：HOST=0.0.0.0 ./start.sh\n'
