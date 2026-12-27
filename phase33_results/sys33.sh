#!/bin/bash
# Phase 33（201）：整套系統，一份影像清單 → 配對。訓練用照片池、驗證、驗收集 V 都走這一支（驗收 = 凍結之後只跑一次）。
# 用法：sys33.sh <步驟,…> <清單 json：[{"id","image"}…]> <ds：tw|intl> <工作資料夾> [CPU 同時幾個程序]
#   步驟：ocr（CPU；順便存讀字當下的 CTC 機率與四角座標；行高中位數 > 40 像素的頁縮到約 32 像素再讀）→ tilt（歪的頁面轉正再讀）→ script（CPU，韓 / 俄 / 泰 / 阿拉伯 / 天城文補讀）→ lines → ink（第二次偵測補框，跑完會重做 lines）→ open（OpenOCRv2 的 CTC 模型重讀每一行，CPU）→ fix（PP-OCRv6、墨色影像、OpenOCRv2 逐行投票 ＋ 字典修字）→ cache。整套不用 VLM
#         → 之後由 kvllm33 / vlm33 / merge 讀 <工作資料夾>/pages_f.jsonl
# 偵測設定 DET（只用訓練頁選的）與投票的權重（vote33.py 的 W）都寫在程式裡，凍結時一起算 sha256。
set -e
cd "$(dirname "$0")"
steps=,$1,; list=$2; ds=$3; w=$4; n=${5:-2}
P=/d/miniconda3/envs/dev/python.exe
DET="OCR_DET_BOX_THRESH=0.25 OCR_DET_THRESH=0.15 SHRINK_T=40 SHRINK_H=32"
export OCR_ONNX_DIR=${OCR_ONNX_DIR:-D:/p33/recft/final}                      # 微調後的 PP-OCRv6（偵測模型是原版）
export OPENOCR_REC=${OPENOCR_REC:-}                                            # OpenOCRv2 微調後的權重夾；空的 = 原版
mkdir -p "$w/log"
wd=$(cygpath -m "$w")
has() { [[ "$steps" == *",$1,"* ]]; }
m=$($P -c "import json,sys; print((len(json.load(open(sys.argv[1],encoding='utf-8')))+11)//12)" "$list")
par() {                                    # 切成 m 片（每片約 12 張）、同時跑 n 片：OpenVINO 的動態形狀快取一直長大，做完一小批就結束程序才會還記憶體
  export w tag m; seq 0 $((m - 1)) | xargs -P "$n" -I{} sh -c '"$@" --shard {}/$m > "$w/log/$tag-{}.log" 2>&1' _ "$@"
}
export PYTHONIOENCODING=utf-8
if has ocr; then
  tag=ocr_; par env KV_NEURAL=0 OCR_DEVICE=cpu OV_THREADS=${T:-4} $DET $P -I ocr33.py --list "$list" --out "$wd/ocr"
  grep -h 失敗 "$w"/log/ocr_-*.log || true
fi
if has tilt; then                          # 歪 ≥ 2° 的頁面：影像轉正、重讀那幾張（tilt33.py）
  $P -I tilt33.py --list "$list" --ocr "$wd/ocr" --out "$wd/up"
  m0=$m; m=$($P -c "import json,sys; print((len(json.load(open(sys.argv[1],encoding='utf-8')))+11)//12)" "$wd/up/redo.json"); m=${m%$'\r'}
  if [ "$m" -gt 0 ]; then tag=ocr2_; par env KV_NEURAL=0 OCR_DEVICE=cpu OV_THREADS=${T:-4} $DET $P -I ocr33.py --list "$wd/up/redo.json" --out "$wd/ocr"; fi; m=$m0
fi
if [ -f "$w/up/list.json" ]; then list="$wd/up/list.json"; fi      # 之後每一步都用轉正的影像
if has script; then tag=script_; par env CUDA_VISIBLE_DEVICES=-1 $P -I script33.py fix --list "$list" --ocr "$wd/ocr" --out "$wd/ocr_s"; grep -h "^[^0-9].*{" "$w"/log/script_-*.log || true; fi
mk() { $P -I page33.py lines --list "$list" --ocr "$wd/ocr_s" --probs "$wd/ocr" --ctc "$wd/ctc" --ds "$ds" --out "$wd/pages.jsonl" "$@"; }
if has lines; then mk; fi
if has ink; then                           # 墨色影像（ink33.py：底紋、紅章變淡，褪色的字變深）再偵測一次，只補原本沒框到的行
  $P -I ink33.py "$wd/pages.jsonl" "$wd/ink"; tag=ink_
  par env KV_NEURAL=0 OCR_DEVICE=cpu OV_THREADS=${T:-4} $DET $P -I ocr33.py --list "$wd/ink/list.json" --out "$wd/ocr_k"; grep -h 失敗 "$w"/log/ink_-*.log || true
  mk --ink "$wd/ocr_k"
fi
if has open; then $P -I open33.py --data "$wd/pages.jsonl" --out "$wd/ctc_o" --threads ${RT:-8} > "$w/log/open.log" 2>&1; tail -n 1 "$w/log/open.log"; fi
if has fix; then o=; [ -d "$w/ocr_k" ] && o="K=$wd/ocr_k"; [ -d "$w/ctc_o" ] && o="$o,O=$wd/ctc_o"; $P -I page33.py fix --pages "$wd/pages.jsonl" --ctc "$wd/ctc" --others "$o" --out "$wd/pages_f.jsonl"; fi
if has cache; then $P -I imgcache33.py "$wd/pages_f.jsonl"; $P -I rules33.py "$wd/pages_f.jsonl"; fi
echo "完成 $1"
