#!/bin/bash
# Phase 33（292、293）：sys33.sh 的下一版（sys33.sh 是第二輪驗收凍結的那一版，不動）。改兩處：① 最前面多一步 split（split34.py：含多張單據的圖先切成獨立的圖）② 補讀其他文字用 script34.py；讀字用 ocr34.py（一張圖就是一份，要不要切只由 split34.py 決定）
# 用法：sys34.sh <步驟,…> <清單 json：[{"id","image"}…]> <ds：tw|intl> <工作資料夾> [CPU 同時幾個程序]
#   步驟：split（含多張單據的圖切開）→ ocr（CPU；順便存讀字當下的 CTC 機率與四角座標；行高中位數 > 40 像素的頁縮到約 32 像素再讀）→ turn（橫躺、上下顛倒的頁面轉正）→ tilt（歪的頁面轉正再讀）→ script（CPU，韓 / 俄 / 泰 / 阿拉伯 / 天城文補讀）→ lines → ink（第二次偵測補框，跑完會重做 lines）→ open（OpenOCRv2 的 CTC 模型重讀每一行，CPU）→ fix（PP-OCRv6、墨色影像、OpenOCRv2 逐行投票 ＋ 字典修字）→ box（box34.py：看影像補回勾選方塊）→ cache。整套不用 VLM
#         → 之後由 kvllm33 / vlm33 / merge 讀 <工作資料夾>/pages_f.jsonl
# 偵測設定 DET（只用訓練頁選的）與投票的權重（vote33.py 的 W）都寫在程式裡，凍結時一起算 sha256。
set -e
cd "$(dirname "$0")"
steps=,$1,; list=$2; ds=$3; w=$4; n=${5:-2}
P=${PY:-/d/miniconda3/envs/dev/python.exe}
DET="OCR_DET_BOX_THRESH=0.25 OCR_DET_THRESH=0.15 SHRINK_T=40 SHRINK_H=32"
export OCR_ONNX_DIR=${OCR_ONNX_DIR:-${P33:-D:/p33}/recft/final}                      # 微調後的 PP-OCRv6（偵測模型是原版）
export OPENOCR_REC=${OPENOCR_REC:-}                                            # OpenOCRv2 微調後的權重夾；空的 = 原版
mkdir -p "$w/log"
wd=$(cygpath -m "$w")
has() { [[ "$steps" == *",$1,"* ]]; }
if has split; then $P -I split34.py --list "$list" --out "$wd/parts"; fi
if [ -f "$w/parts/list.json" ]; then list="$wd/parts/list.json"; fi            # 之後每一步都用切開的影像
m=$($P -c "import json,sys; print((len(json.load(open(sys.argv[1],encoding='utf-8')))+11)//12)" "$list")
par() {                                    # 切成 m 片（每片約 12 張）、同時跑 n 片：OpenVINO 的動態形狀快取一直長大，做完一小批就結束程序才會還記憶體
  export w tag m; seq 0 $((m - 1)) | xargs -P "$n" -I{} sh -c '"$@" --shard {}/$m > "$w/log/$tag-{}.log" 2>&1' _ "$@"
}
export PYTHONIOENCODING=utf-8
if has ocr; then
  tag=ocr_; par env KV_NEURAL=0 OCR_DEVICE=cpu OV_THREADS=${T:-4} $DET $P -I ocr34.py --list "$list" --out "$wd/ocr"
  grep -h 失敗 "$w"/log/ocr_-*.log || true
fi
if has turn; then                          # 橫躺、上下顛倒的頁面（turn34.py）：轉正試讀，讀得比較好才換
  $P -I turn34.py guess --list "$list" --ocr "$wd/ocr" --out "$wd/turn"
  if grep -q '"id"' "$w/turn/redo.json"; then KV_NEURAL=0 OCR_DEVICE=cpu OV_THREADS=${T:-4} env $DET $P -I ocr34.py --list "$wd/turn/redo.json" --out "$wd/turn/ocr" > "$w/log/turn.log" 2>&1; fi
  $P -I turn34.py adopt --list "$list" --ocr "$wd/ocr" --out "$wd/turn"
fi
if [ -f "$w/turn/list.json" ]; then list="$wd/turn/list.json"; fi
if has tilt; then                          # 歪 ≥ 2° 的頁面：影像轉正、重讀那幾張（tilt33.py）
  $P -I tilt33.py --list "$list" --ocr "$wd/ocr" --out "$wd/up"
  m0=$m; m=$($P -c "import json,sys; print((len(json.load(open(sys.argv[1],encoding='utf-8')))+11)//12)" "$wd/up/redo.json"); m=${m%$'\r'}
  if [ "$m" -gt 0 ]; then tag=ocr2_; par env KV_NEURAL=0 OCR_DEVICE=cpu OV_THREADS=${T:-4} $DET $P -I ocr34.py --list "$wd/up/redo.json" --out "$wd/ocr"; fi; m=$m0
fi
if [ -f "$w/up/list.json" ]; then list="$wd/up/list.json"; fi      # 之後每一步都用轉正的影像
if has script; then tag=script_; par env CUDA_VISIBLE_DEVICES=-1 $P -I script34.py fix --list "$list" --ocr "$wd/ocr" --out "$wd/ocr_s"; grep -h "^[^0-9].*{" "$w"/log/script_-*.log || true; fi
mk() { $P -I page33.py lines --list "$list" --ocr "$wd/ocr_s" --probs "$wd/ocr" --ctc "$wd/ctc" --ds "$ds" --out "$wd/pages.jsonl" "$@"; }
if has lines; then mk; fi
if has ink; then                           # 墨色影像（ink33.py：底紋、紅章變淡，褪色的字變深）再偵測一次，只補原本沒框到的行
  $P -I ink33.py "$wd/pages.jsonl" "$wd/ink"; tag=ink_
  par env KV_NEURAL=0 OCR_DEVICE=cpu OV_THREADS=${T:-4} $DET $P -I ocr34.py --list "$wd/ink/list.json" --out "$wd/ocr_k"; grep -h 失敗 "$w"/log/ink_-*.log || true
  mk --ink "$wd/ocr_k"
fi
if has open; then $P -I open33.py --data "$wd/pages.jsonl" --out "$wd/ctc_o" --threads ${RT:-8} > "$w/log/open.log" 2>&1; tail -n 1 "$w/log/open.log"; fi
if has fix; then o=; [ -d "$w/ocr_k" ] && o="K=$wd/ocr_k"; [ -d "$w/ctc_o" ] && o="$o,O=$wd/ctc_o"; $P -I page33.py fix --pages "$wd/pages.jsonl" --ctc "$wd/ctc" --others "$o" --out "$wd/pages_f.jsonl"; q=; [ -d "$w/ctc_o" ] && q="--open $wd/ctc_o"; $P -I accent34.py --pages "$wd/pages_f.jsonl" --ctc "$wd/ctc" $q --out "$wd/pages_f.jsonl"; fi      # 重音第二步（accent34.py）
if has box; then $P -I box34.py --pages "$wd/pages_f.jsonl" --ctc "$wd/ctc" --out "$wd/pages_f.jsonl" | tail -n 1; fi      # 勾選方塊（□／☑）補回文字
if has cache; then $P -I imgcache33.py "$wd/pages_f.jsonl"; $P -I rules33.py "$wd/pages_f.jsonl"; fi
echo "完成 $1"
