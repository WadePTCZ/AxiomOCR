#!/bin/bash
# Phase 33（201）：驗收集 V 跑一次（順序見 PROTOCOL9 補充 f：系統凍結 → 做答案、答案凍結 → 這支）。
# 用法：accept_run.sh <工作夾> <配對模型[,模型…]> <組=ds …>      例：COMPARE=S2 accept_run.sh /d/p33/V2 E610,E210 tw=tw intl=intl
#   工作夾裡要有 <組>.list.json（[{"id","image"}…]）；輸出 <工作夾>/<組>/pages_f.jsonl 與 raw.pt → final33.py 計分。中途停掉可以接著跑；系統檔案和凍結時不同就不跑。
#   配對模型 = 小型純編碼器（enc33.py；主系統，沒有 VLM、沒有語言模型）或 kvllm33 的模型（cpuinfer33.py）；COMPARE = 另外算的對照模型（逗號分開，各算各的；A+B = 兩個模型平均）→ raw_<名稱>.pt
set -e
cd "$(dirname "$0")"
w=$1; run=$2; shift 2; wd=$(cygpath -m "$w"); P=/d/miniconda3/envs/dev/python.exe; X=/d/p33/venv_xpu/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 ONEDNN_PRIMITIVE_CACHE_CAPACITY=16384 CUDA_VISIBLE_DEVICES=-1
if [ -z "$REHEARSAL" ]; then $P -I freeze33.py --check --out D:/p33/freeze.json; fi
for s in "$@"; do
  g=${s%%=*}; ds=${s#*=}; date "+%T $g 讀字"
  bash sys33.sh ocr,tilt,script,lines,ink "$wd/$g.list.json" "$ds" "$w/$g" 2          # 完成的影像會跳過
  date "+%T $g OpenOCRv2 重讀、投票、修字"; RT=${RT:-8} bash sys33.sh open,fix "$wd/$g.list.json" "$ds" "$w/$g" 1
done
one() {                                    # one <模型,…> <頁檔> <輸出>：四個視角平均
  if grep -q '"enc"' /d/p33/runs/${1%%,*}/cfg.json; then $X -I enc33.py predict --run "$1" --data "$2" --out "$3" --dev xpu --threads 4 --views 4
  else $X -I cpuinfer33.py --run "$1" --data "$2" --out "$3" --dev xpu --threads 4 --views 4 --vis none --dict 0; fi 2>&1 | grep -v Warn | tail -n 1
}
for s in "$@"; do g=${s%%=*}; date "+%T $g 配對（四視角平均）"; one "$run" "$wd/$g/pages_f.jsonl" "$wd/$g/raw.pt"; for c in ${COMPARE//,/ }; do one "${c//+/,}" "$wd/$g/pages_f.jsonl" "$wd/$g/raw_$c.pt"; done; done
date "+%T 完成"
