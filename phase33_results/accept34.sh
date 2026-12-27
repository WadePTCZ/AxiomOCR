#!/bin/bash
# Phase 33（310）：第三輪驗收（PROTOCOL10）。順序：系統凍結 → 做答案、答案凍結 → 這支。系統檔案和凍結時不同就不跑；final_V3.json 已經有了就不再計分
# accept34.sh read <組> <ds> [同時幾個程序]   讀字（答案凍結之前只在背景跑，不開輸出）：清單 = V3/<組>.list.json（或 <組>.read.json）
# accept34.sh pair                          主系統（main35.json）＋ 對照：S2、訓練也沒有語言模型的 E210＋E210n、第二輪的 L2＋E210d；每一個都有自己的驗證器（用同樣的開發資料練）
# accept34.sh base                          部署中的系統（base_run34.sh：整頁不切）
# 預演：REHEARSAL=<工作夾> MAIN=<main35 格式的檔> DEVX=cpu accept34.sh …（不檢查凍結紀錄）
# accept34.sh score                         計分（只有這一步會打開答案）
set -e
cd "$(dirname "$0")"; V=D:/p33/V3; u=/d/p33/V3; P=/d/miniconda3/envs/dev/python.exe; X=/d/p33/venv_xpu/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1 ONEDNN_PRIMITIVE_CACHE_CAPACITY=16384 CUDA_VISIBLE_DEVICES=-1
[ -n "$REHEARSAL" ] && { V=$REHEARSAL; u=$(cygpath -u $V); } || $P -I freeze35.py --check
get() { $P -I -c "import json,sys; print(json.load(open(sys.argv[2],encoding='utf-8'))[sys.argv[1]])" "$1" ${MAIN:-D:/p33/main35.json} | tr -d '\r'; }
case $1 in
read) l=$V/$2.list.json; [ -s $u/$2.read.json ] && l=$V/$2.read.json
  bash sys34.sh split,ocr,turn,tilt,script,lines,ink "$l" $3 $u/$2 ${4:-1}; RT=${RT:-6} bash sys34.sh open,fix,box "$l" $3 $u/$2 1;;
pair) M=$(get 主系統); K=$(get 驗證器); echo "主系統 $M"
  for s in tw intl; do w=$V/$s
    $X -I pair34.py --work $w --ds $s --models $M --verifier $K --dev ${DEVX:-xpu} --out pairs_main.json 2>&1 | grep 組
    $X -I pair34.py --work $w --ds $s --models E210,E210n --verifier D:/p33/nb/ver_EEn.pkl --dev ${DEVX:-xpu} --out pairs_nolm.json 2>&1 | grep 組
    $X -I pair34.py --work $w --ds $s --models L2,E210d --verifier D:/p33/nb/ver_LE.pkl --dev ${DEVX:-xpu} --out pairs_r2.json 2>&1 | grep 組
    [ -s $u/$s/raw_S2.pt ] || $X -I cpuinfer33.py --run S2 --data $w/pages_f.jsonl --out $w/raw_S2.pt --dev ${DEVX:-xpu} --threads 4 --views 4 --vis none --dict 0 2>&1 | grep -v Warn | tail -n 1
    $P -I verify34.py apply --model D:/p33/nb/ver_S2.pkl --work $w --ds $s --pc none --src mix=$w/raw_S2.pt --out $w/pairs_S2.json
  done;;
base) mkdir -p $u/base; for s in tw intl; do $P -I -c "
import json, sys
s, V = sys.argv[1:]; L = json.load(open(f'{V}/{s}.list.json', encoding='utf-8')); json.dump([{**x, 'id': ('b_' if s == 'tw' else '') + x['id']} for x in L], open(f'{V}/base/{s}.list.json', 'w', encoding='utf-8'), ensure_ascii=False)" $s $V; done
  T=${T:-4} bash base_run34.sh $u/base tw=tw intl=intl; cp $u/base/tw.base.json $u/base/intl.base.json $u/;;
score) [ -e $u/final_V3.json ] && { echo "已經計過分 → 不重跑"; exit 1; }
  [ -n "$REHEARSAL" ] || for f in tw.gt.json intl.gt.json; do grep -q "$(sha256sum $u/$f | cut -d' ' -f1)" PROTOCOL10.md || { echo "$f 和凍結時不同 → 停"; exit 1; }; done
  fin() { $P -I final34.py --set "國內=$V/tw.gt.json|$V/tw/pages_f.jsonl|$V/tw/$1$3" --set "國外=$V/intl.gt.json|$V/intl/pages_f.jsonl|$V/intl/$1$4" --out $V/$2; }
  echo "== 主系統"; fin pairs_main.json final_V3.json "|$V/tw.base.json" "|$V/intl.base.json"; for c in nolm r2 S2; do echo "== $c"; fin pairs_$c.json final_V3_$c.json; done;;
esac
