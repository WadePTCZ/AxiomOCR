#!/bin/bash
# 小型編碼器在開發資料（V1 ＋ V2，161 份；零 VLM 讀字）上的分數。e_eval5.sh <名稱> → r2/enc4/<名稱>.pt、z_<名稱>.pt；V1 的特徵已經有（r2/enc/z_<名稱>.pt）就只跑 V2
cd "/d/Workspace/OCR experiment/phase33_results"; export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 ONEDNN_PRIMITIVE_CACHE_CAPACITY=16384; X=/d/p33/venv_xpu/Scripts/python.exe; P=/d/miniconda3/envs/dev/python.exe; r=D:/p33/r2; n=$1; o=$r/enc4; mkdir -p /d/p33/r2/enc4
A=$r/v1tw/pages_f3f.jsonl,$r/v1intl/pages_f3g.jsonl; B=D:/p33/V2/tw/pages_f.jsonl,D:/p33/V2/intl/pages_f.jsonl
if [ -s /d/p33/r2/enc/z_$n.pt ]; then
  $X -I enc34.py predict --run $n --data $B --out $o/v2_$n.pt --z $o/v2z_$n.pt --views 4 --dev xpu --threads 6 2>&1 | tail -n 1
  $P -I -c "import torch; o='$o'; n='$n'; e='$r/enc'; torch.save(torch.load(f'{e}/z_{n}.pt', weights_only=False) + torch.load(f'{o}/v2z_{n}.pt', weights_only=False), f'{o}/z_{n}.pt'); torch.save({**torch.load(f'{e}/{n}.pt', weights_only=False), **torch.load(f'{o}/v2_{n}.pt', weights_only=False)}, f'{o}/{n}.pt')"
  rm -f /d/p33/r2/enc4/v2z_$n.pt /d/p33/r2/enc4/v2_$n.pt
else $X -I enc34.py predict --run $n --data $A,$B --out $o/$n.pt --z $o/z_$n.pt --views 4 --dev xpu --threads 6 2>&1 | tail -n 1; fi
w=D:/p33/r3/webread/w; [ -s /d/p33/r3/webread/w/z_$n.pt ] || $X -I enc34.py predict --run $n --data $w/pages_f.jsonl --out $w/raw_$n.pt --z $w/z_$n.pt --views 4 --dev xpu --threads 6 2>&1 | tail -n 1      # A4 的 52 頁（pick35.py 平手時看）
$P -I /d/p33/devf1.py -v $o/$n.pt
