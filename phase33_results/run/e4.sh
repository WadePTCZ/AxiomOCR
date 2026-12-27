#!/bin/bash
# 小型純編碼器第二階段，用清過的標籤（clean33.py；label_page 補上冒號切點）。e4.sh <新名稱> <從哪個模型> <總份數> [其他參數，蓋過預設]
# 環境變數：MORE = 另外加的訓練檔（逗號分開；老師標的照片池 ds = pl）、SW = 每一輪換標籤頁幾份（預設 1500）。驗證頁（39 ＋ 32 份）也拿來訓練，決定只看 V1；V1 不訓練
cd "/d/Workspace/OCR experiment/phase33_results"; export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 ONEDNN_PRIMITIVE_CACHE_CAPACITY=16384; D=D:/p33; C=$D/clean
M=$(/d/miniconda3/envs/dev/python.exe -I -c "import json; print(json.load(open('D:/p33/runs/$2/cfg.json'))['model'])" | tr -d '\r')
/d/p33/venv_xpu/Scripts/python.exe -I enc34.py train --model $M --init $D/runs/$2 --out $D/runs/$1 --docs $3 --dev xpu --threads 6 --lr 3e-5 --lr_head 2e-4 --eval_every 2000 --save_every 2000 \
  --data $C/aligned_train.jsonl,$C/tw_b1v6.jsonl,$C/tw_b2v6.jsonl,$C/tr_tw_train_e.jsonl,$C/tw_intl_train.jsonl,$C/tr_intl_train_e.jsonl,$C/sibr_aligned_train.jsonl,$C/kvp10k_aligned_train.jsonl,$C/synth_type_train_n.jsonl,$C/synth_open_train_n.jsonl,$C/swap_own_e.jsonl,$C/swap_pub.jsonl,$C/plr.jsonl,$C/swap_plr.jsonl,$C/swap_eu.jsonl,$C/v/x_val_tw_e.jsonl,$C/v/val_intl_val_e.jsonl,$C/v/swap_val_e.jsonl${MORE:+,$MORE} \
  --caps form=30,sibr=60,kvp10k=60,wildreceipt=40,vat=20,swap=${SW:-1500},pl=1400,plr=500,synth_type=100,synth_open=60 --cord 40 --sroie 0 --fatura 15 --tw_rep 2 --inline 0.4 \
  --val V1國內=$D/r2/v1tw/v1_e.jsonl,V1國外=$D/r2/v1intl/v1_e.jsonl --gt $D/V/tw.gt.json,$D/V/intl.gt.json "${@:4}" >> /d/p33/logs/$1.log 2>&1
tail -n 2 /d/p33/logs/$1.log | cut -c1-900
