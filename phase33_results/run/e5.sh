#!/bin/bash
# 小型純編碼器一次練完（清過的標籤；自己標註方式的頁面約六成）。e5.sh <名稱> <骨幹> <總份數> [其他參數]；MORE = 另外加的訓練檔（老師標的照片池）。驗證頁（39 ＋ 32 份）也拿來訓練，決定只看 V1；V1 不訓練
cd "/d/Workspace/OCR experiment/phase33_results"; export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 ONEDNN_PRIMITIVE_CACHE_CAPACITY=16384; D=D:/p33; C=$D/clean
/d/p33/venv_xpu/Scripts/python.exe -I enc34.py train --model $D/models/$2 --out $D/runs/$1 --docs $3 --dev xpu --threads 6 --eval_every 3000 \
  --data $C/aligned_train.jsonl,$C/tw_b1v6.jsonl,$C/tw_b2v6.jsonl,$C/tr_tw_train_e.jsonl,$C/tw_intl_train.jsonl,$C/tr_intl_train_e.jsonl,$C/sibr_aligned_train.jsonl,$C/kvp10k_aligned_train.jsonl,$C/synth_tw_train.jsonl,$C/synth_fmt_train_n.jsonl,$C/synth_intl_train_n.jsonl,$C/synth_type_train_n.jsonl,$C/synth_open_train_n.jsonl,$C/swap_own_e.jsonl,$C/swap_pub.jsonl,$C/plr.jsonl,$C/swap_plr.jsonl,$C/swap_eu.jsonl,$C/v/x_val_tw_e.jsonl,$C/v/val_intl_val_e.jsonl,$C/v/swap_val_e.jsonl${MORE:+,$MORE} \
  --caps form=150,sibr=400,kvp10k=400,wildreceipt=150,vat=25,swap=2200,pl=1400,plr=800,synth_tw=200,synth_fmt=200,synth_intl=200,synth_type=400,synth_open=200 --cord 150 --sroie 0 --fatura 60 --tw_rep 3 --inline 0.4 \
  --val V1國內=$D/r2/v1tw/v1_e.jsonl,V1國外=$D/r2/v1intl/v1_e.jsonl --gt $D/V/tw.gt.json,$D/V/intl.gt.json "${@:4}" >> /d/p33/logs/$1.log 2>&1
tail -n 2 /d/p33/logs/$1.log | cut -c1-900
