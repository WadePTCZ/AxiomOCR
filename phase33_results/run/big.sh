#!/bin/bash
# 299：EuroBERT-2.1B（純編碼器；只訓練 LoRA 與頭）。big.sh test <份數> = 測速度與記憶體；big.sh train <名稱> <份數> = 訓練（建立 runs/<名稱>/STOP 可停，同一個指令再跑 = 接續）
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 ONEDNN_PRIMITIVE_CACHE_CAPACITY=16384 HEADS=E210d; cd /d/p33; x=D:/p33/x; W=D:/p33/extra/swap
if [ "$1" = test ]; then timeout 1500 /d/p33/venv_xpu/Scripts/python.exe -u -I enc34_test.py D:/p33/models/EuroBERT-2.1B xpu float16 $2 2>&1 | grep -v Warn; exit; fi
export MORE=$x/pl_w.jsonl,$W/pool_t.jsonl,$W/pubpl_t.jsonl,$W/pubpl2_t.jsonl,$W/web_t.jsonl; for f in $x/pl_w2.jsonl $W/web2_t.jsonl; do [ -s "$(cygpath -u $f)" ] && MORE=$MORE,$f; done      # 和 mmBERT 相同的資料
WRAP=0.35 ROWS=0.6 NUMF=0.35 OPTS=0.15 bash e5.sh $2 EuroBERT-2.1B $3 --amp float16 --lr 2e-4 --lr_head 6e-4 --eval_every 2500 --save_every 800 --caps form=100,sibr=150,kvp10k=150,wildreceipt=80,vat=20,swap=2800,pl=3800,plr=600,synth_tw=100,synth_fmt=100,synth_intl=100,synth_type=250,synth_open=120 --cord 60 --fatura 30 --wild 100
