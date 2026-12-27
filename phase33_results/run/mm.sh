#!/bin/bash
# 318：mmBERT-base（MIT；純遮字雙向編碼器，1,800 多種語言，不看影像、不生成文字），新骨幹一次練完。mm.sh test | mm.sh train <名稱> <份數>（建立 runs/<名稱>/STOP 可停，同一個指令再跑 = 接續）
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 ONEDNN_PRIMITIVE_CACHE_CAPACITY=16384; cd /d/p33; x=D:/p33/x; W=D:/p33/extra/swap
if [ "$1" = test ]; then timeout 600 /d/p33/venv_xpu/Scripts/python.exe -u -I enc34_test.py D:/p33/models/mmBERT-base xpu "" ${2:-40} 2>&1 | grep -v -i warn | tail -n 5; exit; fi
export MORE=$x/pl_w.jsonl,$W/pool_t.jsonl,$W/pubpl_t.jsonl,$W/pubpl2_t.jsonl,$W/web_t.jsonl; for f in $x/pl_w2.jsonl $W/web2_t.jsonl; do [ -s "$(cygpath -u $f)" ] && MORE=$MORE,$f; done      # 第二批網路 PDF（web2.sh）
WRAP=0.35 ROWS=0.6 NUMF=0.35 OPTS=0.15 bash e5.sh $2 mmBERT-base $3 --save_every 2000 --caps form=100,sibr=200,kvp10k=200,wildreceipt=100,vat=20,swap=3000,pl=4200,plr=700,synth_tw=150,synth_fmt=150,synth_intl=150,synth_type=300,synth_open=150 --cord 100 --fatura 40
