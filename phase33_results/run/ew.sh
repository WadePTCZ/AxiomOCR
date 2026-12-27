#!/bin/bash
# 328：E210w = E210d 用和 L2w 相同的配方接著練（網路 PDF 的弱標籤、長表格、各國數字寫法、折行、勾選題；多了第二批網路 PDF）。ew.sh <名稱> <份數>（建立 runs/<名稱>/STOP 可停，同一個指令再跑 = 接續）
cd /d/p33; x=D:/p33/x; W=D:/p33/extra/swap; export MORE=$x/pl_w.jsonl,$W/pool_t.jsonl,$W/pubpl_t.jsonl,$W/pubpl2_t.jsonl,$W/web_t.jsonl; for f in $x/pl_w2.jsonl $W/web2_t.jsonl; do [ -s "$(cygpath -u $f)" ] && MORE=$MORE,$f; done
WRAP=0.35 ROWS=0.6 NUMF=0.35 OPTS=0.15 SW=2800 bash e4.sh $1 E210d $2 --caps form=60,sibr=120,kvp10k=60,wildreceipt=40,vat=20,plr=500,synth_type=250,synth_open=100,swap=2800,pl=3800
