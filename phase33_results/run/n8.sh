#!/bin/bash
# 第三輪前的訓練（task_plan 301–302）。① 等網路 PDF 的老師標籤 → 併成 x/pl_w.jsonl、換標籤頁 extra/swap/web_t.jsonl ② L2w：從 L2s 接著練（＋網路 PDF、長表格、各國數字寫法、折行）③ 在開發資料上評分
# 做過的跳過；/d/p33/HOLD_N8 存在 → 做完手上這一步就停
cd /d/p33; L=/d/p33/logs/n8.log; P=/d/miniconda3/envs/dev/python.exe; x=D:/p33/x; W=D:/p33/extra/swap; H="/d/Workspace/OCR experiment/phase33_results"
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 ONEDNN_PRIMITIVE_CACHE_CAPACITY=16384
say() { echo "$(date '+%F %T') $*" | tee -a $L; }
F="x/webpl/p_00 x/webpl/p_01 x/webpl/p_02 x/webpl/p_03"
if [ ! -s x/pl_w.jsonl ]; then
  for f in $F; do [ -s $f.soft.jsonl ] || { say "缺 $f.soft.jsonl → 停"; exit 1; }; done
  { cat x/pl_s2.jsonl; for f in $F; do grep -v -F -f x/webpl/held.txt $f.soft.jsonl | sed 's/"ds": "[^"]*"/"ds": "pl"/'; done; } > x/pl_w.raw; for f in $F; do grep -v -F -f x/webpl/held.txt $f.strong_f.jsonl; done > x/web_f.raw      # held.txt：讀字測試的 52 頁（與同一份 PDF、同一個網站的頁）不訓練，留著量 A4 上的配對
  ( cd "$H"; $P -I party34.py $x/pl_w.raw $x/pl_w.tmp; $P -I party34.py $x/web_f.raw $x/web_f.jsonl ) >> $L 2>&1; rm -f x/pl_w.raw x/web_f.raw      # 買賣方區塊、品項表的續行接成一個值（party34.py）
  ( cd "$H"; $P -I swap33.py --in $x/web_f.jsonl --n 1 --ds swap --out $W/web_t.jsonl | tail -n 1 ) >> $L 2>&1; mv x/pl_w.tmp x/pl_w.jsonl; say "弱標籤一共 $(wc -l < x/pl_w.jsonl) 份、網路 PDF 換標籤頁 $(wc -l < extra/swap/web_t.jsonl) 份"
fi
[ -e HOLD_N8 ] && { say "有 HOLD_N8 → 停"; exit 0; }
export MORE=$x/pl_w.jsonl,$W/pool_t.jsonl,$W/pubpl_t.jsonl,$W/pubpl2_t.jsonl,$W/web_t.jsonl
if [ ! -s runs/L2w/best.pt ]; then
  say "L2w（從 L2s 接著練 ${N1:-9000} 份；長表格 0.6、數字寫法 0.35、折行 0.35、勾選題 0.15）"
  WRAP=0.35 ROWS=0.6 NUMF=0.35 OPTS=0.15 SW=2800 bash e4.sh L2w L2s ${N1:-9000} --caps form=60,sibr=120,kvp10k=60,wildreceipt=40,vat=20,plr=500,synth_type=250,synth_open=100,swap=2800,pl=3800 >> $L 2>&1
fi
[ -s r2/enc4/L2w.pt ] || bash e_eval5.sh L2w >> $L 2>&1
say "$($P -I pick34.py E210d,L2s,L2w)"
