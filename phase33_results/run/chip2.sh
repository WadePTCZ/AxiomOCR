#!/bin/bash
# 晶片的下一段（L2w 練完、評分完之後；一次一個晶片工作）：① 老師讀給驗證器的 A4 頁 ② 參考答案 ③ 三個編碼器在 A4 頁上的機率 ④ 老師標第二批的其他頁 ⑤ E210w（E210d 接著練） ⑥ mmBERT 測試、訓練
cd "/d/Workspace/OCR experiment/phase33_results"; P=/d/miniconda3/envs/dev/python.exe; X=/d/p33/venv_xpu/Scripts/python.exe; V=D:/p33/r3/a4v; v=/d/p33/r3/a4v; export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 ONEDNN_PRIMITIVE_CACHE_CAPACITY=16384
say() { echo "$(date '+%T') $*"; }; hold() { [ -e /d/p33/HOLD_C2 ] && { say "有 HOLD_C2 → 停"; exit 0; }; true; }
until grep -q "畫好" /d/p33/logs/a4v_more.out; do sleep 10; done
[ -s $v/text.raw.pt ] || { say "老師讀 A4 頁 $(wc -l < $v/text.jsonl)"; $X -I cpuinfer33.py --run D:/p33/runs/S2 --data $V/text.norm.jsonl --out $V/text.raw.pt --dev xpu --threads 5 --views 1 --vis none --dict 0 > /d/p33/logs/teach_a4v.log 2>&1; }
$P -I a4set34.py ref $V --raw $V/text.jsonl=$V/text.raw.pt $(for k in 0 1 2 3; do echo D:/p33/x/webpl/p_0$k.jsonl=D:/p33/x/webpl/p_0$k.raw.pt; done); hold
if ! grep -q "讀完" /d/p33/logs/a4v_more.out; then say "先標第二批"; bash /d/p33/web2.sh 2>&1 | tail -n 3; fi; hold
until grep -q "讀完" /d/p33/logs/a4v_more.out; do sleep 10; done
say "A4 頁的機率"; bash /d/p33/a4v_pred.sh xpu L2s E210d L2w; hold
bash /d/p33/web2.sh 2>&1 | tail -n 3; hold
say "E210w 訓練 9000 份"; bash /d/p33/ew.sh E210w 9000; [ -s /d/p33/runs/E210w/best.pt ] && { bash /d/p33/e_eval5.sh E210w; bash /d/p33/a4v_pred.sh xpu E210w; }; hold
say "mmBERT 測試"; q=$(bash /d/p33/mm.sh test 40); echo "$q"; case "$q" in *可以*) ;; *) say "mmBERT 不能用"; exit 1;; esac; hold
say "MB 訓練 ${N:-22000} 份"; bash /d/p33/mm.sh train MB ${N:-22000}; [ -s /d/p33/runs/MB/best.pt ] && { bash /d/p33/e_eval5.sh MB; bash /d/p33/a4v_pred.sh xpu MB; }; say "chip2 完成"
