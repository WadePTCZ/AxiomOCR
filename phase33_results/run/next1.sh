#!/bin/bash
# 下一輪（288、289）第一步：老師標「第三批公開頁」與「網路 PDF」（每檔 ≤ 500 頁，一次一個晶片工作）→ 有把握的當硬標籤，其他補軟標籤。
# 做過的跳過；/d/p33/HOLD_NEXT 存在 → 做完手上這一檔就停。next1.sh <檔案…>（D:/p33/x/pubpl3/p_00.jsonl …；檔名旁邊放 raw / strong / soft）
# 前提：第二輪已經計分（老師那支會佔用晶片）
[ -e /d/p33/V2/final_V2.json ] || { echo "第二輪還沒計分 → 不跑"; exit 1; }
cd "/d/Workspace/OCR experiment/phase33_results"; P=/d/miniconda3/envs/dev/python.exe; X=/d/p33/venv_xpu/Scripts/python.exe; L=/d/p33/logs/next1.log
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 ONEDNN_PRIMITIVE_CACHE_CAPACITY=16384
for f in "$@"; do b=${f%.jsonl}; u=$(cygpath -u $b); d=$f; [ -s $u.norm.jsonl ] && d=$b.norm.jsonl      # 老師看數字寫法換過的版本（webnorm.py）；標籤套回原文
  [ -e /d/p33/HOLD_NEXT ] && { echo "$(date +%T) 有 HOLD_NEXT → 停"; exit 0; }
  [ -s $u.raw.pt ] || { echo "$(date +%T) 老師標 $f（$(wc -l < $u.jsonl) 頁）" | tee -a $L; $X -I cpuinfer33.py --run D:/p33/runs/S2 --data $d --out $b.raw.pt --dev xpu --threads 5 --views 1 --vis none --dict 0 > /d/p33/logs/teach_$(basename $b).log 2>&1; }
  [ -s $u.soft.jsonl ] || { $P -I pseudo33.py strong --lines $f --raw $b.raw.pt --out $b.strong.jsonl --pl 0.95 --pr 0.95 | tail -n 1
    case $f in *pubpl*) $P -I /d/p33/pubpl.py filter --in $b.strong.jsonl --out $b.strong_f.jsonl | head -n 1;; *) cp $u.strong.jsonl $u.strong_f.jsonl;; esac
    $P -I enc34.py soft --strong $b.strong.jsonl --filtered $b.strong_f.jsonl --raw $b.raw.pt --out $b.soft.jsonl 2>&1 | grep -v -i warn; } | tee -a $L
done
echo "$(date +%T) next1 完成" | tee -a $L
