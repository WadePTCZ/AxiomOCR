#!/bin/bash
# 316：每個編碼器在 A4 頁（a4v，給驗證器練）上的機率。a4v_pred.sh <xpu|cpu> <名稱…>；比 pages_f.jsonl 舊的重做
cd "/d/Workspace/OCR experiment/phase33_results"; export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 ONEDNN_PRIMITIVE_CACHE_CAPACITY=16384; d=$1; shift; w=D:/p33/r3/a4v/w; X=/d/p33/venv_xpu/Scripts/python.exe; [ $d = cpu ] && X=/d/miniconda3/envs/dev/python.exe
for n in "$@"; do [ /d/p33/r3/a4v/w/z_$n.pt -nt /d/p33/r3/a4v/w/pages_f.jsonl ] || $X -I enc34.py predict --run $n --data $w/pages_f.jsonl --out $w/raw_$n.pt --z $w/z_$n.pt --views 4 --dev $d --threads ${T:-6} 2>&1 | grep -v -i warn | tail -n 1; done
