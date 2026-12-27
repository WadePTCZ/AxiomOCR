#!/bin/bash
# Phase 33（253）：第三讀者的伺服器（Qwen3.6-35B-A3B，Q2 量化 12.3 GB，llama.cpp，只聽 127.0.0.1、只用 CPU）。serve35.sh [埠]；輸出請導到檔案；停掉 = 結束這個工作
# --no-repack：重排過的權重會另外佔 20 GB 的記憶體額度 → 直接用檔案對應；-t 6：生成受記憶體頻寬限制，再多執行緒也不會快
cd /d/p33/llamacpp/bin; export CUDA_VISIBLE_DEVICES=-1; M=/d/p33/models/Qwen3.6-35B-A3B-GGUF
exec ./llama-server.exe -m $M/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf --mmproj $M/mmproj-F16.gguf --host 127.0.0.1 --port ${1:-8091} -c 16384 -np 1 --reasoning off --jinja \
  --device none -ngl 0 --no-mmproj-offload -t 6 -tb 14 -ub 1024 -b 2048 --no-repack --cache-ram 0
