#!/usr/bin/env bash
# [Phase 44] Ubuntu／Linux：關閉網頁，釋放記憶體與顯示卡（用別的埠啟動的：PORT=8010 ./stop.sh）
cd "$(dirname "$(readlink -f "$0")")/webapp" && .venv/bin/python ctl.py stop
