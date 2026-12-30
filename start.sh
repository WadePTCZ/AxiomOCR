#!/usr/bin/env bash
# [Phase 44] Ubuntu／Linux：在背景啟動網頁（關掉終端機也會繼續跑）。給區網的人用：HOST=0.0.0.0 ./start.sh（網頁沒有登入機制，只在可信任的網路開放）；換埠：PORT=8010 ./start.sh
cd "$(dirname "$(readlink -f "$0")")/webapp" || exit 1
if .venv/bin/python ctl.py running; then .venv/bin/python ctl.py status; exit 0; fi
nohup .venv/bin/python app.py > server.log 2> server.err.log < /dev/null &
.venv/bin/python ctl.py wait
