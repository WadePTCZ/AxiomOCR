#!/bin/bash
# 316：A4 頁（畫成掃描圖）讀字。a4v.sh <清單 json>；做過的頁會跳過；執行期間不要改 sys34.sh
T=4 bash "/d/Workspace/OCR experiment/phase33_results/sys34.sh" ocr,turn,tilt,script,lines,ink,open,fix,box "$1" intl /d/p33/r3/a4v/w ${2:-1}
