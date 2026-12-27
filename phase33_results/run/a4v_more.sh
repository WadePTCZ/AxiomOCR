#!/bin/bash
# 316：第二批網路 PDF 抽完 → 其他 8 種語言各抽 22 頁畫成掃描圖 → 接著第一段之後讀字。步驟都可以重跑
cd "/d/Workspace/OCR experiment/phase33_results"; P=/d/miniconda3/envs/dev/python.exe; V=D:/p33/r3/a4v; export PYTHONIOENCODING=utf-8
until grep -q "抽頁完成" /d/p33/logs/web_new.out; do sleep 15; done
$P -I /d/p33/web_join2.py 2000 eng_Latn,deu_Latn,fra_Latn,ita_Latn,spa_Latn,por_Latn,nld_Latn,pol_Latn,ces_Latn,jpn_Jpan
$P -I a4set34.py draw $V --pages $(ls /d/p33/x/webpl2/p_[0-9][0-9].jsonl | xargs -n1 cygpath -m | paste -sd,) --n 22 --langs fra_Latn,ita_Latn,spa_Latn,por_Latn,nld_Latn,pol_Latn,ces_Latn,jpn_Jpan
$P -I a4set34.py text $V --pages $(ls /d/p33/web/page3/*.jsonl | xargs -n1 cygpath -m | paste -sd,) --skip D:/p33/x/webpl/p_00.jsonl,D:/p33/x/webpl/p_01.jsonl,D:/p33/x/webpl/p_02.jsonl,D:/p33/x/webpl/p_03.jsonl
echo "畫好 $(date +%T)"
until grep -q "^完成 ocr" /d/p33/logs/a4v_1.out; do sleep 10; done
bash /d/p33/a4v.sh $V/list.json 1; echo "讀完 $(date +%T)"
