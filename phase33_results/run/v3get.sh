#!/bin/bash
# 第三輪：系統凍結之後才跑。下載候選（每個程序 3 條連線，同時 2 個程序）→ 第 1 頁轉成圖 → 「其他」組重排
[ -s /d/p33/V3/freeze.json ] || { echo "還沒凍結 → 停"; exit 1; }
P=/d/miniconda3/envs/dev/python.exe; export PYTHONIOENCODING=utf-8
one() { $P -I /d/p33/web_sget.py $1 v3 2>&1 | tail -n 1; $P -I /d/p33/v3.py render $1 2>&1 | tail -n 1; }; export -f one; export P
printf '%s\n' cmn_Hani eng_Latn deu_Latn fra_Latn ita_Latn spa_Latn por_Latn nld_Latn pol_Latn ces_Latn jpn_Jpan hun_Latn tur_Latn ron_Latn swe_Latn dan_Latn fin_Latn kor_Hang | xargs -P 2 -I{} bash -c 'one {}'
$P -I /d/p33/v3.py other; echo "V3 下載完成 $(date +%T)"
