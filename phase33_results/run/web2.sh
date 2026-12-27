#!/bin/bash
# 315：第二批網路 PDF 裡「沒有給驗證器」的頁 → 老師標（晶片；每檔 300 頁，讀完一檔程序結束、記憶體還回去）→ 清理（party34）→ x/pl_w2.jsonl、換標籤頁 extra/swap/web2_t.jsonl（給 mmBERT、2.1B 練）
cd "/d/Workspace/OCR experiment/phase33_results"; P=/d/miniconda3/envs/dev/python.exe; x=D:/p33/x; export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8; u=/d/p33/x/webpl2
[ -s /d/p33/x/pl_w2.jsonl ] && { echo "做過了"; exit 0; }
ls $u/t_[0-9][0-9].jsonl > /dev/null 2>&1 || $P -I - <<'PY'
import glob, json, os, sys
sys.path.insert(0, "D:/p33")
import hashlib
from pathlib import Path
from web_cand_dom import dom
URL = {hashlib.sha1(r["id"].encode()).hexdigest()[:12]: r["url"] for f in Path("D:/p33/web").glob("url*/*.jsonl") for r in map(json.loads, open(f, encoding="utf-8"))}
V = {x["id"] for x in json.load(open("D:/p33/r3/a4v/list.json", encoding="utf-8"))}; D = {dom(URL[i.split("_")[3]]) for i in V}; k = 0; A = {"": [], ".norm": []}      # 給驗證器的頁與同一個網站的頁都不訓練
for suf in A:
    for f in sorted(glob.glob(f"D:/p33/x/webpl2/p_[0-9][0-9]{suf}.jsonl")):
        for l in open(f, encoding="utf-8"):
            if dom(URL[json.loads(l)["id"].split("_")[3]]) in D: k += 1
            else: A[suf].append(l)
assert len(A[""]) == len(A[".norm"]); [open(f"D:/p33/x/webpl2/t_{j // 300:02d}{suf}.jsonl", "w", encoding="utf-8").writelines(L[j:j + 300]) for suf, L in A.items() for j in range(0, len(L), 300)]
print("訓練用", len(A[""]), "頁、留給驗證器或同網站", k // 2)
PY
F=$(ls $u/t_[0-9][0-9].jsonl | xargs -n1 cygpath -m); bash /d/p33/next1.sh $F || exit 1
for f in $F; do [ -s ${f%.jsonl}.soft.jsonl ] || { echo "老師沒標完 $f"; exit 1; }; done
for f in $F; do sed 's/"ds": "[^"]*"/"ds": "pl"/' ${f%.jsonl}.soft.jsonl; done > /d/p33/x/pl_w2.raw; for f in $F; do cat ${f%.jsonl}.strong_f.jsonl; done > /d/p33/x/web2_f.raw
$P -I party34.py $x/pl_w2.raw $x/pl_w2.tmp; $P -I party34.py $x/web2_f.raw $x/web2_f.jsonl; $P -I swap33.py --in $x/web2_f.jsonl --n 1 --ds swap --out D:/p33/extra/swap/web2_t.jsonl | tail -n 1; rm -f /d/p33/x/pl_w2.raw /d/p33/x/web2_f.raw; mv /d/p33/x/pl_w2.tmp /d/p33/x/pl_w2.jsonl; echo "第二批 $(wc -l < /d/p33/x/pl_w2.jsonl) 份、換標籤頁 $(wc -l < /d/p33/extra/swap/web2_t.jsonl) 份"
