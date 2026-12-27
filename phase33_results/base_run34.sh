#!/bin/bash
# Phase 33（312）：base_run.sh 的第三輪版本：讀字用 ocr34.py（整頁不切；A4 有兩個表格時部署的切法會漏掉其他塊 → 給它整頁，不讓對照組吃虧）。其他都一樣。
# 對照組 = 目前部署的系統（PP-OCRv6 預設偵測門檻 ＋ 規則 ＋ 連結器 NEW）在同一批影像上跑一次。
# 用法：base_run34.sh <工作夾> <組=ds …>   （<工作夾>/<組>.list.json 和 accept_run.sh 用同一份）→ <工作夾>/<組>.base.json（final33.py --set 的第四欄）
set -e
cd "$(dirname "$0")"
w=$1; shift; wd=$(cygpath -m "$w"); P=/d/miniconda3/envs/dev/python.exe; export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
for s in "$@"; do
  g=${s%%=*}; ds=${s#*=}; b=$wd/$g.base; mkdir -p "$w/$g.base"
  n=$($P -c "import json,sys; print((len(json.load(open(sys.argv[1],encoding='utf-8')))+11)//12)" "$wd/$g.list.json"); n=${n%$'\r'}
  for k in $(seq 0 $((n - 1))); do KV_NEURAL=0 OCR_DEVICE=cpu OV_THREADS=${T:-8} $P -I ocr34.py --list "$wd/$g.list.json" --out "$b/ocr" --shard $k/$n > "$w/$g.base/ocr-$k.log" 2>&1; done     # 部署的設定：不改偵測門檻
  $P -c "
import json,sys
sys.path.insert(0,'.'); sys.path.insert(0,'../webapp'); lst,b,ds=sys.argv[1:]; sys.argv=['x']
from page33 import region
with open(b+'/pages.jsonl','w',encoding='utf-8') as fo:                # OCR 原始的行（不接標籤、不修字）
    for it in json.load(open(lst,encoding='utf-8')):
        o=json.load(open(f\"{b}/ocr/{it['id']}.json\",encoding='utf-8'))['pages']; k=max(range(len(o)),key=lambda i:o[i]['width']*o[i]['height']); g=o[k]
        fo.write(json.dumps({'ds':ds,'id':it['id'],'doc':it['id'],'page':k,'image':it['image'],'crop':region(it['image'],len(o),k) if len(o)>1 else None,'W':g['width'],'H':g['height'],'lines':[{'text':l['text'],'box':l['box']} for l in g['lines'] if (l.get('text') or '').strip()]},ensure_ascii=False)+chr(10))" "$wd/$g.list.json" "$b" "$ds"
  $P -I base33.py --data "$b/pages.jsonl" --tag "V_$g" 2>&1 | tail -n 1
  $P -c "
import json,sys
b,g=sys.argv[1:]; P=json.load(open(f'D:/p33/pred/DEPLOY_V_{g}.json',encoding='utf-8')); o={}
for l in open(b+'/pages.jsonl',encoding='utf-8'):
    r=json.loads(l); d=r['doc'].split('_',1)[1] if r['ds']=='tw' else r['doc']; o[d]={'pairs':[{'key':p['key'],'value':p['value']} for p in P.get(r['ds']+'|'+r['doc'],[])],'lines':[{'text':x['text'],'box':x['box']} for x in r['lines']]}
json.dump(o,open(b+'.json','w',encoding='utf-8'),ensure_ascii=False); print(g,len(o),'份',sum(len(x['pairs']) for x in o.values()),'組')" "$b" "$g"
done
