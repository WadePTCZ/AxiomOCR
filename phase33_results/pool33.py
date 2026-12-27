"""Phase 33（211）：照片池讀好的頁面 → 挑出像單據的 → （推論之後）弱標籤與換標籤的訓練檔。
python -I pool33.py pages --sets cat_tw,pool_tw,cat_intl --out D:/p33/x/pool_use.jsonl
      排除個人紀錄（登記卡、證件、病歷）與網頁截圖；留下：6–150 行、≥ 3 行有數字、≥ 3 個字典標籤（車站看板、街景、售票機大多在這裡或下一步的「≥ 3 組有把握的配對」被擋掉）
python -I pool33.py pl --in <pseudo33 strong 的輸出> --out <同一份，ds 改成 pl>      沒換標籤的那一份（分組、字典隨機拿掉都用 pl）"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
# 不拿來訓練：集中營 / 監獄登記卡、身分證件、病歷這類個人紀錄，以及網頁截圖
NO = re.compile(r"onzentrationslager|Schutzhaft|Haftart|H[aä]ftling|\bRasse\b|Gestapo|Passport No|PASSEPORT|REISEPASS|IDENTITY CARD|Personalausweis|driv(?:er|ing)\W?s? licen[cs]e|Patient(?:en)?name|Diagnos[ei]|https?://\S*wiki|Upload ?Wizard", re.I)
ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["pages", "pl"]); ap.add_argument("--sets", default=""); ap.add_argument("--in", dest="src", default=""); ap.add_argument("--out", required=True)
a = ap.parse_args(_a[1:]); C = Counter()
with open(a.out, "w", encoding="utf-8") as fo:
    if a.cmd == "pl":
        for l in open(a.src, encoding="utf-8"):
            fo.write(json.dumps(dict(json.loads(l), ds="pl"), ensure_ascii=False) + "\n"); C["pl"] += 1
    else:
        from flat33 import flat
        from gaz33 import spans
        for s in a.sets.split(","):
            for l in open(f"D:/p33/x/{s}/pages.jsonl", encoding="utf-8"):
                r = flat(json.loads(l))[0]; t = [x["text"] for x in r["lines"]]; C[s, "全部"] += 1
                if NO.search("\n".join(t)):
                    C[s, "排除（個人紀錄 / 截圖）"] += 1
                elif 6 <= len(t) <= 150 and sum(any(c.isdigit() for c in x) for x in t) >= 3 and sum(len(spans(x)) for x in t) >= 3:
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n"); C[s, "留下"] += 1; C[s, "其中攤平"] += "flat" in r
print(a.out, dict(C))
