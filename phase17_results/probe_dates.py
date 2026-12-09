"""師大 n01 / n02 / n03 / n07 的日期：GT、管線輸出的日期欄位、頁面上「年 / 月 / 日 / 中華民國」印刷字的位置（手寫日期偵測補框的前置檢查）。"""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parent / "runs" / "NTNU"
for did in ("n01", "n02", "n03", "n07"):
    d = json.loads((R / f"{did}.json").read_text(encoding="utf-8"))
    gts = [g for g in d["values"] if re.search(r"date|日期|period", g["k"]) or re.search(r"\d+年|年\d+月", g["v"])]
    print(f"== {did}  GT 日期：{[(g['k'], g['v'], g.get('flags')) for g in gts]}")
    for pi, pg in enumerate(d["pages"]):
        print(f"  p{pi} {pg['width']}x{pg['height']}")
        for f in pg["fields"]:
            v = f["values"].get("E4") or ""
            if f["type"] == "date" or re.search(r"年|月|日|中華民國|民國", v + (f.get("e1") or "")):
                print(f"    field {f['key']:<14} {f['type']:<5} roi={f['roi']} E4={v!r} e1={f.get('e1')!r}")
        for ln in pg["lines"]:
            if re.search(r"年|月|日|中華|民國", ln["text"]):
                print(f"    line  {ln['box']} {ln['text']!r} {ln['score']}")
