"""E4K 與 E5K 值不同的欄位（看決策模型改了什麼、知識層有沒有再改）：python diff_e4_e5.py <runs/資料集> [上限]"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
d = Path(sys.argv[1]); lim = int(sys.argv[2]) if len(sys.argv) > 2 else 60
n = 0
for p in sorted(d.glob("*.json")):
    if p.name.endswith(".e5p.json"):
        continue
    doc = json.loads(p.read_text(encoding="utf-8"))
    for pi, pg in enumerate(doc["pages"]):
        for f in pg["fields"]:
            a, b = f["values"].get("E4"), f["values"].get("E5")
            if a == b:
                continue
            n += 1
            if n > lim:
                continue
            dec = f.get("decider") or {}
            ki = f.get("kb_info") or {}
            fl = f.get("flags") or {}
            dd = (f"choice {dec.get('options')} p={[round(x, 2) for x in dec.get('probs', [])]}" if dec.get("kind") == "choice"
                  else (f"verify {dec.get('value')} p_yes={dec.get('p_yes', 0):.2f}" if dec else "-"))
            print(f"{p.stem} p{pi} [{f['key']}|{f['type']}|{f['group']}] E4={a!r} E5={b!r}\n"
                  f"    kb E4={ (ki.get('E4') or {}).get('rule')} E5={(ki.get('E5') or {}).get('rule')}  "
                  f"flags4={ {k: v for k, v in (fl.get('E4') or {}).items() if v not in (None, False)} }  "
                  f"flags5={ {k: v for k, v in (fl.get('E5') or {}).items() if v not in (None, False)} }\n"
                  f"    e1={f.get('e1')!r}  ev={[c for c, _, _ in f.get('ev', [])[:4]]}  dec={dd}")
print(f"共 {n} 個欄位 E4 ≠ E5")
