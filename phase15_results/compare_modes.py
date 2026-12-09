"""比較 KIE_MODE（rules / hybrid / ranker）在各資料集、各欄位的正確數：python compare_modes.py <phase15_results>"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
d = Path(sys.argv[1])
modes = [m for m in ("rules", "hybrid", "ranker", "best") if (d / f"foreign_{m}.json").exists()]
R = {m: json.loads((d / f"foreign_{m}.json").read_text(encoding="utf-8")) for m in modes}
for ds in R["rules"]:
    print("==", ds)
    for slot, s in R["rules"][ds]["by_slot"].items():
        cells = "  ".join(f"{m} {R[m][ds]['by_slot'].get(slot, {}).get('exact', 0):>3}/{s['n']}" for m in modes)
        print(f"   {slot:<13} {cells}")
