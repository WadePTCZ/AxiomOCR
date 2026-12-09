"""印出指定欄位的 ROI 與值。python show_rois.py <run_dir> <doc> <key> [key...]"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
pages = json.loads((Path(sys.argv[1]) / f"{sys.argv[2]}.json").read_text(encoding="utf-8"))
for res in pages:
    for f in res["fields"]:
        if f["key"] in sys.argv[3:]:
            print(f["key"], f["group"], f["roi"], repr(f["values"].get("E4")), repr(f.get("e1")))
