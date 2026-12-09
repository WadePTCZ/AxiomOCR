"""看一張 WildReceipt 收據裡價格欄位的型別與讀值（找「12,00 1」→「12,001」的來源）。python probe_wild.py <project_dir> <image>"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
P = Path(sys.argv[1]); sys.path.insert(0, str(P / "webapp"))
from runner import Pipeline, load_document   # noqa: E402

res, _ = Pipeline().process_page(load_document(Path(sys.argv[2]))[0], False, lambda m: None)
for f in res["fields"]:
    v = f["values"].get("E4") or ""
    if ",0" in v or ",9" in v or ",5" in v or ",4" in v:
        print(f["key"], f["type"], f["group"], repr(f.get("e1")), "→", repr(v), "| T0 raw:", repr((f.get("tracks") or [{}])[0].get("raw")))
