"""Phase 21 ②：用補了 key 候選字（alts）的快取跑 phase19 eval_kv.py 的 ocr 模式 —— 驗證 CTC 讀錯容錯在其他資料集不會誤改。
phase19 的 eval_kv.py 建行時只留 box / text，這裡改成連 alts 一起傳給 kv_link，快取資料夾換成 add_alts.py 的輸出。
python -I eval_kv_alts.py <資料集 VAT> <補了 alts 的快取資料夾>   （KEY_FUZZY=0 → 對照組）
不寫回 phase19_results/eval_kv_ocr.json；結果印出來並存成 eval_kv_alts_<資料集>_<on|off>.json。"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "phase19_results" / "eval_kv.py"
ds, alts_dir = sys.argv[1], Path(sys.argv[2])
code = SRC.read_text(encoding="utf-8")
for a, b in [('cache = RUNS / ds / f"{did}.json"', 'cache = ALTS / f"{did}.json"'),
             ('lines = [{"box": [v / s for v in ln["box"]], "text": ln["text"] or ""} for ln in pg["lines"] if ln.get("box")]',
              'lines = [{"box": [v / s for v in ln["box"]], "text": ln["text"] or "", **({"alts": ln["alts"]} if ln.get("alts") else {})}'
              ' for ln in pg["lines"] if ln.get("box")]'),
             ('out = Path(__file__).with_name(f"eval_kv_{MODE}.json")',
              'out = ALTS_OUT')]:
    assert code.count(a) == 1, a
    code = code.replace(a, b)
code = code.replace("old = json.loads(out.read_text(encoding=\"utf-8\")) if out.exists() else {}", "old = {}")
tag = "off" if os.environ.get("KEY_FUZZY", "1") == "0" else "on"
g = {"__file__": str(SRC), "__name__": "__main__", "ALTS": alts_dir, "ALTS_OUT": HERE / f"eval_kv_alts_{ds}_{tag}.json"}
sys.argv = ["eval_kv.py", "ocr", ds]
exec(compile(code, str(SRC), "exec"), g)
