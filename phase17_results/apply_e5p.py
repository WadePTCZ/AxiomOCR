"""離線套用 E5p（知識層優先的決策模型，webapp/decider_kb.py）到 run_all.py 的結果。
python apply_e5p.py <runs_dir> <資料集,…> [每個資料集上限]
決策模型用 decider_client（連到 decider_worker，port 8002；沒在跑就啟動）→ 不需要 PaddleOCR，可與 run_all 同時跑。
每份文件存 <doc>.e5p.json = {"pages": [{欄位 id: {"value", "canon"}}…], "log": [每個問過決策模型的欄位]}；已存在就跳過。"""
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "webapp"))
from runner import load_document                  # noqa: E402
from decider_client import DeciderClient          # noqa: E402
from decider_kb import decide_after_kb            # noqa: E402

runs, names = Path(sys.argv[1]), sys.argv[2].split(",")
limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
dec = DeciderClient()
dec.load(print)
for name in names:
    n, t0, n_ch, n_ask = 0, time.time(), 0, 0
    for p in sorted((runs / name).glob("*.json")):
        if p.name.endswith(".e5p.json"):
            continue
        if limit and n >= limit:
            break
        n += 1
        op = p.with_name(p.stem + ".e5p.json")
        if op.exists():
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        pages_out, log = [], []
        imgs = load_document(Path(doc["image"])) if doc["pages"] else []
        for img, res in zip(imgs, doc["pages"]):
            r = copy.deepcopy(res)
            lg = decide_after_kb(r, img, dec, base="E4", out="E5p")
            pages_out.append({str(f["id"]): {"value": f["values"]["E5p"], "canon": f["canon"]["E5p"]}
                              for f in r["fields"] if f["values"].get("E5p") != f["values"].get("E4")})
            log.append(lg)
        n_ch += sum(len(x) for x in pages_out); n_ask += sum(len(x) for x in log)
        op.write_text(json.dumps({"pages": pages_out, "log": log}, ensure_ascii=False), encoding="utf-8")
    print(f"== {name}: {n} 份；問決策模型 {n_ask} 個欄位、改了 {n_ch} 個；{(time.time() - t0) / 60:.1f} 分", flush=True)
