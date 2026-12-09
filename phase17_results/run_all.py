"""Phase 17 全資料集實驗：GPU 版 PaddleOCR（py312gpu）＋ 決策模型 worker（decider_worker.py），每份文件跑一次 E1–E5。
同一次執行同時得到 E4K（E4 ＋ 知識層）與 E5K（現行：E4 → 決策模型 → 知識層）→ 成對比較不受 OCR 隨機性影響。
python run_all.py <out_dir> <資料集,…> [每個資料集上限]
存 <out>/<資料集>/<doc>.json = {"image", "slots", "values", "cluster", "pages": [res…], "sec", "n_forward"}；已存在就跳過（可續跑）。"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from datasets17 import SETS                     # noqa: E402  （也把 webapp 加進 sys.path）
from runner import Pipeline, load_document      # noqa: E402

out, names = Path(sys.argv[1]), sys.argv[2].split(",")
limit = int(sys.argv[3]) if len(sys.argv) > 3 else None
use_dec = os.environ.get("USE_DEC", "1") == "1"
pipe = Pipeline()
for name in names:
    od = out / name
    od.mkdir(parents=True, exist_ok=True)
    n, ts, t_ds = 0, [], time.time()
    for did, img, slots, vals, cl in SETS[name]():
        if limit and n >= limit:
            break
        n += 1
        p = od / f"{did}.json"
        if p.exists():
            continue
        t = time.perf_counter()
        n0 = pipe.decider.n_calls if pipe.decider is not None else 0
        try:
            pages = [pipe.process_page(pg, use_dec, lambda m: None)[0] for pg in load_document(Path(img))]
        except Exception as e:                    # noqa: BLE001  單張失敗不中斷整批（記下來，評分時算全錯）
            print(f"  ✗ {name}/{did}: {type(e).__name__}: {e}", flush=True)
            pages = []
        sec = round(time.perf_counter() - t, 2)
        nf = (pipe.decider.n_calls if pipe.decider is not None else 0) - n0
        ts.append(sec)
        p.write_text(json.dumps({"image": img, "slots": slots, "values": vals, "cluster": cl, "pages": pages, "sec": sec,
                                 "n_forward": nf}, ensure_ascii=False), encoding="utf-8")
        if len(ts) % 25 == 1:
            print(f"  {name} {n}: {did} {sec} s（決策模型前向 {nf} 次）", flush=True)
    print(f"== {name}: {n} 份（本次新跑 {len(ts)}），平均 {sum(ts) / max(1, len(ts)):.1f} s / 份，共 {(time.time() - t_ds) / 60:.1f} 分", flush=True)
