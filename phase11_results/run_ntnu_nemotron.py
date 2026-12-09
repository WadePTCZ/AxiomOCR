"""Nemotron 3.5 Parse（transformers 後端，官方 DocumentParser）跑師大 10 張單據，存原始輸出、區塊與 units。
python -I run_ntnu_nemotron.py <model_snapshot_dir> <ntnu_dir> <out_root> [single,double]
units：Table 區塊拆成每個儲存格；其他區塊轉純文字後逐行。"""
import json, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
snap = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(snap))                       # 匯入模型 repo 內附的 nemotron_parse 套件（官方前後處理）
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor, GenerationConfig
from nemotron_parse.inference import DocumentParser, TransformersBackend

src, root = Path(sys.argv[2]), Path(sys.argv[3])
modes = (sys.argv[4] if len(sys.argv) > 4 else "single,double").split(",")

t0 = time.perf_counter()
model = AutoModel.from_pretrained(snap, trust_remote_code=True, dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
processor = AutoProcessor.from_pretrained(snap, trust_remote_code=True, local_files_only=True)
gen = GenerationConfig.from_pretrained(snap, trust_remote_code=True, local_files_only=True)
parser = DocumentParser(backend=TransformersBackend(model, processor, gen))
print(f"load {time.perf_counter() - t0:.1f}s, VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)


sys.path.insert(0, str(Path(__file__).parent))
from units_nemotron import units_of               # 任何含 <table> 的區塊都拆成儲存格（被判成 Chart 的表格也是）


for mode in modes:
    out = root / f"nemotron_{mode}"; out.mkdir(parents=True, exist_ok=True)
    times = {}
    for p in sorted(src.glob("n[0-9][0-9].png")):
        img = Image.open(p).convert("RGB")
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        try:
            doc = parser.parse(img, mode=mode)
        except Exception as e:                      # 例如輸出被截斷（GenerationError）→ 記錄、units 留空
            print(f"{p.stem} {mode}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            doc = {"blocks": [], "error": str(e), "raw_out": getattr(e, "response", {}).get("raw_out", "")}
        dt = time.perf_counter() - t
        times[p.stem] = {"s": round(dt, 2), "peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                         "requests": doc.get("inference", {}).get("requests")}
        u = units_of(doc)
        (out / f"{p.stem}.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        (out / f"{p.stem}.units.json").write_text(json.dumps(u, ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"{p.stem} {mode}: {len(doc['blocks'])} blocks, {len(u)} units, {dt:.1f}s, peak {times[p.stem]['peak_GiB']} GiB", flush=True)
    (out / "_times.json").write_text(json.dumps(times, ensure_ascii=False), encoding="utf-8")
