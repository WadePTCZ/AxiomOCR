"""Phase 20 / 118: latency and memory of the fine-tuned LiLT seller-line model (finetuned/) in a fresh process, batch 1, the same
50 pages as lilt_seller.py's GPU numbers (random.Random(0) sample of the eval docs that have candidates); only those 50 pages
are loaded, so the process memory is model + runtime, not the eval set.
  python -I lilt_bench.py cpu  -> GPU hidden (CUDA_VISIBLE_DEVICES=-1 before torch is imported); LiLT fp32 with default / 4 threads,
                                  RSS, and GBDT v1 on the same pages -> speed.cpu, memory_cpu_inference in lilt_seller.json
  python -I lilt_bench.py gpu  -> LiLT fp32 on the GPU: latency, VRAM (weights / peak) -> speed.gpu_fresh_process"""
import os
import sys
MODE = sys.argv[1] if len(sys.argv) > 1 else "cpu"
if MODE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import gc            # noqa: E402
import json          # noqa: E402
import random        # noqa: E402
import threading     # noqa: E402
import time          # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np   # noqa: E402
import psutil        # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lilt_seller as L  # noqa: E402  (module level only: webapp imports + eval_foreign.match; main() is not run)

proc = psutil.Process()
GB = 2**30
RES = HERE / "lilt_seller.json"


class PeakRSS(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.peak = 0; self.stop = False

    def run(self):
        while not self.stop:
            self.peak = max(self.peak, proc.memory_info().rss); time.sleep(0.005)


def load_pages():
    docs = json.loads((HERE / "lilt_seller_docs.json").read_text(encoding="utf-8"))
    with_cands = [d for d in docs if d["lilt"] is not None]          # = [e for e in ev if e["cands"]] in lilt_seller.py
    pages = []
    for i in random.Random(0).sample(range(len(with_cands)), 50):
        d = with_cands[i]
        page = L.slim(json.loads((L.RUNS / d["ds"] / f"{d['doc']}.json").read_text(encoding="utf-8"))["pages"][0])
        pages.append({"ds": d["ds"], "doc": d["doc"], "page": page, "cands": L.SR.candidates(page), "gpu_pick": d["lilt"]})
    gc.collect()
    return pages


def machine_load():
    others = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.pid != proc.pid and p.info["name"] and p.info["name"].lower().startswith("python"):
                others.append(" ".join((p.info["cmdline"] or [])[-2:])[-100:])
        except psutil.Error:
            pass
    return {"system_cpu_busy_pct_before": psutil.cpu_percent(interval=2.0), "other_python_processes": others}


def load_model(dev):
    from transformers import AutoTokenizer, LiltForTokenClassification
    tok = AutoTokenizer.from_pretrained(L.CKPT, local_files_only=True, trust_remote_code=False)
    model = LiltForTokenClassification.from_pretrained(L.CKPT, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    return tok, model.to(dev).eval()


def main_cpu():
    import torch
    assert not torch.cuda.is_available()
    pages = load_pages()
    load = machine_load()
    print(load)
    rss_imports = proc.memory_info().rss
    mon = PeakRSS(); mon.start()
    t0 = time.perf_counter()
    dev = torch.device("cpu")
    tok, model = load_model(dev)
    t_load = time.perf_counter() - t0
    rss_loaded = proc.memory_info().rss
    same = 0                                                          # same pick as on the GPU (fp32)?
    with torch.inference_mode():
        for e in pages:
            ex = L.encode(tok, e["page"], e["cands"])
            ids, bbox, am, _ = L.collate([ex], dev, tok.pad_token_id)
            p1 = torch.softmax(model(input_ids=ids, bbox=bbox, attention_mask=am).logits.float(), -1)[0, :, 1].numpy()
            same += e["cands"][int(np.argmax(L.line_scores(p1, ex["line"], ex["n_lines"])))]["text"] == e["gpu_pick"]
    default_threads = torch.get_num_threads()
    lat = {}
    for nt in (default_threads, 4):
        torch.set_num_threads(nt)
        lat[f"threads_{nt}"] = L.bench_latency(model, tok, pages, dev, amp=False, warm=3)
        print(f"LiLT CPU fp32, {nt} threads:", lat[f"threads_{nt}"])
    torch.set_num_threads(default_threads)
    mon.stop = True; mon.join()
    peak_wset = getattr(proc.memory_info(), "peak_wset", 0)
    v1 = L.SR.SellerRanker(L.V1_PKL)
    tp, tf = [], []
    for e in pages[:3] + pages:
        a = time.perf_counter(); kvp = L.kv_link.pairs(L.lines_of(e["page"]))
        b = time.perf_counter(); v1.pick(e["page"], kvp)
        c = time.perf_counter(); tp.append((b - a) * 1000); tf.append((c - b) * 1000)
    tp, tf = tp[3:], tf[3:]
    gbdt = {"pages": len(tp), "ms_kv_link_pairs_mean": round(float(np.mean(tp)), 2), "ms_features_predict_mean": round(float(np.mean(tf)), 2),
            "ms_total_mean": round(float(np.mean(np.add(tp, tf))), 2)}
    print("GBDT v1 CPU:", gbdt)
    res = json.loads(RES.read_text(encoding="utf-8"))
    res.setdefault("speed", {})["cpu"] = {
        "cpu": "Intel Core Ultra 5 125H (14 cores / 18 threads), fp32, batch 1, GPU hidden", "default_threads": default_threads,
        "lilt": lat, "lilt_model_load_sec": round(t_load, 2), "same_pick_as_gpu_fp32": f"{same}/{len(pages)}",
        "gbdt_v1_same_pages": gbdt, **load, "bench_pages": [f"{e['ds']}/{e['doc']}" for e in pages]}
    res["memory_cpu_inference"] = {
        "rss_after_imports_gb": round(rss_imports / GB, 2), "rss_after_model_load_gb": round(rss_loaded / GB, 2),
        "peak_rss_load_and_inference_gb": round(mon.peak / GB, 2), "process_peak_working_set_gb": round(peak_wset / GB, 2),
        "note": "imports = torch + transformers + webapp modules (kv_link, seller_rank, schema); model fp32"}
    RES.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("memory:", res["memory_cpu_inference"])


def main_gpu():
    import torch
    assert torch.cuda.is_available(), "no CUDA device"
    pages = load_pages()
    load = machine_load()
    print(load)
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    tok, model = load_model(dev)
    torch.cuda.synchronize()
    t_load = time.perf_counter() - t0
    weights = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    lat = L.bench_latency(model, tok, pages, dev, amp=False, warm=5)
    out = {"device": torch.cuda.get_device_name(0), "fp32": lat, "model_load_sec": round(t_load, 2),
           "vram_weights_gb": round(weights / GB, 2), "vram_peak_allocated_gb": round(torch.cuda.max_memory_allocated() / GB, 2),
           "vram_peak_reserved_gb": round(torch.cuda.max_memory_reserved() / GB, 2), **load}
    print(out)
    res = json.loads(RES.read_text(encoding="utf-8"))
    res.setdefault("speed", {})["gpu_fresh_process"] = out
    res["speed"]["gpu"]["peak_vram_inference_fp32_gb_note"] = "measured in the training process with AdamW states still allocated; see gpu_fresh_process"
    RES.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main_cpu() if MODE == "cpu" else main_gpu()
