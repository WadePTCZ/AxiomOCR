"""整頁轉錄加速實驗（Phase 14）：
  A 整頁一次（現況，FLA）
  S 依 E1 文字行的空白處把頁面切成 k 條橫帶、一個批次同時轉錄（解碼受 kernel 啟動開銷限制 → 批次幾乎不增加每步時間）
  C 靜態 KV cache ＋ 編譯（CUDA graphs；可能不支援）
python bench_vlm2.py <project_dir> <out.json> <結果資料夾（nXX.json，取 lines）> <影像資料夾> <模式 A,S,C> <k> <頁 id...>"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
P = Path(sys.argv[1]); sys.path.insert(0, str(P / "webapp"))
import cv2                                   # noqa: E402
import torch                                 # noqa: E402
from vlm_reader import VLMReader            # noqa: E402

out_path, rdir, idir, modes, K = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5].split(","), int(sys.argv[6])
pages = sys.argv[7:]
vr = VLMReader(); vr.load()
tok = vr.processor.tokenizer


def fit(bgr, mp=4.1):
    h, w = bgr.shape[:2]
    s = min(1.0, (mp * 1e6 / (w * h)) ** 0.5)
    return cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr


def strips(img, boxes, k):
    """在文字行之間的空白處切 k 條（每條的文字行數大致相同）；切點不穿過任何文字框，上下各多留 6 px。"""
    H = img.shape[0]
    bs = sorted(boxes, key=lambda b: b[1])
    if k <= 1 or len(bs) < 2 * k:
        return [img]
    cuts, target = [], len(bs) / k
    for j in range(1, k):
        i = int(round(j * target))
        best = None
        for d in range(0, len(bs)):
            for ii in (i - d, i + d):
                if 0 < ii < len(bs):
                    y = (max(b[3] for b in bs[:ii]) + min(b[1] for b in bs[ii:])) / 2
                    if all(not (b[1] < y < b[3]) for b in bs):
                        best = int(y); break
            if best is not None:
                break
        if best is not None and (not cuts or best > cuts[-1] + 20):
            cuts.append(best)
    ys = [0] + cuts + [H]
    return [img[max(0, a - 6):min(H, b + 6)] for a, b in zip(ys[:-1], ys[1:])]


def gen(images, max_new, **kw):
    msgs = [[{"role": "system", "content": [{"type": "text", "text": vr.prompt}]}, {"role": "user", "content": [{"type": "image"}]}]
            for _ in images]
    texts = [vr.processor.apply_chat_template(m, add_generation_prompt=True, tokenize=False, enable_thinking=False) for m in msgs]
    inputs = vr.processor(text=texts, images=[vr._pil(x) for x in images], padding=True, return_tensors="pt").to("cuda")
    torch.cuda.synchronize(); t = time.perf_counter()
    with torch.inference_mode():
        seq = vr.model.generate(**inputs, max_new_tokens=max_new, do_sample=False, **kw)
    torch.cuda.synchronize(); dt = time.perf_counter() - t
    seq = seq[:, inputs["input_ids"].shape[1]:]
    outs = [vr.processor.decode(s, skip_special_tokens=True) for s in seq]
    return outs, dt, int(seq.shape[1]), int(inputs["input_ids"].shape[1])


warm = cv2.imread(str(idir / f"{pages[0]}.png"))
gen([warm[100:200, 100:700]], 8)
res = {}
for pid in pages:
    img = cv2.imread(str(idir / f"{pid}.png"))
    doc = json.loads((rdir / f"{pid}.json").read_text(encoding="utf-8"))
    r0 = doc[0] if isinstance(doc, list) else doc
    boxes = [ln["box"] for ln in r0["lines"]]
    res[pid] = {}
    if "A" in modes:
        o, dt, n, nin = gen([fit(img)], 4096)
        res[pid]["A"] = {"s": round(dt, 2), "steps": n, "in_tokens": nin, "tok_s": round(n / dt, 1), "text": o[0]}
        print(pid, "A", {k: v for k, v in res[pid]["A"].items() if k != "text"}, flush=True)
    if "S" in modes:
        st = strips(img, boxes, K)
        o, dt, n, nin = gen([fit(x, 4.1 / len(st)) for x in st], 2048)
        res[pid]["S"] = {"s": round(dt, 2), "steps": n, "k": len(st), "in_tokens": nin, "texts": o,
                         "heights": [x.shape[0] for x in st]}
        print(pid, "S", {k: v for k, v in res[pid]["S"].items() if k != "texts"}, flush=True)
    if "C" in modes:
        try:
            o, dt, n, nin = gen([fit(img)], 4096, cache_implementation="static")
            res[pid]["C"] = {"s": round(dt, 2), "steps": n, "tok_s": round(n / dt, 1), "text": o[0]}
            o, dt, n, nin = gen([fit(img)], 4096, cache_implementation="static")
            res[pid]["C2"] = {"s": round(dt, 2), "steps": n, "tok_s": round(n / dt, 1)}
            print(pid, "C", res[pid]["C"]["s"], "C2", res[pid]["C2"], flush=True)
        except Exception as e:
            res[pid]["C"] = {"error": repr(e)[:400]}
            print(pid, "C error", repr(e)[:400], flush=True)
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
