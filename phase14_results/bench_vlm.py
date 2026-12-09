"""OCRia-1（第二讀者）速度：整頁轉錄與欄位裁切重讀（Phase 14）。
python bench_vlm.py <project_dir> <out.json> <結果資料夾（nXX.json）> <影像資料夾> <頁 id...>
環境變數：NO_FLA=1 → 隱藏 flash-linear-attention（transformers 走參考實作，與舊版相同）；
          PAGE_MP（整頁影像預算，百萬像素，預設 4.1）、PAGE_TOK（整頁最多 token，預設 4096）、CROP_BATCH（預設 4）、N_CROPS（預設 24）。"""
import json
import os
import sys
import time
from pathlib import Path

if os.environ.get("NO_FLA") == "1":
    sys.modules["fla"] = None                       # find_spec("fla") → None：transformers 判定沒有安裝
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
P = Path(sys.argv[1]); sys.path.insert(0, str(P / "webapp"))
import cv2                                   # noqa: E402
import torch                                 # noqa: E402
from vlm_reader import VLMReader            # noqa: E402
from layout import region_crop               # noqa: E402

out_path, rdir, idir = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
pages = sys.argv[5:]
mp_budget = float(os.environ.get("PAGE_MP", "4.1")); page_tok = int(os.environ.get("PAGE_TOK", "4096"))
batch = int(os.environ.get("CROP_BATCH", "4")); n_crops = int(os.environ.get("N_CROPS", "24"))
t = time.perf_counter()
vr = VLMReader(); vr.load()
res = {"config": {"no_fla": os.environ.get("NO_FLA") == "1", "page_mp": mp_budget, "page_tok": page_tok, "batch": batch,
                  "load_s": round(time.perf_counter() - t, 1)}, "pages": {}}
import transformers.utils.import_utils as iu  # noqa: E402
res["config"]["fla_available"] = bool(getattr(iu, "is_flash_linear_attention_available", lambda: None)())
print("config", res["config"], flush=True)


def page_img(bgr):
    h, w = bgr.shape[:2]
    s = min(1.0, (mp_budget * 1e6 / (w * h)) ** 0.5)
    return cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr


warm = cv2.imread(str(idir / f"{pages[0]}.png"))
vr.read_crops([warm[100:180, 100:600]])        # 暖機（Triton 第一次編譯 kernel）
for pid in pages:
    img = cv2.imread(str(idir / f"{pid}.png"))
    doc = json.loads((rdir / f"{pid}.json").read_text(encoding="utf-8"))
    r0 = doc[0] if isinstance(doc, list) else doc
    H, W = img.shape[:2]
    torch.cuda.synchronize(); t = time.perf_counter()
    md, p = vr._generate([vr._pil(page_img(img))], page_tok)[0]
    torch.cuda.synchronize(); t_page = time.perf_counter() - t
    n_tok = len(vr.processor.tokenizer(md)["input_ids"])
    fields = [f for f in r0["fields"] if f.get("roi") and not f.get("geometric") and not f.get("kb_derived")][:n_crops]
    crops = []
    for f in fields:
        x0, y0, x1, y1 = f["roi"]; pd = max(4, int(0.15 * (y1 - y0)))
        roi = [max(0, x0 - pd), max(0, y0 - pd), min(W, x1 + pd), min(H, y1 + pd)]
        crops.append(region_crop(img, f["roi"] if f.get("parts") else roi, f.get("parts"), vertical=f.get("vertical", False)))
    torch.cuda.synchronize(); t = time.perf_counter()
    reads = vr.read_crops(crops, batch=batch)
    torch.cuda.synchronize(); t_crops = time.perf_counter() - t
    res["pages"][pid] = {"page_s": round(t_page, 2), "page_tokens": n_tok, "page_tok_per_s": round(n_tok / t_page, 1),
                         "crops_s": round(t_crops, 2), "n_crops": len(crops), "ms_per_crop": round(1000 * t_crops / max(1, len(crops)), 1),
                         "page_md": md, "reads": [[a, round(b, 4)] for a, b in reads],
                         "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    print(pid, {k: v for k, v in res["pages"][pid].items() if k not in ("page_md", "reads")}, flush=True)
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
