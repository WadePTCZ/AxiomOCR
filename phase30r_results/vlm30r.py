"""Phase 30R VLM 對照組（依 Phase 30 指南 §6.8 重寫）：Qwen3.5-4B（AutoModelForImageTextToText），每頁一次、不做單據切分。
python -I vlm30r.py --model D:/p30r/models/Qwen3.5-4B --out D:/p30r/pred/VLM_invoices.json [--bits 16|4] <來源資料夾>
python -I vlm30r.py ... --glob "zh_val_*.jpg" --limit 20 --out D:/p30r/pred/VLM_xfund_val.json D:/p30r/data/XFUND/zh_img
影像：PDF 150 dpi 渲染（與 E4 相同）；長邊縮到 ≤ 1800 px。生成：enable_thinking=False、greedy、max_new_tokens=2048、repetition_penalty=1.05。
--bits 4 = 指南的 NF4（double quant、bf16 運算；visual 與 lm_head 保留 bf16；要 bitsandbytes）；--bits 16 = bf16 整個放 GPU（≥ 12 GB 顯卡）。
檔案依檔名排序（XFUND 的「前 20 份」= 檔名排序的前 20 份）；每處理完一個檔案就存檔，中斷後重跑接著做。
pairs = 嚴格解析（要求的 [{"key","value"}] 陣列）；計分時 score30r.vlm_pairs 用 raw 重新寬鬆解析。只印檔名的序號與秒數（不印內容）。"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--model", default="D:/p30r/models/Qwen3.5-4B")
ap.add_argument("--out", required=True)
ap.add_argument("--bits", type=int, default=16, choices=[4, 16])
ap.add_argument("--glob", default="*")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max_side", type=int, default=1800)
ap.add_argument("--max_new", type=int, default=2048)
A = ap.parse_args()
PROMPT = ("請仔細閱讀這張單據影像，列出單據上所有「欄位名稱（key）→ 欄位內容（value）」的配對。\n"
          "規則：\n"
          "1. key 與 value 都照影像上的文字原樣抄寫，不要翻譯、不要改寫、不要補字。\n"
          "2. 每一個印出來的標籤和它的值算一組；值空白的欄位 value 用 null。\n"
          "3. 表格：每一列的每一欄都輸出「欄名 → 該列的值」。\n"
          "4. 只輸出 JSON 陣列，格式為 [{\"key\": \"...\", \"value\": \"...\"}]，不要輸出其他文字。")
EXTS = {".png", ".jpg", ".jpeg", ".pdf", ".bmp", ".tif", ".tiff"}


def pages_of(path: Path):
    from PIL import Image
    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(path))
        ims = [pdf[i].render(scale=150 / 72).to_pil().convert("RGB") for i in range(min(len(pdf), 20))]
    else:
        ims = [Image.open(path).convert("RGB")]
    out = []
    for im in ims:
        s = min(1.0, A.max_side / max(im.size))
        out.append(im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS) if s < 1 else im)
    return out


def strict_pairs(raw):
    t = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        x = json.loads(t)
    except Exception:                                    # noqa: BLE001
        return []
    if not isinstance(x, list):
        return []
    return [{"key": str(o["key"]), "value": None if o["value"] is None else str(o["value"])}
            for o in x if isinstance(o, dict) and "key" in o and "value" in o]


def main():
    from transformers import AutoModelForImageTextToText, AutoProcessor
    src = Path(A.src)
    files = sorted(f for f in src.glob(A.glob) if f.is_file() and f.suffix.lower() in EXTS)
    if A.limit:
        files = files[: A.limit]
    out_p = Path(A.out)
    out = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {"model": A.model, "bits": A.bits, "prompt": PROMPT, "docs": {}}
    kw = {"dtype": torch.bfloat16, "device_map": "cuda"}
    if A.bits == 4:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["visual", "lm_head"])
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(A.model, **kw).eval()
    proc = AutoProcessor.from_pretrained(A.model)
    out["load_sec"] = round(time.time() - t0, 1)
    out["gpu_mem_gb"] = round(torch.cuda.memory_allocated() / 2 ** 30, 2)
    print(json.dumps({"files": len(files), "done": len(out["docs"]), "load_sec": out["load_sec"], "gpu_mem_gb": out["gpu_mem_gb"]}), flush=True)
    for n, f in enumerate(files):
        if f.stem in out["docs"]:
            continue
        recs = []
        for im in pages_of(f):
            t = time.time()
            msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": PROMPT}]}]
            inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                                           enable_thinking=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**inp, max_new_tokens=A.max_new, do_sample=False, repetition_penalty=1.05)
            new = gen[0, inp["input_ids"].shape[1]:]
            raw = proc.decode(new, skip_special_tokens=True)
            recs.append({"raw": raw, "pairs": strict_pairs(raw), "sec": round(time.time() - t, 1), "new_tokens": int(new.numel()),
                         "size": list(im.size)})
        out["docs"][f.stem] = {"file": f.name, "pages": recs}
        out_p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        print(f"[{n + 1}/{len(files)}] {len(recs)} 頁、{sum(r['sec'] for r in recs):.0f} s、生成 {sum(r['new_tokens'] for r in recs)} token", flush=True)


if __name__ == "__main__":
    main()
