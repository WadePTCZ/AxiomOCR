"""實驗：用 OCRia-1 逐欄位重讀我們管線找到的欄位框（批次生成），存每個欄位的第二讀值。
python -I exp_crops_ocria.py <model_snapshot_dir> <ntnu_dir> <ours_dir（n01.json…）> <out.json> [batch]"""
import json, re, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
import torch
from PIL import Image
from bs4 import BeautifulSoup
from transformers import AutoModelForImageTextToText, AutoProcessor

snap, src, ours, outp = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
B = int(sys.argv[5]) if len(sys.argv) > 5 else 16
prompt = (snap / "prompt.txt").read_text(encoding="utf-8")
model = AutoModelForImageTextToText.from_pretrained(snap, dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
processor = AutoProcessor.from_pretrained(snap, local_files_only=True)
processor.tokenizer.padding_side = "left"


def crop(img, roi, min_h=96):
    x0, y0, x1, y1 = roi
    h = y1 - y0
    pad = max(4, int(0.15 * h))
    c = img.crop((max(0, x0 - pad), max(0, y0 - pad), min(img.width, x1 + pad), min(img.height, y1 + pad)))
    s = max(1.0, min_h / max(1, c.height))
    if c.width * s > 1600:
        s = max(1.0, 1600 / c.width)
    return c.resize((round(c.width * s), round(c.height * s)), Image.LANCZOS) if s > 1 else c


def clean(text):
    m = re.search(r"```markdown\n(.*?)(?:\n```|$)", text, re.S)
    md = m.group(1) if m else text
    md = re.sub(r"<table\b.*?</table>", lambda t: " ".join(c.get_text(" ", strip=True) for c in
                BeautifulSoup(t[0], "html.parser").find_all(["td", "th"])), md, flags=re.S | re.I)
    md = re.sub(r"!\[(\w+):\s*([^\]]*)\]", r"\2", md)                  # ![seal: 文字] → 文字
    md = re.sub(r"~~\s*(.*?)\s*~~|\*\*(.*?)\*\*", lambda m_: m_.group(1) or m_.group(2) or "", md)
    md = re.sub(r"</?(u|mark|sub|sup|page_header|page_footer|page_number|watermark)[^>]*>", "", md)
    md = re.sub(r"(?m)^\s*(#+|>|\\\*)\s+", "", md)
    return " ".join(l.strip() for l in md.splitlines() if l.strip())


res, t_all = {}, time.perf_counter()
for p in sorted(src.glob("n[0-9][0-9].png")):
    img = Image.open(p).convert("RGB")
    pages = json.loads((ours / f"{p.stem}.json").read_text(encoding="utf-8"))
    fields = [(pi, f) for pi, pg in enumerate(pages) for f in pg["fields"]]
    crops = [crop(img, f["roi"]) for _, f in fields]
    outs = []
    t = time.perf_counter()
    for i in range(0, len(crops), B):
        msgs = [[{"role": "system", "content": [{"type": "text", "text": prompt}]},
                 {"role": "user", "content": [{"type": "image"}]}] for _ in crops[i:i + B]]
        texts = [processor.apply_chat_template(m, add_generation_prompt=True, tokenize=False, enable_thinking=False) for m in msgs]
        inputs = processor(text=texts, images=crops[i:i + B], padding=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
        outs += [clean(processor.decode(x[inputs["input_ids"].shape[1]:], skip_special_tokens=True)) for x in ids]
    dt = time.perf_counter() - t
    res[p.stem] = [{"page": pi, "id": f["id"], "key": f["key"], "group": f["group"], "type": f["type"],
                    "ours": f["values"]["E4"], "vlm": o} for (pi, f), o in zip(fields, outs)]
    print(f"{p.stem}: {len(crops)} crops, {dt:.1f}s", flush=True)
outp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"total {time.perf_counter() - t_all:.1f}s")
