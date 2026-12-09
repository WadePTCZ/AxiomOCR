"""OCRia-1（transformers 後端，模型卡的用法：prompt.txt 當 system、沒有 user 文字、enable_thinking=False、greedy）
跑師大 10 張單據，存 markdown 與 units（HTML 表格拆成儲存格，其餘逐行去掉 markdown 標記；保留 [x] 勾選記號）。
python -I run_ntnu_ocria.py <model_snapshot_dir> <ntnu_dir> <out_dir>"""
import json, re, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
import torch
from PIL import Image
from bs4 import BeautifulSoup
from transformers import AutoModelForImageTextToText, AutoProcessor

snap, src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
prompt = (snap / "prompt.txt").read_text(encoding="utf-8")
t0 = time.perf_counter()
model = AutoModelForImageTextToText.from_pretrained(snap, dtype=torch.bfloat16, local_files_only=True).to("cuda").eval()
processor = AutoProcessor.from_pretrained(snap, local_files_only=True)
print(f"load {time.perf_counter() - t0:.1f}s, VRAM {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)

MD = [(re.compile(r"~~\s*(.*?)\s*~~"), r"\1"), (re.compile(r"\*\*(.*?)\*\*"), r"\1"), (re.compile(r"</?(u|mark|sub|sup)[^>]*>"), ""),
      (re.compile(r"</?(page_header|page_footer|page_number|watermark)>"), ""), (re.compile(r"^\s*(#+|>|\\\*|\*|-)\s+"), "")]


def units_of(md):
    units = []
    html_tables = re.findall(r"<table\b.*?</table>", md, flags=re.S | re.I)
    for tb in html_tables:
        for cell in BeautifulSoup(tb, "html.parser").find_all(["td", "th"]):
            t = cell.get_text(" ", strip=True)
            if t:
                units.append(t)
    rest = re.sub(r"<table\b.*?</table>", "\n", md, flags=re.S | re.I)
    for line in rest.splitlines():
        for pat, rep in MD:
            line = pat.sub(rep, line)
        line = line.strip()
        if line and line not in ("```", "```markdown"):
            units.append(line)
    return units


times = {}
for p in sorted(src.glob("n[0-9][0-9].png")):
    img = Image.open(p).convert("RGB")
    scale = min(1.0, (4_100_000 / (img.width * img.height)) ** 0.5)       # 模型卡：影像預算約 4.1 MP
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    messages = [{"role": "system", "content": [{"type": "text", "text": prompt}]},
                {"role": "user", "content": [{"type": "image", "image": img}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt", enable_thinking=False).to(model.device)
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=8192, do_sample=False)
    dt = time.perf_counter() - t
    text = processor.decode(ids[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    m = re.search(r"```markdown\n(.*?)(?:\n```|$)", text, re.S)
    md = m.group(1) if m else text
    n_tok = int(ids.shape[1] - inputs["input_ids"].shape[1])
    times[p.stem] = {"s": round(dt, 2), "tokens": n_tok, "peak_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    (out / f"{p.stem}.md").write_text(md, encoding="utf-8")
    u = units_of(md)
    (out / f"{p.stem}.units.json").write_text(json.dumps(u, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"{p.stem}: {n_tok} tokens, {len(u)} units, {dt:.1f}s, peak {times[p.stem]['peak_GiB']} GiB", flush=True)
(out / "_times.json").write_text(json.dumps(times, ensure_ascii=False), encoding="utf-8")
