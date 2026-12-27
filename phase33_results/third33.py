"""Phase 33（253）：第三個讀者 = 本機的 Qwen3.6-35B-A3B（llama.cpp，Q2 量化，只聽 127.0.0.1；伺服器由 serve35.sh 開）。只重讀前兩個讀者不一致的行。
同一頁的行疊成一張圖（左邊藍色編號，每張 10 行），一次抄 10 行：一行只要幾秒，而且有同一張單據的上下文 → 褪色的點陣字、手寫字比逐行讀好得多。
它的輸出只是候選，要不要採用由 vote33.py 和前兩個讀者、CTC 機率一起裁決（大模型會照語言習慣補字）。
python -I third33.py --pages <pages.jsonl> --ctc <CTC 夾> --rr <第二讀者夾> --out <夾> [--port 8091] [--only id,…] [--seed <舊 pages.jsonl>|<舊輸出夾>：框一樣的行沿用上次讀的]
每頁一個 json：[{"t": 文字, "lp": 平均 ln P, "s": 總 ln P}…]，沒重讀的行 t = ""；做過的頁會跳過。"""
import argparse
import base64
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]
sys.stdout.reconfigure(encoding="utf-8")
ASK = ("Each numbered row is one text line cropped from the same receipt, invoice, ticket or form. Copy every row exactly as printed: same language, digits, punctuation and symbols. "
       "Do not correct, translate, complete or explain anything. Output one line per row in the form\n1| text\n2| text")
N, H, W, GAP, LEFT, GATE = 10, 64, 1280, 16, 72, 0.005      # 每張幾行、行高、最寬、行距、編號欄寬、「沒把握」的門檻（同第二讀者）


def ns(s):
    return re.sub(r"\s", "", s)


def sheet(C):
    """幾張裁切圖 → 一張編號的圖（邊長是 32 的倍數：一個視覺 token 一格）"""
    from PIL import Image, ImageDraw, ImageFont
    F = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 30)
    C = [c.resize((max(16, round(c.width * s)), max(16, round(c.height * s))), Image.LANCZOS) for c in C for s in [min(H / c.height, W / c.width)]]
    w, h = LEFT + max(c.width for c in C) + 8, sum(max(c.height, 40) + GAP for c in C) + GAP
    m = Image.new("RGB", ((w + 31) // 32 * 32, (h + 31) // 32 * 32), "white"); d = ImageDraw.Draw(m); y = GAP
    for i, c in enumerate(C, 1):
        d.text((8, y + max(c.height, 40) // 2 - 18), f"{i}|", fill=(0, 0, 200), font=F); m.paste(c, (LEFT, y)); y += max(c.height, 40) + GAP
    return m


def ask(port, m, k):
    """→ {第幾行: {"t", "s", "lp"}}"""
    b = io.BytesIO(); m.save(b, "PNG")
    q = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}}, {"type": "text", "text": ASK}]}],
         "temperature": 0, "max_tokens": k, "logprobs": True, "cache_prompt": False}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(q).encode(), {"Content-Type": "application/json"}), timeout=1800))["choices"][0]
    T = [(t["token"], t["logprob"]) for t in ((r.get("logprobs") or {}).get("content") or [])]; rows, cur, lp = {}, "", []
    for t, p in [*T, ("\n", 0.0)]:
        if "\n" not in t:
            cur += t; lp.append(p); continue
        z = re.match(r"\s*(\d+)\s*\|\s?(.*)$", cur + t.split("\n")[0])
        if z:
            rows[int(z[1])] = {"t": z[2].strip(), "s": round(sum(lp), 3), "lp": round(sum(lp) / max(len(lp), 1), 3)}
        cur, lp = t.split("\n")[-1], []
    return rows


def main():
    from lexfix33 import load_probs
    from reread33 import crops, unsure
    from trad import to_trad
    ap = argparse.ArgumentParser()
    for k in ("pages", "ctc", "rr", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--port", type=int, default=8091); ap.add_argument("--only", default=""); ap.add_argument("--seed", default=""); a = ap.parse_args(_a[1:])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0, n, only = time.time(), 0, set(filter(None, a.only.split(",")))
    old = {}                                               # 讀的是裁切圖，和前兩個讀者的文字無關 → 同一個框不用再讀
    if a.seed:
        for r in map(json.loads, open(a.seed.split("|")[0], encoding="utf-8")):
            g = Path(a.seed.split("|")[1]) / (r["id"].replace("#", "_") + ".json")
            old.update({(r["id"], json.dumps(x.get("poly") or x["box"])): y for x, y in zip(r["lines"], json.loads(g.read_text(encoding="utf-8"))) if y["t"]} if g.exists() else {})
    for l in open(a.pages, encoding="utf-8"):
        r = json.loads(l); f = out / (r["id"].replace("#", "_") + ".json")
        if only and r["id"] not in only or f.exists():
            continue
        V = json.loads((Path(a.rr) / f.name).read_text(encoding="utf-8")) if r["lines"] else []; R = [{"t": "", "s": 0.0, "lp": 0.0} for _ in V]
        J = [i for i, (x, c, v) in enumerate(zip(r["lines"], load_probs(a.ctc, r["id"]), V)) if x["text"].strip() and not x.get("src") and unsure(c[1]) >= GATE and v["t"] and ns(to_trad(v["t"])) != ns(x["text"])]
        for i in J:
            R[i] = old.get((r["id"], json.dumps(r["lines"][i].get("poly") or r["lines"][i]["box"])), R[i])
        J = [i for i in J if not R[i]["t"]]; J.sort(key=lambda i: (r["lines"][i]["box"][1], r["lines"][i]["box"][0])); cs = crops(r) if J else []
        for z in range(0, len(J), N):
            q = J[z:z + N]; g = ask(a.port, sheet([cs[i] for i in q]), 40 + sum(12 + 2 * len(r["lines"][i]["text"]) for i in q))
            for k, i in enumerate(q, 1):
                R[i] = g.get(k, R[i])
        f.write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8"); n += len(J); print(r["id"], len(J), "行", round(time.time() - t0), "秒，共", n, flush=True)
    print("完成", n, "行", round(time.time() - t0), "秒")


if __name__ == "__main__":
    main()
