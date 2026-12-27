"""Phase 33（199）：第二個讀者 = Qwen3-VL-4B-Instruct（配對模型的基底，原始權重）重讀每一個文字行的裁切圖。
它的輸出只是「候選」：要不要換掉 PP-OCRv6 的文字，由 (1) PP-OCRv6 自己的 CTC 機率、(2) 它對兩種寫法的機率 一起決定（arbit），門檻只在國內第一、二批訂。
python -I reread33.py read --data <aligned.jsonl[,…]> --out <dir> [--model …] [--shard k/n]      每頁一個 <id>.json：[{"t": 重讀的文字, "s0": ln P(原文字), "s1": ln P(重讀的文字)}…]
python -I reread33.py tune --rr <dir> --probs <CTC dir> --data b1=…,b2=…,b3=… --gt b1=…,b2=…,b3=…   掃權重，看「一字不差」的讀字率
為什麼要兩個分數：VLM 會照語言習慣「改正」原文（把印錯的字改對、把糊掉的數字猜出來）；CTC 分數只看影像上每一格像什麼字 → 兩邊都說得通才換。"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np                                        # noqa: E402

ASK = "Read the text in this image. Output only the text, exactly as printed."


def crops(r):
    import cv2
    from PIL import Image
    from rerec33 import page_image
    from second33 import crop
    im = page_image(r)
    out = []
    for l in r["lines"]:
        x0, y0, x1, y1 = l["box"]
        p = max(2, 0.15 * (y1 - y0)); tilt = None
        if l.get("poly"):                                  # 歪斜的行（外接矩形比字高多 25% 以上）：先拉正，不然會讀到上下行
            (cx, cy), (w, h), ang = cv2.minAreaRect(np.array(l["poly"], np.int32)); k = min(w, h)
            if x1 - x0 > y1 - y0 > 1.25 * k:
                tilt = crop(im, {"poly": cv2.boxPoints(((cx, cy), (w + 0.3 * k, h + 0.3 * k), ang)).tolist()})
        c = tilt if tilt is not None else im[int(max(0, y0 - p)):int(min(im.shape[0], y1 + p)) + 1, int(max(0, x0 - p)):int(min(im.shape[1], x1 + p)) + 1]
        if min(c.shape[:2]) < 4:
            c = np.full((32, 32, 3), 255, np.uint8)
        s = 72 / c.shape[0]                                # 字高放大到約 55–60 px（視覺 token 一格 32 px）
        c = cv2.resize(c, (int(np.clip(c.shape[1] * s, 40, 2400)), 72), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
        out.append(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
    return out


def unsure(M):
    """1 − 這一行最沒把握的那個字的機率（CTC 貪婪路徑：每個字取它最高的那一格）"""
    if not len(M):
        return 0.0                                         # 沒有機率（接回來的行）→ 之後也沒有證據可以裁決，不用重讀
    best, last = [], 0
    for t, j in enumerate(M.argmax(1)):
        if j and j != last:
            best.append(0.0)
        if j:
            best[-1] = max(best[-1], float(M[t, j]))
        last = j
    return 1 - min(best, default=0.0)


def read(a):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    import os
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "xpu" if os.environ.get("KV_XPU") and torch.xpu.is_available() else "cpu"      # KV_XPU=1：Intel 內建顯示晶片（venv_xpu）
    vl = "PaddleOCR-VL" in a.model                         # PaddleOCR-VL-1.8（0.9B）：任務詞固定是「OCR:」
    if a.threads:
        torch.set_num_threads(a.threads)
    pr = AutoProcessor.from_pretrained(a.proc or a.model); pr.tokenizer.padding_side = "left"
    m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32, attn_implementation="sdpa").to(dev).eval()
    if vl:                                                 # 同一批影像要用三次（產生、兩次強制解碼）→ 視覺塔只算一次，結果不變
        f0, mem = m.model.get_image_features, [None, None]

        def feats(pixel_values, image_grid_thw=None, **k):
            if mem[0] is None or mem[0].shape != pixel_values.shape or not torch.equal(mem[0], pixel_values):
                mem[:] = [pixel_values, f0(pixel_values, image_grid_thw, **k)]
            return mem[1]
        m.model.get_image_features = feats
    head = pr.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "OCR:" if vl else ASK}]}], tokenize=False, add_generation_prompt=True)
    eos = pr.tokenizer.eos_token if vl else "<|im_end|>"
    end = pr.tokenizer.convert_tokens_to_ids(eos)
    kw = {"images_kwargs": {"size": {"shortest_edge": 28 * 28 * 4, "longest_edge": 1280 * 28 * 28}}} if vl else {"min_pixels": 32 * 32, "max_pixels": 4 * 1024 * 1024}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = [json.loads(l) for f in a.data.split(",") for l in open(f, encoding="utf-8")]
    k, n = map(int, a.shard.split("/")); R = R[k::n]
    todo = [(r, out / (r["id"].replace("#", "_") + ".json")) for r in R]
    if a.ctc:                                              # 只重讀沒把握的行（訓練頁讀得到的組數，門檻 0.05 / 0.005 / 全部重讀：國內 663 / 663 / 663、國外 965 / 970 / 971；0.005 = 45–60% 的行）
        from lexfix33 import load_probs
        need = {ri: [bool(x["text"].strip()) and not x.get("src") and unsure(c[1]) >= a.gate for x, c in zip(r["lines"], load_probs(a.ctc, r["id"]))] for ri, (r, f) in enumerate(todo) if not f.exists()}
    items = [(ri, li, c) for ri, (r, f) in enumerate(todo) if not f.exists() for li, c in enumerate(crops(r)) if not a.ctc or need[ri][li]]
    res, t0, part = {}, time.time(), out / f"_part{k}of{n}.jsonl"                 # 每批寫一次：中途停掉再跑一次就接續
    if part.exists():
        at = {todo[ri][0]["id"]: ri for ri, _, _ in items}
        for q in map(json.loads, part.read_text(encoding="utf-8").splitlines()):
            ri = at.get(q["id"])
            if ri is not None and q["li"] < len(todo[ri][0]["lines"]) and todo[ri][0]["lines"][q["li"]]["text"] == q["x"]:
                res.setdefault(ri, {})[q["li"]] = {z: q[z] for z in ("t", "s0", "s1")}
        items = [x for x in items if x[1] not in res.get(x[0], {})]
        print("接續：已經讀過", sum(map(len, res.values())), "行，還有", len(items), "行", flush=True)
    items.sort(key=lambda x: x[2].size[0])                 # 寬度相近的放同一批
    with torch.inference_mode():
        for i in range(0, len(items), a.bs):
            bt = items[i:i + a.bs]
            x = pr(text=[head] * len(bt), images=[c for *_, c in bt], return_tensors="pt", padding=True, **kw).to(dev)
            g = m.generate(**x, max_new_tokens=min(240, 16 + 2 * max(len(todo[ri][0]["lines"][li]["text"]) for ri, li, _ in bt)), do_sample=False, use_cache=True)          # 模型的設定檔把快取關掉 → 每個字都重算整段，慢 14 倍
            t1 = [t.strip().replace("\n", " ") for t in pr.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)]
            t0s = [todo[ri][0]["lines"][li]["text"] for ri, li, _ in bt]
            sc = []
            for ts in (t0s, t1):                           # 強制解碼：ln P(文字 ＋ 結束 | 影像)
                y = pr(text=[head + t + eos for t in ts], images=[c for *_, c in bt], return_tensors="pt", padding=True, **kw).to(dev)
                ln = [len(pr.tokenizer(t + eos, add_special_tokens=False)["input_ids"]) for t in ts]
                n1 = max(ln) + 1                           # 只算文字那一段的機率（影像 token 不用，省 10 倍記憶體）
                lp = torch.log_softmax(m(**y, logits_to_keep=n1).logits[:, -n1:-1].float(), -1).gather(-1, y["input_ids"][:, 1 - n1:, None])[..., 0]
                assert all(int(y["input_ids"][j, -1]) == end for j in range(len(bt)))
                sc.append([float(lp[j, -q:].sum()) for j, q in enumerate(ln)])
            for (ri, li, _), t, s0, s1 in zip(bt, t1, *sc):
                res.setdefault(ri, {})[li] = {"t": t, "s0": round(s0, 3), "s1": round(s1, 3)}
            with open(part, "a", encoding="utf-8") as fo:
                fo.writelines(json.dumps({"id": todo[ri][0]["id"], "li": li, "x": todo[ri][0]["lines"][li]["text"], **res[ri][li]}, ensure_ascii=False) + "\n" for ri, li, _ in bt)
            if i // a.bs % 20 == 0:
                print(i + len(bt), "/", len(items), "行", round(time.time() - t0), "秒", flush=True)
    for ri, (r, f) in enumerate(todo):
        if not f.exists():
            d = res.get(ri, {}); f.write_text(json.dumps([d.get(j, {"t": "", "s0": 0.0, "s1": 0.0}) for j in range(len(r["lines"]))], ensure_ascii=False), encoding="utf-8")      # "" = 沒重讀
    part.unlink(missing_ok=True)
    print("完成", len(todo), "頁", len(items), "行", round(time.time() - t0), "秒")


ONE = "員序頁機站號班店桌櫃台時日月年"                     # 收銀機小票上的單字標籤（員 001、序 0513、頁 1）


def label_chars(t, lab, ref=None):
    """這行文字裡有幾個字屬於字典標籤（後面接冒號、數字或行尾；單字標籤要接冒號或數字）。ref = 原本的文字：一個字母都沒有時，外文標籤不加分（9904 不會因此變成 POUR）"""
    from metric33 import nk
    n, lat = 0, ref is None or re.search(r"[^\W\d_]", ref)
    for m in re.finditer(r"([^\W\d_][^\d:：$＄€£¥]*?)\s*(?=[:：$＄€£¥]|\d|$)", t):         # 幣別也是標籤的結尾（發票金額 $）
        k = nk(m[1])
        if len(k) >= 2 and k in lab and (lat or re.search("[㐀-鿿]", k)):
            n += len(k)
        elif m[1].strip()[-1:] in ONE and re.match(r"\s*[:：]?\s*\d", t[m.end(1):]):
            n += 1
    return n


def plain(t, ref=""):
    """第二讀者有時把「$500 x 1」「z = 0%」寫成 LaTeX（\\(\\$500 \\times 1\\)）→ 換回一般文字；換不回來的（分數、陣列…）= 不採用（空字串）。乘號照主讀者（ref）的寫法"""
    import re
    if "\\" not in t:
        return t
    for a, b in (("\\(", ""), ("\\)", ""), ("\\%", "%"), ("\\$", "$"), ("\\#", "#"), ("\\&", "&"), ("\\times", next((c for c in "x×X*" if c in ref), "x")), ("\\rightarrow", "→")):
        t = t.replace(a, b)
    t = re.sub(r"\^\{(\w)\}", r"\1", re.sub(r"\\(?:mathbf|mathrm|textbf|text)\s*\{([^{}]*)\}", r"\1", t))
    return "" if "\\" in t else t.strip()


def phone0(a, b):
    """電話開頭的 0 被第二讀者讀成 8 / 9（02-nnnnnnnn → 82-…；訓練頁它改到電話區碼的 2 次都是這種錯）→ 還原"""
    import re
    if re.search(r"(?<!\d)[(（]?0\d{1,2}[)）\-－–]\s*\d{3,4}", a) and not re.search(r"(?<!\d)[(（]?0\d{1,2}[)）\-－–]\s*\d{3,4}", b):
        b = re.sub(r"(?<!\d)([(（]?)[89](\d{1,2}[)）\-－–]\s*\d{3,4})", r"\g<1>0\2", b, count=1)
    return b


def arbit(t, q, names, M, words, wset, tau0, lam, tau1, lat=None, lab=None, gam=8.0, z8=12.0):          # gam：訓練頁上 4–12 一樣好或更好，取 8（4 擋不住「序 → 房」）
    """一行：先用標籤字典修（lexfix），再看要不要採用重讀的文字（一律先轉繁體，跟產線其他文字一致）。
    候選 = 不改、整行換、把不同的地方各自裁決後換掉過關的那幾段 → 總分最高的。
    總分 = [ln P_ctc(候選) − ln P_ctc(現在)] ＋ lam · [ln P_vlm(重讀) − ln P_vlm(原文)] ×（換掉的段數比例）＋ gam ·（屬於字典標籤的字數增減，有給 lab 才算），要大於 tau1；
    點陣字的 0 中間有斜線，第二讀者常看成 8（標過的 309 頁：0 → 8 改錯 5 次、改對 1 次；8 → 0 改對 6 次、改錯 0 次）→ 每一個 0 → 8 扣 z8。
    去空白後相同就不動（保留原本的空白）。整行一起換會讓一個字的好處夾帶別的錯字（「頁→页」的分數把「序→房」也帶進來）。"""
    import difflib
    import lexfix33 as lf
    from metric33 import nv
    from trad import to_trad
    if not len(M):                                         # 接回來的行沒有機率 → 沒有證據，不改
        return t
    q = q and dict(q, t=plain(q["t"], t))
    t2 = lf.fix(t, names, M, words, wset, tau0) if tau0 is not None else t
    if tau0 is not None and lat:
        t2 = lf.lat_fix(t2, names, M, *lat, 1.0)           # 外文標籤字典（門檻在國外訓練頁選的）
    if q is None or not q["t"].strip() or nv(q["t"]) == nv(t2) or lam is None:
        return t2
    ix = {c: k + 1 for k, c in enumerate(names)}
    P = np.concatenate([M.astype(np.float64), np.full((len(M), 1), 1e-9)], 1)

    def lp(x):
        a = [ix.get(to_trad(c), P.shape[1] - 1) for c in "".join(x.split())]
        return -1e3 if not a else -1e6 if len(a) > len(M) else lf.logp(P, a)       # 比 CTC 的格數還長 → 不可能
    n = to_trad(q["t"]); b0, dv = lp(t2), q["s1"] - q["s0"]; h0 = label_chars(t2, lab) if lab else 0
    diff = lambda a, b: [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != "equal"]      # noqa: E731
    ops, nr = diff(t2, n), max(1, len(diff(t, q["t"])))    # 段數用原始輸出算：繁簡不同也佔一份分數，但不會真的換

    def put(o):
        out, p = "", 0
        for x in o:
            out += t2[p:x[1]] + n[x[3]:x[4]]; p = x[2]
        return out + t2[p:]

    def score(c, m, os_):
        n08 = sum(x == "0" and y == "8" for o in os_ if o[2] - o[1] == o[4] - o[3] for x, y in zip(t2[o[1]:o[2]], n[o[3]:o[4]]))
        return lp(c) - b0 + lam * dv * min(1, m / nr) + (gam * (label_chars(c, lab, t2) - h0) if lab else 0) - z8 * n08
    good = [o for o in ops if nv(put([o])) != nv(t2) and score(put([o]), 1, [o]) > tau1]
    C = [(tau1, t2), (score(n, nr, ops), n)] + ([(score(put(good), len(good), good), put(good))] if good else [])
    return phone0(t2, max(C, key=lambda x: x[0])[1])


def tune(a):
    import re
    from accept33 import doc
    import lexfix33 as lf
    words = lf.lexicon(); wset = set(words); lat = lf.lat_lexicon()
    kv = lambda s: dict(x.split("=", 1) for x in s.split(","))     # noqa: E731
    data, gts, rrs, prs, D = kv(a.data), kv(a.gt), kv(a.rr), kv(a.probs), {}
    for pre, f in data.items():
        g = json.loads(Path(gts[pre]).read_text(encoding="utf-8"))["docs"]
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            did = re.sub(r"#p\d+$", "", r["id"])
            did = did if did in g else did.split("_", 1)[1]             # 國內 GT 的文件名沒有批次前綴（b3_s1_046 → s1_046）
            fr, fp = Path(rrs[pre]) / (r["id"].replace("#", "_") + ".json"), Path(prs[pre]) / (r["id"].replace("#", "_") + ".npz")
            if did in g and fr.exists() and fp.exists():
                D.setdefault(pre, []).append((did, g[did]["pairs"], r["lines"], json.loads(fr.read_text(encoding="utf-8")), lf.load_probs(prs[pre], r["id"])))
    grid = [("原本", None, None, 0), ("字典", 2.5, None, 0), ("只用重讀", None, "vlm", 0)]
    grid += [(f"λ={lam} τ1={t1}", 2.5, lam, t1) for lam in (0.25, 0.5, 1.0, 2.0, 4.0) for t1 in (0.0, 2.0, 5.0)]
    for name, t0, lam, t1 in grid:
        row, show = [], []
        for pre, X in D.items():
            z = [0] * 4
            for did, pairs, L, Q, C in X:
                L2 = [dict(l, text=q["t"] or l["text"]) if lam == "vlm" else dict(l, text=arbit(l["text"], q, c[0], c[1], words, wset, t0, lam, t1, lat)) for l, q, c in zip(L, Q, C)]
                d = doc(pairs, L2)
                z[0] += len(d["gt"]); z[1] += sum(d["k"]); z[2] += sum(d["v"]); z[3] += sum(x and y for x, y in zip(d["k"], d["v"]))
                if name == a.show:
                    show += [(pre, did, x["text"], y["text"]) for x, y in zip(L, L2) if x["text"] != y["text"]] + [(pre, did, "沒讀到", q, round(s)) for q, s in d["miss"]]
            row.append(f"{pre}：key {100 * z[1] / z[0]:.1f} 值 {100 * z[2] / z[0]:.1f} 兩者 {100 * z[3] / z[0]:.1f}")
        print(f"{name:16s}", "　".join(row), flush=True)
        for s in show:
            print("     ", *s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["read", "tune"])
    ap.add_argument("--data", required=True); ap.add_argument("--out", default=""); ap.add_argument("--model", default="D:/p33/models/Qwen3-VL-4B-Instruct")
    ap.add_argument("--proc", default="", help="測試用：小模型借用別的處理器"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--cpu", type=int, default=0); ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--ctc", default="", help="給了就只重讀沒把握的行"); ap.add_argument("--gate", type=float, default=0.005)
    ap.add_argument("--rr", default=""); ap.add_argument("--probs", default=""); ap.add_argument("--gt", default=""); ap.add_argument("--show", default="")
    a = ap.parse_args(); sys.argv = sys.argv[:1]
    {"read": read, "tune": tune}[a.cmd](a)
