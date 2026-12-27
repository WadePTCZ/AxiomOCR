"""Phase 33（188）：OCR 讀字的損失是哪一類（train / val；每個 key / 值實體的「框內 OCR 字元」對 GT 文字）。
python -I ocrerr33.py → phase33_results/ocrerr33.json ＋ 畫面
類別（依序判斷，只看嚴格不相同的實體）：沒讀到（框附近沒有任何 OCR 文字）/ 只差標點符號 / 只差重音符號或大小寫 / 只差勾選框符號 /
  編輯相似度 ≥ 0.8（少數錯字）/ 0.5–0.8 / < 0.5（讀錯或框對不上）。另列最常見的替換字。"""
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "phase32_results"))
sys.path.insert(0, str(PROJ / "webapp"))
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
import gt32                                               # noqa: E402
from rapidfuzz.distance import Levenshtein                # noqa: E402

sys.argv = [sys.argv[0]]
from decomp33 import COMPLETE, fix, inter, nk, nv         # noqa: E402

BOXES = "□■☐☑☒✓✔√×口○●◯〇◎"


def nopunct(t):
    return "".join(c for c in t if unicodedata.category(c)[0] not in "PSZ")


def noacc(t):
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn").lower()


def one(args):
    (ds, doc), pages, it = args
    from PIL import Image
    g = gt32.load(it)
    with Image.open(it["image"]) as im:
        ow, oh = im.size
    sc = min(1.0, 2400 / max(oh, ow))
    ws, hs = (int(ow * sc), int(oh * sc)) if sc < 1 else (ow, oh)
    out = []
    linked = {x for l in g["links"] for x in l}
    for e in g["entities"]:
        if e["role"] not in ("key", "value") or e["id"] not in linked:
            continue
        nrm = nk if e["role"] == "key" else nv
        tx = nrm(e["text"])
        best = None
        for p in pages:
            x0, y0, x1, y1 = p["crop"] or [0, 0, ws, hs]
            u = p["W"] / max(1, x1 - x0)
            b = [(e["box"][0] * ws / ow - x0) * u, (e["box"][1] * hs / oh - y0) * u,
                 (e["box"][2] * ws / ow - x0) * u, (e["box"][3] * hs / oh - y0) * u]
            if min(b[2], p["W"]) <= max(b[0], 0) or min(b[3], p["H"]) <= max(b[1], 0):
                continue
            chars, whole = [], []
            for sg in p["segs"]:
                sb = sg["box"]
                h = sb[3] - sb[1]
                it_ = inter(sb, b)
                if it_ <= 0:
                    continue
                if it_ / max(1.0, (sb[2] - sb[0]) * h) >= 0.5:
                    whole.append(sg["text"])
                yc = (sb[1] + sb[3]) / 2
                if not (b[1] - 0.2 * h <= yc <= b[3] + 0.2 * h):
                    continue
                L = max(1, len(sg["text"]))
                chars += [ch for k, ch in enumerate(sg["text"])
                          if b[0] - 0.3 * h <= sb[0] + (sb[2] - sb[0]) * (k + 0.5) / L <= b[2] + 0.3 * h]
            for t in ("".join(chars), "".join(whole)):
                t = nrm(t)
                if best is None or Levenshtein.normalized_similarity(t, tx) > Levenshtein.normalized_similarity(best, tx):
                    best = t
        if best is None:
            continue
        r = Levenshtein.normalized_similarity(best, tx)
        if best == tx:
            c = "same"
        elif not best:
            c = "missed"
        elif nopunct(best) == nopunct(tx) and nopunct(tx):
            c = "punct"
        elif noacc(nopunct(best)) == noacc(nopunct(tx)) and nopunct(tx):
            c = "accent_case"
        elif not nopunct(tx) or all(ch in BOXES or unicodedata.category(ch)[0] in "PS" for ch in tx):
            c = "symbol_only"
        elif r >= 0.8:
            c = "few"
        elif r >= 0.5:
            c = "some"
        else:
            c = "bad"
        subs = [(tx[o.src_pos] if o.tag != "insert" else "", best[o.dest_pos] if o.tag != "delete" else "")
                for o in Levenshtein.editops(tx, best)] if c in ("punct", "accent_case", "few") else []
        out.append((e["role"], c, subs, len(tx), tx[:40], best[:40]))
    return ds, out


def main():
    man = {}
    for it in json.loads(Path("D:/p32/manifest.json").read_text(encoding="utf-8"))["items"]:
        it["image"] = fix(it["image"]); it["ann"] = {k: fix(v) for k, v in it["ann"].items()}
        man[(it["ds"], it["id"])] = it
    recs = defaultdict(list)
    for sp in ("train", "val"):
        for line in open(f"D:/p32/aligned/{sp}.jsonl", encoding="utf-8"):
            d = json.loads(line)
            if d["ds"] in COMPLETE:
                recs[(d["ds"], d["doc"])].append({k: d[k] for k in ("segs", "crop", "W", "H")})
    cnt = defaultdict(Counter); subs = defaultdict(Counter); ex = defaultdict(lambda: defaultdict(list))
    with Pool(12) as pool:
        for ds, out in pool.imap_unordered(one, [(k, v, man[k]) for k, v in recs.items()], chunksize=8):
            for role, c, sb, n, tx, bt in out:
                cnt[(ds, role)][c] += 1
                for a, b in sb:
                    subs[ds][(a, b)] += 1
                if c in ("bad", "some", "few", "missed", "symbol_only") and len(ex[ds][c]) < 8:
                    ex[ds][c].append((role, tx, bt))
    cats = ["same", "punct", "accent_case", "symbol_only", "few", "some", "bad", "missed"]
    print("ds       role    n    " + "  ".join(f"{c:>11s}" for c in cats))
    res = {}
    for ds in COMPLETE:
        for role in ("key", "value"):
            c = cnt[(ds, role)]; n = max(1, sum(c.values()))
            res[f"{ds}|{role}"] = {k: c[k] for k in cats} | {"n": n}
            print(f"{ds:9s}{role:6s}{n:5d} " + "  ".join(f"{100 * c[k] / n:10.1f}%" for k in cats))
    for ds in COMPLETE:
        print(ds, "常見替換（GT→OCR）", [f"{a or '∅'}→{b or '∅'} {n}" for (a, b), n in subs[ds].most_common(22)])
    (HERE / "ocrerr33.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    json.dump({d: dict(v) for d, v in ex.items()}, open("D:/p33/ocrerr_examples.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
