"""Phase 33（200）：在合成單據裡插進真實的「一般文字」（店名、地址、標語、品項、說明…），讓「不是標籤也不是值」的比例接近真實單據。
為什麼：真實訓練頁的一般文字佔 45%（國外）、61–66%（國內），合成的只有 20–32% → 模型看太少反例，會把一般文字當成標籤。
來源：只用訓練頁裡沒有被標成 key / 值的行，一次拿同一頁連續的幾行（保留原本的排法）。我們自己標的頁（國內第一、二批、國外訓練頁）直接用；
      公開資料集的「其他」照它們自己的標法（Tel: 03-… 常常算其他）→ 有字典標籤或冒號配對的行不用。
插入位置：頁首、頁尾，或中間沒有任何 key → 值 跨過去的地方；下面的行整個往下移。
python -I mixin33.py --in D:/p33/extra/synth_intl/train.jsonl --out …/train_n.jsonl --share 0.45 [--lang tw]"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_a, sys.argv = sys.argv, sys.argv[:1]
from post33 import colon, labels, prefix, wide            # noqa: E402
from metric33 import nk                                   # noqa: E402
R = random.Random(33)
LANG = {"sroie": "en", "wildreceipt": "en", "cord": "en", "funsd": "en", "xfund_de": "de", "xfund_fr": "fr", "xfund_es": "es", "xfund_it": "it", "xfund_pt": "pt", "xfund_ja": "ja", "xfund_zh": "cn", "vat": "cn", "sibr": "cn"}


def blocks(f, lang, own, L, cap=4000):
    """→ {語言: [[(文字, x0/W, 字高 ÷ 頁中位字高)…]…]}"""
    out = defaultdict(list)
    for l in open(f, encoding="utf-8"):
        r = json.loads(l); g = lang or LANG.get(r["ds"])
        if not g or not r["lines"]:
            continue
        used = {s[0] for s in r["spans"] if s[3] in (2, 3)} | set(x if isinstance(x, int) else x[0] for x in r.get("ign") or [])
        hs = sorted(x["box"][3] - x["box"][1] for x in r["lines"]); h, cur = hs[len(hs) // 2] or 1, []
        for i, x in enumerate(r["lines"]):
            t = x["text"].strip()
            ok = i not in used and len(t) >= 2 and (own or not (nk(t) in L or colon(t, L) or prefix(t, L) or re.search("[:：]", t)))
            if ok:
                cur.append((t, max(0.02, x["box"][0] / r["W"]), min(1.8, max(0.6, (x["box"][3] - x["box"][1]) / h))))
            if (not ok or len(cur) == 7 or i == len(r["lines"]) - 1) and cur:
                out[g].append(cur); cur = []
    for g in out:
        R.shuffle(out[g]); out[g] = out[g][:cap]
    return out


def insert(r, B, share):
    """一份合成單據 → 插到一般文字佔 share（每份在 ±0.15 內隨機）為止"""
    L, W = [dict(x) for x in r["lines"]], r["W"]
    use = {s[0] for s in r["spans"] if s[3] in (2, 3)}
    goal = min(0.8, max(0.05, share + R.uniform(-0.15, 0.15)))
    ent = defaultdict(list)
    for s in r["spans"]:
        ent[s[5]].append(s[0])
    hs = sorted(x["box"][3] - x["box"][1] for x in L); h = hs[len(hs) // 2] if hs else r["W"] / 40
    old, H = list(range(len(L))), r["H"]                   # old[i] = 原本的行號（插進來的 = None）
    for _ in range(12):
        n = len(L)
        if n - len(use) >= goal * n:
            break
        pos = {k: i for i, k in enumerate(old) if k is not None}
        b = [x["box"] for x in L]
        edge = sorted((q[1], q[3]) for q in b); cut, low = [0.0], edge[0][1] if edge else 0
        for y0, y1 in edge[1:]:                            # 沒有任何一行跨過的水平線
            if y0 > low:
                cut.append((y0 + low) / 2)
            low = max(low, y1)
        cut.append(low + 0.3 * h)
        cross = lambda y: any((min(b[pos[i]][1] for i in ent[k]) < y) != (max(b[pos[i]][3] for i in ent[v]) < y) for k, v in r["links"] if ent[k] and ent[v]) or any(len({b[pos[i]][1] < y for i in q}) > 1 for q in ent.values() if q)     # noqa: E731
        mid = [y for y in cut[1:-1] if not cross(y)]
        y = R.choices([cut[0], cut[-1], R.choice(mid) if mid else cut[-1]], [3, 4, 3])[0]
        blk = R.choice(B); blk = blk[:R.randint(1, len(blk))]
        yy, new = y + 0.4 * h, []
        for t, x, k in blk:
            hh = h * k; w = sum(2.0 if wide(c) else 1.04 for c in t) / 2 * hh
            if w > 0.96 * W:                               # 太寬 → 縮小字高（最多縮到 0.6 倍），再不行就截短
                q = max(0.6, 0.96 * W / w); hh *= q; w *= q
                while w > 0.96 * W and len(t) > 2:
                    t = t[:-1]; w = sum(2.0 if wide(c) else 1.04 for c in t) / 2 * hh
            x0 = min(x * W, 0.98 * W - w); new.append({"text": t, "box": [round(max(1.0, x0), 1), round(yy, 1), round(max(1.0, x0) + w, 1), round(yy + hh, 1)]}); yy += hh * R.uniform(1.25, 1.9)
        d = yy - y
        for x in L:
            if x["box"][1] >= y - 1e-6:
                x["box"] = [x["box"][0], round(x["box"][1] + d, 1), x["box"][2], round(x["box"][3] + d, 1)]
        i = sum(x["box"][1] < y for x in L) if y > 0 else 0
        i = next((j for j, x in enumerate(L) if x["box"][1] >= y), len(L)) if y > 0 else 0
        L[i:i] = new; old[i:i] = [None] * len(new); use = {j for j, k in enumerate(old) if k is not None and k in {s[0] for s in r["spans"] if s[3] in (2, 3)}}; H = max(H, int(max(x["box"][3] for x in L) + h))
    pos = {k: i for i, k in enumerate(old) if k is not None}
    sp = [[pos[s[0]], *s[1:]] for s in r["spans"]] + [[i, 0, len(L[i]["text"]), 0, -100, -1] for i, k in enumerate(old) if k is None]
    ign = [pos[x] if isinstance(x, int) else [pos[x[0]], *x[1:]] for x in r.get("ign") or []]
    return dict(r, lines=L, spans=sorted(sp), ign=ign, H=H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--share", type=float, required=True); ap.add_argument("--lang", default="")
    a = ap.parse_args(_a[1:]); sys.stdout.reconfigure(encoding="utf-8")
    L, B = labels(), defaultdict(list)
    for f, lang, own in ([("D:/p33/tw/b1v6f.jsonl", "tw", True), ("D:/p33/tw/b2v6f.jsonl", "tw", True)] if a.lang == "tw" else [("D:/p33/tw/intl_trainf.jsonl", "own", True), ("D:/p33/aligned/train.jsonl", "", False), ("D:/p33/tw/b1v6f.jsonl", "tw", True), ("D:/p33/tw/b2v6f.jsonl", "tw", True)]):
        for g, q in blocks(f, lang, own, L).items():
            B[g] += q
    print("一般文字的段數", {g: len(q) for g, q in B.items()})
    n = c0 = c1 = m0 = m1 = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for l in open(a.src, encoding="utf-8"):
            r = json.loads(l); g = a.lang or re.search(r"_([a-z]{2})_\d+$", r["id"])[1]
            q = insert(r, (B[g] or B["en"]) + (R.sample(B["own"], min(60, len(B["own"]))) if g == "en" else []), a.share) if r["lines"] else r
            for z, w in ((r, 0), (q, 1)):
                u = {s[0] for s in z["spans"] if s[3] in (2, 3)}
                if w:
                    c1 += len(z["lines"]) - len(u); m1 += len(z["lines"])
                else:
                    c0 += len(z["lines"]) - len(u); m0 += len(z["lines"])
            n += 1; fo.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"{n} 份：一般文字 {100 * c0 / m0:.0f}% → {100 * c1 / m1:.0f}%、平均 {m0 / n:.1f} → {m1 / n:.1f} 行 → {a.out}")


if __name__ == "__main__":
    main()
