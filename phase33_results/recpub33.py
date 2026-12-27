"""Phase 33（249）：公開資料集（只用訓練部分）有標準答案的真實文字行 → 辨識模型的訓練資料（格式同 recft33.py 的 .npz，多一欄 hard：原模型讀錯的行 = 1）。
一個 OCR 行的正確文字 = 高度重疊 ≥ 50%、水平有重疊的標註字詞，由左到右接起來；要整行都對得上才用：
  · 標註字詞的左右邊界和 OCR 框差 ≤ 0.7 個行高（框切掉一半的行不用）
  · 去空白、全半形 / 繁簡 / 大小寫統一之後，和原模型的讀法相似度 ≥ 0.55（避免對到別行）
  · 原模型讀錯的行只用人工標註的四個資料集（HUMAN）；XFUND、SIBR、增值稅發票的標註是機器讀的，抽看發現常常是標註錯
  · 只差標點的行不用（各資料集標點的習慣不同，不知道誰對）
標籤的字：和讀法相同的字 → 用標註的繁簡與大小寫（SROIE 的標註全部寫成大寫 → 用讀法的大小寫）、讀法的全半形；空白照讀法的，換掉的字用標註的。
python -I recpub33.py --out D:/p33/recft/pub.npz [--easy 5000] [--jobs 4]
python -I recpub33.py own --out D:/p33/recft/own.npz --sets tr_tw,tr_intl        自己標的訓練單據：答案沒讀到、但有一行很像（編輯距離 ≤ 40%）→ 把那一段換成答案"""
import argparse
import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "webapp", HERE.parent / "phase32_results"):
    sys.path.insert(0, str(p))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
import cv2                                                # noqa: E402
import numpy as np                                        # noqa: E402
import align33 as al                                      # noqa: E402
import gt32                                               # noqa: E402
from rapidfuzz.distance import Levenshtein                # noqa: E402
from recft33 import chars, h48, pack                      # noqa: E402
from second33 import crop                                 # noqa: E402
from trad import to_trad                                  # noqa: E402
sys.argv = _a
HUMAN = ("cord", "funsd", "sroie", "wildreceipt")
CJ = re.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
key = lambda c: to_trad(unicodedata.normalize("NFKC", c)).lower()                                                 # noqa: E731
punct = lambda s: re.sub(r"[\W_]", "", s)                                                                         # noqa: E731


def infix(k, t):
    """t 裡面最像 k 的一段（編輯距離最小；一樣小取長度最接近 k 的）→ (距離, 起, 迄)"""
    D = [(0, j) for j in range(len(t) + 1)]                # (距離, 這一段的起點)
    for i, c in enumerate(k):
        E = [(i + 1, 0)]
        for j, d in enumerate(t):
            E.append(min((D[j][0] + (c != d), D[j][1]), (D[j + 1][0] + 1, D[j + 1][1]), (E[j][0] + 1, E[j][1]), key=lambda z, i=i, j=j: (z[0], abs(j - z[1] - i))))
        D = E
    d, s, e = min(((d, s, j) for j, (d, s) in enumerate(D)), key=lambda z: (z[0], abs(z[2] - z[1] - len(k)))); return d, s, e


def merge(o, g, upper=False):
    """o = 原模型的讀法、g = 標註（都含空白）→ 標籤"""
    O, G = [(c, i > 0 and o[i - 1] == " ") for i, c in enumerate(o) if c != " "], [(c, i > 0 and g[i - 1] == " ") for i, c in enumerate(g) if c != " "]; out = []
    for op in Levenshtein.opcodes([key(c) for c, _ in O], [key(c) for c, _ in G]):
        if op.tag == "equal":
            for (a, sa), (b, _) in zip(O[op.src_start:op.src_end], G[op.dest_start:op.dest_end]):
                n = unicodedata.normalize; same = n("NFKC", a) == n("NFKC", b) or upper and n("NFKC", a).lower() == n("NFKC", b).lower(); out.append((" " if sa else "") + (a if same else b))
        else:
            for k, (b, sb) in enumerate(G[op.dest_start:op.dest_end]):
                sa = k == 0 and op.src_start < len(O) and op.src_end > op.src_start and O[op.src_start][1]; out.append((" " if sb or sa else "") + b)
    return "".join(out).strip()


def page(it):
    ds = it["ds"]; f = Path("D:/p33/extra/sibr/ocr" if "g" in it else "D:/p32/ocr/trainval") / f"{ds}__{it['id']}.json"
    if not f.exists():
        return ds, [], 0
    o = json.loads(f.read_text(encoding="utf-8"))
    if len(o["pages"]) != 1:
        return ds, [], 0
    im = cv2.imdecode(np.fromfile(it["image"], np.uint8), 1); oh, ow = im.shape[:2]; pg = o["pages"][0]; sc = min(1.0, 2400 / max(oh, ow)); ws, hs = (int(ow * sc), int(oh * sc)) if sc < 1 else (ow, oh)
    if sc < 1:
        im = cv2.resize(im, (ws, hs), interpolation=cv2.INTER_AREA)
    if im.shape[:2] != (pg["height"], pg["width"]):
        im = cv2.resize(im, (pg["width"], pg["height"]), interpolation=cv2.INTER_CUBIC)
    g = it.get("g") or gt32.load(it); W = {e["id"]: e["words"] for e in g["entities"]} if "g" in it else al.words_of(it, g); fx, fy = pg["width"] / ow, pg["height"] / oh
    ws_ = [((b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy), t.strip()) for w in W.values() for b, t in w if t.strip()]; L, n = [], 0
    for l in pg["lines"]:
        t = (l.get("text") or "").strip(); x0, y0, x1, y1 = l["box"]; h = max(1.0, y1 - y0)
        if len(t) < 2 or x1 - x0 < h * 0.8 or h < 9:
            continue
        q = [(b, u) for b, u in ws_ if min(y1, b[3]) - max(y0, b[1]) >= 0.5 * min(h, b[3] - b[1]) and min(x1, b[2]) - max(x0, b[0]) > 0.3 * min(x1 - x0, max(1.0, b[2] - b[0])) and b[3] - b[1] < 2.2 * h]; q.sort()
        if not q or abs(min(b[0] for b, _ in q) - x0) > 0.7 * h or abs(max(b[2] for b, _ in q) - x1) > 0.7 * h or any(a[0][2] - b[0][0] > 0.5 * h for a, b in zip(q, q[1:])):
            continue                                       # 最後一個條件：字詞互相重疊 = 上下兩列混在一起
        s = q[0][1]
        for (_, a), (_, b) in zip(q, q[1:]):
            s += ("" if CJ.search(a[-1]) and CJ.search(b[0]) else " ") + b
        a, b = "".join(map(key, t.replace(" ", ""))), "".join(map(key, s.replace(" ", ""))); n += 1
        if Levenshtein.normalized_similarity(a, b) < 0.55 or a != b and punct(a) == punct(b) or ds == "sroie" and re.search("[a-z]", t) and a != b:
            continue
        m = merge(t, s, ds == "sroie"); hard = int(a != b); c = crop(im, l)
        if min(c.shape[:2]) >= 9 and c.shape[1] / c.shape[0] < 20 and len(m) >= 2:
            L.append((h48(np.ascontiguousarray(c)), m, hard, t))
    return ds, L, n


def public(a):
    M = [{**it, "image": al.fix(it["image"]), "ann": {k: al.fix(v) for k, v in it.get("ann", {}).items()}} for it in json.loads(Path("D:/p32/manifest.json").read_text(encoding="utf-8"))["items"]] + json.loads(Path("D:/p33/extra/sibr/items.json").read_text(encoding="utf-8"))
    use = {(r["ds"], r["doc"]) for f in ("D:/p33/aligned/train.jsonl", "D:/p33/extra/sibr/aligned/train.jsonl") for r in map(json.loads, open(f, encoding="utf-8"))}            # 只有配對模型的訓練文件（驗證、測試的影像不碰）
    M = [it for it in M if it["split"] == "train" and (it["ds"], it["id"]) in use and it["ds"] != "fatura"]; random.Random(0).shuffle(M); t0 = time.time(); H, E, N, D = [], [], Counter(), Counter(); C = set(chars())
    with Pool(a.jobs) as pool:
        for ds, L, n in pool.imap_unordered(page, M, chunksize=8):
            N[ds] += n; D[ds, "份"] += 1
            for x, m, h, t in L:
                if all(c in C for c in m) and (not h or ds in HUMAN):
                    (H if h else E).append((x, m, ds, t)); D[ds, "錯" if h else "對"] += 1
    print({d: (D[d, "份"], N[d], D[d, "對"], D[d, "錯"]) for d in N}, "（份、行、讀對、讀錯）", f"{time.time() - t0:.0f} s"); py = random.Random(1); py.shuffle(E); py.shuffle(H); E = E[:a.easy]; Q = H + E
    pack([(x, m) for x, m, _, _ in Q], a.out, hard=np.array([1] * len(H) + [0] * len(E)), ds=np.array([d for _, _, d, _ in Q]), old=np.array([t for _, _, _, t in Q])); print(a.out, len(H), "行讀錯的 ＋", len(E), "行讀對的")
    for d in sorted(N):
        print(d, [(t, m) for _, m, e, t in H if e == d][:14])


def own(a):
    from rerec33 import page_image
    from vlm33 import answers
    A = dict(answers()); C = set(chars()); L, n = [], 0
    for s in a.sets.split(","):
        if s in ("v1tw", "v1intl"):                        # 第一輪驗收（現在是開發資料）：只給最後一版用，先在它上面選好配方才加
            A.update({k: [(p["key"], p["value"]) for p in v["pairs"]] for k, v in json.loads(Path(f"D:/p33/V/{s[2:]}.gt.json").read_text(encoding="utf-8"))["docs"].items()})
        for r in map(json.loads, open(f"D:/p33/{'r2' if s[:2] == 'v1' else 'x'}/{s}/pages.jsonl", encoding="utf-8")):
            d = re.sub(r"#p\d+$", "", r["doc"]); d = next((x for x in (d, d.split("_", 1)[-1]) if x in A), None)
            if d is None:
                print("沒有答案", r["doc"]); continue
            T = [("".join(map(key, l["text"].replace(" ", ""))), l) for l in r["lines"] if l.get("poly")]; im = page_image(r); done = {}
            for g in {x for p in A[d] for x in p if x and "□" not in x and "\n" not in x}:
                k = "".join(map(key, re.sub(r"[\s:：]", "", g)))
                if len(k) < 2 or any(k in t.replace(":", "") for t, _ in T):
                    continue
                n += 1; q = sorted((infix(k, t), j) for j, (t, _) in enumerate(T) if len(t) >= 0.6 * len(k))
                if not q or q[0][0][0] > max(1, 0.4 * len(k)) or len(q) > 1 and q[1][0][0] == q[0][0][0]:      # 差太多，或兩行一樣像（不知道是哪一行）
                    continue
                (_, b, e), j = q[0]; done.setdefault(j, []).append((b, e, re.sub(r"\s*[:：]\s*$", "", g)))
            for j, P in done.items():
                l = T[j][1]; t = l["text"]; ix = [i for i, c in enumerate(t) if c != " " for _ in key(c)]; P.sort()
                if len(ix) != len(T[j][0]) or any(p[1] > q[0] for p, q in zip(P, P[1:])):
                    continue
                u, last = "", 0
                for b, e, g in P:
                    b, e = ix[b], ix[e - 1] + 1; u += t[last:b] + merge(t[b:e], g); last = e
                u += t[last:]; c = crop(im, l)
                if all(x in C for x in u) and u != t and min(c.shape[:2]) >= 9 and c.shape[1] / c.shape[0] < 20:
                    L.append((h48(np.ascontiguousarray(c)), u, d, t))
    pack([(x, m) for x, m, _, _ in L], a.out, hard=np.ones(len(L), int), ds=np.array([d for _, _, d, _ in L]), old=np.array([t for _, _, _, t in L])); print(a.out, "沒讀到的答案", n, "→ 可用的行", len(L)); print([(t, m) for _, m, _, t in L][:60])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", nargs="?", default="public", choices=["public", "own"]); ap.add_argument("--out", required=True); ap.add_argument("--easy", type=int, default=5000); ap.add_argument("--jobs", type=int, default=4); ap.add_argument("--sets", default="tr_tw,tr_intl"); a = ap.parse_args(); {"public": public, "own": own}[a.what](a)
