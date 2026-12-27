"""Phase 33（210）：真實版面換標籤 —— 標好的真實單據，版面與一般文字不動，欄位名稱換成同一種值型態的其他名稱（types33、labels33），數字重抽、文字值換成別份單據的真實值。
為什麼：沒看過的標籤是最大的錯誤來源。合成單據標籤多、但版面不真；真實單據版面真、但照我們規則標的只有 141 份，標籤會被背起來 → 換掉標籤，模型只能靠版面與語意判斷。
作法（同「把一個欄位的關鍵片語換成另一個欄位的」這類擴增）：
  1. 每個 key 的型態（types33 有這個標籤 → 照表；沒有 → 看它的值：日期、金額、編號、電話…）→ 從同語言、同型的標籤抽一個寬度 0.5–1.6 倍的；大寫、字距照原本的樣子
  2. 值：日期 → 合法的別的日期；其他數字 → 逐位重抽（格式不變）；沒有數字的文字 → 一半換成同語言別份單據的值（寬度 0.5–1.5 倍）
  3. 行框的寬度照文字寬度縮放（整行都是值而且在右半邊 → 右緣不動）；會壓到右邊那一行 → 這一行不換
key 跨好幾段的（雙語上下兩行…）不換。沒有看驗證頁與驗收集。
python -I swap33.py --in D:/p33/x/tr_tw/train.jsonl,D:/p33/x/tr_intl/train.jsonl --n 14 --ds swap --out D:/p33/extra/swap/own.jsonl [--show 3]"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]
import types33                                            # noqa: E402
from metric33 import nk, nv                               # noqa: E402
from mixin33 import LANG                                  # noqa: E402
from post33 import CUR, wide                              # noqa: E402
from synth33 import CONF                                  # noqa: E402
from trad import to_trad                                  # noqa: E402

R = random.Random(20261227)
MON = "jan feb mar apr may jun jul aug sep oct nov dec".split()
W = lambda t: sum(2.0 if wide(c) else 1.0 for c in t)     # noqa: E731


def kind(v):
    t = nv(v)
    if "@" in t:
        return "email"
    if not re.search(r"\d", t):
        return "org" if re.search(r"公司|商行|企業|商店|Ltd|Inc\b|GmbH|S\.?A\.?\b|LLC|Bhd", t, re.I) else "text"
    if re.search(r"\d{1,4}[年./-]\d{1,2}[月./-]\d{1,4}|\d{1,2}[月년월]|\d{1,2}[-/ ]?(?:%s)[a-z]*[-/ ,.]*\d" % "|".join(MON), t, re.I):
        return "date"
    if re.fullmatch(r"\d{1,2}[:：時时]\d{2}.*", t):
        return "time"
    if "%" in t:
        return "pct"
    if re.match(rf"^-?{CUR}", t) or re.fullmatch(r"[-(]?\d{1,3}(?:[,.]\d{3})+(?:[.,]\d{1,2})?[元円원)€]*|[-(]?\d+[.,]\d{2}[元円원)€]*|\d+[元円원]", t):
        return "amount"
    if re.fullmatch(r"[+(]?\d[\d()\-–/#~轉]{7,}", t) and re.search(r"[-()+–]", t):
        return "tel"
    if re.fullmatch(r"\d{1,4}(?:\.\d+)?\D{0,3}", t):
        return "qty"
    return "addr" if re.search(r"[市縣區路街巷].*\d|\d+\s*(?:street|st\b|road|rd\b|ave|jalan)", t, re.I) and len(t) > 8 else "code" if sum(c.isdigit() for c in t) >= .4 * len(t) else "text"


def pools():
    """→ {語言: {型態: [標籤…]}}：types33 為主（同一個標籤可以在好幾種單據出現 → 常見的抽多一點），labels33 的開放詞彙當少數"""
    P = defaultdict(lambda: defaultdict(list))
    for g, ts in types33.load().items():
        for d in ts:
            for f in d["fields"] + d["cols"]:
                P[g]["text" if f[3] else f[2]] += [to_trad(t) for t in f[0]]
            P[g]["amount"] += [to_trad(t) for t in d["fees"]]
    return P, json.loads(Path("D:/p33/extra/labels/x.json").read_text(encoding="utf-8"))


def lang(r, words):
    """文件的語言：資料集固定的照表；其他看標籤在哪一種語言的詞彙裡最多"""
    if r["ds"] in LANG or r["ds"] == "tw":
        return LANG.get(r["ds"], "tw")
    t = "".join(l["text"] for l in r["lines"]); n = Counter()
    if len(re.findall("[가-힣]", t)) > 5:
        return "ko"
    if len(re.findall("[ぁ-ヿ]", t)) > 5:
        return "ja"
    if len(re.findall("[㐀-鿿]", t)) > .2 * len(t):
        return "cn"
    for li, a, b, ro, *_ in r["spans"]:
        if ro == 2:
            k = nk(r["lines"][li]["text"][a:b]).lower()
            for g in ("en", "de", "fr", "es", "it", "pt"):
                n[g] += k in words[g]
    return n.most_common(1)[0][0] if n and n.most_common(1)[0][1] else "en"


def digits(t):
    out = []
    for i, c in enumerate(t):
        out.append(c if not c.isdigit() or not c.isascii() else R.choice("123456789") if c != "0" and not (i and t[i - 1].isdigit()) else c if c == "0" and R.random() < .6 else R.choice("0123456789"))
    return "".join(out)


def date(t):
    """數字 > 31 的當年份（最後兩位重抽），其他照原本的大小換成合法的月 / 日"""
    def f(m):
        s = m[0]; v = int(s)
        if len(s) >= 5:
            return digits(s)
        if len(s) >= 3:
            return s[:-1] + R.choice("0123456789")
        return str(R.randint(1, 12) if v <= 12 else R.randint(13, 28) if v <= 31 else R.randint(32, 59)).zfill(len(s))
    return re.sub(r"\d+", f, t)


def like(new, old):
    """大小寫、中文字距照原本的"""
    if re.search("[A-Z]", old) and old == old.upper():
        new = new.upper()
    if re.search("[㐀-鿿] [㐀-鿿]", old) and all(map(wide, new)):
        new = (" " * max(1, len(re.search("[㐀-鿿]( +)[㐀-鿿]", old)[1]))).join(new)
    return new


def swap(r, P, X, words, vals, p, noise, KO, to=()):
    g, L = lang(r, words), r["lines"]; ent = defaultdict(list); new_g = R.choice(to) if to else g      # new_g = 新標籤的語言（--to：整份換成別的語言；型態仍然照原本的語言判斷）
    for s in r["spans"]:
        if s[3] in (2, 3):
            ent[s[5]].append(s)
    T = {e: " ".join(L[s[0]]["text"][s[1]:s[2]] for s in q) for e, q in ent.items()}; val = defaultdict(list)
    for a, b in r["links"]:
        val[a].append(b)
    lock = {x if isinstance(x, int) else x[0] for x in r.get("ign") or []}; seen = {nk(t) for e, t in T.items() if ent[e][0][3] == 2}; new = {}
    for e, q in ent.items():
        t = T[e]; li, a, b = q[0][:3]
        if q[0][3] == 2:
            if len(q) > 1 or R.random() > p or not re.search(r"[^\W\d_]", t) or len(nk(t)) == 1 and R.random() < .6:
                continue
            c = Counter(kind(T[v]) for v in val.get(e, []) if v in T); k = R.choice(KO[g][nk(t).lower()]) if nk(t).lower() in KO[g] else c.most_common(1)[0][0] if c else R.choice(["text", "text", "code", "date", "person"])
            if k == "qty":                                 # 不認得的標籤 ＋ 單純的小數字：金額、數量、編號都有可能
                k = R.choice(["qty", "amount", "amount", "code"])
            elif k == "text" and R.random() < .25:
                k = "person"
            w0 = W(t)
            for _ in range(30):
                n = R.choice(X[new_g].get(k) or X[new_g]["text"]) if new_g in X and R.random() < .15 else R.choice(P[new_g][k] or P[new_g]["text"])
                if nk(n) not in seen and .5 * w0 <= W(n) <= max(1.6 * w0, w0 + 4):
                    seen.add(nk(n)); new[li, a, b] = like(n, t); break
        else:
            for li, a, b, *_ in q:
                s = L[li]["text"][a:b]
                if re.search(r"\d", s):
                    new[li, a, b] = date(s) if kind(s) == "date" else digits(s)
                elif len(q) == 1 and R.random() < .5 and len(s) > 1 and vals[g]:
                    for _ in range(20):
                        n = R.choice(vals[g])
                        if .5 * W(s) <= W(n) <= 1.5 * W(s):
                            new[li, a, b] = like(n, s); break
    rows, out, sp = defaultdict(list), [dict(l) for l in L], []
    for s in r["spans"]:
        rows[s[0]].append(s)
    n = 0
    for li, l in enumerate(L):
        t, q, y, pos, z = l["text"], sorted(rows[li], key=lambda s: s[1]), "", 0, []
        if li not in lock and any((li, s[1], s[2]) in new for s in q):
            for s in q:
                y += t[pos:s[1]]; m = new.get((li, s[1], s[2]), t[s[1]:s[2]])
                if (li, s[1], s[2]) in new and s[3] == 2 and noise:
                    m = "".join(R.choice(CONF[c]) if c in CONF and R.random() < noise else c for c in m)
                z.append([li, len(y), len(y) + len(m), *s[3:]]); y += m; pos = s[2]
            y += t[pos:]; b = l["box"]; w = (b[2] - b[0]) * W(y) / max(1.0, W(t)); right = all(s[3] == 3 for s in q) and b[0] > .5 * r["W"]
            nb = [b[2] - w, b[1], b[2], b[3]] if right else [b[0], b[1], b[0] + w, b[3]]
            h = b[3] - b[1]; same = [x["box"] for j, x in enumerate(L) if j != li and min(x["box"][3], b[3]) - max(x["box"][1], b[1]) > .5 * min(h, x["box"][3] - x["box"][1])]
            hi = min([x[0] for x in same if x[0] >= b[2] - .3 * h] + [r["W"]]); lo = max([x[2] for x in same if x[2] <= b[0] + .3 * h] + [0])
            if nb[2] - hi > .12 * w or lo - nb[0] > .12 * w:
                z = []
            else:
                nb[2], nb[0] = min(nb[2], max(hi, b[2])), max(nb[0], min(lo, b[0])); out[li] = {"text": y, "box": [round(v, 1) for v in nb]}; n += 1
        sp += z or rows[li]
    return dict(r, lines=out, spans=sorted(sp)), n, new_g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=1); ap.add_argument("--ds", default="", help="輸出的資料集名稱（空 = 照原本的，保留它的來源標記）")
    ap.add_argument("--only", default="", help="只取這些資料集（開頭相符）"); ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--to", default="", help="新標籤的語言（逗號分開，每份隨機一種）；extra/labels/eu.txt 另有 nl、pl、cs、sv、da、no、fi、ro、hu、tr")
    a = ap.parse_args(_a[1:]); sys.stdout.reconfigure(encoding="utf-8")
    P, X = pools(); to = [x for x in a.to.split(",") if x]
    if to:
        for l in Path("D:/p33/extra/labels/eu.txt").read_text(encoding="utf-8").splitlines():
            if "|" in l and l[0] != "#":
                g, k, v = l.split("|"); P[g][k] += [x.strip() for x in v.split(",") if x.strip()]
    words = {g: {nk(t).lower() for q in k.values() for t in q} for g, k in P.items()}
    KO = {g: defaultdict(list) for g in P}
    for g, k in P.items():
        for x, q in k.items():
            for t in q:
                KO[g][nk(t).lower()].append(x)
    D = [r for f in a.src.split(",") for r in map(json.loads, open(f, encoding="utf-8")) if r["links"] and (not a.only or r["ds"].startswith(tuple(a.only.split(","))))]
    vals = defaultdict(list)
    for r in D:
        g = lang(r, words)
        for li, x, y, ro, *_ in r["spans"]:
            v = r["lines"][li]["text"][x:y]
            if ro == 3 and len(v) > 1 and not re.search(r"\d", v):
                vals[g].append(v)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); C, K, ch, tot = Counter(), set(), 0, 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for i in range(a.n):
            for r in D:
                q, n, g = swap(r, P, X, words, vals, R.choice([.5, .8, 1, 1]), R.choice([0, 0, .01, .03]), KO, to); ch += n; tot += len(q["lines"]); C[g] += 1
                q["id"], q["doc"], q["image"] = f"{r['id']}~w{i}", f"{r['doc']}~w{i}", ""
                if a.ds:
                    q["ds"] = a.ds
                t = defaultdict(str)
                for s in q["spans"]:
                    t[s[5]] += (" " if s[5] in t else "") + q["lines"][s[0]]["text"][s[1]:s[2]]
                K |= {nk(t[x]) for x, _ in q["links"]}; fo.write(json.dumps(q, ensure_ascii=False) + "\n")
                if i == 0 and a.show > sum(C.values()) - 1:
                    print("==", q["id"], g); print([(x["text"], y["text"]) for x, y in zip(r["lines"], q["lines"]) if x["text"] != y["text"]][:40])
    print(sum(C.values()), "份，換了", f"{ch / tot:.0%} 的行，標籤", len(K), "種", dict(C.most_common()), "→", a.out)


if __name__ == "__main__":
    main()
