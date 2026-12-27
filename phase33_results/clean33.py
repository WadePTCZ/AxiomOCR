"""Phase 33（274）：清訓練標籤。公開資料集與合成單據裡有很多「標籤: 值」整行被標成一般文字、整行值或不監督 → 等於教模型「不要切開」。原檔不動，另外寫一份。
python -I clean33.py mask --in a.jsonl,b.jsonl --out D:/p33/clean            看得出是「標籤: 值」（冒號）或「字典標籤 ＋ 數字」的一段，卻標成一般文字 / 沒有標籤的值 → 不監督（−100）；
                                                                               FATURA 整行的值（INVOICE ID INV16291505）→ 切成標籤 ＋ 值 ＋ 連結
    自己標的單據（ds = tw / intl）：這個標籤在這一份的答案裡有（第二聯重複、漏標）才改成不監督；其他是照規則不列的（印刷廠電話…），留著當反例；漏標的發票背面兩欄（LIST）補標。換標籤頁（swap）：自己的單據裡改掉的那幾行文字也一樣改
python -I clean33.py own --in D:/p33/aligned/train.jsonl --out D:/p33/clean/plr.jsonl      公開收據照片（WildReceipt、SROIE、CORD）→ 照我們的標註規則的弱標籤（ds = plr）：
    資料集本來標好的「標籤－值」照舊；其他行用 post33 的兩條切開規則（冒號、字典標籤 ＋ 數字）切成標籤 ＋ 值；剩下的整行：有把握是一般文字的（plain）→ 反例，其他不監督。< 3 組的不要"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]
from metric33 import nk                                   # noqa: E402
from post33 import colon, head, labels, prefix            # noqa: E402
from vlm33 import answers                                 # noqa: E402

KEY, VAL, NO = 2, 3, -100
HEAD = re.compile(r"\b(?:qty|quantity|quant|descr\w*|desc|price|amount|items?|disc|unit|cant|import\w*|preis|menge|prix|qt[eé]|prezzo|precio|total)\b", re.I)
LIST = {"國稅局全國免費服務專線", "檢舉貪瀆不法信箱"}       # 自己標的 20 / 16 份印了這兩欄，只有 13 / 11 份有列（同一批漏標）；標註規則是照列 → 補標


def trim(t, a, b, key):
    """去掉頭尾的空白、冒號、沒有成對的括號（(GST ID No: 000504664064) → GST ID No、000504664064）"""
    while a < b and (t[a].isspace() or t[a] in ":：" or key and t[a] in "(（" and not re.search("[)）]", t[a:b])):
        a += 1
    while a < b and (t[b - 1].isspace() or t[b - 1] in ":：" or not key and t[b - 1] in ")）" and not re.search("[(（]", t[a:b])):
        b -= 1
    return a, b


def cut(t, L):
    """→ [(key 起, 迄, 值起, 迄)…]，頭尾都修過、兩邊都要有字"""
    out = []
    for ka, kb, va, vb in colon(t, L) or prefix(t, L):
        k, v = trim(t, ka, kb, 1), trim(t, va, vb, 0)
        if k[1] > k[0] and v[1] > v[0] and nk(t[k[0]:k[1]]) and nk(t[v[0]:v[1]]):
            out.append((*k, *v))
    return out


def doubt(t, x):
    """切得出來但不可靠：值裡有稅率 / 含稅字樣（TOTAL INCLUDES 6% GST）、兩個字母以內的代號 ＋ 沒有數字的值（SR｜TEA）"""
    k, v = t[x[0]:x[1]], t[x[2]:x[3]]
    return bool(re.search(r"[@%]|\bincl|\bGST\b", v, re.I) or len(k.strip(".")) <= 2 and not re.search(r"\d", v))


def mask(r, L, A, same, c):
    T, new, linked, mine = r["lines"], [], {x for p in r["links"] for x in p}, r["ds"] in ("tw", "intl"); e = max([s[5] for s in r["spans"]] + [0]) + 1
    keys = {nk(T[s[0]]["text"][s[1]:s[2]]) for s in r["spans"] if s[3] == KEY} | {nk(k) for k, _ in A.get(r["doc"], [])}
    for s in r["spans"]:
        t = T[s[0]]["text"][s[1]:s[2]]; bad = len(t) > 3 and (s[3] == 0 or s[3] == VAL and s[5] not in linked and r["has"]["link"]); p = cut(t, L) if bad else []
        if not (bad and t.strip() in same if r["ds"] == "swap" else any(nk(t[x[0]:x[1]]) in keys | LIST for x in p) if mine else p):
            new.append(s); continue
        if mine:
            same.add(t.strip())
        if s[3] == VAL and r["ds"] == "fatura" or mine and any(nk(t[x[0]:x[1]]) in LIST for x in p):
            for x in p:
                new += [[s[0], s[1] + x[0], s[1] + x[1], KEY, NO, e], [s[0], s[1] + x[2], s[1] + x[3], VAL, NO, e + 1]]; r["links"].append([e, e + 1]); e += 2; c["切開"] += 1
        else:
            new.append([*s[:3], NO, *s[4:]]); c["不監督（原本是" + ("一般文字）" if s[3] == 0 else "整行值）")] += 1
    return dict(r, spans=sorted(new))


def plain(r, left, spans, L):
    """剩下的整行裡有把握是一般文字的（照我們的規則不列 → 反例）：店名、地址、沒有標籤的日期／時間／電話、沒有欄名的品項與金額、不帶數字的雜項文字。
    可能是漏標的標籤（有冒號、在字典裡、字典標籤開頭、右邊有數字）或它的值（左邊或正上方有這種標籤）→ 不算"""
    T, F = r["lines"], {}
    for s in r["spans"]:
        F.setdefault(s[0], s[4])
    B = [l["box"] for l in T]; tx = [l["text"] for l in T]; num = [bool(re.search(r"\d", t)) for t in tx]
    lab = {i for i in left if re.search(r"[:：](?!\d)|[:：]\s*$", tx[i]) or nk(tx[i]) in L or head(tx[i], 0, L) is not None}
    row = lambda i, j: min(B[i][3], B[j][3]) - max(B[i][1], B[j][1]) > .5 * min(B[i][3] - B[i][1], B[j][3] - B[j][1])      # noqa: E731
    col = [i for i, t in enumerate(tx) if not num[i] and len(t.split()) <= 4 and HEAD.search(t)]          # 欄名
    top, bot, ok = min([B[i][1] for i in col] + [1e9]), max(B[s[0]][3] for s in spans if s[3] == KEY) if any(s[3] == KEY for s in spans) else 1e9, set()      # 欄名（或合計）以上、最後一個標籤以下，中間是品項表
    for i in left:
        f, h = F.get(i, 0), B[i][3] - B[i][1]; same = [j for j in range(len(T)) if j != i and row(i, j)]
        L1 = max((j for j in same if B[j][2] <= B[i][0] + .5 * h), key=lambda j: B[j][2], default=None); R1 = min((j for j in same if B[j][0] >= B[i][2] - .5 * h), key=lambda j: B[j][0], default=None)
        up = [j for j in lab if j != i and 0 <= B[i][1] - B[j][3] < 1.5 * h and min(B[i][2], B[j][2]) > max(B[i][0], B[j][0])]
        if i in lab or L1 in lab or up or f in range(16, 24):
            continue
        if f in (1, 2, 3, 12, 13) or B[i][3] <= top and f >= 24 or (B[i][3] <= top or B[i][1] >= bot) and not num[i] and (R1 is None or not num[R1]):
            ok.add(i)
    return ok


def own(r, L):
    T, by, ent, lk, spans, links, e = r["lines"], defaultdict(list), defaultdict(list), {b: a for a, b in r["links"]}, [], [], 0
    on, left = {x for p in r["links"] for x in p}, []
    for s in r["spans"]:
        ent[s[5]].append(s)
        if s[5] in on and s[3] in (KEY, VAL):
            by[s[0]].append(s)
    good = lambda t: [x for x in cut(t, L) if not doubt(t, x)]     # noqa: E731
    use, done = set(), {}                                  # done：整行改用切開規則的（資料集標好的鍵值都包含在裡面、標籤一樣）
    for li, l in enumerate(T):
        p = good(l["text"]); q = by[li]
        if p and all(len(ent[s[5]]) == 1 and any(nk(l["text"][s[1]:s[2]]) == nk(l["text"][x[0]:x[1]]) if s[3] == KEY else x[2] <= s[1] + 1 and s[2] <= x[3] + 1 for x in p) for s in q) and all(ent[k][0][0] == ent[v][0][0] for v, k in lk.items() if any(s[5] in (k, v) for s in q)):
            done[li] = p; use |= {s[5] for s in q}
    for li, l in enumerate(T):
        t, z = l["text"], []
        for x in done.get(li, ()):
            z += [[li, x[0], x[1], KEY, NO, e], [li, x[2], x[3], VAL, NO, e + 1]]; links.append([e, e + 1]); e += 2
        if li not in done:
            for s in by[li]:
                a, b = trim(t, s[1], s[2], s[3] == KEY)
                if b > a and s[5] not in use:
                    z.append([li, a, b, s[3], NO, f"o{s[5]}"])
            pos = 0
            for a, b in sorted((s[1], s[2]) for s in z) + [(len(t), len(t))]:
                for x in good(t[pos:a]):
                    z += [[li, pos + x[0], pos + x[1], KEY, NO, e], [li, pos + x[2], pos + x[3], VAL, NO, e + 1]]; links.append([e, e + 1]); e += 2
                pos = max(pos, b)
        pos = 0; left += [li] * (not z and bool(t.strip()))
        for a, b in sorted((s[1], s[2]) for s in z) + [(len(t), len(t))]:
            u, v = trim(t, pos, a, 0) if a > pos else (0, 0)
            if v > u:
                spans.append([li, u, v, NO, NO, -1])
            pos = max(pos, b)
        spans += z
    neg = plain(r, left, spans, L); spans = [[*s[:3], 0, *s[4:]] if s[0] in neg else s for s in spans]
    old = {}
    for s in spans:                                        # 原本的實體編號 → 新的
        if isinstance(s[5], str):
            s[5] = old.setdefault(s[5], e + len(old))
    links += [[old[f"o{a}"], old[f"o{b}"]] for a, b in r["links"] if f"o{a}" in old and f"o{b}" in old]; ok = {x for p in links for x in p}
    for s in spans:
        if s[3] in (KEY, VAL) and s[5] not in ok:
            s[3], s[5] = NO, -1
    return {**{k: r[k] for k in ("split", "doc", "page", "crop", "image", "W", "H", "lines")}, "ds": "plr", "id": f"{r['id']}~r", "spans": sorted(spans), "links": links, "ign": [], "has": {"role": True, "field": False, "link": True, "row": False}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["mask", "own"]); ap.add_argument("--in", dest="src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args(_a[1:]); L, A, same = labels(), answers(), set()
    if a.cmd == "own":
        n = Counter()
        with open(a.out, "w", encoding="utf-8") as fo:
            for l in open(a.src, encoding="utf-8"):
                r = json.loads(l)
                if r["ds"] in ("wildreceipt", "sroie", "cord"):
                    q = own(r, L); n[r["ds"], "讀了"] += 1
                    if len(q["links"]) >= 3:
                        fo.write(json.dumps(q, ensure_ascii=False) + "\n"); n[r["ds"], "留下"] += 1; n[r["ds"], "組"] += len(q["links"])
        print(a.out, dict(n)); return
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for f in a.src.split(","):                             # 自己的單據要排在換標籤頁前面（same 由前往後累積）
        p = Path(f); o = Path(a.out) / "_".join(p.parts[-3:] if p.parent.name == "aligned" and p.parent.parent.name != "p33" else p.parts[-2:]); C = defaultdict(Counter)
        with open(o, "w", encoding="utf-8") as fo:
            for l in open(f, encoding="utf-8"):
                r = json.loads(l); C[r["ds"]]["份"] += 1; fo.write(json.dumps(mask(r, L, A, same, C[r["ds"]]), ensure_ascii=False) + "\n")
        print(o, {k: dict(v) for k, v in C.items()})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
