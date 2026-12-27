"""Phase 33（192）：Commons 單據（GT 只有文字配對、沒有框）→ align33 的格式（行、span、連結）。
python -I align_tw33.py --gt <gt.json> --img <資料夾> --prefix b1 --ocr D:/p33/tw/ocr --ds tw --split train --out D:/p33/tw/b1.jsonl
每組 GT 配對（key 文字, 值文字）在 OCR 行裡找位置：
  候選 = 每一行裡與 key / 值最像的子字串（編輯相似度 ≥ 0.75；短於 3 個字要完全相同），值太長一行放不下就用連續幾行（同欄、上下相鄰）接起來；
  配對的代價 = 相似度的損失 ＋ 幾何距離（同一行右邊最好，其次正下方），全部配對用貪婪法依代價由小到大指派，每個字元區間只用一次（key 可以給好幾個值共用）。
  雙語標籤（「座位 Seat」）OCR 常分成兩行：先對到其中一半，再到附近（同一列相鄰或上下 ≤ 2.5 個字高）找另一半，兩段都算同一個 key。
  找不到的配對丟掉（OCR 沒讀到）。
  沒有任何配對用到的文字：--other 1 → 標成 other（實體編號 −1，不監督合併）：GT 列了每一組「標籤 → 值」，沒列的就不是配對的一部分；
  和「沒對到的配對」的 key / 值有點像的（相似度 ≥ 60）不標（−100），免得把 OCR 讀錯的 key 教成 other。不加 --other = 全部不標。
統計：對到的比例。這個對應只給訓練 / 分析用；評分（①②）只用 GT 的文字。"""
import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
from kv_neural import reading_order                        # noqa: E402
from metric33 import content, nv                           # noqa: E402
from rapidfuzz import fuzz                                 # noqa: E402
from rapidfuzz.distance import Levenshtein                 # noqa: E402


def cmap(t):
    """行文字 → (content 字串, 每個 content 字元在原文的索引)。"""
    s, ix = [], []
    for i, ch in enumerate(t):
        for c in content(ch):
            s.append(c); ix.append(i)
    return "".join(s), ix


def raw_find(q, line):
    """沒有字母 / 數字 / 漢字的標籤（#、¥、%）：直接找原文（只收前後都不是英數字的，免得 $ 對到金額前面的 $）"""
    t, q, out = line["text"], "".join(q.split()), []
    n = [unicodedata.normalize("NFKC", c) for c in t]
    w = [unicodedata.normalize("NFKC", c) for c in q]
    for i in range(len(t) - len(q) + 1):
        if n[i:i + len(q)] == w and not (i and content(t[i - 1])) and not (i + len(q) < len(t) and content(t[i + len(q)])):
            out.append((1.0, i, i + len(q)))
    return out


def near(a, b, wide):
    """b 接在 a 後面：同一列右邊（空隙 ≤ wide 個字高）或正下方（≤ 1.6 個字高、水平有重疊）"""
    h = max(1.0, min(a[3] - a[1], b[3] - b[1]))
    if min(a[3], b[3]) - max(a[1], b[1]) > 0.4 * h:
        return -0.5 * h < b[0] - a[2] < wide * h
    return -0.6 * h < b[1] - a[3] < 1.6 * h and min(a[2], b[2]) - max(a[0], b[0]) > -0.3 * h


def chain(q, lines, wide, maxn=6):
    """q 被 OCR 拆成好幾行：某一行的結尾 ＋（整行）＊ ＋ 某一行的開頭，內容一字不差 → [[(行, 起, 迄)…]…]"""
    out = []

    def go(rest, i, parts, used):
        for j, l in enumerate(lines):
            c, ix = l["_c"]
            if j in used or not c or len(out) > 40 or not near(lines[i]["box"], l["box"], wide):
                continue
            if c.startswith(rest):
                out.append(parts + [(j, ix[0], ix[len(rest) - 1] + 1)])
            elif rest.startswith(c) and len(parts) < maxn:
                go(rest[len(c):], j, parts + [(j, ix[0], ix[-1] + 1)], used | {j})
    for i, l in enumerate(lines):
        c, ix = l["_c"]
        for n in range(min(len(c), len(q) - 1), 0, -1):
            if c.endswith(q[:n]):
                go(q[n:], i, [(i, ix[len(c) - n], ix[-1] + 1)], {i})
    return out


def find(q, line, th=0.75):
    """content 字串 q 在這一行最像的子字串 → (相似度, 起, 迄)（原文索引）或 None。"""
    s, ix = line["_c"]
    if not q or not s:
        return []
    out = []
    p = s.find(q)
    while p >= 0:
        out.append((1.0, ix[p], ix[p + len(q) - 1] + 1))
        p = s.find(q, p + 1)
    if out or len(q) < 3:
        return out
    a = fuzz.partial_ratio_alignment(q, s)
    if a is None or a.dest_end <= a.dest_start:
        return []
    u, v = a.dest_start, a.dest_end
    sm = 1 - Levenshtein.distance(q, s[u:v]) / max(len(q), v - u)
    if sm < th:
        return []
    gone = {o.src_pos for o in Levenshtein.editops(q, s[u:v]) if o.tag == "delete"}
    n = 0                                                  # q 開頭 / 結尾沒對到的字：多半是 OCR 讀錯的那個字 → 緊鄰的字也框進來（登票金額 → 發票金額，不是只框「票金額」）
    while n in gone and u > 0 and ix[u - 1] == ix[u] - 1:
        u -= 1; n += 1
    n = len(q) - 1
    while n in gone and v < len(s) and ix[v] == ix[v - 1] + 1:
        v += 1; n -= 1
    return [(sm, ix[u], ix[v - 1] + 1)]


def grow(q, t, a, b, left=True, right=True):
    """對到的區間 t[a:b] 往兩邊補上 GT 原文 q 頭尾也有的標點 / 符號（$、括號、句點…）：content() 會去掉它們，但嚴格比對要一字不差。"""
    n = lambda c: unicodedata.normalize("NFKC", c)         # noqa: E731
    q = "".join(q.split())
    ok = [i for i, c in enumerate(q) if content(c)]
    if not ok:
        return a, b
    if left:
        for c in reversed(q[:ok[0]]):
            k = a - 1
            while k >= 0 and t[k].isspace():
                k -= 1
            if k < 0 or n(t[k]) != n(c):
                break
            a = k
    if right:
        for c in q[ok[-1] + 1:]:
            k = b
            while k < len(t) and t[k].isspace():
                k += 1
            if k >= len(t) or n(t[k]) != n(c):
                break
            b = k + 1
    return a, b


def multi(q, lines, i, th=0.8):
    """值跨好幾行：從第 i 行開始往下接（左緣相近、行距 < 1.5 個字高），接起來與 q 的相似度 ≥ th。"""
    s = lines[i]["_c"][0]
    if not s or len(s) >= len(q) or fuzz.partial_ratio(s, q) < 80:
        return None
    use, txt, cur = [i], s, lines[i]["box"]
    for _ in range(6):
        h = cur[3] - cur[1]
        nx = [j for j, l in enumerate(lines) if j not in use and l["_c"][0] and -0.5 * h < l["box"][1] - cur[3] < 1.5 * h
              and min(cur[2], l["box"][2]) > max(cur[0], l["box"][0])]
        if not nx:
            break
        j = min(nx, key=lambda j: abs(lines[j]["box"][0] - cur[0]) + abs(lines[j]["box"][1] - cur[3]))
        use.append(j); txt += lines[j]["_c"][0]; cur = lines[j]["box"]
        sm = 1 - Levenshtein.distance(q, txt) / max(len(q), len(txt))
        if sm >= th:
            return sm, use
        if len(txt) > 1.3 * len(q):
            break
    return None


def cost(lines, k, v):
    """key 位置 (行, 起, 迄) → 值位置：越小越好；不合理的位置 = None。"""
    a, b = lines[k[0]]["box"], lines[v[0]]["box"]
    ha = max(1.0, a[3] - a[1])
    if k[0] == v[0]:
        if v[1] >= k[2]:
            return 0.0 + 0.02 * (v[1] - k[2])
        gap = k[1] - v[2]                                  # 值在前、標籤在後：「2021/11/27發行」「…有效」→ 緊鄰的優先；其他標籤只有沒別的可選時才用
        return None if gap < 0 else (-0.2 if content(lines[k[0]]["text"][k[1]:k[2]]) in POST and gap <= 1 else 2.5 + 0.1 * gap)
    ka = a[0] + (a[2] - a[0]) * k[1] / max(1, len(lines[k[0]]["text"]))
    kb = a[0] + (a[2] - a[0]) * k[2] / max(1, len(lines[k[0]]["text"]))
    yo = min(a[3], b[3]) - max(a[1], b[1])
    if yo > 0.4 * min(ha, b[3] - b[1]) and b[2] > kb:
        return 0.2 + 0.02 * max(0.0, b[0] - kb) / ha
    dy = (b[1] - a[3]) / ha
    if dy > -0.6 and min(kb, b[2]) - max(ka, b[0]) > -0.5 * ha:
        return 0.6 + 0.08 * max(0.0, dy)
    if dy > -0.6 and dy < 3:
        return 1.5 + 0.08 * dy + 0.02 * abs(b[0] - ka) / ha
    return 4.0 + 0.05 * (abs(b[1] - a[1]) + abs(b[0] - a[0])) / ha


POST = {"發行", "有效"}
BI = re.compile(r"^(.*[\u4e00-\u9fff].*?)\s*/?\s*([A-Za-z][A-Za-z .#/&()\-]*)$")


def other_half(key, k, lines, used):
    """key 只對到雙語標籤的一半 → 另一半的位置（行, 起, 迄）或 None。"""
    m = BI.match(key.strip())
    if not m:
        return None
    li, a, b = k
    got = content(lines[li]["text"][a:b])
    halves = [content(m.group(1)), content(m.group(2))]
    sims = [1 - Levenshtein.distance(got, h) / max(1, len(got), len(h)) for h in halves]
    if max(sims) < 0.6 or 1 - Levenshtein.distance(got, content(key)) / max(1, len(got), len(content(key))) >= 0.85:
        return None
    q = halves[1 - sims.index(max(sims))]
    bx = lines[li]["box"]; h = max(1.0, bx[3] - bx[1])
    L = max(1, len(lines[li]["text"]))
    x0, x1 = bx[0] + (bx[2] - bx[0]) * a / L, bx[0] + (bx[2] - bx[0]) * b / L
    best = None
    for i, l in enumerate(lines):
        for sm, u, v in find(q, l):
            c = l["box"]; n = max(1, len(l["text"]))
            y = max(c[1] - bx[3], bx[1] - c[3])
            cx0, cx1 = c[0] + (c[2] - c[0]) * u / n, c[0] + (c[2] - c[0]) * v / n
            gx = max(cx0 - x1, x0 - cx1)
            if (i, u, v) == k or any(i == y2[0] and min(v, y2[2]) > max(u, y2[1]) for y2 in used):
                continue
            if (y <= 2.5 * h and gx <= 0.5 * h) or (y < 0 and gx <= 3 * h):
                d = max(0.0, y) + max(0.0, gx)
                if best is None or d < best[0]:
                    best = (d, (i, u, v))
    return best[1] if best else None


def align_doc(pairs, lines):
    """→ ([(第幾組, [key 的各段], [值的各段])…], 可對的組數)；段 = (行, 起, 迄)"""
    for l in lines:
        l["_c"] = cmap(l["text"])
    cand = []
    for pi, p in enumerate(pairs):
        kq, vq = content(p["key"]), content(p["value"] or "")
        if not p["key"].strip() or not vq and not (p["value"] or "").strip():
            continue
        ks = [(s, [(i, a, b)]) for i, l in enumerate(lines) for s, a, b in (find(kq, l, 0.5) if kq else raw_find(p["key"], l))]   # OCR 常把短 key 讀錯一個字（隨機碼 → 隨錢碼）
        vs = [(s, [(i, a, b)]) for i, l in enumerate(lines) for s, a, b in (find(vq, l) if vq else raw_find(p["value"], l))]
        if len(kq) >= 2:
            ks += [(1.0 - 0.03 * len(c), c) for c in chain(kq, lines, 3.0)]
        if len(vq) >= 2:
            vs += [(1.0 - 0.02 * len(c), c) for c in chain(vq, lines, 12.0)]
        for i in range(len(lines)):
            m = multi(vq, lines, i) if vq else None
            if m:
                vs.append((m[0] - 0.02, [(j, 0, len(lines[j]["text"])) for j in m[1]]))
        for s1, k in ks:
            for s2, v in vs:
                c = min((x for x in (cost(lines, q, v[0]) for q in (k[0], k[-1])) if x is not None), default=None)
                if c is not None and c < 6:
                    cand.append((c + 3 * (1 - s1) + 3 * (1 - s2), pi, tuple(k), v))
    cand.sort(key=lambda x: x[0])
    done, used_v, used_k, res = set(), [], {}, []

    def clash(xs, ys):
        return any(x[0] == y[0] and min(x[2], y[2]) > max(x[1], y[1]) for x in xs for y in ys)
    for c, pi, k, v in cand:
        if pi in done:
            continue
        ok = [y for q in used_k if q != k for y in q]
        if clash(v, used_v) or clash(k, used_v) or clash(v, ok) or clash(k, ok) or clash(v, k):
            continue
        if k in used_k and used_k[k] != content(pairs[pi]["key"]):
            continue
        done.add(pi); used_v += v; used_k[k] = content(pairs[pi]["key"])
        res.append((pi, k, v))
    busy = [x for _, k, v in res for x in (*k, *v)]

    def hit(y, own):                                       # 蓋到別的配對的區間
        return any(z not in own and z[0] == y[0] and min(z[2], y[2]) > max(z[1], y[1]) for z in busy)

    def ext(x, raw, left, right, own):                     # 補標點；不可以蓋到別的區間
        y = (x[0], *grow(raw, lines[x[0]]["text"], x[1], x[2], left, right))
        return x if hit(y, own) else y

    def exts(xs, raw):
        own, ys = set(xs), []                              # 接行的地方：行尾 / 行首的標點（「Amount」＋「(RM)」）與 GT 更像就框進來
        for i, (j, a, b) in enumerate(xs):
            t = lines[j]["text"]
            ys.append((j, a if i == 0 else len(t) - len(t.lstrip()), b if i == len(xs) - 1 else len(t.rstrip())))
        d = lambda zs: Levenshtein.distance(nv("".join(lines[j]["text"][a:b] for j, a, b in zs)), nv(raw))      # noqa: E731
        xs = ys if len(xs) > 1 and not any(hit(y, own) for y in ys) and d(ys) < d(xs) else xs
        return [ext(x, raw, i == 0, i == len(xs) - 1, own) for i, x in enumerate(xs)]
    kx = {k: tuple(exts(k, pairs[pi]["key"])) for pi, k, _ in res}
    res = [(pi, kx[k], exts(v, pairs[pi]["value"])) for pi, k, v in res]
    return res, len([p for p in pairs if p["key"].strip() and (p["value"] or "").strip()])


def label(pairs, lines, res, other):
    """對齊的結果 → (spans, links, 統計)：雙語標籤補另一半、沒用到的文字標成 other（見檔頭說明）。lines 要先經過 align_doc（有 _c）。"""
    got = {r[0] for r in res}
    spans, links, kid, e, n_two, n_oth, n_unk = [], [], {}, 0, 0, 0, 0
    busy = [x for _, k2, v2 in res for x in (*k2, *v2)]
    for pi, kk, vv in res:
        if kk not in kid:
            kid[kk] = e; spans += [[*x, 2, -100, e] for x in kk]
            o2 = other_half(pairs[pi]["key"], kk[0], lines, busy) if len(kk) == 1 else None
            if o2:
                spans.append([*o2, 2, -100, e]); busy.append(o2); n_two += 1
            e += 1
        for x in vv:
            spans.append([*x, 3, -100, e])
        links.append([kid[kk], e]); e += 1
    if other:
        left = [q for i, p in enumerate(pairs) if i not in got for q in (content(p["key"]), content(p["value"] or "")) if q]
        cov = defaultdict(list)
        for s in spans:
            cov[s[0]].append((s[1], s[2]))
        for li, l in enumerate(lines):
            a = 0
            for u, v in sorted(cov[li]) + [(len(l["text"]), len(l["text"]))]:
                t = l["text"][a:u]
                q = content(t)
                x, y = a + len(t) - len(t.lstrip(" :：")), a + len(t.rstrip(" :："))
                if q or y > x:
                    if q and any(fuzz.partial_ratio(q, w) >= 60 for w in left):
                        n_unk += 1
                    elif y > x:
                        spans.append([li, x, y, 0, -100, -1]); n_oth += 1
                a = max(a, v)
    spans.sort()
    return spans, links, (n_two, n_oth, n_unk)


def main():
    ap = argparse.ArgumentParser()
    for n in ("--gt", "--img", "--prefix", "--ocr", "--out"):
        ap.add_argument(n, required=True)
    ap.add_argument("--ds", default="tw"); ap.add_argument("--split", default="train")
    ap.add_argument("--other", type=int, default=0, help="1 = 沒用到的文字標成 other")
    A = ap.parse_args()
    docs = json.loads(Path(A.gt).read_text(encoding="utf-8"))["docs"]
    n_all = n_ok = n_two = n_oth = n_unk = 0
    miss = []
    with open(A.out, "w", encoding="utf-8") as fo:
        for did, d in docs.items():
            o = json.loads((Path(A.ocr) / f"{A.prefix}_{did}.json").read_text(encoding="utf-8"))
            pairs = [p for p in d["pairs"] if p.get("key")]
            pages = []
            for pg in o["pages"]:
                ls = [{"text": l["text"], "box": [round(float(v), 1) for v in l["box"]]} for l in pg["lines"] if (l.get("text") or "").strip()]
                pages.append((pg, [ls[i] for i in reading_order(ls)]))
            # 一圖多張：GT 只標了一張 → 用對到最多組的那一頁
            best = max(((align_doc(pairs, ls), pg, ls, k) for k, (pg, ls) in enumerate(pages)), key=lambda x: len(x[0][0]), default=None)
            if best is None:
                continue
            (res, n), pg, ls, k = best
            n_all += n; n_ok += len(res)
            got = {r[0] for r in res}
            miss += [(did, p["key"], p["value"]) for i, p in enumerate(pairs) if i not in got and (p["value"] or "").strip()]
            spans, links, n = label(pairs, ls, res, A.other)
            n_two += n[0]; n_oth += n[1]; n_unk += n[2]
            for l in ls:
                l.pop("_c", None)
            fo.write(json.dumps({"ds": A.ds, "split": A.split, "id": f"{A.prefix}_{did}" + (f"#p{k}" if len(pages) > 1 else ""), "doc": f"{A.prefix}_{did}", "page": k,
                                 "crop": None, "image": str(Path(A.img) / d["file"]), "W": pg["width"], "H": pg["height"], "lines": ls, "spans": spans,
                                 "links": links, "ign": [], "has": {"role": True, "field": False, "link": True, "row": False}, "full": False,
                                 "npages": len(pages)}, ensure_ascii=False) + "\n")
    print(f"{A.out}: {len(docs)} 份，配對 {n_all}，在 OCR 裡對到 {n_ok}（{100 * n_ok / max(1, n_all):.1f}%）；雙語標籤補上另一半 {n_two}；other {n_oth} 段、不確定 {n_unk} 段；沒對到的例子 {miss[:6]}")


if __name__ == "__main__":
    main()
