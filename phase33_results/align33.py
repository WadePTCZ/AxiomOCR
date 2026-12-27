"""Phase 33（192）：GT → OCR 行的「字元層級」標籤（取代 align32 的「一個 OCR 段落 = 一個實體」）。
python -I align33.py [--splits train,val,test] [--ocr 資料夾] [--out 資料夾] → <out>/<split>.jsonl ＋ stats.json

輸入單位 = PP-OCR 的原始文字行（不先用冒號切），依閱讀順序。每一頁：
  {"ds","split","id","doc","page","crop","image","W","H",
   "lines": [{"text","box"}],
   "spans": [[行, 起, 迄, 角色 0–3, 欄位 0–28 | −100, 實體編號]]（字元區間；同一行可以有好幾個實體、一個實體可以有好幾行 → 閱讀順序）,
   "links": [[key 實體, value 實體]]（實體編號）, "ents": {實體編號: 這一頁裡 OCR 接起來的文字與 GT 的相似度},
   "ign": [[行, 起, 迄]]（對不到任何 GT 的字元 → 不算損失）, "has": {...}, "full": 這個資料集是不是每一段文字都有標（XFUND / FUNSD / WildReceipt / SROIE）}
作法（事先定好，不看任何模型的輸出）：
  1. GT 的字詞框（XFUND / FUNSD / CORD 有；其他 = 整個實體的框，字元等寬）轉到頁面座標；屬於某一 OCR 行 = 高度重疊 ≥ 50%（較矮的那個）而且水平有重疊；
     同一段水平範圍有上下兩個字詞搶同一行 → 留高度重疊大的。
  2. 這一行的 GT 字串 = 字詞依 x 接起來；和 OCR 文字（NFKC ＋ 繁體 ＋ 小寫、去空白）做編輯對齊 → 每個 OCR 字元拿到對齊的 GT 字元的實體；
     OCR 多出來的字：左右同一個實體 → 那個實體；否則依位置最近的（距離 ≤ 1 個字高），再不然就是「對不到」。
  3. 連續、同實體的字元 = 一個 span（頭尾空白去掉）；span 裡沒有任何「相同」的字而且相似度 < 0.3 → 丟掉（位置碰巧重疊）。
  FATURA（只有區域標註）沿用 align32.align_fatura 的角色 / 連結（「X：Y」切開的段落 → 行內的字元區間）。
外加的公開資料集（extra33.py 產生的 items.json，每份自帶 "g"）：--items D:/p33/extra/sibr/items.json --ocr D:/p33/extra/sibr/ocr --out D:/p33/extra/sibr/aligned
  "geo"（標註只有框、沒有可靠的文字）：每個字詞（空白 / 冒號切開）依中心點落在哪個框 → 實體（重疊時取面積最小的）；
  "rest" = other：對不到任何框的字 = other（實體編號 −1、−2… → 不監督合併）；"ignore"：落在這些大框裡的字不監督；角色 skip = 不監督角色，但仍是連結的候選。"""
import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "phase32_results"))
sys.path.insert(0, str(PROJ / "webapp"))
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="train,val,test")
ap.add_argument("--ocr", default="D:/p32/ocr")
ap.add_argument("--out", default="D:/p33/aligned")
ap.add_argument("--jobs", type=int, default=14)
ap.add_argument("--only", default="", help="只做這些資料集（逗號分開）")
ap.add_argument("--items", default="", help="外加資料集的 items.json（自帶 GT）；空白 = Phase 32 的 manifest")
A = ap.parse_args() if __name__ == "__main__" else ap.parse_args([])
_argv = sys.argv
sys.argv = [sys.argv[0]]
import gt32                                               # noqa: E402
from align32 import align_fatura                          # noqa: E402
sys.argv = _argv
from kv_neural import page_segments, reading_order        # noqa: E402
from metric33 import nk, nv, sim                          # noqa: E402
from rapidfuzz.distance import Levenshtein                # noqa: E402
from trad import to_trad                                  # noqa: E402

FIDX = {f: i for i, f in enumerate(gt32.FIELDS)}
RIDX = {r: i for i, r in enumerate(gt32.ROLES)}
FULL = ("xfund", "funsd", "wildreceipt", "sroie")
OLD = str(Path.home() / "Desktop" / "Workspace" / "OCR experiment")


def fix(p):
    return p.replace(OLD, str(PROJ)) if isinstance(p, str) else p


def cn(ch):
    """單一字元 → 比對用的字串（可能 0–3 個字元）。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", to_trad(ch))).lower()


def words_of(it, g):
    """每個實體的字詞 [(框, 文字)]；沒有字詞框的資料集 = 整個實體。"""
    out = {e["id"]: [(e["box"], e["text"])] for e in g["entities"]}
    ds = it["ds"]
    if ds.startswith("xfund_") or ds == "funsd":
        if ds == "funsd":
            src = json.loads(Path(it["ann"]["file"]).read_text(encoding="utf-8"))["form"]
        else:
            data = gt32._cache_json(it["ann"]["file"])
            src = next(x for x in data["documents"] if x["id"] == it["ann"]["doc_id"])["document"]
        for e in src:
            w = [(list(map(float, x["box"])), x["text"]) for x in e.get("words") or [] if (x.get("text") or "").strip()]
            if e["id"] in out and w:
                out[e["id"]] = w
    elif ds == "cord":                                     # 同 gt32.cord_doc 的順序
        a = json.loads(Path(it["ann"]["file"]).read_text(encoding="utf-8"))
        k = 0
        for ln in a["valid_line"]:
            for is_key in (1, 0):
                ws = [w for w in ln["words"] if bool(w.get("is_key")) == bool(is_key) and w["text"].strip()]
                if ws:
                    out[k] = [(gt32._box4([(w["quad"][f"x{q}"], w["quad"][f"y{q}"]) for q in (1, 2, 3, 4)]), w["text"]) for w in ws]
                    k += 1
    return out


def align_line(ln, cand, hmed):
    """一個 OCR 行 ＋ 可能的 GT 字詞 [(實體, 框, 文字)] → 每個字元的實體（None = 對不到）。"""
    x0, y0, x1, y1 = ln["box"]
    h = max(1.0, y1 - y0)
    ws = []
    for eid, b, t in cand:
        yo = min(y1, b[3]) - max(y0, b[1])
        xo = min(x1, b[2]) - max(x0, b[0])
        bh = max(1.0, b[3] - b[1])
        if yo >= 0.5 * min(h, bh) and xo > 0.3 * min(x1 - x0, max(1.0, b[2] - b[0])):
            ws.append((eid, b, t, yo / max(h, bh)))
    keep = []
    for i, (eid, b, t, yo) in enumerate(ws):
        lose = False
        for j, (e2, b2, t2, yo2) in enumerate(ws):
            if i != j and yo2 > yo + 0.15 and min(b[2], b2[2]) - max(b[0], b2[0]) > 0.5 * min(b[2] - b[0], b2[2] - b2[0]):
                lose = True
                break
        if not lose:
            keep.append((eid, b, t))
    keep.sort(key=lambda w: w[1][0])
    gs, gown = [], []                                      # GT 字元與它的實體、x 中心
    for eid, b, t in keep:
        n = max(1, len(t))
        for k, ch in enumerate(t):
            for c in cn(ch):
                gs.append(c); gown.append((eid, b[0] + (b[2] - b[0]) * (k + 0.5) / n))
    text = ln["text"]
    os_, oidx = [], []
    for k, ch in enumerate(text):
        for c in cn(ch):
            os_.append(c); oidx.append(k)
    own, hit = [None] * len(text), [False] * len(text)
    if not gs or not os_:
        return own, hit
    a, b = "".join(os_), "".join(gs)
    for op in Levenshtein.opcodes(a, b):
        if op.tag == "equal":
            for d in range(op.src_end - op.src_start):
                own[oidx[op.src_start + d]] = gown[op.dest_start + d][0]
                hit[oidx[op.src_start + d]] = True
        elif op.tag == "replace":
            n, m = op.src_end - op.src_start, op.dest_end - op.dest_start
            for d in range(n):
                o = oidx[op.src_start + d]
                if own[o] is None:
                    own[o] = gown[op.dest_start + min(m - 1, d * m // max(1, n))][0]
    # OCR 多出來的字：左右同一個實體 → 那個；否則最近的 GT 字元（≤ 1 個字高）
    L = max(1, len(text))
    for k, ch in enumerate(text):
        if own[k] is not None or ch.isspace():
            continue
        lf = next((own[q] for q in range(k - 1, -1, -1) if own[q] is not None), None)
        rt = next((own[q] for q in range(k + 1, len(text)) if own[q] is not None), None)
        if lf is not None and lf == rt:
            own[k] = lf
            continue
        xc = x0 + (x1 - x0) * (k + 0.5) / L
        near = min(gown, key=lambda g: abs(g[1] - xc))
        if abs(near[1] - xc) <= h and near[0] in (lf, rt):
            own[k] = near[0]
    return own, hit


def geo_line(ln, cand):
    """只有框的標註：每個字詞依中心點（x）落在哪個框（而且高度重疊 ≥ 50%）→ 實體；重疊時取面積最小的框。"""
    x0, y0, x1, y1 = ln["box"]
    h, text = max(1.0, y1 - y0), ln["text"]
    own, hit = [None] * len(text), [False] * len(text)
    L = max(1, len(text))
    ok = [(e, b) for e, b, _ in cand if min(y1, b[3]) - max(y0, b[1]) >= 0.5 * min(h, max(1.0, b[3] - b[1])) and min(x1, b[2]) > max(x0, b[0])]
    for m in re.finditer(r"[^\s:：]+[:：]*|[:：]+", text):
        xc = x0 + (x1 - x0) * (m.start() + m.end()) / 2 / L
        best = min(((b[2] - b[0]) * (b[3] - b[1]), e) for e, b in ok if b[0] - 0.3 * h <= xc <= b[2] + 0.3 * h) if any(
            b[0] - 0.3 * h <= xc <= b[2] + 0.3 * h for _, b in ok) else None
        if best:
            for k in range(m.start(), m.end()):
                own[k] = best[1]; hit[k] = True
    return own, hit


def in_big(ln, s, big):
    x0, y0, x1, y1 = ln["box"]
    L = max(1, len(ln["text"]))
    xc, yc = x0 + (x1 - x0) * (s[1] + s[2]) / 2 / L, (y0 + y1) / 2
    return any(b[0] <= xc <= b[2] and b[1] <= yc <= b[3] for b in big)


def spans_of(text, own, hit, nt):
    out, k = [], 0
    while k < len(text):
        if own[k] is None:
            k += 1
            continue
        j = k + 1
        while j < len(text) and (own[j] == own[k] or (own[j] is None and text[j].isspace())):
            j += 1
        a, b = k, j
        while b > a and (text[b - 1].isspace() or own[b - 1] is None):
            b -= 1
        while a < b and text[a].isspace():
            a += 1
        if b > a:
            seg = nv(text[a:b]).lower()
            if any(hit[a:b]) or sim(seg, nt[own[k]]) >= 0.3:
                out.append([a, b, own[k]])
        k = j
    return out


def one(it):
    try:
        return _one(it)
    except Exception as ex:                                # 一份壞掉不要停掉全部；統計裡看得到
        return it["ds"], [], {"error": f"{type(ex).__name__}: {ex}", "id": it["id"]}


def _one(it):
    import cv2
    import numpy as np
    from PIL import Image
    ds = it["ds"]
    sub = "" if "g" in it else "test" if it["split"] == "test" else "trainval"
    f = Path(A.ocr) / sub / f"{ds}__{it['id']}.json"
    if not f.exists():
        return ds, [], {"no_ocr": 1}
    o = json.loads(f.read_text(encoding="utf-8"))
    with Image.open(it["image"]) as im:
        ow, oh = im.size
    sc = min(1.0, 2400 / max(oh, ow))
    ws, hs = (int(ow * sc), int(oh * sc)) if sc < 1 else (ow, oh)
    if len(o["pages"]) > 1:
        from layout import split_documents
        im = cv2.imdecode(np.fromfile(it["image"], np.uint8), cv2.IMREAD_COLOR)
        oh, ow = im.shape[:2]
        ws, hs = (int(ow * sc), int(oh * sc)) if sc < 1 else (ow, oh)
        if sc < 1:
            im = cv2.resize(im, (ws, hs), interpolation=cv2.INTER_AREA)
        regs = split_documents(im)
    else:
        regs = [[0, 0, ws, hs]]
    if len(regs) != len(o["pages"]):
        return ds, [], {"page_mismatch": 1}
    g = it.get("g") or gt32.load(it)
    W = {} if ds == "fatura" else {e["id"]: e["words"] for e in g["entities"]} if "g" in it else words_of(it, g)
    ents = {e["id"]: e for e in g["entities"]}
    nt = {i: nv(e["text"]).lower() for i, e in ents.items()}
    st = defaultdict(float)
    st["docs"] = 1
    recs, doc_txt = [], {i: "" for i in ents}
    for k, (pg, (x0, y0, x1, y1)) in enumerate(zip(o["pages"], regs)):
        u = pg["width"] / max(1, x1 - x0)
        tf = lambda b, x0=x0, y0=y0, u=u: [(b[0] * ws / ow - x0) * u, (b[1] * hs / oh - y0) * u,   # noqa: E731
                                          (b[2] * ws / ow - x0) * u, (b[3] * hs / oh - y0) * u]
        lines = [{"text": l["text"], "box": [round(float(v), 1) for v in l["box"]]} for l in pg["lines"] if (l.get("text") or "").strip()]
        lines = [lines[i] for i in reading_order(lines)]
        rec = {"ds": ds, "split": it["split"], "id": it["id"] + (f"#p{k}" if len(regs) > 1 else ""), "doc": it["id"], "page": k,
               "crop": [x0, y0, x1, y1] if len(regs) > 1 else None, "image": it["image"], "W": pg["width"], "H": pg["height"],
               "lines": lines, "has": g["has"], "full": ds.startswith(FULL)}
        spans, links, ign = [], [], []
        if ds == "fatura":
            segs = page_segments(pg["lines"])
            role, field, _, lk, _, _ = align_fatura(segs, g, tf, pg["width"], pg["height"])
            used = {}
            pos = {}
            for si, s in enumerate(segs):                  # 段落 → 行內字元區間
                for li, l in enumerate(lines):
                    if abs(l["box"][1] - s["box"][1]) < 0.6 and abs(l["box"][3] - s["box"][3]) < 0.6 and \
                            s["box"][0] >= l["box"][0] - 1 and s["box"][2] <= l["box"][2] + 1:
                        t = s["text"][:-1] if s.get("inline") else s["text"]
                        at = l["text"].find(t, used.get(li, 0))
                        if at < 0:
                            continue
                        e = at + len(t)
                        if s.get("inline"):
                            while e < len(l["text"]) and l["text"][e] in ":： ":
                                e += 1
                            e = at + len(l["text"][at:e].rstrip())
                        used[li] = e
                        pos[si] = (li, at, e)
                        break
            for si in range(len(segs)):
                if si not in pos:
                    continue
                li, a, b = pos[si]
                if role[si] == -100 and field[si] == -100:
                    ign.append([li, a, b])
                    continue
                spans.append([li, a, b, role[si] if role[si] != -100 else -100, field[si], si])
            ok = {s[5] for s in spans}
            links = [[a, b] for a, b in lk if a in ok and b in ok]
            rec["ents"] = {}
        else:
            cand = []
            for eid, wl in W.items():
                for b, t in wl:
                    fb = tf(b)
                    if fb[2] > 0 and fb[3] > 0 and fb[0] < pg["width"] and fb[1] < pg["height"]:
                        cand.append((eid, fb, t))
            big = [tf(b) for b in g.get("ignore", ())]
            for li, l in enumerate(lines):
                own, hit = geo_line(l, cand) if g.get("geo") else align_line(l, cand, 0)
                for a, b, eid in spans_of(l["text"], own, hit, nt):
                    e = ents[eid]
                    r = RIDX.get(e["role"], -100) if g["has"]["role"] or e["role"] in ("key", "value") else -100
                    fl = FIDX[e["field"]] if g["has"]["field"] and e.get("field") in FIDX else -100
                    spans.append([li, a, b, r, fl, eid])
                    doc_txt[eid] += l["text"][a:b]
                q = 0
                while q < len(l["text"]):
                    if own[q] is None and not l["text"][q].isspace():
                        z = q
                        while z < len(l["text"]) and own[z] is None:
                            z += 1
                        if g.get("rest") == "other":
                            spans.append([li, q, q + len(l["text"][q:z].rstrip()), 0, -100, -1 - len(spans)])
                        else:
                            ign.append([li, q, z])
                        q = z
                    else:
                        q += 1
            if big:                                        # 落在整欄 / 整列大框裡、又不屬於任何欄位的字：不監督
                spans = [s for s in spans if s[3] != 0 or not in_big(lines[s[0]], s, big)]
            on = {s[5] for s in spans if s[5] >= 0}
            links = [[a, b] for a, b in g["links"] if a in on and b in on]
            rec["fbox"] = {str(i): [round(v, 1) for v in tf(ents[i]["box"])] for i in ents
                           if min(tf(ents[i]["box"])[2], pg["width"]) > max(tf(ents[i]["box"])[0], 0)
                           and min(tf(ents[i]["box"])[3], pg["height"]) > max(tf(ents[i]["box"])[1], 0)}
            rec["ents"] = {str(i): round(sim(nv("".join(lines[s[0]]["text"][s[1]:s[2]] for s in spans if s[5] == i)).lower(), nt[i]), 3) for i in on}
        rec["spans"], rec["links"], rec["ign"] = spans, links, ign
        recs.append(rec)
        st["pages"] += 1
        st["lines"] += len(lines)
        st["spans"] += len(spans)
        st["links_page"] += len(links)
        per = defaultdict(int)
        for s in spans:
            per[s[0]] += 1
        st["lines_multi"] += sum(1 for v in per.values() if v > 1)
    if ds != "fatura":
        good = {i: (sim((nk if e["role"] == "key" else nv)(doc_txt[i]).lower(), nk(e["text"]).lower() if e["role"] == "key" else nt[i])) for i, e in ents.items()}
        st["ents"] = len(ents)
        st["ents_hit"] = sum(1 for i in ents if doc_txt[i])
        st["ents_08"] = sum(1 for i in ents if good[i] >= 0.8)
        seen = set()
        for a, b in g["links"]:
            t = (ents[a]["text"].strip(), ents[b]["text"].strip())
            if t in seen:
                continue
            seen.add(t)
            st["pairs"] += 1
            st["pairs_hit"] += bool(doc_txt[a]) and bool(doc_txt[b])
            st["pairs_08"] += good[a] >= 0.8 and good[b] >= 0.8
            st["pairs_eq"] += nk(doc_txt[a]) == nk(ents[a]["text"]) and nv(doc_txt[b]) == nv(ents[b]["text"])
    return ds, recs, dict(st)


def _init(d):
    """Windows 的子程序會重新 import（參數回到預設值）→ 把參數傳進去。"""
    vars(A).update(d)


def main():
    if A.items:
        m = json.loads(Path(A.items).read_text(encoding="utf-8"))
    else:
        m = json.loads(Path("D:/p32/manifest.json").read_text(encoding="utf-8"))["items"]
    for it in m:
        it["image"] = fix(it["image"]); it["ann"] = {k: fix(v) for k, v in it.get("ann", {}).items()}
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    only = set(A.only.split(",")) - {""}
    stats = {}
    with Pool(A.jobs, initializer=_init, initargs=(vars(A),)) as pool:
        for split in A.splits.split(","):
            todo = [x for x in m if x["split"] == split and (not only or x["ds"] in only)]
            S = defaultdict(lambda: defaultdict(float))
            errs = []
            with open(out / f"{split}.jsonl", "w", encoding="utf-8") as fo:
                for ds, recs, st in pool.imap(one, todo, chunksize=8):
                    if "error" in st:
                        errs.append((ds, st["id"], st["error"]))
                        continue
                    for r in recs:
                        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                    for k, v in st.items():
                        S[ds][k] += v
            stats[split] = {d: dict(v) for d, v in S.items()}
            print(f"== {split}：{len(todo)} 份，錯誤 {len(errs)} {errs[:3]}")
            for ds, s in S.items():
                if s.get("pairs"):
                    print(f"  {ds:12s} 份 {int(s['docs']):4d} 行 {int(s['lines']):6d} 一行多實體 {100 * s['lines_multi'] / max(1, s['lines']):4.1f}%  "
                          f"實體 對到 {100 * s['ents_hit'] / s['ents']:5.1f}% 相似≥0.8 {100 * s['ents_08'] / s['ents']:5.1f}%  | "
                          f"配對 對到 {100 * s['pairs_hit'] / s['pairs']:5.1f}% ≥0.8 {100 * s['pairs_08'] / s['pairs']:5.1f}% 逐字 {100 * s['pairs_eq'] / s['pairs']:5.1f}%")
                else:
                    print(f"  {ds:12s} 份 {int(s['docs']):4d} 行 {int(s['lines']):6d} span {int(s['spans'])} 連結 {int(s['links_page'])}")
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
