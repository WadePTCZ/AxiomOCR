"""Phase 33（193）：兩個辨識器怎麼合 → 「OCR 上限」（切分 / 合併 / 連結全對時，② 內容指標拿得到的 GT 配對比例），只用 val。
python -I fuse33.py --rerec D:/p33/rerec/val_ctc.json [--rerec2 D:/p33/rerec/val_ar.json] --ds funsd,tw,…
每一種合法把每一行的文字換掉 → 重跑標籤對齊（align33._one / align_tw33.align_doc 的同一套規則）→ 算上限。
  pp：只有 PP-OCRv6；alt：只有 OpenOCRv2；conf@d：alt 的信心 > pp 的信心 ＋ d 才換；oracle：每行選和 GT 對得比較好的（合併的天花板）"""
import argparse
import json
import os
import sys
import tempfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(PROJ / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
import align33 as A3                                      # noqa: E402
import eval33 as E                                        # noqa: E402
import metric33 as M                                      # noqa: E402
from align_tw33 import align_doc                          # noqa: E402
from trad import to_trad                                  # noqa: E402

PRE = {"tw": "D:/p33/tw/ocr"}


def ocr_path(r, split):
    if r["ds"] == "tw":
        return Path(PRE["tw"]) / f"{r['doc']}.json"
    if r["ds"] == "sibr":
        return Path("D:/p33/extra/sibr/ocr") / f"sibr__{r['doc']}.json"
    return Path("D:/p32/ocr") / ("test" if split == "test" else "trainval") / f"{r['ds']}__{r['doc']}.json"


def ceiling_box(gt, recs):
    """有框的 GT：每個實體在 OCR 裡接起來的字 vs GT。"""
    read = defaultdict(str)
    for p in recs:
        for s in p["spans"]:
            read[s[5]] += p["lines"][s[0]]["text"][s[1]:s[2]]
    C = M.content
    ok = n = 0
    seen = set()
    for a, b in gt["pairs"]:
        k, v = C(gt["ents"][a]["text"]), C(gt["ents"][b]["text"])
        if not v or (k, v) in seen:
            continue
        seen.add((k, v)); n += 1
        ok += M.sim(C(read[a]), k) >= .8 and M.sim(C(read[b]), v) >= .8
    return ok, n


def ceiling_tw(d, lines_pages):
    C = M.content
    pairs = [p for p in d["pairs"] if p.get("key") and C(p.get("value") or "")]
    best = 0
    for ls in lines_pages:
        res, _ = align_doc(pairs, [dict(l) for l in ls])
        ok = 0
        for pi, k, vv in res:
            kt = ls[k[0]]["text"][k[1]:k[2]]; vt = "".join(ls[x[0]]["text"][x[1]:x[2]] for x in vv)
            ok += M.sim(C(kt), C(pairs[pi]["key"])) >= .8 and M.sim(C(vt), C(pairs[pi]["value"])) >= .8
        best = max(best, ok)
    return best, len(pairs)


def one(arg):
    key, it, recs, alt, score, variants, twd = arg
    out = {}
    for name, d in variants:
        rs = []
        for r in recs:
            al = alt.get(f"{r['ds']}|{r['id']}")
            ls = []
            for i, l in enumerate(r["lines"]):
                t = l["text"]
                if al and i < len(al) and al[i][0]:
                    a, s2 = al[i]
                    a = to_trad(a)
                    s1 = score.get((r["page"], tuple(round(v) for v in l["box"])), 1.0)
                    if name == "alt" or name == "conf" and s2 > s1 + d or name == "low" and s1 < d and s2 > s1:
                        t = a
                ls.append(dict(l, text=t))
            rs.append(dict(r, lines=ls))
        if it["ds"] == "tw":
            out[name, d] = ceiling_tw(twd, [r["lines"] for r in rs])
        else:
            tmp = OcrTmp(it, rs)
            ds, rec, st = A3._one(tmp.it)
            out[name, d] = ceiling_box(M.gt_doc(it.get("g") or E.gt32.load(it)), rec)
    return key, it["ds"], out


class OcrTmp:
    """把換過文字的行寫成暫時的 OCR json 給 align33._one 用。"""

    def __init__(self, it, rs):
        self.it = dict(it)
        A3.A.ocr = TMP
        sub = "" if "g" in it else "trainval"
        p = Path(TMP) / sub
        p.mkdir(parents=True, exist_ok=True)
        raw = json.loads(ocr_path(rs[0], "val").read_text(encoding="utf-8")) if rs else {"pages": []}
        by = {r["page"]: r for r in rs}
        for k, pg in enumerate(raw["pages"]):
            if k in by:
                pg["lines"] = by[k]["lines"]
        (p / f"{it['ds']}__{it['id']}.json").write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")


TMP = str(Path(tempfile.gettempdir()) / f"fuse33_{os.getpid()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rerec", required=True); ap.add_argument("--ds", default="funsd,xfund_ja,xfund_de,xfund_zh,sibr,tw"); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(_a[1:])
    alt = json.loads(Path(a.rerec).read_text(encoding="utf-8"))
    its, pages = E.items("val"), E.load_pages("val")
    for l in open("D:/p33/tw/b3v2.jsonl", encoding="utf-8"):
        r = json.loads(l); pages[f"tw|{r['doc']}"].append(r)
    twd = json.loads((PROJ / E.TW["val"][0]).read_text(encoding="utf-8"))["docs"]
    variants = [("pp", 0), ("alt", 0), ("conf", 0.0), ("conf", 0.05), ("conf", 0.1), ("conf", 0.2), ("low", 0.9), ("low", 0.8)]
    todo = []
    for k, it in its.items():
        if it["ds"] not in a.ds.split(",") or not pages.get(k):
            continue
        sc = {}
        for pi, pg in enumerate(json.loads(ocr_path(pages[k][0], "val").read_text(encoding="utf-8"))["pages"]):
            for l in pg["lines"]:
                sc[pi, tuple(round(v) for v in l["box"])] = l.get("score", 1.0)
        if it["ds"] != "tw":
            it = {**it, "image": A3.fix(it["image"])}
        todo.append((k, it, pages[k], {f"{r['ds']}|{r['id']}": alt.get(f"{r['ds']}|{r['id']}") for r in pages[k]}, sc, variants, twd.get(k.split("|")[1][3:]) if it["ds"] == "tw" else None))
    S = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    with Pool(a.jobs) as pool:
        for k, ds, o in pool.imap_unordered(one, todo, chunksize=2):
            for v, (x, n) in o.items():
                S[ds][v][0] += x; S[ds][v][1] += n
    print("上限（%）      " + "".join(f"{n}@{d}".rjust(10) for n, d in variants))
    for ds, s in S.items():
        print(f"{ds:10s} {s['pp', 0][1]:5d}" + "".join(f"{100 * s[v][0] / max(1, s[v][1]):10.1f}" for v in variants))


if __name__ == "__main__":
    main()
