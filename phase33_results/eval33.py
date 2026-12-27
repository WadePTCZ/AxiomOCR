"""Phase 33：計分（metric33 的 ①②③）—— 任何系統都先轉成同一種預測檔。
預測檔：json {"<ds>|<doc>": [{"key","value","kb":[框…],"vb":[框…],"page":k, "p": 機率}…]}
python -I eval33.py --split val --pred 名稱=檔案 [--pred …] [--boot]  → 每個資料集的 P / R / F1（三個指標），可加兩兩成對的文件 bootstrap
python -I eval33.py --split val --from32                               → 把 Phase 32 的 NEW / D4 預測（pred_<split>/*.pt）轉成預測檔"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ / "phase32_results"))
sys.path.insert(0, str(PROJ / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--split", default="val")
ap.add_argument("--data", default="D:/p33/aligned")
ap.add_argument("--pred", action="append", default=[])
ap.add_argument("--from32", action="store_true")
ap.add_argument("--boot", action="store_true")
ap.add_argument("--out", default="")
A = ap.parse_args() if __name__ == "__main__" else ap.parse_args([])
sys.argv = [sys.argv[0]]
import gt32                                               # noqa: E402
import metric33 as M                                      # noqa: E402
FORMS = ["xfund_zh", "xfund_ja", "xfund_es", "xfund_fr", "xfund_it", "xfund_de", "xfund_pt", "funsd"]
SETS = FORMS + ["cord", "vat", "wildreceipt", "sibr", "tw"]
PARTIAL = ("wildreceipt", "vat")                           # 只標了一部分配對（12 個欄位 / 每份約 10 組）→ 系統的配對只算「值對到有標的值」的
FULL = FORMS + ["cord", "sibr", "tw"]                      # 完整標註（每一組 key → value 都標）
SIBR = Path("D:/p33/extra/sibr")
TW = {"val": ("phase23_results/unseen/commons3/gt.json", "D:/p33/tw/b3.jsonl", "b3"), "test": ("D:/p33/commons4/gt.json", "", "b4")}   # 國內：第三批 = val；第四批 = test（PROTOCOL8 §A）
OLD = str(Path.home() / "Desktop" / "Workspace" / "OCR experiment")


def items(split):
    out = {}
    for it in json.loads(Path("D:/p32/manifest.json").read_text(encoding="utf-8"))["items"]:
        if it["split"] == split and it["ds"] in SETS:
            it["ann"] = {k: v.replace(OLD, str(PROJ)) if isinstance(v, str) else v for k, v in it["ann"].items()}
            out[f"{it['ds']}|{it['id']}"] = it
    if "sibr" in SETS and (SIBR / "aligned" / f"{split}.jsonl").exists():
        for it in json.loads((SIBR / "items.json").read_text(encoding="utf-8")):
            if it["split"] == split:
                out[f"sibr|{it['id']}"] = it
    gt, al, pre = TW.get(split, ("", "", ""))
    if "tw" in SETS and gt:                                # 國內單據：GT 只有文字（沒有框）→ 只有 ①②
        for did, d in json.loads((PROJ / gt).read_text(encoding="utf-8"))["docs"].items():
            ents, links = [], []
            for q in d["pairs"]:
                if q.get("key") and q.get("value"):
                    ents += [{"id": len(ents), "text": q["key"], "role": "key"}, {"id": len(ents) + 1, "text": q["value"], "role": "value"}]
                    links.append((len(ents) - 2, len(ents) - 1))
            out[f"tw|{pre}_{did}"] = {"ds": "tw", "id": f"{pre}_{did}", "g": {"entities": ents, "links": links}}
    return out


def load_pages(split):
    pages = defaultdict(list)
    for f in (Path(A.data) / f"{split}.jsonl", SIBR / "aligned" / f"{split}.jsonl"):
        for line in open(f, encoding="utf-8") if f.exists() else ():
            r = json.loads(line)
            if r["ds"] in SETS:
                pages[f"{r['ds']}|{r['doc']}"].append(r)
    return pages


def span_box(ln, a, b):
    x0, y0, x1, y1 = ln["box"]
    L = max(1, len(ln["text"]))
    return [x0 + (x1 - x0) * a / L, y0, x0 + (x1 - x0) * b / L, y1]


def prep(it, pages):
    """GT 文件 ＋ 每個實體在哪一頁、頁面座標的框、OCR 讀到的字元框。"""
    gt = M.gt_doc(it.get("g") or gt32.load(it))
    readable = set()
    for p in pages:
        for s in p["spans"]:
            e = gt["ents"].get(s[5])
            if e is None:
                continue
            fb = p["fbox"].get(str(s[5]))
            if fb is None:
                continue
            if e.get("page", p["page"]) != p["page"]:
                continue                                   # 跨頁的實體：留第一頁
            e["page"], e["fbox"] = p["page"], fb
            e.setdefault("_occ", []).append(span_box(p["lines"][s[0]], s[1], s[2]))
            if M.content(p["lines"][s[0]]["text"][s[1]:s[2]]):
                readable.add(s[5])
        for i, fb in p["fbox"].items():
            e = gt["ents"].get(int(i))
            if e is not None and "fbox" not in e:
                e["page"], e["fbox"] = p["page"], fb
    return gt, readable


def one(args):
    key, it, pages, preds = args
    gt, readable = prep(it, pages)
    out = {}
    for name, sp in preds.items():
        if it["ds"] in PARTIAL:                            # 只標了部分配對：值沒有對到「有標的值」的系統配對不計
            vals = {v for _, v in gt["links"]}
            keep = []
            for s in sp:
                pe = {i: e for i, e in gt["ents"].items() if e.get("page") == s["page"]}
                if M.locate(s["vb"], pe) in vals:
                    keep.append(s)
            sp = keep
        out[name] = (M.score_strict(gt, sp), M.score_content(gt, sp), M.score_pairing(gt, sp, readable))
    return key, out


def from32(split):
    import torch
    from eval32_decode import decode
    P = {m: torch.load(f"D:/p32/pred_{split}/{m}.pt", weights_only=False) for m in ("M1", "M2", "C4", "B2") if Path(f"D:/p32/pred_{split}/{m}.pt").exists()}
    res = {n: defaultdict(list) for n, ms in (("NEW", ("M1", "M2")), ("D4", ("C4", "B2"))) if all(m in P for m in ms)}
    for line in open(f"D:/p32/aligned/{split}.jsonl", encoding="utf-8"):
        d = json.loads(line)
        k = f"{d['ds']}|{d['id']}"
        for n, ms in (("NEW", ("M1", "M2")), ("D4", ("C4", "B2"))):
            if n not in res or any(k not in P[m] for m in ms):
                continue
            for i, j, p in decode([P[m][k]["cand"] for m in ms], P[ms[0]][k]["role"], True):
                a, b = d["segs"][i], d["segs"][j]
                res[n][f"{d['ds']}|{d['doc']}"].append({"key": re.sub(r"[\s:：]+$", "", a["text"]).strip(), "value": b["text"].strip(),
                                                        "kb": [a["box"]], "vb": [b["box"]], "page": d["page"], "p": round(p, 4)})
    Path("D:/p33/pred").mkdir(parents=True, exist_ok=True)
    for n, r in res.items():
        json.dump(r, open(f"D:/p33/pred/{n}_{split}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(n, sum(map(len, r.values())), "對")


def main():
    if A.from32:
        return from32(A.split)
    preds = {}
    for a in A.pred:
        n, f = a.split("=", 1)
        preds[n] = json.load(open(f, encoding="utf-8"))
    its, pages = items(A.split), load_pages(A.split)
    todo = [(k, it, pages.get(k, []), {n: p.get(k, []) for n, p in preds.items()}) for k, it in its.items()]
    per = {}
    with Pool(12) as pool:
        for k, o in pool.imap_unordered(one, todo, chunksize=4):
            per[k] = o
    names = ["strict", "content", "pairing"]
    res = {}
    for n in preds:
        print(f"== {n}（{A.split}）  {'':10s}      ① strict P/R/F1        ② content P/R/F1       ③ pairing P/R/F1")
        res[n] = {}
        for ds in SETS:
            ks = [k for k in per if k.startswith(ds + "|")]
            if not ks:
                continue
            row = {}
            for mi, mn in enumerate(names):
                t = [sum(per[k][n][mi][c] for k in ks) for c in range(3)]
                row[mn] = [round(100 * x, 1) for x in M.prf(*t)] + t
            res[n][ds] = row
            print(f"  {ds:12s} {len(ks):4d} 份   " + "    ".join("{:5.1f} {:5.1f} {:5.1f}".format(*row[mn][:3]) for mn in names) + f"   GT {row['content'][5]}")
        for tag, grp in (("表單 8", FORMS), ("完整標註", FULL)):
            g = [d for d in grp if d in res[n]]
            mean = lambda mn: [res[n][d][mn][2] for d in g if d != "tw" or mn != "pairing"]      # noqa: E731（國內的 GT 沒有框 → 沒有 ③）
            print(f"  {tag:10s} 平均       " + "    ".join("{:5s} {:5s} {:5.1f}".format("", "", sum(mean(mn)) / max(1, len(mean(mn)))) for mn in names))
    if A.boot and len(preds) >= 2:
        a, b = list(preds)[:2]
        rng = random.Random(20261223)
        by = {ds: [k for k in per if k.startswith(ds + "|")] for ds in FULL}
        by = {d: v for d, v in by.items() if v}
        for mi, mn in enumerate(names):
            def mean(sm, n):
                return sum(M.prf(*[sum(per[k][n][mi][c] for k in ks) for c in range(3)])[2] for ks in sm.values()) / len(sm)
            ds_ = []
            for _ in range(2000):
                sm = {d: [ks[rng.randrange(len(ks))] for _ in ks] for d, ks in by.items()}
                ds_.append(mean(sm, a) - mean(sm, b))
            ds_.sort()
            print(f"  {mn}: {a} − {b} = {100 * (mean(by, a) - mean(by, b)):+.1f} [{100 * ds_[49]:+.1f}, {100 * ds_[1949]:+.1f}]")
    if A.out:
        Path(A.out).write_text(json.dumps({"summary": res, "per_doc": per}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
