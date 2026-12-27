"""Phase 33（198）：agent 看圖標註的 JSONL（D:/p33/anno/out）→ 訓練 / 驗證用的格式（行、span、連結）＋ 驗收計分用的 GT。
python -I anno33.py intl    國外：影像來自公開資料集 train / val（D:/p33/intlpub/sel.json），OCR 行沿用那一頁原本的 → D:/p33/tw/intl_{train,val}.jsonl、
                            D:/p33/tw/intl_val.gt.json、D:/p33/tw/ocr_intl/<id>.json（accept33 --gt intl=… --ocr D:/p33/tw/ocr_intl --ds intl）
python -I anno33.py pool <OCR 資料夾>   國內照片池：→ D:/p33/tw/pool.jsonl（ds = tw、split = train）；OCR = <資料夾>/pool_<id>.json
標註 = 我們自己的規則（D:/p33/anno/RULES.md）；含 □ 的 key / 值不拿來對齊（那一段文字標成「不確定」，不監督）。"""
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
import imgcache33                                          # noqa: E402
import rules33                                             # noqa: E402
from align_tw33 import align_doc, label                    # noqa: E402
from kv_neural import reading_order                        # noqa: E402

ANN, OUT = Path("D:/p33/anno/out"), Path("D:/p33/tw")


def labels(pat):
    """檔名 → 標註（只收 ok 而且有配對的）。"""
    D = {}
    for f in sorted(ANN.glob(pat)):
        for l in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(l) if l.strip() else {}
            if r.get("ok") and r.get("pairs"):
                D[r["file"]] = [{"key": k, "value": v} for k, v in r["pairs"] if k]
    return D


def build(pairs, lines):
    """→ (spans, links, 對到幾組, 可對的組數)。含 □ 的字串：□ 去掉後照樣找（找得到就當那一組）。"""
    P = [{"key": p["key"].replace("□", ""), "value": (p["value"] or "").replace("□", "")} for p in pairs]
    res, n = align_doc(P, lines)
    spans, links, _ = label(P, lines, res, 1)
    for l in lines:
        l.pop("_c", None)
    return spans, links, len(res), n


def rec(ds, split, i, r, lines, spans, links):
    return {"ds": ds, "split": split, "id": i, "doc": i, "page": 0, "crop": r.get("crop"), "image": r["image"], "W": r["W"], "H": r["H"], "lines": lines, "spans": spans,
            "links": links, "ign": [], "has": {"role": True, "field": False, "link": True, "row": False}, "full": False, "npages": 1}


def intl():
    sel = json.loads(Path("D:/p33/intlpub/sel.json").read_text(encoding="utf-8"))
    src = {}
    for sp in ("train", "val"):
        for f in (f"D:/p33/aligned/{sp}.jsonl", f"D:/p33/extra/sibr/aligned/{sp}.jsonl", f"D:/p33/extra/kvp10k/aligned/{sp}.jsonl"):
            for l in open(f, encoding="utf-8"):
                r = json.loads(l)
                src[(sp, r["ds"], str(r["id"]))] = r
    (OUT / "ocr_intl").mkdir(exist_ok=True)
    for sp in ("train", "val"):
        D, gt, n_all, n_ok, docs = labels(f"intl_{sp}_*.jsonl"), {}, 0, 0, 0
        with open(OUT / f"intl_{sp}.jsonl", "w", encoding="utf-8") as fo:
            for f, pairs in D.items():
                x = sel[f]
                assert x["split"] == sp, f
                r = src[(sp, x["ds"], str(x["id"]))]
                i = re.sub(r"[^\w\-#.]", "_", Path(f).stem)
                lines = [{"text": l["text"], "box": l["box"]} for l in r["lines"]]
                spans, links, ok, n = build(pairs, lines)
                n_all += n; n_ok += ok; docs += 1
                q = rec("intl", sp, i, r, lines, spans, links)
                fo.write(json.dumps(q, ensure_ascii=False) + "\n")
                for mod in (imgcache33.name, rules33.name):    # 影像與格線的快取：從原本那一頁複製
                    if mod(r).exists() and not mod(q).exists():
                        mod(q).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(mod(r), mod(q))
                if sp == "val":
                    gt[i] = {"file": f, "pairs": pairs}
                    (OUT / "ocr_intl" / f"intl_{i}.json").write_text(json.dumps({"pages": [{"width": r["W"], "height": r["H"], "lines": lines}]}, ensure_ascii=False), encoding="utf-8")
        if gt:
            (OUT / "intl_val.gt.json").write_text(json.dumps({"docs": gt}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"intl {sp}：{docs} 份、{n_all} 組，在 OCR 行裡對到 {n_ok}（{100 * n_ok / max(1, n_all):.1f}%）")


def pool(ocr):
    D, n_all, n_ok = labels("pool_*.jsonl"), 0, 0
    with open(OUT / "pool.jsonl", "w", encoding="utf-8") as fo:
        for f, pairs in D.items():
            i = f"pool_{Path(f).stem}"
            best = None
            for k, pg in enumerate(json.loads((Path(ocr) / f"{i}.json").read_text(encoding="utf-8"))["pages"]):
                ls = [{"text": l["text"], "box": [round(float(v), 1) for v in l["box"]]} for l in pg["lines"] if (l.get("text") or "").strip()]
                ls = [ls[j] for j in reading_order(ls)]
                x = (*build(pairs, ls), pg, ls, k)
                if best is None or x[2] > best[2]:
                    best = x
            if best is None:
                continue
            spans, links, ok, n, pg, ls, k = best
            n_all += n; n_ok += ok
            fo.write(json.dumps(rec("tw", "train", i, {"image": f"D:/p33/pool/img/{f}", "W": pg["width"], "H": pg["height"]}, ls, spans, links), ensure_ascii=False) + "\n")
    print(f"pool：{len(D)} 份、{n_all} 組，在 OCR 行裡對到 {n_ok}（{100 * n_ok / max(1, n_all):.1f}%）")


if __name__ == "__main__":
    intl() if sys.argv[1] == "intl" else pool(sys.argv[2])
