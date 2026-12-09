"""Phase 19：通用 key → value 配對（webapp/kv_link.py）的評分。
GT 配對：
  增值税发票（XFUND 格式）：question → linking 的 answer
  WildReceipt test：*_key 框 → 同類別的 *_value 框（不含明細欄頭 Prod_*_key：它的值是整欄）
  CORD test：同一個 line group 裡 is_key 的字（key）與其他字（value）
兩種模式：
  gt  ：把 GT 框 ＋ 文字當成 OCR 結果（只評配對方法）
  ocr ：Phase 17 快取的 E1 偵測行（端到端：漏框、辨識錯、行合併都算進去）
指標（每個 GT 配對）：
  key：有一個預測的 key 段落蓋到 GT key 框（交集 / GT 面積 ≥ 0.3 或 交集 / 預測面積 ≥ 0.5）
  區域對：那個 key 配到的值，框蓋到任一個 GT 值框（同上的條件）
  文字對：值的文字（NFKC、去空白、小寫；金額比數值）等於某個 GT 值，或互相包含且長度差 ≤ 20%
python -I eval_kv.py [gt|ocr] [資料集,…] → phase19_results/eval_kv_<模式>.json"""
import glob
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
DS = PROJ / "dataset"
RUNS = PROJ / "phase17_results" / "runs"
sys.path.insert(0, str(PROJ / "webapp")); sys.path.insert(0, str(PROJ / "phase17_results"))
import kv_link                                           # noqa: E402
import datasets17                                        # noqa: E402
from trad import to_trad                                 # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "gt"
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else ["VAT", "WildReceipt", "CORD"]
WR_KEY = {2: "seller", 4: "address", 6: "phone", 8: "date", 10: "time", 18: "subtotal", 20: "tax", 22: "tips", 24: "total"}


def local(p):
    """Phase 17 快取存的是舊電腦的絕對路徑（C:\\Users\\gilbe\\…）→ 換成本專案的 dataset\\…"""
    p = Path(p)
    if p.exists() or "dataset" not in p.parts:
        return p
    return PROJ.joinpath(*p.parts[p.parts.index("dataset"):])


def nz(t):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", t or "")).lower()


def amt(t):
    m = re.findall(r"\d[\d,]*\.\d{1,2}|\d+", nz(t).replace("¥", "").replace("$", ""))
    try:
        return float(m[-1].replace(",", "")) if m else None
    except ValueError:
        return None


def text_ok(pred, gts):
    if not pred:
        return False
    p = nz(pred)
    for g in gts:
        q = nz(g)
        if not q:
            continue
        if p == q or ((q in p or p in q) and abs(len(p) - len(q)) <= max(2, 0.2 * len(q))):
            return True
        a, b = amt(p), amt(q)
        if a is not None and b is not None and a == b and re.search(r"\d[.,]\d", q):
            return True
    return False


def bb(xs, ys):
    return [min(xs), min(ys), max(xs), max(ys)]


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a):
    return max(1, (a[2] - a[0]) * (a[3] - a[1]))


def hit(pred_box, gt_box):
    if not pred_box:
        return False
    i = inter(pred_box, gt_box)
    return i / area(gt_box) >= 0.3 or i / area(pred_box) >= 0.5


# ---------------------------------------------------------------- GT：每份文件的 (GT 行, GT 配對)
def gt_vat():
    for split in ("train.json", "val.json"):
        for line in (DS / "增值税发票数据集" / "zzsfp" / split).read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            n, js = line.split("\t", 1)
            anns = json.loads(js)
            by = {a["id"]: a for a in anns}
            box = lambda a: bb([p[0] for p in a["points"]], [p[1] for p in a["points"]])
            lines = [{"box": box(a), "text": to_trad(a["transcription"])} for a in anns if a["transcription"].strip()]
            prs = []
            for a in anns:
                if a.get("label", "").lower() != "question":
                    continue
                vs = [by[j] for i, j in (tuple(p) for p in a.get("linking", [])) if i == a["id"] and j in by]
                if vs:
                    prs.append({"key": to_trad(a["transcription"]), "key_box": box(a), "slot": to_trad(a["transcription"]),
                                "values": [to_trad(v["transcription"]) for v in vs], "value_boxes": [box(v) for v in vs]})
            yield Path(n).stem, str(DS / "增值税发票数据集" / "zzsfp" / "imgs" / n), lines, prs


def gt_wr(split="test.txt"):
    for line in (DS / "Wildreceipt" / "wildreceipt" / split).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        did = Path(r["file_name"]).parent.name + "_" + Path(r["file_name"]).stem
        anns = [a for a in r["annotations"] if a["label"] != 0 and a["text"].strip()]
        box = lambda a: bb(a["box"][0::2], a["box"][1::2])
        lines = [{"box": box(a), "text": a["text"]} for a in anns]
        prs = []
        for a in anns:
            if a["label"] in WR_KEY:
                vs = [v for v in anns if v["label"] == a["label"] - 1]
                if vs:
                    prs.append({"key": a["text"], "key_box": box(a), "slot": WR_KEY[a["label"]],
                                "values": [v["text"] for v in vs], "value_boxes": [box(v) for v in vs]})
        yield did, str(DS / "Wildreceipt" / "wildreceipt" / r["file_name"]), lines, prs


def gt_cord(split="test"):
    root = DS / "CORD A Consolidated Receipt Dataset for Post-OCR Parsing"
    for j in sorted(glob.glob(str(root / "CORD-1k-00*" / "CORD" / split / "json" / "*.json"))):
        g = json.loads(Path(j).read_text(encoding="utf-8"))
        qb = lambda q: bb([q["x1"], q["x2"], q["x3"], q["x4"]], [q["y1"], q["y2"], q["y3"], q["y4"]])
        rows = defaultdict(list)
        for ln in g["valid_line"]:
            for w in ln["words"]:
                rows[w.get("row_id")].append(w)
        lines = []
        for ws in rows.values():
            ws = sorted(ws, key=lambda w: w["quad"]["x1"])
            bxs = [qb(w["quad"]) for w in ws]
            lines.append({"box": [min(b[0] for b in bxs), min(b[1] for b in bxs), max(b[2] for b in bxs), max(b[3] for b in bxs)],
                          "text": " ".join(w["text"] for w in ws)})
        prs = []
        for ln in g["valid_line"]:
            kw = [w for w in ln["words"] if w.get("is_key")]
            vw = [w for w in ln["words"] if not w.get("is_key")]
            if kw and vw:
                kb = [qb(w["quad"]) for w in kw]; vbx = [qb(w["quad"]) for w in vw]
                prs.append({"key": " ".join(w["text"] for w in kw), "slot": ln["category"],
                            "key_box": [min(b[0] for b in kb), min(b[1] for b in kb), max(b[2] for b in kb), max(b[3] for b in kb)],
                            "values": [" ".join(w["text"] for w in vw)],
                            "value_boxes": [[min(b[0] for b in vbx), min(b[1] for b in vbx), max(b[2] for b in vbx), max(b[3] for b in vbx)]]})
        yield Path(j).stem, None, lines, prs


GT = {"VAT": gt_vat, "WildReceipt": gt_wr, "CORD": gt_cord,
      # 保留驗證（規則是看著 VAT / WildReceipt test / CORD test 調的 → 這兩個切分從沒看過，只能用 gt 模式：沒有 OCR 快取）
      "WildReceiptTrain": lambda: gt_wr("train.txt"), "CORDdev": lambda: gt_cord("dev")}
report = {}
for ds in ONLY:
    agg = defaultdict(lambda: defaultdict(int))
    examples = []
    n_docs = n_pred_pairs = 0
    for did, img, glines, gprs in GT[ds]():
        if not gprs:
            continue
        if MODE == "gt":
            lines, s = glines, 1.0
        else:
            cache = RUNS / ds / f"{did}.json"
            if not cache.exists():
                continue
            r = json.loads(cache.read_text(encoding="utf-8"))
            if len(r["pages"]) != 1:
                continue
            pg = r["pages"][0]
            if ds == "CORD":
                j = json.loads(Path(glob.glob(str(DS / "CORD A Consolidated Receipt Dataset for Post-OCR Parsing" / "CORD-1k-001" / "CORD" / "test"
                                                 / "json" / f"{did}.json"))[0]).read_text(encoding="utf-8"))
                s = pg["width"] / j["meta"]["image_size"]["width"]
            else:
                s = pg["width"] / Image.open(local(r["image"])).size[0]
            lines = [{"box": [v / s for v in ln["box"]], "text": ln["text"] or ""} for ln in pg["lines"] if ln.get("box")]
        n_docs += 1
        pred = kv_link.pairs(lines)
        n_pred_pairs += sum(p["value"] is not None for p in pred)
        for g in gprs:
            a = agg[g["slot"] if ds == "WildReceipt" else "全部"]
            tot = agg["_全部"]
            ks = [p for p in pred if hit(p["key_box"], g["key_box"])]
            kfound = bool(ks)
            withv = [p for p in ks if p["value"] is not None]
            reg = any(any(hit(p["value_box"], vb) for vb in g["value_boxes"]) for p in withv)
            txt = any(text_ok(p["value"], g["values"]) for p in withv)
            for t in (a, tot):
                t["n"] += 1; t["key"] += kfound; t["has_value"] += bool(withv); t["region"] += reg; t["text"] += txt
            if not reg and len(examples) < 25:
                examples.append({"doc": did, "key": g["key"], "gt": g["values"][0][:40],
                                 "pred": [(p["key"], p["value"], p["how"]) for p in ks][:2]})
    res = {}
    for k, t in agg.items():
        n = max(1, t["n"])
        res[k] = {"n": t["n"], "key_found": round(t["key"] / n, 4), "has_value": round(t["has_value"] / n, 4),
                  "region_ok": round(t["region"] / n, 4), "text_ok": round(t["text"] / n, 4)}
    report[ds] = {"mode": MODE, "docs": n_docs, "pred_pairs_with_value": n_pred_pairs, "by": res, "examples": examples}
    a = res["_全部"]
    print(f"{ds}（{MODE}，{n_docs} 份，GT 配對 {a['n']}）：key 找到 {a['key_found']:.1%}；有配到值 {a['has_value']:.1%}；"
          f"值的區域對 {a['region_ok']:.1%}；值的文字對 {a['text_ok']:.1%}")
    if ds == "WildReceipt":
        for k, v in sorted(res.items(), key=lambda kv: -kv[1]["n"]):
            if not k.startswith("_"):
                print(f"   {k:<10} n={v['n']:4d}  key {v['key_found']:6.1%}  區域對 {v['region_ok']:6.1%}  文字對 {v['text_ok']:6.1%}")
out = Path(__file__).with_name(f"eval_kv_{MODE}.json")
old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
old.update(report)
out.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
