"""Phase 19 基準：漏框（偵測召回）與漏辨識，用 Phase 17 快取的 E1 偵測框（phase17_results/runs/<資料集>/<doc>.json 的 pages[0].lines）。
GT 框：WildReceipt（全部文字，含 key / value / Others 類別）、CORD（詞）、SROIE（行，task1）、VAT（增值税发票，文字區塊）。
定義（顆粒度不同：CORD 是詞、PaddleOCR 是行 → 不用 IoU 當主要指標）：
  覆蓋率 cov(g) = max_p 面積(g ∩ p) / 面積(g)；cov ≥ 0.5 = 有偵測到（漏框 = 沒有任何一個偵測框蓋住 GT 框一半以上）
  辨識：有偵測到的 GT 框，GT 文字（去空白、小寫）是否出現在蓋住它的偵測框文字裡（exact）；相似度 = rapidfuzz partial_ratio
  （GT 文字在偵測文字中最像的一段）。另報 IoU ≥ 0.5 的召回（同顆粒度時才有意義）。
python -I det_recall.py [資料集 ...] → phase19_results/det_recall.json"""
import glob
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

from PIL import Image
from rapidfuzz import fuzz

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
DS = PROJ / "dataset"
RUNS = PROJ / "phase17_results" / "runs"
sys.path.insert(0, str(PROJ / "phase17_results"))
import datasets17                                          # noqa: E402
from trad import to_trad                                   # noqa: E402  （datasets17 已把 webapp 加進 sys.path）

WR_CLS = {0: "Ignore", 1: "Store_name_value", 2: "Store_name_key", 3: "Store_addr_value", 4: "Store_addr_key", 5: "Tel_value",
          6: "Tel_key", 7: "Date_value", 8: "Date_key", 9: "Time_value", 10: "Time_key", 11: "Prod_item_value", 12: "Prod_item_key",
          13: "Prod_quantity_value", 14: "Prod_quantity_key", 15: "Prod_price_value", 16: "Prod_price_key", 17: "Subtotal_value",
          18: "Subtotal_key", 19: "Tax_value", 20: "Tax_key", 21: "Tips_value", 22: "Tips_key", 23: "Total_value", 24: "Total_key",
          25: "Others"}


def norm(t):
    """全形 → 半形（NFKC）、去空白、小寫：只比文字內容，不比全半形與空格。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", t or "")).lower()


def bbox(xs, ys):
    return [min(xs), min(ys), max(xs), max(ys)]


def gt_boxes(name, did, img):
    """[(box[x0,y0,x1,y1] 原圖座標, 文字, 類別)]"""
    out = []
    if name == "WildReceipt":
        rec = GT_WR.get(did)
        for a in rec["annotations"]:
            if a["label"] == 0 or not a["text"].strip():
                continue
            b = a["box"]
            out.append((bbox(b[0::2], b[1::2]), a["text"], WR_CLS[a["label"]]))
    elif name == "CORD":
        j = json.loads(Path(GT_CORD[did]).read_text(encoding="utf-8"))
        for ln in j["valid_line"]:
            for w in ln["words"]:
                q = w["quad"]
                if not w["text"].strip():
                    continue
                out.append((bbox([q["x1"], q["x2"], q["x3"], q["x4"]], [q["y1"], q["y2"], q["y3"], q["y4"]]), w["text"],
                            ("key:" if w.get("is_key") else "") + ln["category"].split(".")[0]))
    elif name == "SROIE":
        t = Path(GT_SROIE_DIR) / f"{did}.txt"
        if not t.exists():
            return []
        for line in t.read_text(encoding="utf-8", errors="ignore").splitlines():
            p = line.split(",", 8)
            if len(p) < 9 or not p[8].strip():
                continue
            c = list(map(int, p[:8]))
            out.append((bbox(c[0::2], c[1::2]), p[8], "line"))
    elif name == "VAT":
        for a in GT_VAT[did]:
            pts = a["points"]
            if not a["transcription"].strip():
                continue
            # 管線輸出已轉成繁體（trad.py）→ GT 也轉繁體再比
            out.append((bbox([p[0] for p in pts], [p[1] for p in pts]), to_trad(a["transcription"]), a.get("label", "other").lower()))
    return out


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def area(a):
    return max(1, (a[2] - a[0]) * (a[3] - a[1]))


# ---------------------------------------------------------------- GT 索引
GT_WR = {}
for line in (DS / "Wildreceipt" / "wildreceipt" / "test.txt").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    GT_WR[Path(r["file_name"]).parent.name + "_" + Path(r["file_name"]).stem] = r
GT_CORD = {Path(p).stem: p for p in glob.glob(str(DS / "CORD A Consolidated Receipt Dataset for Post-OCR Parsing" / "CORD-1k-001"
                                                    / "CORD" / "test" / "json" / "*.json"))}
GT_SROIE_DIR = glob.glob(str(DS / "SROIE (ICDAR 2019)" / "*" / "0325updated.task1train(626p)"))[0]
GT_VAT = {}
for split in ("train.json", "val.json"):
    for line in (DS / "增值税发票数据集" / "zzsfp" / split).read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            n, js = line.split("\t", 1)
            GT_VAT[Path(n).stem] = json.loads(js)

names = sys.argv[1:] or ["WildReceipt", "CORD", "SROIE", "VAT"]
report = {}
for name in names:
    agg = defaultdict(lambda: defaultdict(float))
    skipped = defaultdict(int)
    worst = []
    for did, img, _, _, _ in getattr(datasets17, name.lower() if name != "WildReceipt" else "wildreceipt")():
        cache = RUNS / name / f"{did}.json"
        if not cache.exists():
            skipped["沒有快取"] += 1
            continue
        r = json.loads(cache.read_text(encoding="utf-8"))
        if len(r["pages"]) != 1:
            skipped["一張切成多頁"] += 1
            continue
        pg = r["pages"][0]
        W0, H0 = Image.open(img).size
        s = pg["width"] / W0
        if abs(pg["height"] / H0 - s) > 0.02:
            skipped["尺寸對不上（裁切過）"] += 1
            continue
        if name == "CORD":                               # CORD 的標註座標以 meta.image_size 為準
            meta = json.loads(Path(GT_CORD[did]).read_text(encoding="utf-8"))["meta"]["image_size"]
            s = pg["width"] / meta["width"]
        preds = [(ln["box"], ln["text"] or "") for ln in pg["lines"] if ln.get("box")]
        gts = gt_boxes(name, did, img)
        miss_here = 0
        for gb, gtxt, cls in gts:
            g = [v * s for v in gb]
            covs = [(inter(g, p) / area(g), p, t) for p, t in preds]
            cov = max((c for c, _, _ in covs), default=0.0)
            iou = max((inter(g, p) / (area(g) + area(p) - inter(g, p)) for p, _ in preds), default=0.0)
            txt = "".join(t for c, _, t in sorted(covs, key=lambda x: x[1][0]) if c >= 0.3)
            ng = norm(gtxt)
            exact = bool(ng) and ng in norm(txt)
            sim = fuzz.partial_ratio(ng, norm(txt)) if ng and txt else 0.0
            for key in ("全部", cls if name in ("WildReceipt", "VAT") else ("key" if cls.startswith("key:") else "value")):
                a = agg[key]
                a["n"] += 1
                a["det"] += cov >= 0.5
                a["iou50"] += iou >= 0.5
                if cov >= 0.5:
                    a["rec_exact"] += exact
                    a["rec_sim"] += sim
                    a["n_det"] += 1
                else:
                    a["missed_chars"] += len(ng)
            if cov < 0.5:
                miss_here += 1
        worst.append((miss_here, len(gts), did))
    res = {}
    for k, a in agg.items():
        n, nd = a["n"], max(1, a["n_det"])
        res[k] = {"n": int(n), "det_recall": round(a["det"] / n, 4), "iou50_recall": round(a["iou50"] / n, 4),
                  "rec_exact_given_det": round(a["rec_exact"] / nd, 4), "rec_sim_given_det": round(a["rec_sim"] / nd, 1),
                  "end_to_end_exact": round(a["rec_exact"] / n, 4)}
    worst.sort(reverse=True)
    report[name] = {"skipped": dict(skipped), "by_class": dict(sorted(res.items(), key=lambda kv: -kv[1]["n"])),
                    "worst_docs": [{"doc": d, "missed": m, "gt": g} for m, g, d in worst[:10]]}
    a = res["全部"]
    print(f"{name}: GT 框 {a['n']}；漏框 {1 - a['det_recall']:.2%}（偵測召回 {a['det_recall']:.2%}，IoU≥0.5 {a['iou50_recall']:.2%}）；"
          f"有框時辨識完全正確 {a['rec_exact_given_det']:.2%}（相似度 {a['rec_sim_given_det']}）；整體讀到 {a['end_to_end_exact']:.2%}；略過 {dict(skipped)}")
out = Path(__file__).with_name("det_recall.json")
old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
old.update(report)
out.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
