"""Phase 21 ③：低解析度的受控實驗（只用開發集；FATURA 測試集與 Commons 測試集都不碰）。
每頁：load_document（與管線相同）→ 縮小 s 倍（INTER_AREA，模擬低解析度掃描 / 遠拍）→ 放大 k 倍（INTER_CUBIC）→ E1 整頁 OCR。
k 可以是固定倍數，或 auto:T:H = 先只跑偵測量中位數字高 h（寬 ≥ 高的框），h < T 才放大 k = min(3, H / h)，
或 prod = 管線本身的規則（E1 → runner.upscale_factor，環境變數 UPSCALE_T / UPSCALE_H → 放大重跑 E1）。
指標：GT 文字召回 = GT 每一行文字（正規化：NFKC、去空白、小寫、轉繁體；長度 ≥ 2）在這頁 OCR 全文（依閱讀順序串起來）裡找得到的比例。
  SROIE：task1 的逐行標註；CORD test：每個字（word）；WildReceipt test：label ≠ 0 的框；台灣 15 張：GT 的欄位值、key 與值。
python -I lowres_exp.py run <s> <k | auto:T:H> <輸出.json> [每個資料集幾份 = 40]
python -I lowres_exp.py report <輸出.json> …"""
import glob
import json
import os
import random
import re
import statistics as st
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
DS = PROJ / "dataset"
sys.path.insert(0, str(PROJ / "webapp"))
from trad import to_trad                                 # noqa: E402

SEED = 21


def nz(t):
    return to_trad(re.sub(r"\s+", "", unicodedata.normalize("NFKC", t or "")).lower())


def docs_sroie():
    root = DS / "SROIE (ICDAR 2019)" / "SROIE2019-20261128T021315Z-1-001" / "0325updated.task1train(626p)"
    for txt in sorted(root.glob("*.txt")):
        img = txt.with_suffix(".jpg")
        if not img.exists():
            continue
        gts = [ln.split(",", 8)[8] for ln in txt.read_text(encoding="utf-8", errors="replace").splitlines() if ln.count(",") >= 8]
        yield "SROIE", txt.stem, img, gts


def docs_cord():
    root = DS / "CORD A Consolidated Receipt Dataset for Post-OCR Parsing"
    for j in sorted(glob.glob(str(root / "CORD-1k-00*" / "CORD" / "test" / "json" / "*.json"))):
        imgs = glob.glob(str(root / "CORD-1k-00*" / "CORD" / "test" / "image" / (Path(j).stem + ".*")))
        if not imgs:
            continue
        g = json.loads(Path(j).read_text(encoding="utf-8"))
        gts = [w["text"] for ln in g["valid_line"] for w in ln["words"]]       # 逐字（整個 row 串起來時，閱讀順序一交錯就找不到）
        yield "CORD", Path(j).stem, Path(imgs[0]), gts


def docs_wr():
    for line in (DS / "Wildreceipt" / "wildreceipt" / "test.txt").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        did = Path(r["file_name"]).parent.name + "_" + Path(r["file_name"]).stem
        gts = [a["text"] for a in r["annotations"] if a["label"] != 0 and a["text"].strip()]
        yield "WildReceipt", did, DS / "Wildreceipt" / "wildreceipt" / r["file_name"], gts


def docs_tw():
    g = json.loads((PROJ / "phase20_results" / "tw_gt.json").read_text(encoding="utf-8"))["docs"]
    for did, d in g.items():
        gts = [str(v) for k, v in (d.get("fields") or {}).items() if k not in ("date_iso", "currency") and v]
        for p in d.get("pairs") or []:
            gts += [p["key"]] + ([str(p["value"])] if p.get("value") else [])
        yield "TW15", did, PROJ / "參考資料" / "台灣發票收據" / d["file"], gts


def sample(n):
    out = []
    for gen in (docs_sroie, docs_cord, docs_wr):
        ds = list(gen())
        out += random.Random(SEED).sample(ds, min(n, len(ds)))
    return out + list(docs_tw())


def med_h(polys):
    import numpy as np
    hs = []
    for p in polys:
        p = np.asarray(p, dtype=float)
        w, h = np.ptp(p[:, 0]), np.ptp(p[:, 1])
        if w >= h:
            hs.append(h)
    return float(st.median(hs)) if hs else None


def run(s, kspec, out, n):
    import cv2
    from ocr_core import PaddleEngine
    from runner import load_document
    eng = PaddleEngine()
    pp = getattr(eng.ocr, "paddlex_pipeline", None); pp = getattr(pp, "_pipeline", pp)
    det = pp.text_det_model
    res = []
    t_all = time.time()
    for ds, did, img_path, gts in sample(n):
        t0 = time.perf_counter()
        texts, info = [], []
        for img in load_document(img_path):
            if s != 1.0:
                img = cv2.resize(img, (max(8, round(img.shape[1] * s)), max(8, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
            h0 = None
            if kspec == "prod":                          # 與管線完全相同：E1 → runner.upscale_factor（UPSCALE_T / UPSCALE_H）→ 放大重跑 E1
                from runner import upscale_factor, upscale_image
                lines = eng.page_ocr(img)
                h0 = med_h([l[0] for l in lines])
                k = upscale_factor(lines, img.shape)
                if k > 1:
                    img = upscale_image(img, k)
                    lines = eng.page_ocr(img)
            else:
                if kspec.startswith("auto:"):
                    _, T, H = kspec.split(":")
                    h0 = med_h(list(det(img))[0]["dt_polys"])
                    k = min(3.0, float(H) / h0) if h0 and h0 < float(T) else 1.0
                else:
                    k = float(kspec)
                if k != 1.0:
                    img = cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_CUBIC)
                lines = eng.page_ocr(img)
            lines.sort(key=lambda l: (min(p[1] for p in l[0]), min(p[0] for p in l[0])))
            texts += [t for _, t, _ in lines]
            info.append({"shape": list(img.shape[:2]), "k": round(k, 3), "h_det": h0, "h_ocr": med_h([l[0] for l in lines]), "n_lines": len(lines)})
        full = nz("".join(texts))
        g = [x for x in (nz(t) for t in gts) if len(x) >= 2]
        hit = [x in full for x in g]
        res.append({"ds": ds, "doc": did, "n": len(g), "hit": sum(hit), "pages": info, "sec": round(time.perf_counter() - t0, 2)})
        print(f"{ds:11s} {did[:28]:28s} {sum(hit):3d}/{len(g):3d}  k={info[0]['k'] if info else '-'}  {res[-1]['sec']:.1f}s", flush=True)
    Path(out).write_text(json.dumps({"s": s, "k": kspec, "n": n, "docs": res, "sec": round(time.time() - t_all, 1)}, ensure_ascii=False), encoding="utf-8")


def report(paths):
    for p in paths:
        r = json.loads(Path(p).read_text(encoding="utf-8"))
        by = {}
        for d in r["docs"]:
            a = by.setdefault(d["ds"], [0, 0, 0.0, []])
            a[0] += d["hit"]; a[1] += d["n"]; a[2] += d["sec"]
            a[3] += [pg["k"] for pg in d["pages"]]
        cells = "  ".join(f"{ds} {a[0] / max(1, a[1]):.1%} (k>1: {sum(k > 1 for k in a[3])}/{len(a[3])}, {a[2] / max(1, len(a[3])):.1f}s)"
                          for ds, a in by.items())
        print(f"s={r['s']:<5} k={r['k']:<12} {cells}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(float(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 40)
    else:
        report(sys.argv[2:])
