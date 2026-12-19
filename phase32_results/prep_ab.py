"""Phase 32（171b）：PaddleOCR 的三個文件前處理模型（webapp 一直關著、沒評估過）對拍照單據的影響 —— 成對 A/B，只量「讀得到」。
臂：base（三個都關 = 現行）、ori（PP-LCNet 文件方向 0/90/180/270）、unwarp（UVDoc 攤平）、tline（文字行方向 0/180）、all（三個都開）。
同一份 PP-OCRv6 medium det / rec（部署包的權重）、PaddleOCR 原生管線（不經 webapp 的行重組，五個臂一樣）。
資料：WildReceipt test 前 100 張（手機拍的收據；GT = 每個標註框的文字）＋ 台灣 24 份裡的照片（.jpg / .webp；GT = 葉節點）。
python -I prep_ab.py --arm base|ori|unwarp|tline|all → D:/p32/prep_ab/<arm>/<id>.json（全部文字）；python -I prep_ab.py --score"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
ap = argparse.ArgumentParser()
ap.add_argument("--arm", default="")
ap.add_argument("--score", action="store_true")
A = ap.parse_args()
OUT = Path("D:/p32/prep_ab")
ARMS = {"base": (False, False, False), "ori": (True, False, False), "unwarp": (False, True, False), "tline": (False, False, True),
        "all": (True, True, True)}


def items():
    man = json.loads(Path("D:/p32/manifest.json").read_text(encoding="utf-8"))["items"]
    wr = [it for it in man if it["ds"] == "wildreceipt" and it["split"] == "test"][:100]
    out = []
    for it in wr:
        line = Path(it["ann"]["file"]).read_text(encoding="utf-8").splitlines()[it["ann"]["line"]]
        gt = [a["text"] for a in json.loads(line)["annotations"] if a["text"].strip() and a["label"] != 0]
        out.append({"id": "wr_" + it["id"], "image": it["image"], "gt": gt})
    for it in json.loads(Path("D:/p32/vl18/lists/tw24.json").read_text(encoding="utf-8")):
        if Path(it["image"]).suffix.lower() in (".jpg", ".jpeg", ".webp"):
            out.append({"id": "tw_" + it["id"], "image": it["image"], "gt_file": it["gt"]})
    return out


def run(arm):
    import cv2
    import numpy as np
    sys.path.insert(0, str(PROJ / "webapp"))
    from model_paths import paddle_dir
    from paddleocr import PaddleOCR
    ori, unwarp, tline = ARMS[arm]
    ocr = PaddleOCR(text_detection_model_name="PP-OCRv6_medium_det", text_detection_model_dir=paddle_dir("PP-OCRv6_medium_det"),
                    text_recognition_model_name="PP-OCRv6_medium_rec", text_recognition_model_dir=paddle_dir("PP-OCRv6_medium_rec"),
                    use_doc_orientation_classify=ori, use_doc_unwarping=unwarp, use_textline_orientation=tline)
    d = OUT / arm
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for it in items():
        f = d / f"{it['id']}.json"
        if f.exists():
            continue
        im = cv2.imdecode(np.fromfile(it["image"], np.uint8), cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        s = min(1.0, 2400 / max(h, w))
        if s < 1:
            im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        t = time.time()
        res = list(ocr.predict(im))
        texts = [x for r in res for x in (r.json.get("res", r.json).get("rec_texts") or [])]
        f.write_text(json.dumps({"texts": texts, "sec": round(time.time() - t, 2)}, ensure_ascii=False), encoding="utf-8")
    print(f"{arm} 完成 {time.time() - t0:.0f} s", flush=True)


def score():
    import ast
    import hashlib
    import re
    import unicodedata
    from math import comb
    from rapidfuzz import fuzz
    sys.path.insert(0, str(PROJ / "webapp"))
    from trad import to_trad
    src = (PROJ / "phase30r_results" / "score_inv.py").read_bytes()
    assert hashlib.sha256(src).hexdigest().startswith("a5e92306")
    ns = {"re": re, "unicodedata": unicodedata, "fuzz": fuzz, "to_trad": to_trad}
    t = ast.parse(src.decode("utf-8"))
    exec(compile(ast.Module(body=[n for n in t.body if isinstance(n, ast.FunctionDef) and n.name in {"nfc", "leaves", "nz"}], type_ignores=[]),
                 "s", "exec"), ns)
    nz, leaves = ns["nz"], ns["leaves"]
    found = {arm: [] for arm in ARMS}
    secs = {arm: [] for arm in ARMS}
    groups = []
    for it in items():
        gt = it.get("gt") or [g for _, g in leaves(json.loads(Path(it["gt_file"]).read_text(encoding="utf-8")))]
        gt = [nz(g) for g in gt if nz(g)]
        recs = {arm: OUT / arm / f"{it['id']}.json" for arm in ARMS}
        if not all(f.exists() for f in recs.values()):
            continue
        for arm, f in recs.items():
            d = json.loads(f.read_text(encoding="utf-8"))
            txt = nz(" ".join(d["texts"]))
            found[arm] += [g in txt for g in gt]
            secs[arm].append(d["sec"])
        groups.append(it["id"][:2])
    res = {}
    for arm in ARMS:
        a, b = found["base"], found[arm]
        x = sum(1 for p, q in zip(a, b) if q and not p); y = sum(1 for p, q in zip(a, b) if p and not q)
        n = x + y
        p = min(1.0, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
        res[arm] = {"found": sum(b) / max(1, len(b)), "better": x, "worse": y, "p": p, "sec_median": sorted(secs[arm])[len(secs[arm]) // 2]}
        print(f"{arm:7s} 讀得到 {100 * res[arm]['found']:.2f}%  vs base +{x} / −{y}（p = {p:.2g}）  每張 {res[arm]['sec_median']} s")
    res["n_values"] = len(found["base"])
    res["n_images"] = len(groups)
    (HERE / "prep_ab.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    score() if A.score else run(A.arm)
