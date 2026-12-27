"""Phase 33：目前部署的配對（規則 schema.kv_pairs ＋ 連結器 NEW）跑在同一份 OCR 行上 → eval33 的預測檔（對照組）。
python -I base33.py --data a.jsonl[,b.jsonl] --tag val --ds sibr,tw   → D:/p33/pred/{RULES,LINK,DEPLOY}_<tag>.json
RULES = 只有規則；LINK = 只有 NEW（與 Phase 32 公開資料集的算法相同）；DEPLOY = 規則 ＋ NEW 補（kv_neural.fill，部署的合併方式；不含勾選框的幾何偵測）。
影像：ocr32 / runner.load_document 的框架（長邊 ≤ 2400、一圖多張先切），再縮放到紀錄的 W × H。"""
import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("MODELS_DIR", str(PROJ / "output"))
import cv2                                                # noqa: E402
import numpy as np                                        # noqa: E402
import torch                                              # noqa: E402,F401
import kv_neural                                          # noqa: E402
from schema import kv_pairs                               # noqa: E402


def page_image(r):
    im = cv2.imdecode(np.fromfile(r["image"], np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    s = min(1.0, 2400 / max(h, w))
    if s < 1:
        im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    if r.get("crop"):
        x0, y0, x1, y1 = r["crop"]
        im = im[y0:y1, x0:x1]
    return cv2.resize(im, (r["W"], r["H"])) if im.shape[:2] != (r["H"], r["W"]) else im


def conv(ps, page):
    out = []
    for p in ps:
        if p.get("value") in (None, "") or not p.get("key"):
            continue
        out.append({"key": re.sub(r"[\s:：]+$", "", p["key"]).strip(), "value": str(p["value"]).strip(), "kb": [p["key_box"]] if p.get("key_box") else [],
                    "vb": [p["value_box"]] if p.get("value_box") else [], "page": page, "p": float(p.get("score") or p.get("p") or 0)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--ds", default="")
    a = ap.parse_args()
    only = set(a.ds.split(",")) - {""}
    out = {n: defaultdict(list) for n in ("RULES", "LINK", "DEPLOY")}
    t0, n = time.time(), 0
    for f in a.data.split(","):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if only and r["ds"] not in only:
                continue
            k = f"{r['ds']}|{r['doc']}"
            lines = [{"text": l["text"], "box": [int(round(v)) for v in l["box"]]} for l in r["lines"]]
            rules = kv_pairs({"lines": lines, "width": r["W"], "height": r["H"]})
            kn = kv_neural.page_pairs(lines, r["W"], r["H"], page_image(r)) or {"pairs": []}
            out["RULES"][k] += conv(rules, r["page"])
            out["LINK"][k] += conv(kn["pairs"], r["page"])
            out["DEPLOY"][k] += conv(kv_neural.fill([dict(p) for p in rules], kn), r["page"])
            n += 1
    for m, d in out.items():
        Path(f"D:/p33/pred/{m}_{a.tag}.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print(n, "頁", round(time.time() - t0, 1), "s", {m: sum(map(len, d.values())) for m, d in out.items()})


if __name__ == "__main__":
    main()
