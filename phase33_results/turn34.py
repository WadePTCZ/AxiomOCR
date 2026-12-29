"""Phase 33（308）：轉了 90／180／270 度的掃描頁先轉正再讀（V1、V2 的照片都是正的，A4 掃描件偶爾會橫著掃）。只用第一次讀字的結果判斷，正的頁面完全不動。
判斷（字數 ≥ 3 的行至少 5 行）：過半的行是直的（高 > 1.5 寬）→ 橫躺；這時裁切會自動逆時針轉 90 度去讀，讀得順（平均信心 ≥ 0.8）→ 整頁逆時針 90 度，不順 → 順時針 90 度。
行是橫的但平均信心 < 0.88 → 可能上下顛倒 → 轉 180 度試讀。
guess ：python -I turn34.py guess --list <清單> --ocr <OCR 夾> --out <夾>      → <夾>/<id>.jpg、redo.json（要試讀的，讀到 <夾>/ocr）
adopt ：python -I turn34.py adopt --list <清單> --ocr <OCR 夾> --out <夾>      試讀之後行是橫的，而且信心沒有變差（橫躺的頁：不低於原本 0.05）或明顯變好（上下顛倒：高 0.1 以上）、讀得好的字（信心 ≥ 0.8）沒有變少才採用（換掉影像與 OCR）→ <夾>/list.json（採用的頁多寫 turn = 逆時針轉了幾個 90 度）"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np


def look(f):
    """→ (直的行的比例, 平均信心（用字數加權）, 行數, 讀得好的字數（信心 ≥ 0.8 的行））"""
    pg = max(json.loads(f.read_text(encoding="utf-8"))["pages"], key=lambda p: p["width"] * p["height"]); L = [l for l in pg["lines"] if len(l["text"].replace(" ", "")) >= 3]; n = sum(len(l["text"]) for l in L)
    return sum(l["box"][3] - l["box"][1] > 1.5 * (l["box"][2] - l["box"][0]) for l in L) / max(1, len(L)), sum(l["score"] * len(l["text"]) for l in L) / max(1, n), len(L), sum(len(l["text"]) for l in L if l["score"] >= 0.8)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); ap = argparse.ArgumentParser(); ap.add_argument("cmd"); [ap.add_argument("--" + x, required=True) for x in ("list", "ocr", "out")]; a = ap.parse_args()
    O, R = Path(a.out), Path(a.ocr); O.mkdir(parents=True, exist_ok=True); L = json.loads(Path(a.list).read_text(encoding="utf-8")); redo = []; T = {x["id"]: x["turn"] for x in json.loads((O / "redo.json").read_text(encoding="utf-8"))} if a.cmd == "adopt" else {}
    for it in L:
        f, q, new = R / f"{it['id']}.json", O / f"{it['id']}.jpg", O / "ocr" / f"{it['id']}.json"
        if a.cmd == "guess" and f.exists():
            s, c, n, _ = look(f); k = 0 if n < 5 else (1 if c >= 0.8 else 3) if s > 0.5 else 2 if c < 0.88 else 0
            if k:
                im = cv2.imdecode(np.fromfile(it["image"], np.uint8), cv2.IMREAD_COLOR); cv2.imencode(".jpg", np.rot90(im, k), [1, 95])[1].tofile(str(q)); redo.append({**it, "image": q.as_posix(), "turn": k}); print(it["id"], f"直的行 {s:.2f}、信心 {c:.2f} → 逆時針 {90 * k} 度試讀")
        if a.cmd == "adopt" and new.exists() and q.exists():
            (s0, c0, _, g0), (s, c, _, g) = look(f), look(new); ok = s <= 0.5 and c > (c0 - 0.05 if s0 > 0.5 else c0 + 0.1) and g >= 0.9 * g0; print(it["id"], f"信心 {c0:.2f} → {c:.2f}", "採用" if ok else "不採用")
            if ok:
                it["image"] = q.as_posix(); it["turn"] = T[it["id"]]; [g.unlink() for g in R.glob(f"{it['id']}.*")]; [shutil.copy(g, R) for g in (O / "ocr").glob(f"{it['id']}.*")]
    if a.cmd == "guess": (O / "redo.json").write_text(json.dumps(redo, ensure_ascii=False), encoding="utf-8"); print(f"{len(L)} 張，要試讀 {len(redo)} 張")
    else: (O / "list.json").write_text(json.dumps(L, ensure_ascii=False), encoding="utf-8")
