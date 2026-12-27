"""Phase 33（316）：給驗證器認識 A4 用的頁：有文字層的網路 PDF 頁 → 畫成掃描圖（150 dpi；四種劣化，和讀字測試 webread.py 相同）→ 之後由 sys34.sh 讀字。
這些頁（與同一個網站的頁）都不給編碼器訓練；標準答案 = 老師 S2 在 PDF 原文字上的完整輸出，不是人工答案，只用來練驗證器、比較模型。
python -I a4set34.py draw <資料夾> --ids <id 清單.json>                       指定的頁
python -I a4set34.py draw <資料夾> --pages <jsonl,…> --n 22 --langs eng_Latn,… 每種語言抽幾頁（固定亂數）
      → <資料夾>/img/<id>.png、<資料夾>/list.json（已經有的留著，新的接在後面）
python -I a4set34.py text <資料夾> --pages <jsonl,…> --skip <已經有老師輸出的 jsonl,…>   list.json 裡還沒有老師輸出的頁 → <資料夾>/text.jsonl、text.norm.jsonl（數字寫法換成老師熟的，字數不變）
python -I a4set34.py ref <資料夾> --raw <頁 jsonl>=<老師 raw.pt> …              → <資料夾>/ref.json：{id: [[標籤, 值]…]}（買賣方區塊、品項表續行先接回來）"""
import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as P

NOISE = {0: (0.5, 0.95, 4, 75), 1: (0.8, 0.85, 7, 55), 2: (1.0, 0.75, 9, 40)}      # 模糊 σ、對比、雜訊 σ、JPEG 品質


def draw(i, seed):
    """→ (灰階圖, 劣化種類, 歪幾度)"""
    _, a, b, h, pi = i.split("_"); f = next(q for q in (Path(f"D:/p33/web/pdf2/{a}_{b}/{h}.pdf"), Path(f"D:/p33/web/pdf/{a}_{b}/{h}.pdf")) if q.exists())
    m = int(hashlib.sha1(i.encode()).hexdigest(), 16) % 4; z = np.random.default_rng(m * 1000 + seed); g = cv2.cvtColor(np.array(P.PdfDocument(str(f))[int(pi)].render(scale=(200 if m == 3 else 150) / 72).to_numpy()), cv2.COLOR_BGR2GRAY)
    hh, ww = g.shape; k = float(z.normal(0, 0.35)); g = cv2.warpAffine(g, cv2.getRotationMatrix2D((ww / 2, hh / 2), k, 1), (ww, hh), flags=cv2.INTER_CUBIC, borderValue=255)
    if m == 3:                                             # 黑白二值（影印機、傳真）
        g = cv2.GaussianBlur(g, (0, 0), 0.7); return np.where(g + z.normal(0, 12, g.shape) < 150, 0, 255).astype(np.uint8), m, k
    s, c, n, q = NOISE[m]; g = cv2.GaussianBlur(g, (0, 0), s).astype(float) * c + 255 * (1 - c) * 0.8; g = np.clip(g + z.normal(0, n, g.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 0), m, k


def rows(fs):
    return [r for f in fs.split(",") for r in map(json.loads, open(f, encoding="utf-8"))]


def text(a):
    """數字寫法 1 234,56 → 1.234,56（和 webnorm.py 相同）"""
    sp = re.compile(r"(?<![\d.,])(\d{1,3}(?: \d{3})+)([.,])(\d{2})(?!\d)"); f = lambda m: m[1].replace(" ", "," if m[2] == "." else ".") + m[2] + m[3]                     # noqa: E731
    W = Path(a.dir); I = {x["id"] for x in json.loads((W / "list.json").read_text(encoding="utf-8"))} - {r["id"] for r in rows(a.skip)}; R = {r["id"]: r for r in rows(a.pages) if r["id"] in I}; assert set(R) == I, sorted(I - set(R))[:5]
    with open(W / "text.jsonl", "w", encoding="utf-8") as o, open(W / "text.norm.jsonl", "w", encoding="utf-8") as q:
        for i in sorted(R):
            r = R[i]; o.write(json.dumps(r, ensure_ascii=False) + "\n")
            for x in r["lines"]:
                t = sp.sub(f, x["text"]); assert len(t) == len(x["text"]); x["text"] = t
            q.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("要老師標的", len(R), "頁")


def ref(a):
    import torch
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "webapp")]; sys.argv = sys.argv[:1]
    from party34 import join, joincells
    from post33 import decode, labels
    W, L, O = Path(a.dir), labels(), {}; I = {x["id"] for x in json.loads((W / "list.json").read_text(encoding="utf-8"))}
    for s in a.raw:
        p, f = s.split("="); T = torch.load(f, weights_only=False)
        for r in rows(p):
            if r["id"] in I and f"{r['ds']}|{r['id']}" in T:
                O[r["id"]] = [[c["key"], c["value"]] for c in joincells(join(decode(r, T[f"{r['ds']}|{r['id']}"], L=L)), r["lines"])]
    (W / "ref.json").write_text(json.dumps(O, ensure_ascii=False), encoding="utf-8"); print("參考答案", len(O), "頁、", sum(map(len, O.values())), "組；缺", len(I - set(O)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["draw", "text", "ref"]); ap.add_argument("dir"); ap.add_argument("--ids"); ap.add_argument("--pages"); ap.add_argument("--n", type=int, default=22); ap.add_argument("--langs", default=""); ap.add_argument("--skip"); ap.add_argument("--raw", nargs="+"); a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    if a.cmd != "draw":
        return {"text": text, "ref": ref}[a.cmd](a)
    W = Path(a.dir); (W / "img").mkdir(parents=True, exist_ok=True); f = W / "list.json"; L = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []; have = {x["id"] for x in L}
    if a.ids:
        I = json.loads(Path(a.ids).read_text(encoding="utf-8"))
    else:
        R = [r["id"] for p in a.pages.split(",") for r in map(json.loads, open(p, encoding="utf-8"))]; I = []
        for g in a.langs.split(","):
            q = sorted(i for i in R if "_".join(i.split("_")[1:3]) == g); random.Random(316).shuffle(q); I += q[:a.n]
    for i in I:
        if i not in have:
            g, m, k = draw(i, len(L)); o = W / "img" / f"{i}.png"; cv2.imencode(".png", g)[1].tofile(str(o)); L.append({"id": i, "image": o.as_posix(), "m": m, "angle": round(k, 2), "pdf": True})
    f.write_text(json.dumps(L, ensure_ascii=False, indent=0), encoding="utf-8"); print("一共", len(L), "頁，這次加", len(L) - len(have))


if __name__ == "__main__":
    main()
