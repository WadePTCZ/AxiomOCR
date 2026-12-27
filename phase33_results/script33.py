"""Phase 33（199）：其他文字系統的補讀。PP-OCRv6 的字表只有中 / 日 / 拉丁 / 希臘字母，沒有韓文、西里爾、泰文、阿拉伯文、天城文 → 這些單據一個標籤都讀不到。
官方的 <語言>_PP-OCRv5_mobile_rec（各約 8 MB，Apache-2.0）補讀同一批文字框（偵測不分文字系統，不用重跑）：
  主模型遇到不認得的字會輸出空白、信心卻很高 → 可信度 = 信心 × min(1, 讀到的字數 ÷ (0.6 × 框的長寬比))
  1. 這一頁有沒有這種文字：取可信度最低的 PROBE 行，各語言模型各讀一次；「一半以上的字母屬於那種文字、信心 ≥ S_MIN、而且高過主模型」的行數 ≥ max(N_MIN, 25%) → 有
  2. 有的話，那個語言的模型讀整頁每一行；讀出來有那種文字、信心 ≥ S_MIN 而且 ≥ 主模型可信度 → 換掉（標 src，後面的中文 / 拉丁字典修正不碰）
python -I script33.py fix --ocr <ocr32 的輸出夾> --list <list.json> --out <新的夾> [--threads 6]
python -I script33.py test --list … --ocr …        只印判斷結果，不寫檔"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
SCRIPTS = {"korean": "가-힣ㄱ-ㅎㅏ-ㅣ", "cyrillic": "Ѐ-ԯ", "th": "฀-๿", "arabic": "؀-ۿݐ-ݿ", "devanagari": "ऀ-ॿ"}
PROBE, N_MIN, S_MIN = 16, 3, 0.85
_M = {}


def rec(name, crops):
    """→ [(文字, 信心)]"""
    if name not in _M:
        from paddlex import create_model
        _M[name] = create_model(model_name=f"{name}_PP-OCRv5_mobile_rec", device="cpu")
    order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1] / max(1, crops[i].shape[0]))
    out = [None] * len(crops)
    for i, r in zip(order, _M[name].predict([crops[i] for i in order], batch_size=8)):
        out[i] = (str(r["rec_text"]), float(r["rec_score"]))
    return out


def ratio(t, name):
    a = [c for c in t if c.isalpha()]
    return len(re.findall(f"[{SCRIPTS[name]}]", t)) / len(a) if a else 0.0


def trust(l):
    b = l["box"]
    return l.get("score", 1.0) * min(1.0, sum(c.isalnum() for c in l["text"]) / max(1.0, 0.6 * (b[2] - b[0]) / max(1, b[3] - b[1])))


def fix_page(im, lines, k=1.0):
    """im = 原圖（BGR）、lines = ocr32 的行（就地改）、k = 原圖 ÷ OCR 頁面的倍率（OCR 把長邊縮到 2400）→ {語言: 換了幾行}"""
    H, W = im.shape[:2]
    cr = []
    for l in lines:
        x0, y0, x1, y1 = [int(v * k) for v in l["box"]]
        c = im[max(0, y0 - 2):min(H, y1 + 2), max(0, x0 - 2):min(W, x1 + 2)]
        cr.append(c if c.size and min(c.shape[:2]) >= 6 else None)
    ok = [i for i in range(len(lines)) if cr[i] is not None and cr[i].shape[1] >= 0.8 * cr[i].shape[0]]
    tr = {i: trust(lines[i]) for i in ok}
    pb = [i for i in sorted(ok, key=tr.get)[:PROBE] if tr[i] < 0.9]
    done = {}
    if len(pb) < N_MIN:
        return done
    for name in SCRIPTS:
        q = rec(name, [cr[i] for i in pb])
        hit = sum(ratio(t, name) >= 0.5 and len(t) >= 2 and s >= S_MIN and s > tr[i] for i, (t, s) in zip(pb, q))
        if hit < max(N_MIN, 0.25 * len(pb)):
            continue
        n = 0
        for i, (t, s) in zip(ok, rec(name, [cr[i] for i in ok])):
            if re.search(f"[{SCRIPTS[name]}]", t) and s >= S_MIN and s >= tr[i]:
                lines[i].update(text=t, score=s, src=name); n += 1
        done[name] = n
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fix", "test"]); ap.add_argument("--ocr", required=True); ap.add_argument("--list", required=True); ap.add_argument("--out", default=""); ap.add_argument("--shard", default="0/1")
    a = ap.parse_args(); sys.argv = sys.argv[:1]
    import cv2
    import numpy as np
    L = json.loads(Path(a.list).read_text(encoding="utf-8"))
    k, n = map(int, a.shard.split("/"))
    c = [0, 0]
    for x in L[k::n]:
        f = Path(a.ocr) / f"{x['id']}.json"
        if not f.exists() or a.out and (Path(a.out) / f.name).exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        im = cv2.imdecode(np.fromfile(x["image"], np.uint8), cv2.IMREAD_COLOR)
        for p in d["pages"]:
            if im is None or not p["lines"] or abs(im.shape[1] / im.shape[0] * p["height"] / p["width"] - 1) > 0.02:      # 長寬比不同（轉正過的頁）：不處理
                continue
            r = fix_page(im, p["lines"], im.shape[1] / p["width"]); c[0] += 1; c[1] += bool(r)
            if r:
                print(x["id"], r, "｜".join(l["text"] for l in p["lines"] if l.get("src"))[:160], flush=True)
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True); (Path(a.out) / f.name).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print(f"{c[0]} 頁、其中 {c[1]} 頁有其他文字")


if __name__ == "__main__":
    main()
