"""Phase 33（201）：沒有標籤的新影像 → kvllm33 / vlm33 吃的頁面記錄（訓練用的照片池、驗收集 V 共用同一支）。
python -I page33.py lines --list <清單 json：[{"id","image"}…]> --ocr <OCR 資料夾> --ds tw|intl --out <pages.jsonl>
      OCR = ocr32.py 的輸出（<id>.json）；一張影像被切成好幾頁時取面積最大的一頁（PROTOCOL9 補充 b）
      --ink <ocr33 讀墨色影像的輸出夾>：第二次偵測，只補原本沒框到的行
      --probs <ocr33 的輸出夾> --ctc <新的夾>：把讀字當下的 CTC 機率（ocr33.py）排成跟 pages.jsonl 一樣的行順序；接回來的行、多語補讀的行沒有機率（空的 → 之後不修）
python -I page33.py fix --pages <pages.jsonl> --ctc <資料夾> [--others K=<墨色影像的 OCR 夾>,O=<OpenOCRv2 的機率夾>,…] --out <pages_f.jsonl>
      讀字修正：好幾個 CTC 辨識模型一起裁決（vote33.py，不用 VLM）＋ 中文 / 外文標籤字典；沒有 --others = 只用主讀者與字典。
      最後一步 = 座標攤平（flat33：微歪、捲曲的頁面；影像用完之後才做，box0 = 原本的框）
      多語補讀的行（src，script33）不修：字典與第二讀者的字表都沒有那些文字"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]


def region(f, n, k):
    """一張影像被切成 n 頁時，第 k 頁在（長邊縮到 ≤ 2400 的）影像上的範圍；與 align33 同一個算法"""
    import cv2
    import numpy as np
    from layout import split_documents
    im = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    s = min(1.0, 2400 / max(h, w))
    R = split_documents(cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else im)
    assert len(R) == n, f
    return [int(v) for v in R[k]]


def ink(L, f, w):
    """墨色影像讀到、但原本的框蓋不到 3 成的行（信心 ≥ 0.8；一個字的要是英文字母或數字：QR 碼常被讀成「回」）→ 加進來"""
    if not f.exists():
        return L, 0
    p = json.loads(f.read_text(encoding="utf-8"))["pages"]; p = max(p, key=lambda p: p["width"] * p["height"]); k, new = w / p["width"], []
    for j, x in enumerate(p["lines"]):
        b, t = [round(v * k, 1) for v in x["box"]], (x.get("text") or "").strip(); s = max((b[2] - b[0]) * (b[3] - b[1]), 1)
        if x["score"] >= 0.8 and t and not re.fullmatch(r"[回口□日田圖品\W_]+", t) and (len(t) > 1 or t.isascii() and t.isalnum()) and all(max(0, min(b[2], c["box"][2]) - max(b[0], c["box"][0])) * max(0, min(b[3], c["box"][3]) - max(b[1], c["box"][1])) < 0.3 * s for c in L):
            new.append({"text": x["text"], "box": b, **({"poly": [[round(v * k) for v in q] for q in x["poly"]]} if x.get("poly") else {}), "i": f"k{j}"})
    return L + new, len(new)


def lines(a):
    import numpy as np
    from kv_neural import reading_order
    from join33 import rejoin
    from post33 import labels
    n, add, lab = 0, 0, labels()
    with open(a.out, "w", encoding="utf-8") as fo:
        for it in json.loads(Path(a.list).read_text(encoding="utf-8")):
            f = Path(a.ocr) / f"{it['id']}.json"
            if not f.exists():
                print("沒有 OCR：", it["id"]); continue
            o = json.loads(f.read_text(encoding="utf-8"))
            k = max(range(len(o["pages"])), key=lambda i: o["pages"][i]["width"] * o["pages"][i]["height"])
            pg = o["pages"][k]
            L = [{"text": l["text"], "box": [round(float(v), 1) for v in l["box"]], **{q: l[q] for q in ("src", "poly") if l.get(q)}, "i": n0} for n0, l in enumerate(pg["lines"]) if (l.get("text") or "").strip()]
            zk, nk = None, 0
            if a.ink and len(o["pages"]) == 1:             # 墨色影像（ink33.py）再偵測一次：只加入原本沒有框到的行，編號 "k<行>"
                L, nk = ink(L, Path(a.ink) / f"{it['id']}.json", pg["width"]); add += nk; zk = np.load(str(Path(a.ink) / f"{it['id']}.p0.npz")) if nk else None
            L = rejoin(L, lab)                             # 標籤被切在字中間（數量單｜價金｜額）→ 接回來
            L = [L[i] for i in reading_order(L)]
            n += len(L); rid = it["id"] + (f"#p{k}" if len(o["pages"]) > 1 else ""); ix = [None if l.get("src") else l.get("i") for l in L]
            if a.probs:
                z = np.load(str(Path(a.probs) / f"{it['id']}.p{k}.npz")); Path(a.ctc).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(str(Path(a.ctc) / (rid.replace("#", "_") + ".npz")), **{f"{q}{m}": (zk[q + j[1:]] if isinstance(j, str) else z[f"{q}{j}"]) if j is not None else np.zeros((0, 1), np.float16) if q == "p" else np.array([], dtype="<U1") for m, j in enumerate(ix) for q in "cp"})
            for l in L:
                l.pop("i", None)
            fo.write(json.dumps({"ds": a.ds, "split": "x", "id": rid, "doc": it["id"], "page": k, "crop": region(it["image"], len(o["pages"]), k) if len(o["pages"]) > 1 else None, "image": it["image"],
                                 "W": pg["width"], "H": pg["height"], "lines": L, "spans": [], "links": [], "ign": [], "has": {"role": True, "field": False, "link": True, "row": False},
                                 "full": False, "npages": len(o["pages"])}, ensure_ascii=False) + "\n")
    print(a.out, n, "行" + (f"（墨色影像補了 {add} 行）" if a.ink else ""))


def fix(a):
    import lang33 as la
    import lexfix33 as lf
    import vote33 as vt
    from kv_neural import reading_order
    from flat33 import flat
    from join33 import rejoin, unstack
    from post33 import labels
    lab = labels(); words = lf.lexicon(); wset = set(words); lat0 = lf.lat_lexicon(); spec = dict(x.split("=", 1) for x in a.others.split(",") if x)
    n = ch = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for l in open(a.pages, encoding="utf-8"):
            r = json.loads(l); lat = (lat0[0], lat0[1] | la.own(la.languages([x["text"] for x in r["lines"]])))      # 這一頁語言的常用詞不改
            C = lf.load_probs(a.ctc, r["id"]); O = vt.Others(spec, r); assert len(C) == len(r["lines"]), r["id"]
            L = [x if x.get("src") or not len(c[1]) else dict(x, text=vt.final(vt.prepare(x["text"], c, O[i], (words, wset, lat, lab)))) for i, (x, c) in enumerate(zip(r["lines"], C))]
            L = [x if x.get("src") else dict(x, text=lf.zh_fix(lf.taxid(lf.unmix(lf.single(x["text"], *c), lat0[1]), *c), *c, lab)) for x, c in zip(L, C)]
            L = lf.seps(L, C)                              # 同一份單據的小數點只有一種寫法
            L, g = lf.alpha(L)                             # 捷克文、波蘭文沒有的字母 → 換掉之後再對一次標籤字典
            L = [x if x.get("src") or not len(c[1]) else dict(x, text=lf.lat_fix(x["text"], *c, *lat, 1.0)) for x, c in zip(L, C)] if g else L
            L = lf.lang_fix(L, C)                          # 外文：語言詞頻表（重音符號、差一個字母的常用詞）
            L = [dict(x, text=lf.rtl(x["text"], lab)) for x in L]      # 由右往左印的章
            n += len(L); ch += sum(x["text"] != y["text"] for x, y in zip(L, r["lines"]))
            r = flat(dict(r, lines=L))[0]; L = r["lines"]
            J = rejoin(unstack(L), lab)                    # 直的數字框照列拆開；字修對之後（而且列對齊之後）才看得出來的標籤，再接一次
            if [x["text"] for x in J] != [x["text"] for x in L]:
                L = [J[i] for i in reading_order(J)]
            fo.write(json.dumps(dict(r, lines=L), ensure_ascii=False) + "\n")
    print(a.out, n, "行，改了", ch, "行")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lines", "fix"])
    for k in ("list", "ocr", "ds", "pages", "ctc", "others", "probs", "ink", "out"):
        ap.add_argument(f"--{k}", default="")
    a = ap.parse_args(_a[1:])
    {"lines": lines, "fix": fix}[a.cmd](a)
