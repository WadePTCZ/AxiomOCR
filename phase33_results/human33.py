"""Phase 33（194 的參考線）：獨立標註者只看圖抄 key → value，和資料集的 GT 比 → 「人」在這些 GT 上能拿幾分（文獻沒有人報過）。
python -I human33.py make            → D:/p33/human/{img/*.jpg（val 抽 10 份）, examples/（train 的 4 份圖 ＋ GT 當示範）, key.json（檔名 ↔ 資料集，標註者不看）}
python -I human33.py score           → 讀 D:/p33/human/answers.json {"h01": [{"key","value"}…]}，用 metric33 的 ①② 計分；同時列出部署中的 NEW 在同一批的分數
python -I human33.py agree           → 兩組真人標同一批表單的一致率（驗收的同一把尺）→ D:/p33/human/agree.json"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
cmd, sys.argv = sys.argv[1], sys.argv[:1]
import cv2                                                # noqa: E402
import numpy as np                                        # noqa: E402
import eval33 as E                                        # noqa: E402
import metric33 as M                                      # noqa: E402
ROOT = Path("D:/p33/human")


def save(it, dst):
    im = cv2.imdecode(np.fromfile(it["image"], np.uint8), cv2.IMREAD_COLOR)
    s = min(1.0, 2400 / max(im.shape[:2]))
    if s < 1:
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(dst))


def fix(it):
    return dict(it, image=it["image"].replace(E.OLD, str(E.PROJ)))


# ───────────────────────── agree：人對人的一致率（2026-12-25 使用者問「人看沒看過的單據大約幾 % 準」） ─────────────────────────
def agree():
    """同一批表單、兩組真人的標籤互比，用驗收的同一把尺（標籤與值都逐字相同，同一份裡相同的配對只算一次）。
    F1 = 2 ×（兩邊都有的配對）÷（甲的配對 ＋ 乙的配對）；區間 = 以文件為單位重抽 1,000 次。結果 → ROOT/agree.json（報告與簡報從這裡讀）。
    資料：FUNSD 原版（P30R）、Vu & Nguyen 2020 修訂版（arXiv 2010.05322 的公開檔）、RFUND（PEneo 作者 2024 重標；也含 XFUND）；V1 國內的初稿與定稿。"""
    import zipfile
    from collections import Counter
    from extra33 import join, rfund_g
    from accept33 import doc
    RF, FU = Path("D:/p33/data/RFUND/x/labels"), Path("D:/p30r/data/FUNSD/dataset")
    LAB = {"question": "key", "answer": "value"}
    J = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))   # noqa: E731

    def pairs(ents, links):
        t, out = {e["id"]: e for e in ents}, set()
        for a, b in links:
            if a in t and b in t:
                a, b = t[a], t[b]
                a, b = (b, a) if (a["role"], b["role"]) == ("value", "key") else (a, b)
                if (a["role"], b["role"]) == ("key", "value") and M.nk(a["text"]) and M.nv(b["text"]):
                    out.add((M.nk(a["text"]), M.nv(b["text"])))
        return out

    def orig(es):
        return pairs([{"id": e["id"], "role": LAB.get(e["label"]), "text": join(w["text"] for w in e["words"]) if e.get("words") else e["text"]} for e in es], {tuple(l) for e in es for l in e["linking"]})

    def rfund(d):
        g = rfund_g(d); return pairs(g["entities"], g["links"])

    def soft(A, B):                                        # 內容大致相同（相似度 ≥ 0.8）的一對一配對
        B, n = [(M.content(k), M.content(v)) for k, v in B], 0
        for k, v in ((M.content(k), M.content(v)) for k, v in A):
            j = next((i for i, b in enumerate(B) if min(M.sim(k, b[0]), M.sim(v, b[1])) >= 0.8), None)
            if j is not None:
                n += 1; B.pop(j)
        return n

    def f1(R, c):
        return 200 * sum(r[c] for r in R) / max(1, sum(r[0] + r[1] for r in R))

    def stat(R):
        rng = random.Random(0); S = [[rng.choice(R) for _ in R] for _ in range(1000)]
        ci = lambda c: [round(x, 1) for x in (lambda v: (v[25], v[974]))(sorted(f1(s, c) for s in S))]   # noqa: E731
        return {"份數": len(R), "組數": [sum(r[0] for r in R), sum(r[1] for r in R)], "嚴格": round(f1(R, 2), 1), "嚴格區間": ci(2), "內容": round(f1(R, 3), 1), "內容區間": ci(3)}
    row = lambda A, B: (len(A), len(B), len(A & B), soft(A, B))   # noqa: E731
    out, X = {}, []
    for lg in ("zh", "ja", "fr", "it", "pt"):
        O = {d["id"]: d["document"] for d in J(HERE.parent / "dataset" / f"xfund_{lg}" / f"{lg}.val.json")["documents"]}
        N = {d["uid"]: d for d in J(RF / f"{lg}.val.json")["documents"]}
        R = [row(orig(O[k]), rfund(N[k])) for k in sorted(set(O) & set(N))]; X += R; out[f"XFUND {lg}"] = stat(R)
    out["XFUND 五種語言"] = stat(X)
    z = zipfile.ZipFile("D:/p33/dl/funsd_vu/vu.zip"); VU = {(n.split("/")[1], Path(n).stem): n for n in z.namelist() if n.startswith("FUNSD/") and "adjusted" in n and n.endswith(".json")}
    D, why = [], Counter()
    for sp, sd in (("val", "testing_data"), ("train", "training_data")):
        N = {d["uid"]: d for d in J(RF / f"en.{sp}.json")["documents"]}
        for p in sorted((FU / sd / "annotations").glob("*.json")):
            if p.stem in N and (sd, p.stem) in VU:
                D.append((orig(J(p)["form"]), orig(json.loads(z.read(VU[sd, p.stem]).decode("utf-8-sig"))["form"]), rfund(N[p.stem])))
    for n, i, j in (("原版 對 Vu", 0, 1), ("原版 對 RFUND", 0, 2), ("Vu 對 RFUND", 1, 2)):
        out[f"FUNSD {n}"] = stat([row(d[i], d[j]) for d in D])
    out["FUNSD 三版平均"] = {k: round(sum(out[f"FUNSD {n}"][k] for n in ("原版 對 Vu", "原版 對 RFUND", "Vu 對 RFUND")) / 3, 1) for k in ("嚴格", "內容")}
    for o, _, n in D:                                      # 不一致的原因（原版 對 RFUND）
        why["一致"] += 2 * len(o & n)
        for A, B in ((o - n, n), (n - o, o)):
            for k, v in A:
                why["文字差幾個字" if any(M.sim(a, k) >= .8 and M.sim(b, v) >= .8 for a, b in B) else "界線不同" if any((k in a or a in k) and (v in b or b in v) for a, b in B)
                    else "同鍵不同值或同值不同鍵" if any(a == k or b == v for a, b in B) else "只有一邊列了"] += 1
    out["不一致的原因"] = {k: [v, round(100 * v / sum(why.values()), 1)] for k, v in why.most_common()}
    A, B = J("D:/p33/commons4/gt.json")["docs"], J("D:/p33/V/tw.gt.json")["docs"]; R = []   # V1 國內：標註者的初稿 對 核對原圖後的定稿
    for k in B:
        g = doc(B[k]["pairs"], None); d = {x for x in doc(A[k]["pairs"], None)["gt"] if x[0] not in g["skip"]}; g = set(g["gt"]); R.append(row(d, g))
    out["V1 國內 初稿 對 定稿"] = stat(R)
    (ROOT / "agree.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, json.dumps(v, ensure_ascii=False))


if cmd == "agree":
    agree()
elif cmd == "make":
    (ROOT / "img").mkdir(parents=True, exist_ok=True); (ROOT / "examples").mkdir(exist_ok=True)
    rng = random.Random(20261223)
    V, T = E.items("val"), E.items("train")
    pick = [(d, 1) for d in E.FORMS[:7]] + [("funsd", 1), ("sibr", 2)]
    key, i = {}, 0
    for ds, n in pick:
        for k in rng.sample(sorted(k for k in V if k.startswith(ds + "|")), n):
            i += 1
            key[f"h{i:02d}"] = k
            save(fix(V[k]), ROOT / "img" / f"h{i:02d}.jpg")
    for j, ds in enumerate(("xfund_zh", "xfund_fr", "funsd", "sibr"), 1):
        k = rng.choice(sorted(k for k in T if k.startswith(ds + "|")))
        it = fix(T[k]); g = it.get("g") or E.gt32.load(it); en = {e["id"]: e["text"] for e in g["entities"]}
        save(it, ROOT / "examples" / f"ex{j}.jpg")
        (ROOT / "examples" / f"ex{j}.json").write_text(json.dumps([{"key": en[a], "value": en[b]} for a, b in g["links"]], ensure_ascii=False, indent=0), encoding="utf-8")
    (ROOT / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(key)
else:
    key, ans = json.loads((ROOT / "key.json").read_text(encoding="utf-8")), json.loads((ROOT / "answers.json").read_text(encoding="utf-8"))
    base = json.loads(Path("D:/p33/pred/BASE_val.json").read_text(encoding="utf-8"))
    V = E.items("val")
    tot = {n: [[0, 0, 0], [0, 0, 0]] for n in ("標註者", "部署中的系統")}
    for h, k in key.items():
        gt = M.gt_doc(V[k].get("g") or E.gt32.load(V[k]))
        row = []
        for n, sp in (("標註者", ans.get(h, [])), ("部署中的系統", base.get(k, []))):
            for q, f in enumerate((M.score_strict, M.score_content)):
                t = f(gt, sp)
                tot[n][q] = [a + b for a, b in zip(tot[n][q], t)]
                row.append("{:.0f}".format(100 * M.prf(*t)[2]))
        print(f"{h} {k:34s} GT {len(gt['pairs']):3d}   標註者 嚴格 {row[0]:>3s} 內容 {row[1]:>3s}   部署 嚴格 {row[2]:>3s} 內容 {row[3]:>3s}")
    for n, (a, b) in tot.items():
        print(f"{n}：嚴格 P/R/F1 " + " ".join(f"{100 * x:.1f}" for x in M.prf(*a)) + "；內容 " + " ".join(f"{100 * x:.1f}" for x in M.prf(*b)))
