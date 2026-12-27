"""Phase 33 驗收的計分（PROTOCOL9 §3；使用者 2026-12-23 訂的標準）：自己看圖做的 GT、嚴格比對，分三段報。
  端到端：嚴格召回率（抓對的組數 / GT 組數）、精確率、F1
  讀字  ：GT 配對的 key 與值都能在 OCR 行裡一字不差找到（允許跨行接起來）的比例；key、值分開也報
  配對  ：讀字成立的 GT 配對裡，系統嚴格配對成功的比例
嚴格相同 = metric33 ①（NFKC、繁簡統一、去空白；key 再去冒號 → 逐字相同；同一份文件裡文字相同的配對只算一次）。
不計：值是 null 的 GT、key 或值含 □ 的 GT；系統的配對如果 key 與某個含 □ 的 GT 相同 → 也不計（不算對、也不算錯）。
python -I accept33.py --gt b3=<gt.json> --ocr <OCR 資料夾> [--pred 名稱=檔案 …] [--show] [--only 檔名前綴]
  OCR = <資料夾>/<前綴>_<id>.json（ocr32 的格式）；預測檔的鍵 = tw|<前綴>_<id>（或 --ds 指定）"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
from metric33 import nk, nv, prf                          # noqa: E402
from rapidfuzz import fuzz                                # noqa: E402


def near(a, b):
    """b 可以接在 a 後面：下一行（上下相鄰、水平有重疊）或同一列右邊。"""
    h = max(1.0, min(a[3] - a[1], b[3] - b[1]))
    if min(a[3], b[3]) - max(a[1], b[1]) > 0.4 * h:
        return b[0] > a[0]
    return -0.6 * h < b[1] - a[3] < 2.5 * h and min(a[2], b[2]) - max(a[0], b[0]) > -h


def exact(q, L):
    """q（正規化後）能不能在 OCR 行裡一字不差找到；L = [(正規化的文字, 框)]。允許跨行接：前一行的結尾 ＋ 後一行的開頭。"""
    if any(q in t for t, _ in L):
        return True

    def go(rest, i, used):
        for j, (t, b) in enumerate(L):
            if j in used or not t or not near(L[i][1], b):
                continue
            if t.startswith(rest) or (rest.startswith(t) and go(rest[len(t):], j, used | {j})):
                return True
        return False
    for i, (t, _) in enumerate(L):
        for n in range(min(len(t), len(q) - 1), 0, -1):    # 這一行的結尾 = q 的開頭
            if t.endswith(q[:n]) and go(q[n:], i, {i}):
                return True
    return False


def doc(pairs, lines):
    """→ {"gt": [(key, 值)], "skip": {不計的 key}, "k"/"v": 讀得到嗎, "best": 沒讀到的最像多少}"""
    skip = {nk(p["key"]) for p in pairs if p.get("key") and "□" in f"{p['key']}{p.get('value') or ''}"}
    G = list(dict.fromkeys((nk(p["key"]), nv(p["value"])) for p in pairs if p.get("key") and p.get("value") and "□" not in p["key"] + p["value"]))
    G = [g for g in G if g[0] and g[1]]
    out = {"gt": G, "skip": skip}
    if lines is not None:
        Lv = [(nv(l["text"]), l["box"]) for l in lines]
        Lk = [(nk(l["text"]), l["box"]) for l in lines]
        out["k"], out["v"] = [exact(k, Lk) for k, _ in G], [exact(v, Lv) for _, v in G]
        out["miss"] = [(q, max((fuzz.partial_ratio(q, t) for t, _ in L), default=0)) for ok, L, qs in ((out["k"], Lk, [g[0] for g in G]), (out["v"], Lv, [g[1] for g in G])) for o, q in zip(ok, qs) if not o]
    return out


def score(d, pred):
    """→ (抓對, 系統組數, GT 組數, 讀得到的組數, 讀得到而且抓對, 抓對的集合)"""
    P = {(nk(p["key"]), nv(p["value"])) for p in pred if p.get("value")}
    P = {x for x in P if x in d["gt"] or x[0] not in d["skip"]}
    hit = P & set(d["gt"])
    ok = {g for g, a, b in zip(d["gt"], d.get("k", [True] * len(d["gt"])), d.get("v", [True] * len(d["gt"]))) if a and b} | hit      # 一字不差輸出的當然讀到了（中英兩行的標籤 exact 接不起來；V2 起適用，PROTOCOL9 補充 j）
    return len(hit), len(P), len(d["gt"]), len(ok), len(hit & ok), hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", action="append", required=True); ap.add_argument("--ocr", required=True); ap.add_argument("--ds", default="tw")
    ap.add_argument("--pred", action="append", default=[]); ap.add_argument("--show", type=int, default=0); ap.add_argument("--only", default="")
    ap.add_argument("--have", type=int, default=0, help="1 = 只算 OCR 檔存在的文件")
    a = ap.parse_args(_a[1:])
    D = {}
    for g in a.gt:
        pre, f = g.split("=", 1)
        for did, x in json.loads(Path(f).read_text(encoding="utf-8"))["docs"].items():
            o = Path(a.ocr) / f"{pre}_{did}.json"
            if a.only and not did.startswith(a.only) or a.have and not o.exists():
                continue
            pages = json.loads(o.read_text(encoding="utf-8"))["pages"] if o.exists() else []
            D[f"{a.ds}|{pre}_{did}"] = doc(x["pairs"], [l for p in pages for l in p["lines"] if (l.get("text") or "").strip()])
    n = sum(len(d["gt"]) for d in D.values())
    print(f"{len(D)} 份、GT {n} 組（不計的 key {sum(len(d['skip']) for d in D.values())} 個）")
    k, v, b = (sum(sum(x) for x in y) for y in ([d["k"] for d in D.values()], [d["v"] for d in D.values()], [[p and q for p, q in zip(d["k"], d["v"])] for d in D.values()]))
    print(f"讀字：key {100 * k / n:.1f}%、值 {100 * v / n:.1f}%、兩個都一字不差 {100 * b / n:.1f}%")
    if a.show:
        M = [(q, r, i) for i, d in D.items() for q, r in d["miss"]]
        print("沒讀到的：", dict(Counter("漏（< 50）" if r < 50 else "錯很多（50–80）" if r < 80 else "差一點（≥ 80）" for _, r, _ in M)))
        for q, r, i in sorted(M, key=lambda x: -x[1])[:a.show]:
            print(f"   {i} {q!r} 最像 {r:.0f}")
    rng = random.Random(20261223)
    for s in a.pred:
        name, f = s.split("=", 1)
        P = json.loads(Path(f).read_text(encoding="utf-8"))
        R = {i: score(d, P.get(i, [])) for i, d in D.items()}
        t = [sum(r[c] for r in R.values()) for c in range(5)]
        p, r, f1 = (100 * x for x in prf(*t[:3]))
        ks, bs = list(R), []
        for _ in range(2000):
            q = [R[ks[rng.randrange(len(ks))]] for _ in ks]
            bs.append(tuple(100 * x for x in prf(*[sum(z[c] for z in q) for c in range(3)])))
        ci = lambda c: "[{:.1f}, {:.1f}]".format(*[sorted(x[c] for x in bs)[z] for z in (49, 1949)])      # noqa: E731
        print(f"{name:10s} 端到端：召回 {r:.1f} {ci(1)}、精確 {p:.1f} {ci(0)}、F1 {f1:.1f} {ci(2)}；讀得到時配對正確 {100 * t[4] / max(1, t[3]):.1f}%（{t[4]}/{t[3]}）")
        by = defaultdict(lambda: [0] * 5)
        for i, z in R.items():
            for c in range(5):
                by[i.split("|")[1].split("_")[1]][c] += z[c]
        print("           分層：" + "、".join(f"{g} 召回 {100 * z[0] / max(1, z[2]):.0f} 精確 {100 * z[0] / max(1, z[1]):.0f} 讀字 {100 * z[3] / max(1, z[2]):.0f} 配對 {100 * z[4] / max(1, z[3]):.0f}" for g, z in sorted(by.items())))


if __name__ == "__main__":
    main()
