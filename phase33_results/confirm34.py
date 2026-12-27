"""[Phase 34] 確認頁（webapp/review.py）確認過的單據 → 訓練資料（和其他訓練檔相同的格式，直接加進 run/e5.sh 的 MORE）。
python -I confirm34.py [--data ../webapp/review_data] --out D:/p33/confirm/train.jsonl
只用「這一頁確認完」而且「可以拿來訓練」的頁。每一組的框（系統給的，或人在圖上點的）→ 文字行的第幾個字到第幾個字（block34.spans）→ 標籤、值、連結；
一個標籤配好幾個值 = 同一個實體；沒有任何一組用到的字 = 其他（整頁都確認過，所以可以當反例）。人改過的字不會寫回去：模型實際會看到的是讀出來的字。
兩組搶同一段字 → 只留一組（人確認過的優先），另一組不放，並列在統計裡。
另外印出系統原本的輸出和確認結果的差距（嚴格召回、精確、F1）：第一次有人確認過的答案。確認的人看得到系統的輸出，漏掉的可能沒全部補上 → 召回會偏高。"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]
from align_tw33 import label                              # noqa: E402
from block34 import spans                                 # noqa: E402
from metric33 import nk, nv                               # noqa: E402

USED = ("ok", "edit", "add", "auto")


def record(d, img):
    """一頁 review.json → (訓練紀錄, 用到的組, 可以用的組)"""
    L, P, K, V, R = d["lines"], [p for s in USED for p in d["pairs"] if p["st"] == s and p["kb"] and p["vb"]], {}, set(), []
    free = lambda S, U: all(a < b and not any(l == m and a < y and x < b for m, x, y in U) for l, a, b in S)                       # noqa: E731
    for n, p in enumerate(P):
        k, v = (tuple(sorted(spans(p[x], L))) for x in ("kb", "vb")); others = [x for t in K for x in t if t != k]
        if free(v, [*V, *(x for t in K for x in t), *k]) and free(k, [*V, *others]):
            K[k] = 1; V.update(v); R.append((n, [list(x) for x in k], [list(x) for x in v]))
    S, links, _ = label([{"key": "", "value": ""}] * len(P), L, [(n, tuple(map(tuple, k)), v) for n, k, v in R], 1)
    return {"ds": "confirm", "split": "train", "id": d["id"], "doc": d["id"], "page": 0, "crop": None, "image": img.as_posix(), "W": d["W"], "H": d["H"], "lines": L, "spans": S, "links": links,
            "ign": [], "has": {"role": True, "field": False, "link": True, "row": False}, "full": False, "npages": 1}, len(R), sum(p["st"] in USED for p in d["pairs"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=str(HERE.parent / "webapp/review_data")); ap.add_argument("--out", required=True)
    a = ap.parse_args(_a[1:]); sys.stdout.reconfigure(encoding="utf-8"); O, n, m, T = [], 0, 0, []; key = lambda P: {(nk(p["key"]), nv(p["value"])) for p in P}      # noqa: E731
    for f in sorted(Path(a.data).glob("*/review.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if d["done"]:
            G, S, A = key(p for p in d["pairs"] if p["st"] in USED), key(d["sys"]), key(p for p in d["sys"] if p["q"] >= 0.8); T.append((len(G), len(S), len(S & G), len(A), len(A & G)))
        if d["done"] and d["train"]:
            r, x, y = record(d, f.parent / "page.jpg"); O.append(r); n += x; m += y
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in O), encoding="utf-8")
    print(f"{len(O)} 頁、{n}／{m} 組放進 {a.out}")
    if T:
        g, s, h, x, y = map(sum, zip(*T)); print(f"系統原本的輸出對照 {len(T)} 頁確認過的結果：答案 {g} 組，召回 {100 * h / max(1, g):.1f}、精確 {100 * h / max(1, s):.1f}、F1 {200 * h / max(1, g + s):.1f}；直接採用（q ≥ 0.8）{x} 組，精確 {100 * y / max(1, x):.1f}")
