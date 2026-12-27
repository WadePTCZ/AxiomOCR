"""Phase 33（198）：老師（vlm33 的大模型，本機執行）照我們的規則替沒有標註的訓練影像標「標籤 → 值」→ 訓練資料（ds = pl，不加來源標記）。
只用訓練影像：公開資料集的 train、Commons 照片池（rank ≥ 61 而且上傳者不在驗收集）。不用：驗證 / 測試影像、驗收集 V、先前被中斷的標註清單（intlpub/sel.json、anno/lists）。
python -I distill33.py select --n xfund=25,funsd=40,cord=60,wildreceipt=90,sroie=70,sibr=110,kvp10k=150,vat=12,fatura=20 --out D:/p33/pl/sel.jsonl
python -I distill33.py build  --rec D:/p33/pl/sel.jsonl --pred D:/p33/pl/teacher.json [--student D:/p33/pl/student.json] --out D:/p33/pl/pl.jsonl
過濾（build）：老師的 key 與值都要能在 OCR 行裡找到（align_doc），一份文件找得到的比例 < --min_ok 就整份不用；
  給了學生（目前的 kvllm33）的預測時：只有老師有的配對照用、只有學生有的配對那幾段文字標成「不確定」（不監督），兩邊的 F1 < --min_f1 的整份不用。"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
SRC = ("D:/p33/aligned/train.jsonl", "D:/p33/extra/sibr/aligned/train.jsonl", "D:/p33/extra/kvp10k/aligned/train.jsonl")


def select(a):
    used = {(x["ds"], str(x["id"])) for x in json.loads(Path("D:/p33/intlpub/sel.json").read_text(encoding="utf-8")).values()}
    want = {k: int(v) for k, v in (x.split("=") for x in a.n.split(","))}
    by = defaultdict(lambda: defaultdict(list))
    for f in SRC:
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if (r["ds"], str(r["id"])) not in used and 6 <= len(r["lines"]) <= 160 and not r.get("crop"):
                by[r["ds"]][r["doc"]].append(r)
    rng, out, c = random.Random(20261224), [], Counter()
    for ds, docs in by.items():
        n = want.get(ds, want.get("xfund", 0) if ds.startswith("xfund") else 0)
        for d in rng.sample(sorted(docs), min(n, len(docs))):
            r = docs[d][0]
            out.append({**{k: r[k] for k in ("image", "W", "H", "crop", "lines")}, "ds": "pl", "src": ds, "id": f"{ds}__{r['id']}", "doc": f"{ds}__{r['id']}"}); c[ds] += 1
    rng.shuffle(out)                                       # 隨機順序：中途停下來也是各資料集都有
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(len(out), "份", dict(c), "→", a.out)


def build(a):
    from align_tw33 import align_doc, label
    from metric33 import nk, nv, prf
    from kv_neural import reading_order
    T = json.loads(Path(a.pred).read_text(encoding="utf-8")); S = json.loads(Path(a.student).read_text(encoding="utf-8")) if a.student else None
    st, c = Counter(), Counter()
    with open(a.out, "w", encoding="utf-8") as fo:
        for l in open(a.rec, encoding="utf-8"):
            r = json.loads(l); k = f"{r['ds']}|{r['id']}"
            if k not in T:
                continue
            st["老師看過"] += 1
            pairs = [{"key": p["key"], "value": p["value"]} for p in T[k]]
            L = [{"text": x["text"], "box": x["box"]} for x in r["lines"]]
            L = [L[i] for i in reading_order(L)]
            res, n = align_doc(pairs, L)
            if not n or len(res) / n < a.min_ok:
                st["對不到"] += 1; continue
            if S is not None:
                A = {(nk(p["key"]), nv(p["value"])) for p in pairs}; B = {(nk(p["key"]), nv(p["value"])) for p in S.get(k, [])}
                if 100 * prf(len(A & B), len(A), len(B))[2] < a.min_f1:
                    st["與學生差太多"] += 1; continue
            spans, links, _ = label(pairs, L, res, 1)
            if S is not None:                              # 只有學生抓到的 key / 值：文字標成不確定（拿掉 other 標籤）
                only = [q for x in B - A for q in x if len(q) >= 2]
                spans = [s for s in spans if not (s[3] == 0 and any(q in nv(L[s[0]]["text"][s[1]:s[2]]) or nv(L[s[0]]["text"][s[1]:s[2]]) in q for q in only))]
            for x in L:
                x.pop("_c", None)
            q = {**{z: r[z] for z in ("image", "W", "H", "crop", "id", "doc")}, "ds": "pl", "split": "train", "page": 0, "lines": L, "spans": spans, "links": links, "ign": [],
                 "has": {"role": True, "field": False, "link": True, "row": False}, "full": False, "npages": 1}
            fo.write(json.dumps(q, ensure_ascii=False) + "\n"); st["收"] += 1; st["配對"] += len(links); c[r.get("src", "?")] += 1
    print(dict(st), dict(c), "→", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "build"])
    ap.add_argument("--n", default=""); ap.add_argument("--out", required=True); ap.add_argument("--rec", default=""); ap.add_argument("--pred", default=""); ap.add_argument("--student", default="")
    ap.add_argument("--min_ok", type=float, default=0.8); ap.add_argument("--min_f1", type=float, default=0.0)
    a = ap.parse_args(); sys.argv = sys.argv[:1]
    {"select": select, "build": build}[a.cmd](a)
