"""Phase 20（115 / 116）：店名 ＋ 地址的行排序器，用更多訓練資料重訓並評估。
訓練資料：phase15_results/foreign_train（SROIE / WildReceipt / FATURA）＋ phase20_results/train_ocr（WildReceipt train、FATURA 40 個訓練版型）；
  以文件代碼去重；排除評測文件（SROIE 評測 517 份、WildReceipt test）與 FATURA 的 10 個測試版型。
標籤：店名 = 與 GT 最像的一行（或這一行 ＋ 下一行，ratio ≥ 80）；地址 = GT 地址（合併字串）裡出現的行（partial_ratio ≥ 90、至少 4 字）。
三個資料集的總權重相同。地址的特徵用店名模型預測的那一行當參考（訓練與使用時一致）。
評估（Phase 17 評測快取，eval_foreign.match 完全相同才算對）：店名 舊模型 vs 新模型；地址 現在的 schema vs 地址排序器。
python -I train_lines.py → webapp/data/seller_ranker_v2.pkl、addr_ranker.pkl、phase20_results/train_lines.json"""
import json
import os
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz
from sklearn.ensemble import HistGradientBoostingClassifier

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "webapp")); sys.path.insert(0, str(PROJ / "phase14_results"))
import kv_link                                           # noqa: E402
import seller_rank as SR                                 # noqa: E402
from schema import extract_schema, clean_text            # noqa: E402

src = (PROJ / "phase14_results" / "eval_foreign.py").read_text(encoding="utf-8")
head = src.split("report = {}")[0].replace("W = Path(sys.argv[1]); sys.path.insert(0, str(W))", "")
head = head.replace("root = Path(sys.argv[2]); S = sys.argv[3] if len(sys.argv) > 3 else \"E4\"", "")
head = head.replace("out_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None", "")
ns = {}
exec(compile(head, "eval_foreign_head", "exec"), ns)
match = ns["match"]
FATURA_TEST = {50, 7, 32, 39, 2, 12, 4, 49, 10, 25}
RUNS = PROJ / "phase17_results" / "runs"
nz = lambda t: re.sub(r"[^0-9a-z一-鿿]", "", (t or "").lower())
lines_of = lambda page: [{"box": l["box"], "text": l["text"]} for l in page.get("lines") or [] if l.get("box") and l.get("text")]


def seller_label(cands, gt):
    best = (0, -1)
    for i, l in enumerate(cands):
        best = max(best, (fuzz.ratio(nz(gt), nz(l["text"])), i))
        if i + 1 < len(cands):
            best = max(best, (fuzz.ratio(nz(gt), nz(l["text"] + cands[i + 1]["text"])), i))
    return best[1] if best[0] >= 80 else -1


def addr_labels(cands, gts):
    g = max((nz(x) for x in gts), key=len, default="")
    return [int(len(nz(l["text"])) >= 4 and bool(g) and fuzz.partial_ratio(nz(l["text"]), g) >= 90) for l in cands]


# ---------------------------------------------------------------- 訓練資料（去重）
eval_sroie = {p.stem for p in (RUNS / "SROIE").glob("*.json") if not p.name.endswith(".e5p.json")}
eval_wr = {p.stem.split("_", 1)[1] for p in (RUNS / "WildReceipt").glob("*.json") if not p.name.endswith(".e5p.json")}
docs = {}
for ds in ("SROIE", "WildReceipt", "FATURA"):
    for g in sorted((PROJ / "phase15_results" / "foreign_train" / ds).glob("*.gt.json")):
        did = g.name[:-len(".gt.json")]
        pf = g.with_name(did + ".json")
        if "(" in did or not pf.exists():
            continue
        docs[(ds, did)] = (json.loads(pf.read_text(encoding="utf-8"))[0], json.loads(g.read_text(encoding="utf-8"))["gt"])
    for f in sorted((PROJ / "phase20_results" / "train_ocr" / ds).glob("*.json")) if (PROJ / "phase20_results" / "train_ocr" / ds).exists() else []:
        d = json.loads(f.read_text(encoding="utf-8"))
        did = f.stem.split("_", 1)[1] if ds == "WildReceipt" else f.stem
        docs.setdefault((ds, did), ({"width": d["width"], "height": d["height"], "lines": d["lines"]}, d["gt"]))
docs = {k: v for k, v in docs.items() if not (k[0] == "SROIE" and k[1] in eval_sroie or k[0] == "WildReceipt" and k[1] in eval_wr or
                                             k[0] == "FATURA" and int(re.match(r"T(\d+)_", k[1]).group(1)) in FATURA_TEST)}
pairs_cache = {k: kv_link.pairs(lines_of(v[0])) for k, v in docs.items()}


def fit(rows):
    """rows：[(ds, X, y)] → 三個資料集總權重相同、正例加權的梯度提升樹。"""
    X = np.vstack([r[1] for r in rows]); y = np.concatenate([r[2] for r in rows])
    per = defaultdict(int)
    for ds, _, yy in rows:
        per[ds] += len(yy)
    w = np.concatenate([np.full(len(yy), 1.0 / per[ds]) for ds, _, yy in rows]) * len(y) / len(per)
    w *= np.where(y == 1, (len(y) - y.sum()) / max(1, y.sum()), 1.0)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, l2_regularization=1.0, max_leaf_nodes=15, random_state=0)
    return m.fit(X, y, sample_weight=w)


# ---- 店名
srows, n_s = [], defaultdict(int)
for (ds, did), (page, gt) in docs.items():
    g = (gt.get("seller") or [None])[0]
    cands = SR.candidates(page)
    k = seller_label(cands, g) if g else -1
    if k < 0:
        continue
    srows.append((ds, SR.features(page, cands, pairs_cache[(ds, did)]), np.array([int(i == k) for i in range(len(cands))])))
    n_s[ds] += 1
seller_model = fit(srows)
# ---- 地址（店名的參考行 = 店名模型預測的那一行）
arows, n_a = [], defaultdict(int)
for (ds, did), (page, gt) in docs.items():
    gts = [x for x in gt.get("seller_addr") or [] if x]
    cands = SR.addr_candidates(page)
    if not gts or not cands:
        continue
    y = np.array(addr_labels(cands, gts))
    if y.sum() == 0:
        continue
    sc = SR.candidates(page)
    si_line = sc[int(np.argmax(seller_model.predict_proba(SR.features(page, sc, pairs_cache[(ds, did)]))[:, 1]))] if sc else None
    si = next((i for i, l in enumerate(cands) if si_line is not None and l["box"] == si_line["box"]), -1)
    arows.append((ds, SR.addr_features(page, cands, pairs_cache[(ds, did)], si), y))
    n_a[ds] += 1
addr_model = fit(arows)
print("訓練文件：店名", dict(n_s), "／ 地址", dict(n_a))
D = PROJ / "webapp" / "data"
with open(D / "seller_ranker_v2.pkl", "wb") as fh:
    pickle.dump({"model": seller_model, "thr": 0.0, "n_train": dict(n_s)}, fh)
with open(D / "addr_ranker.pkl", "wb") as fh:
    pickle.dump({"model": addr_model, "thr": 0.2, "n_train": dict(n_a)}, fh)
old = SR.SellerRanker(D / "seller_ranker.pkl")
new = SR.SellerRanker(D / "seller_ranker_v2.pkl")
ar = SR.AddrRanker(D / "addr_ranker.pkl")

# ---------------------------------------------------------------- 評估（Phase 17 評測快取）
os.environ["KV_MODE"] = "conf"
report = {}
for ds in ("SROIE", "WildReceipt", "FATURA"):
    acc = defaultdict(int); n = defaultdict(int)
    for p in sorted((RUNS / ds).glob("*.json")):
        if p.name.endswith(".e5p.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if not d["pages"]:
            continue
        page = d["pages"][0]
        kvp = kv_link.pairs(lines_of(page))
        sc = {x["key"]: x.get("value") for x in extract_schema(page, "E4")["slots"]}
        gs = [v for v in d["slots"].get("seller") or [] if v]
        if gs:
            n["seller"] += 1
            for name, rk in (("seller_old", old), ("seller_new", new)):
                r = rk.pick(page, kvp)
                acc[name] += bool(r) and any(match("seller", clean_text(r[0]["text"]), g)[0] for g in gs)
        ga = [v for v in d["slots"].get("seller_addr") or [] if v]
        if ga:
            n["addr"] += 1
            acc["addr_schema"] += any(match("seller_addr", sc.get("seller_addr"), g)[0] for g in ga)
            r_s = new.pick(page, kvp)
            r = ar.pick(page, kvp, r_s[0] if r_s else None)
            acc["addr_model"] += bool(r) and any(match("seller_addr", clean_text(r[0]), g)[0] for g in ga)
            acc["addr_model_soft"] += bool(r) and any(match("seller_addr", clean_text(r[0]), g)[1] for g in ga)
    report[ds] = {"n": dict(n)} | {k: round(v / max(1, n["seller" if k.startswith("seller") else "addr"]), 4) for k, v in acc.items()}
    r = report[ds]
    print(f"{ds}：店名 舊 {r.get('seller_old', 0):.1%} → 新 {r.get('seller_new', 0):.1%}（{n['seller']} 份）；"
          f"地址 schema {r.get('addr_schema', 0):.1%} → 排序器 {r.get('addr_model', 0):.1%}（相似 ≥ 0.8：{r.get('addr_model_soft', 0):.1%}；{n['addr']} 份）")
Path(__file__).with_name("train_lines.json").write_text(json.dumps({"train": {"seller": dict(n_s), "addr": dict(n_a)}, "eval": report},
                                                                    ensure_ascii=False, indent=1), encoding="utf-8")
