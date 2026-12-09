"""p.174 #5 國外欄位角色排序器用更多標註重訓，在完整測試集上評估（交叉配適：同一份文件不會同時用來訓練與評分）。
python exp_ranker_more.py
  舊排序器 = webapp/data/kie_ranker.pkl（Phase 15：foreign_train 617 份）。
  新排序器 = 617 份 ＋ 測試集的另一半（2 折：FATURA 依版型、SROIE 依店家、CORD / WildReceipt 依文件交錯）→ 只評分沒用來訓練的那一半。
  比對法與 eval_all 相同（eval_foreign.match）；成對檢定：McNemar ＋ 文件層級 bootstrap。訓練配方與 train_ranker.py 相同（弱監督標籤、門檻 = 5 折 CV 中採用準確率 ≥ 95% 的最小值）。"""
import json
import os
import sys
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "webapp"))
import schema as S                                    # noqa: E402
import kie_ranker as K                                # noqa: E402
from fusion import key_text, sellers_dist             # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier   # noqa: E402
from scipy.stats import binom                         # noqa: E402

src = (PROJ / "phase14_results" / "eval_foreign.py").read_text(encoding="utf-8").split("report = {}")[0]
for a in ("W = Path(sys.argv[1]); sys.path.insert(0, str(W))", 'root = Path(sys.argv[2]); S = sys.argv[3] if len(sys.argv) > 3 else "E4"',
          "out_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None"):
    src = src.replace(a, "")
ns = {}
exec(compile(src, "eval_foreign_head", "exec"), ns)
match = ns["match"]
FATURA_TEST = [50, 7, 32, 39, 2, 12, 4, 49, 10, 25]
DSETS = ["SROIE", "CORD", "WildReceipt", "FATURA"]


def sim(a, b):
    a, b = key_text(a or ""), key_text(b or "")
    if not a or not b:
        return 0.0
    return max(0.0, 1 - (sellers_dist(b, a) if len(a) >= len(b) else sellers_dist(a, b)) / max(len(a), len(b)))


def positive(slot, v, c, gts):                         # 與 train_ranker.py 相同
    for g in gts:
        if not g:
            continue
        if slot in ("total", "subtotal", "tax"):
            gv = S.amount_of(g)
            if gv is not None and S.amount_of(str(v)) == gv:
                return True
        elif slot == "date":
            if v in {p[0] for p in (S.parse_date(g, "DMY"), S.parse_date(g, "MDY")) if p}:
                return True
        elif slot == "seller":
            if sim(c["text"], g) >= 0.8:
                return True
        elif slot == "doc_no":
            kg = key_text(g)
            if len(kg) >= 4 and kg in key_text(c["text"]):
                return True
    return False


def rows(res, gt):
    cands = S.collect(res, "E4")
    amts = K.candidates(res, cands, "amount", S.numbers, S.parse_date)
    page = {"triple": K.triples(amts)}
    os.environ["KIE_MODE"] = "rules"
    rule = {sl["key"]: {"value": sl.get("value"), "src": sl.get("src"), "conf": sl.get("conf")} for sl in S.extract_schema(res, "E4")["slots"]}
    os.environ.pop("KIE_MODE", None)
    out = {}
    for slot, kind in K.SLOT_KINDS.items():
        gts = [g for g in gt.get(slot, []) if g]
        if not gts:
            continue
        items = amts if kind == "amount" else K.candidates(res, cands, kind, S.numbers, S.parse_date)
        if not items:
            continue
        out[slot] = (K.features(res, cands, kind, items, page, rule.get(slot)), np.asarray([int(positive(slot, v, c, gts)) for v, c in items]))
    return out


def fit(docs_rows):
    data = defaultdict(lambda: {"X": [], "y": []})
    for r in docs_rows:
        for slot, (X, y) in r.items():
            data[slot]["X"].append(X); data[slot]["y"].append(y)
    models, thr = {}, {}
    mk = lambda: HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, l2_regularization=1.0, class_weight="balanced", random_state=0)
    for slot, d in data.items():
        idx = np.random.RandomState(0).permutation(len(d["X"]))
        probs_ok = []
        for fold in np.array_split(idx, 5):
            te = set(fold.tolist()); tr = [i for i in range(len(d["X"])) if i not in te]
            ytr = np.concatenate([d["y"][i] for i in tr])
            if ytr.sum() == 0:
                continue
            m = mk().fit(np.vstack([d["X"][i] for i in tr]), ytr)
            for i in te:
                if d["y"][i].any():
                    p = m.predict_proba(d["X"][i])[:, 1]; j = int(np.argmax(p))
                    probs_ok.append((float(p[j]), int(d["y"][i][j] == 1)))
        th = 0.5
        for c in np.arange(0.2, 0.95, 0.05):
            sel = [ok for pr, ok in probs_ok if pr >= c]
            if len(sel) >= 10 and np.mean(sel) >= 0.95:
                th = float(c); break
        models[slot] = mk().fit(np.vstack(d["X"]), np.concatenate(d["y"])); thr[slot] = th
    r = K.Ranker.__new__(K.Ranker); r.models, r.thr = models, thr
    return r


# ---- 資料
old_train = []
for ds in DSETS:
    for gp in sorted((PROJ / "phase15_results" / "foreign_train" / ds).glob("*.gt.json")):
        rp = gp.with_name(gp.name.replace(".gt.json", ".json"))
        if rp.exists():
            old_train.append(rows(json.loads(rp.read_text(encoding="utf-8"))[0], json.loads(gp.read_text(encoding="utf-8"))["gt"]))
print(f"舊訓練文件 {len(old_train)} 份")
test = []
for ds in DSETS:
    files = [p for p in sorted((HERE / "runs" / ds).glob("*.json")) if not p.name.endswith(".e5p.json")]   # 先排除疊加檔再編號（否則全部落在同一折）
    for i, p in enumerate(files):
        d = json.loads(p.read_text(encoding="utf-8"))
        if not d["pages"]:
            continue
        gt = {k: [v for v in vs if v] for k, vs in d["slots"].items()}
        if ds == "FATURA":
            fold = FATURA_TEST.index(int(d["cluster"][1:])) % 2
        elif ds == "SROIE":
            fold = zlib.crc32(key_text((gt.get("seller") or [""])[0]).encode("utf-8")) % 2
        else:
            fold = i % 2
        test.append({"ds": ds, "id": p.stem, "res": d["pages"][0], "gt": gt, "fold": fold, "rows": None})
print(f"測試文件 {len(test)} 份")
for t in test:
    t["rows"] = rows(t["res"], t["gt"])
rankers = {f: fit(old_train + [t["rows"] for t in test if t["fold"] != f]) for f in (0, 1)}
print("新排序器門檻：", {f: {k: round(v, 2) for k, v in r.thr.items()} for f, r in rankers.items()})

# ---- 評分
res_items = defaultdict(lambda: defaultdict(list))
old_r = K.get_ranker()
for t in test:
    outs = {}
    for name, rk in (("old", old_r), ("new", rankers[t["fold"]])):
        K._R = rk
        outs[name] = {s["key"]: s.get("value") for s in S.extract_schema(t["res"], "E4")["slots"]}
    K._R = old_r
    for slot, gts in t["gt"].items():
        if gts:
            res_items[t["ds"]][t["id"]].append({m: any(match(slot, outs[m].get(slot), g)[0] for g in gts) for m in ("old", "new")} | {"k": slot})


def boot(items, R=2000):
    keys = sorted(items); rng = np.random.default_rng(0)
    arr = np.array([(len(items[k]), sum(x["old"] for x in items[k]), sum(x["new"] for x in items[k])) for k in keys], float)
    ds = [(lambda s: (s[2] - s[1]) / max(1, s[0]))(arr[rng.integers(0, len(keys), len(keys))].sum(0)) for _ in range(R)]
    return float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))


report = {}
for ds, items in res_items.items():
    flat = [x for k in items for x in items[k]]
    a = np.array([x["old"] for x in flat]); b = np.array([x["new"] for x in flat])
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if n01 + n10 == 0 else min(1.0, 2 * binom.cdf(min(n01, n10), n01 + n10, 0.5))
    ci = boot(items)
    by = defaultdict(lambda: [0, 0, 0])
    for x in flat:
        by[x["k"]][0] += 1; by[x["k"]][1] += x["old"]; by[x["k"]][2] += x["new"]
    report[ds] = {"n": len(flat), "old": float(a.mean()), "new": float(b.mean()), "old_only": n01, "new_only": n10, "p": p, "ci95": ci,
                  "by_slot": {k: {"n": v[0], "old": v[1] / v[0], "new": v[2] / v[0]} for k, v in by.items()}}
    print(f"== {ds}: n={len(flat)}  舊 {a.mean():.2%} → 新 {b.mean():.2%}（舊對新錯 {n01}、舊錯新對 {n10}，McNemar p = {p:.3g}，"
          f"95% CI [{ci[0]:+.2%}, {ci[1]:+.2%}]）  " + "  ".join(f"{k} {v[1] / v[0]:.0%}→{v[2] / v[0]:.0%}" for k, v in sorted(by.items())))
(HERE / "exp_ranker_more.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
