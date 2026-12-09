"""訓練國外單據的欄位角色排序器（webapp/kie_ranker.py）：python train_ranker.py <webapp_dir> <訓練資料夾（run_foreign.py SPLIT=train 的輸出）> <輸出 .pkl>
標籤（弱監督）：候選的值與資料集標註相同 → 正例（金額 = 數值相同；日期 = ISO 相同；店名 = 正規化相似度 ≥ 0.8；單號 = 標註出現在候選裡）。
某份文件沒有標註某個欄位時，這份文件不拿來訓練那個欄位（沒標註 ≠ 負例）。
評估：以文件分組的 5 折交叉驗證，文件層級 top-1 準確率（只算至少有一個正例候選的文件 = 排序器的上限內）。"""
import json
import os
import pickle
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
W = Path(sys.argv[1]); sys.path.insert(0, str(W))
import schema as S                                    # noqa: E402
import kie_ranker as K                                # noqa: E402
from fusion import key_text, sellers_dist             # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier   # noqa: E402
from sklearn import __version__ as skv                         # noqa: E402

root, out = Path(sys.argv[2]), Path(sys.argv[3])


def sim(a, b):
    a, b = key_text(a or ""), key_text(b or "")
    if not a or not b:
        return 0.0
    return max(0.0, 1 - (sellers_dist(b, a) if len(a) >= len(b) else sellers_dist(a, b)) / max(len(a), len(b)))


def positive(slot, v, c, gts):
    for g in gts:
        if not g:
            continue
        if slot in ("total", "subtotal", "tax"):
            gv = S.amount_of(g)
            if gv is not None and S.amount_of(str(v)) == gv:
                return True
        elif slot == "date":
            ps = {p[0] for p in (S.parse_date(g, "DMY"), S.parse_date(g, "MDY")) if p}
            if v in ps:
                return True
        elif slot == "seller":
            if sim(c["text"], g) >= 0.8:
                return True
        elif slot == "doc_no":
            kg = key_text(g)
            if len(kg) >= 4 and kg in key_text(c["text"]):
                return True
    return False


data = defaultdict(lambda: {"X": [], "y": [], "g": []})
n_docs = 0
for ds in sorted(p for p in root.iterdir() if p.is_dir()):
    for gp in sorted(ds.glob("*.gt.json")):
        rp = gp.with_name(gp.name.replace(".gt.json", ".json"))
        if not rp.exists():
            continue
        res = json.loads(rp.read_text(encoding="utf-8"))[0]
        gt = json.loads(gp.read_text(encoding="utf-8"))["gt"]
        cands = S.collect(res, "E4")
        amts = K.candidates(res, cands, "amount", S.numbers, S.parse_date)
        page = {"triple": K.triples(amts)}
        os.environ["KIE_MODE"] = "rules"                  # stacking：規則的結果當特徵（訓練時只跑規則）
        rule_slots = {sl["key"]: {"value": sl.get("value"), "src": sl.get("src"), "conf": sl.get("conf")}
                      for sl in S.extract_schema(res, "E4")["slots"]}
        n_docs += 1
        for slot, kind in K.SLOT_KINDS.items():
            gts = [g for g in gt.get(slot, []) if g]
            if not gts:
                continue
            items = amts if kind == "amount" else K.candidates(res, cands, kind, S.numbers, S.parse_date)
            if not items:
                continue
            X = K.features(res, cands, kind, items, page, rule_slots.get(slot))
            y = [int(positive(slot, v, c, gts)) for v, c in items]
            d = data[slot]
            d["X"].append(X); d["y"].append(np.asarray(y)); d["g"].append(f"{ds.name}/{gp.name}")
print(f"訓練文件 {n_docs} 份")

models, thr, report = {}, {}, {}
for slot, d in data.items():
    docs = list(range(len(d["X"])))
    has_pos = [i for i in docs if d["y"][i].any()]
    rng = np.random.RandomState(0); perm = rng.permutation(docs)
    folds = np.array_split(perm, 5)
    hits, tot, probs_ok = 0, 0, []
    for k in range(5):
        te = set(folds[k].tolist()); tr = [i for i in docs if i not in te]
        Xtr = np.vstack([d["X"][i] for i in tr]); ytr = np.concatenate([d["y"][i] for i in tr])
        if ytr.sum() == 0:
            continue
        m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, l2_regularization=1.0, class_weight="balanced",
                                           random_state=0).fit(Xtr, ytr)
        for i in te:
            if not d["y"][i].any():
                continue
            p = m.predict_proba(d["X"][i])[:, 1]
            j = int(np.argmax(p)); tot += 1; hits += int(d["y"][i][j] == 1)
            probs_ok.append((float(p[j]), int(d["y"][i][j] == 1)))
    # 門檻：top-1 機率 ≥ θ 才採用（θ 取交叉驗證中「採用的準確率 ≥ 95%」的最小值；沒有就 0.5）
    th = 0.5
    for cand in np.arange(0.2, 0.95, 0.05):
        sel = [ok for pr, ok in probs_ok if pr >= cand]
        if len(sel) >= 10 and np.mean(sel) >= 0.95:
            th = float(cand); break
    Xall = np.vstack(d["X"]); yall = np.concatenate(d["y"])
    models[slot] = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, l2_regularization=1.0, class_weight="balanced",
                                                  random_state=0).fit(Xall, yall)
    thr[slot] = th
    report[slot] = {"docs": len(docs), "docs_with_positive": len(has_pos), "cv_top1_acc_given_positive": hits / max(1, tot),
                    "threshold": th, "n_candidates": int(len(yall)), "n_pos": int(yall.sum())}
    print(f"  {slot:<9} 文件 {len(docs):>3}（有正例 {len(has_pos):>3}）  5 折 top-1 準確率 {hits / max(1, tot):.1%}  門檻 {th:.2f}  候選 {len(yall)}（正例 {int(yall.sum())}）")
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "wb") as fh:
    pickle.dump({"models": models, "thr": thr, "sklearn": skv, "report": report}, fh)
print("saved", out)
