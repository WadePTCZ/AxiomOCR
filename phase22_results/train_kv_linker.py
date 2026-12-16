"""Phase 22 ③'（下一步 #1）：學習的 key → value 連結器，只用 XFUND-zh train 訓練與選門檻（驗證集完全不碰）。
python -I train_kv_linker.py <zh.train.json> <輸出 kv_linker.pkl>
- 實體 = XFUND 標註的段落（文字轉繁體、框）；question → answer 連結 = 正例。
- key 分類：字元 1–3 gram TF-IDF ＋ 邏輯迴歸；配對：梯度提升樹（特徵見 webapp/kv_learned.py）。
- key 機率用 5 折（依文件分組）的 out-of-fold 預測（推論時遇到的是沒看過的文字）。
- 門檻 (tk, tl)：5 折交叉驗證，用 GT 段落模擬解碼，在「精確率 ≥ 0.6」中取 F1 最高的。"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
import kv_learned as KL                                  # noqa: E402
from trad import to_trad                                 # noqa: E402

docs_raw = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["documents"]
out = Path(sys.argv[2])
docs = []
for d in docs_raw:
    ents = [e for e in d["document"] if (e.get("text") or "").strip()]
    segs = [{"text": to_trad(e["text"]), "box": [float(v) for v in e["box"]], "label": e["label"], "id": e["id"]} for e in ents]
    ids = {e["id"] for e in ents}
    lab = {e["id"]: e["label"] for e in ents}
    links = {(a, b) for e in ents for a, b in e["linking"] if a in ids and b in ids and lab[a] == "question" and lab[b] == "answer"}
    docs.append({"segs": segs, "links": links})
print(f"train docs {len(docs)}；段落 {sum(len(d['segs']) for d in docs)}；連結 {sum(len(d['links']) for d in docs)}")

K = 5
fold = np.arange(len(docs)) % K


def fit_key(idx):
    texts = [KL.nt(s["text"]) for i in idx for s in docs[i]["segs"]]
    y = [s["label"] == "question" for i in idx for s in docs[i]["segs"]]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(texts)
    lr = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced").fit(X, y)
    return vec, lr


def link_rows(i, pk):
    d = docs[i]
    segs = d["segs"]
    u = KL.unit(segs)
    cand = KL.candidates(segs, u, pk)
    rows, ys, meta = [], [], []
    for qi, fs in cand.items():
        for j, f in fs:
            rows.append(f)
            ys.append((segs[qi]["id"], segs[j]["id"]) in d["links"])
            meta.append((qi, j))
    return rows, ys, meta


# ---- out-of-fold key 機率
pk_oof = {}
for k in range(K):
    tr = [i for i in range(len(docs)) if fold[i] != k]
    vec, lr = fit_key(tr)
    for i in [i for i in range(len(docs)) if fold[i] == k]:
        pk_oof[i] = lr.predict_proba(vec.transform([KL.nt(s["text"]) for s in docs[i]["segs"]]))[:, 1]
yq = np.concatenate([[s["label"] == "question" for s in docs[i]["segs"]] for i in range(len(docs))])
pq = np.concatenate([pk_oof[i] for i in range(len(docs))])
print(f"key 分類（OOF）：P≥0.5 精確率 {((pq >= .5) & yq).sum() / max(1, (pq >= .5).sum()):.3f}、召回 {((pq >= .5) & yq).sum() / yq.sum():.3f}")

# ---- 配對：每折訓練、在留出的那一折上預測（模擬解碼用）
per_doc = {i: link_rows(i, pk_oof[i]) for i in range(len(docs))}
oof_sc = {}
for k in range(K):
    tr = [i for i in range(len(docs)) if fold[i] != k]
    X = np.array([r for i in tr for r in per_doc[i][0]], dtype=np.float32)
    y = np.array([v for i in tr for v in per_doc[i][1]])
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0).fit(X, y)
    for i in [i for i in range(len(docs)) if fold[i] == k]:
        rows = per_doc[i][0]
        oof_sc[i] = gb.predict_proba(np.array(rows, dtype=np.float32))[:, 1] if rows else np.zeros(0)


def decode(i, tk, tl):
    rows, ys, meta = per_doc[i]
    pk = pk_oof[i]
    sc = oof_sc[i]
    order = np.argsort(-sc)
    uk, uv, got = set(), set(), set()
    for r in order:
        qi, j = meta[r]
        if sc[r] < tl or pk[qi] < tk or qi in uk or j in uv or j in uk or qi in uv:
            continue
        uk.add(qi); uv.add(j)
        got.add((docs[i]["segs"][qi]["id"], docs[i]["segs"][j]["id"]))
    return got


best = None
grid = []
for tk in (0.3, 0.4, 0.5, 0.6, 0.7):
    for tl in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        tp = fp = fn = 0
        for i in range(len(docs)):
            got = decode(i, tk, tl)
            tp += len(got & docs[i]["links"]); fp += len(got - docs[i]["links"]); fn += len(docs[i]["links"] - got)
        p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
        f1 = 2 * p * r / max(1e-9, p + r)
        grid.append((tk, tl, p, r, f1))
        if p >= 0.6 and (best is None or f1 > best[4]):
            best = (tk, tl, p, r, f1)
print("門檻（5 折 OOF，GT 段落）：tk = %.1f、tl = %.1f → 精確率 %.3f、召回 %.3f、F1 %.3f" % best)

# ---- 最終模型：全部 train
vec, lr = fit_key(list(range(len(docs))))
X = np.array([r for i in range(len(docs)) for r in per_doc[i][0]], dtype=np.float32)
y = np.array([v for i in range(len(docs)) for v in per_doc[i][1]])
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0).fit(X, y)
pickle.dump({"vec": vec, "lr": lr, "gbdt": gb, "tk": best[0], "tl": best[1],
             "meta": {"train": "XFUND-zh train（149 份；CC BY-NC-SA 4.0）", "cv": {"precision": best[2], "recall": best[3], "f1": best[4]},
                      "n_pairs": int(len(y)), "n_pos": int(y.sum())}}, open(out, "wb"))
print(f"存檔 {out}：配對訓練樣本 {len(y)}（正例 {int(y.sum())}）")
Path(out).with_suffix(".grid.json").write_text(json.dumps(grid), encoding="utf-8")
