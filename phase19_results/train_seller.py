"""Phase 19：店名行排序器（webapp/seller_rank.py）的訓練與評估。
訓練：phase15_results/foreign_train 的 SROIE / WildReceipt / FATURA（OCR 行 ＋ GT）；排除：SROIE 評測文件、FATURA 測試版型、重複檔（…(1)）。
標籤：與 GT 店名最像的那一行（rapidfuzz ratio ≥ 80；也試「這一行 ＋ 下一行」，店名常跨兩行）。
權重：三個資料集的總權重相同（每行權重 = 1 / 該資料集的行數），避免 FATURA 的版面主導。
評估：Phase 17 的評測快取（SROIE 517、WildReceipt 472、FATURA 2,000），用 eval_foreign.match（key_text 完全相同）比：
  現在的 schema（E4，KV=conf）vs 排序器選的行 vs 排序器 ＋ 合併下一行（下一行是公司字尾 / 這一行以 & 結尾）。
python -I train_seller.py → webapp/data/seller_ranker.pkl、phase19_results/train_seller.json"""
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


def label(cands, gt):
    best = (0, -1)
    for i, l in enumerate(cands):
        best = max(best, (fuzz.ratio(nz(gt), nz(l["text"])), i))
        if i + 1 < len(cands):
            best = max(best, (fuzz.ratio(nz(gt), nz(l["text"] + cands[i + 1]["text"])), i))
    return best[1] if best[0] >= 80 else -1


def lines_of(page):
    return [{"box": l["box"], "text": l["text"]} for l in page.get("lines") or [] if l.get("box") and l.get("text")]


# ---------------------------------------------------------------- 訓練資料
eval_sroie = {p.stem for p in (RUNS / "SROIE").glob("*.json") if not p.name.endswith(".e5p.json")}
eval_wr = {p.stem.split("_", 1)[1] for p in (RUNS / "WildReceipt").glob("*.json") if not p.name.endswith(".e5p.json")}
X, y, w, grp = [], [], [], []
per_ds = defaultdict(int)
for ds in ("SROIE", "WildReceipt", "FATURA"):
    rows = []
    for g in sorted((PROJ / "phase15_results" / "foreign_train" / ds).glob("*.gt.json")):
        did = g.name[:-len(".gt.json")]
        if "(" in did:                                   # 重複檔
            continue
        if ds == "SROIE" and did in eval_sroie or ds == "WildReceipt" and did in eval_wr:
            continue
        if ds == "FATURA" and int(re.match(r"T(\d+)_", did).group(1)) in FATURA_TEST:
            continue
        gt = (json.loads(g.read_text(encoding="utf-8"))["gt"].get("seller") or [None])[0]
        page_f = g.with_name(did + ".json")
        if not gt or not page_f.exists():
            continue
        page = json.loads(page_f.read_text(encoding="utf-8"))[0]
        cands = SR.candidates(page)
        k = label(cands, gt)
        if k < 0:
            continue
        F = SR.features(page, cands, kv_link.pairs(lines_of(page)))
        rows.append((F, [int(i == k) for i in range(len(cands))]))
    n_lines = sum(len(r[1]) for r in rows)
    for F, lab in rows:
        X.append(F); y += lab; w += [1.0 / n_lines] * len(lab); grp.append(ds)
    per_ds[ds] = (len(rows), n_lines)
X = np.vstack(X); y = np.asarray(y); w = np.asarray(w) * len(y) / 3
print("訓練：", dict(per_ds), "正例", int(y.sum()), "／", len(y))
model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, l2_regularization=1.0, max_leaf_nodes=15, random_state=0)
model.fit(X, y, sample_weight=w * np.where(y == 1, (len(y) - y.sum()) / max(1, y.sum()), 1.0))
out_pkl = PROJ / "webapp" / "data" / "seller_ranker.pkl"
with open(out_pkl, "wb") as fh:
    pickle.dump({"model": model, "thr": 0.0, "n_train": dict(per_ds)}, fh)
SR._R = None
rk = SR.SellerRanker(out_pkl)

# ---------------------------------------------------------------- 評估（Phase 17 評測快取）
os.environ["KV_MODE"] = "conf"
report = {}
for ds in ("SROIE", "WildReceipt", "FATURA"):
    acc = defaultdict(int); n = 0
    for p in sorted((RUNS / ds).glob("*.json")):
        if p.name.endswith(".e5p.json"):
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        gts = [v for v in d["slots"].get("seller") or [] if v]
        if not gts or not d["pages"]:
            continue
        page = d["pages"][0]
        n += 1
        cur = next((x.get("value") for x in extract_schema(page, "E4")["slots"] if x["key"] == "seller"), None)
        acc["schema"] += any(match("seller", cur, g)[0] for g in gts)
        cands = SR.candidates(page)
        if not cands:
            continue
        pr = rk.model.predict_proba(SR.features(page, cands, kv_link.pairs(lines_of(page))))[:, 1]
        i = int(np.argmax(pr))
        one = clean_text(cands[i]["text"])
        acc["model"] += any(match("seller", one, g)[0] for g in gts)
        two = one
        if i + 1 < len(cands) and (SR.COMP.search(cands[i + 1]["text"]) and not SR.COMP.search(cands[i]["text"]) or
                                   cands[i]["text"].rstrip().endswith("&")):
            two = clean_text(cands[i]["text"] + " " + cands[i + 1]["text"])
        acc["model+join"] += any(match("seller", two, g)[0] for g in gts)
        acc["oracle_line"] += label(cands, gts[0]) >= 0
    report[ds] = {"n": n} | {k: round(v / max(1, n), 4) for k, v in acc.items()}
    print(f"{ds}（{n} 份）：schema {report[ds]['schema']:.1%}；排序器 {report[ds]['model']:.1%}；排序器＋合併 {report[ds]['model+join']:.1%}；"
          f"（有任何一行 / 兩行 ≥ 80 相似 {report[ds]['oracle_line']:.1%}）")
Path(__file__).with_name("train_seller.json").write_text(json.dumps({"train": dict(per_ds), "eval": report}, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
