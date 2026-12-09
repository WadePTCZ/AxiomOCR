"""Phase 20（117）：key 分類器（字元 n-gram ＋ 邏輯迴歸）—— 規則詞庫找不到 key 時的後備（店家用語的長尾：TOTAAL、AMT DUE、NETTO…）。
訓練：WildReceipt train（*_key 類別 → 欄位；值 / Others → nonkey）＋ CORD train（is_key 的字 → 依 line 的類別；其他字 → nonkey）。
文字正規化：NFKC、大寫、去掉空白（WildReceipt 的標註沒有空白，OCR 的有）。
評估（保留）：CORD dev 的 key / 非 key 分類正確率（沒用來訓練）。
python -I train_keyclf.py → webapp/data/kv_keys.pkl、phase20_results/train_keyclf.json"""
import glob
import json
import pickle
import random
import re
import sys
import unicodedata
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
DS = PROJ / "dataset"
WR = {2: "seller", 4: "address", 6: "phone", 8: "date", 10: "time", 12: "col_item", 14: "col_qty", 16: "col_unit_price",
      18: "subtotal", 20: "tax", 22: "tips", 24: "total"}
CORD = {"total.total_price": "total", "sub_total.subtotal_price": "subtotal", "sub_total.tax_price": "tax", "sub_total.service_price": "service",
        "sub_total.discount_price": "discount", "total.cashprice": "payment", "total.changeprice": "payment", "total.creditcardprice": "payment",
        "total.emoneyprice": "payment", "total.menuqty_cnt": "count", "total.menutype_cnt": "count", "sub_total.etc": "other", "total.total_etc": "other"}


def norm(t):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", t or "")).upper()


def wr(split):
    for line in (DS / "Wildreceipt" / "wildreceipt" / split).read_text(encoding="utf-8").splitlines():
        for a in json.loads(line)["annotations"]:
            t = norm(a["text"])
            if not t or len(t) > 40:
                continue
            if a["label"] in WR:
                yield t, WR[a["label"]]
            elif a["label"] != 0 and re.search(r"[A-Z]", t):
                yield t, "nonkey"


def cord(split):
    for j in glob.glob(str(DS / "CORD A Consolidated Receipt Dataset for Post-OCR Parsing" / "CORD-1k-00*" / "CORD" / split / "json" / "*.json")):
        for ln in json.loads(Path(j).read_text(encoding="utf-8"))["valid_line"]:
            kw = norm(" ".join(w["text"] for w in ln["words"] if w.get("is_key")))
            if kw and ln["category"] in CORD:
                yield kw, CORD[ln["category"]]
            for w in ln["words"]:
                t = norm(w["text"])
                if not w.get("is_key") and re.search(r"[A-Z]{2}", t):
                    yield t, "nonkey"


train = list(wr("train.txt")) + list(cord("train"))
rng = random.Random(0)
keys = [x for x in train if x[1] != "nonkey"]
non = [x for x in train if x[1] == "nonkey"]
non = rng.sample(non, min(len(non), 3 * len(keys)))           # 非 key 很多 → 取 key 的 3 倍，避免全部猜 nonkey
X, y = zip(*(keys + non))
clf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True),
                    LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced"))
clf.fit(X, y)
dev = list(cord("dev"))
dx, dy = zip(*dev)
pred = clf.predict(dx)
acc = sum(p == t for p, t in zip(pred, dy)) / len(dy)
key_rec = sum(p == t for p, t in zip(pred, dy) if t != "nonkey") / max(1, sum(t != "nonkey" for t in dy))
non_ok = sum(p == "nonkey" for p, t in zip(pred, dy) if t == "nonkey") / max(1, sum(t == "nonkey" for t in dy))
print(f"訓練 {len(X)} 筆（key {len(keys)}、非 key {len(non)}）；CORD dev（保留）：整體 {acc:.1%}、key 類別對 {key_rec:.1%}、非 key 判對 {non_ok:.1%}")
out = PROJ / "webapp" / "data" / "kv_keys.pkl"
with open(out, "wb") as fh:
    pickle.dump({"clf": clf, "thr": 0.6}, fh)
Path(__file__).with_name("train_keyclf.json").write_text(json.dumps({"n_train": len(X), "n_keys": len(keys), "cord_dev": {
    "acc": acc, "key_recall": key_rec, "nonkey_ok": non_ok}}, ensure_ascii=False, indent=1), encoding="utf-8")
