"""Phase 33（252）：每一組輸出的可靠度 q ∈ (0, 1) → 哪些可以直接用、哪些請人看（次要指標；不影響驗收的召回與精確率）。
q = σ(w·z + b)，z = 標準化後的特徵：配對模型的連結機率、標籤行與值行最沒把握的那個字的辨識機率（取 log-odds）、文字有沒有被修過、長度、有沒有數字、是不是字典標籤、同一個標籤出現幾次、跨幾行、這一頁幾組、國內 / 國外。
門檻 t 用「依文件 10 折、留一折預測」挑：累計精確率 ≥ 目標（90%、95%）時涵蓋最多的那一點；V2 直接套用，不重挑。
python -I rely33.py fit --set 名稱=<工作夾>|<raw.pt>|<答案 json 或 ->|<tw 或 intl> … --out D:/p33/rely33.json
python -I rely33.py report --model D:/p33/rely33.json --set …（同上）                                   涵蓋率、精確率（有答案才能算）"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]
import numpy as np                                        # noqa: E402
from accept33 import doc, score                           # noqa: E402
from lexfix33 import load_probs                           # noqa: E402
from metric33 import nk, nv                               # noqa: E402
from post33 import decode, labels                         # noqa: E402
from reread33 import unsure                               # noqa: E402


def ns(s):
    return re.sub(r"\s", "", s)


def lg(z):
    return float(np.log(max(z, 1e-4) / max(1 - z, 1e-4)))


def feats(orig, probs, out, L, tw):
    """orig：修字之前的頁（框和辨識機率對得上）；probs：每一行的 CTC 機率；out：decode 的輸出 → 每組一列特徵"""
    C = [1 - unsure(c[1]) if len(c[1]) else 0.5 for c in probs]; T = [ns(q["text"]) for q in orig["lines"]]; n = defaultdict(int); X = []
    for p in out:
        n[nk(p["key"])] += 1

    def look(B, t):                                        # 蓋到這個框的行：最低的把握；修字之前就有這段文字嗎
        m, hit = 1.0, 0
        for b in B:
            for q, c, u in zip(orig["lines"], C, T):
                y = min(b[3], q["box"][3]) - max(b[1], q["box"][1]); x = min(b[2], q["box"][2]) - max(b[0], q["box"][0])
                if y > 0.5 * min(b[3] - b[1], q["box"][3] - q["box"][1]) and x > 0.4 * min(b[2] - b[0], q["box"][2] - q["box"][0]):
                    m = min(m, c); hit |= ns(t) in u
        return m, hit
    for p in out:
        ck, hk = look(p["kb"], p["key"]); cv, hv = look(p["vb"], p["value"]); v = ns(p["value"]); k = nk(p["key"])
        X.append([lg(p["p"]), lg(ck), lg(cv), hk, hv, np.log1p(len(ns(p["key"]))), np.log1p(len(v)), any(c.isdigit() for c in v), k in L, n[k] > 1, len(p["vb"]) > 1, len(p["kb"]) > 1, np.log(len(out)), tw])
    return np.array(X, float).reshape(len(X), 14)


def load(sets):
    """→ X 特徵、Y 對不對、D 哪一份文件（答案裡標成看不清的標籤不算）"""
    import torch
    from vlm33 import answers
    L, X, Y, D = labels(), [], [], []
    for s in sets:
        name, rest = s.split("=", 1); w, raw, gt, ds = rest.split("|"); R = torch.load(raw, weights_only=False)
        G = {k: v["pairs"] for k, v in json.loads(Path(gt).read_text(encoding="utf-8"))["docs"].items()} if gt != "-" else {d: [{"key": k, "value": v} for k, v in x] for d, x in answers().items()}
        O = {json.loads(l)["id"]: json.loads(l) for l in open(f"{w}/pages.jsonl", encoding="utf-8")}
        for l in open(f"{w}/pages_f.jsonl", encoding="utf-8"):
            r = json.loads(l); d = re.sub(r"#p\d+$", "", r["doc"]); d = next((x for x in (d, d.split("_", 1)[-1]) if x in G), None)
            if d is None or f"{r['ds']}|{r['id']}" not in R:
                continue
            g = doc(G[d], r["lines"]); out = decode(r, R[f"{r['ds']}|{r['id']}"], L=L); ok = score(g, out)[5]
            if not out:
                continue
            for p, x in zip(out, feats(O[r["id"]], load_probs(f"{w}/ctc", r["id"]), out, L, ds == "tw")):
                if nk(p["key"]) not in g["skip"]:
                    X.append(x); Y.append((nk(p["key"]), nv(p["value"])) in ok); D.append(f"{name}|{d}")
    return np.array(X), np.array(Y), np.array(D)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--set", action="append", required=True); ap.add_argument("--out"); ap.add_argument("--model"); a = ap.parse_args(_a[1:])
    X, Y, D = load(a.set)
    if a.cmd == "fit":
        from sklearn.linear_model import LogisticRegression
        mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd; u = sorted(set(D)); np.random.default_rng(0).shuffle(u); f = np.array([u.index(d) % 10 for d in D]); q = np.zeros(len(Y))
        for k in range(10):
            q[f == k] = LogisticRegression(C=0.3, max_iter=1000).fit(Z[f != k], Y[f != k]).predict_proba(Z[f == k])[:, 1]
        o = np.argsort(-q); c = np.cumsum(Y[o]) / np.arange(1, len(Y) + 1); T = {}
        for g in (0.90, 0.95):
            i = max(i for i in range(len(c)) if c[i] >= g); T[f"{g:.2f}"] = float(q[o][i]); print(f"目標精確 {g:.0%}：門檻 {q[o][i]:.3f}，涵蓋 {(i + 1) / len(Y):.1%} 的輸出、精確 {c[i]:.1%}")
        m = LogisticRegression(C=0.3, max_iter=1000).fit(Z, Y)
        Path(a.out).write_text(json.dumps({"mu": mu.tolist(), "sd": sd.tolist(), "w": m.coef_[0].tolist(), "b": float(m.intercept_[0]), "t": T, "n": len(Y), "precision": float(Y.mean())}, indent=1), encoding="utf-8"); print("輸出", len(Y), "組，整體精確", round(100 * Y.mean(), 1))
    else:
        m = json.loads(Path(a.model).read_text(encoding="utf-8")); q = 1 / (1 + np.exp(-((X - m["mu"]) / m["sd"] @ np.array(m["w"]) + m["b"])))
        print(f"全部輸出 {len(Y)} 組，精確 {Y.mean():.1%}")
        for g, t in m["t"].items():
            k = q >= t; print(f"可靠度 ≥ {t:.3f}（開發時精確 {float(g):.0%}）：涵蓋 {k.mean():.1%} 的輸出，精確 {Y[k].mean():.1%}；其餘 {(~k).sum()} 組精確 {Y[~k].mean():.1%}")


if __name__ == "__main__":
    main()
