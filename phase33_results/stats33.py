"""Phase 33（194）：eval33 --out 的逐份結果 → 每個資料集的 F1 ＋ 95% 信賴區間、新 − 對照的成對差（以文件為單位重抽 2,000 次，兩個系統用同一組重抽樣本）。
python -I stats33.py --score s.json --new A --base B [--md out.md]
F1 = 2PR /（P ＋ R）；每次重抽先把各文件的（對的組數、系統組數、GT 組數）加總再算 F1；平均 = 各資料集 F1 的簡單平均（③ 不含國內：GT 沒有框）。"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
FORMS = ["xfund_zh", "xfund_ja", "xfund_es", "xfund_fr", "xfund_it", "xfund_de", "xfund_pt", "funsd"]
FULL = FORMS + ["cord", "sibr", "tw"]
NAMES = {"xfund_zh": "XFUND 中", "xfund_ja": "日", "xfund_es": "西", "xfund_fr": "法", "xfund_it": "義", "xfund_de": "德", "xfund_pt": "葡", "funsd": "FUNSD", "cord": "CORD",
         "vat": "增值税发票", "wildreceipt": "WildReceipt", "sibr": "SIBR", "tw": "國內"}
MET = ["strict", "content", "pairing"]
B = 2000


def f1(t):
    tp, p, g = t[..., 0], t[..., 1], t[..., 2]
    P, R = tp / np.maximum(1, p), tp / np.maximum(1, g)
    return np.where(P + R > 0, 2 * P * R / np.maximum(1e-12, P + R), 0.0) * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", required=True); ap.add_argument("--new", required=True); ap.add_argument("--base", required=True); ap.add_argument("--md", default="")
    a = ap.parse_args()
    per = json.loads(Path(a.score).read_text(encoding="utf-8"))["per_doc"]
    rng = np.random.default_rng(20261223)
    by = {}
    for k in sorted(per):
        by.setdefault(k.split("|")[0], []).append(k)
    order = [d for d in NAMES if d in by]
    pt, bs = {}, {}
    for d in order:
        X = {n: np.array([per[k][n] for k in by[d]], float) for n in (a.new, a.base)}          # [文件, 3 指標, 3]
        ix = rng.integers(0, len(by[d]), (B, len(by[d])))
        for n in X:
            pt[d, n], bs[d, n] = f1(X[n].sum(0)), f1(X[n][ix].sum(1))                         # [3]、[B, 3]
    ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))                              # noqa: E731
    out = [f"| 資料集（份） | {a.base}：嚴格 / 內容 / 配對 | {a.new}：嚴格 | 內容 [95%] | 配對 [95%] | 內容的差 [95%] |", "|---|---|---|---|---|---|"]
    fmt = lambda x, c: f"{x:.1f} [{c[0]:.1f}, {c[1]:.1f}]"                                      # noqa: E731
    for d in order:
        n, b = pt[d, a.new], pt[d, a.base]
        df = bs[d, a.new][:, 1] - bs[d, a.base][:, 1]
        out.append(f"| {NAMES[d]}（{len(by[d])}） | {b[0]:.1f} / {b[1]:.1f} / {'—' if d == 'tw' else format(b[2], '.1f')} | {n[0]:.1f} | {fmt(n[1], ci(bs[d, a.new][:, 1]))} | "
                   + ("—" if d == "tw" else fmt(n[2], ci(bs[d, a.new][:, 2]))) + f" | {n[1] - b[1]:+.1f} [{ci(df)[0]:+.1f}, {ci(df)[1]:+.1f}] |")
    for tag, g in (("8 個表單平均", FORMS), ("完整標註 11 組平均（主要比較）", FULL)):
        g = [d for d in g if d in by]
        row = []
        for m in range(3):
            h = [d for d in g if d != "tw" or m != 2]
            row.append((np.mean([pt[d, a.new][m] for d in h]), np.mean([pt[d, a.base][m] for d in h]),
                        np.mean([bs[d, a.new][:, m] for d in h], 0), np.mean([bs[d, a.base][:, m] for d in h], 0)))
        df = row[1][2] - row[1][3]
        out.append(f"| **{tag}** | {row[0][1]:.1f} / {row[1][1]:.1f} / {row[2][1]:.1f} | {row[0][0]:.1f} | {fmt(row[1][0], ci(row[1][2]))} | {fmt(row[2][0], ci(row[2][2]))} | "
                   f"{row[1][0] - row[1][1]:+.1f} [{ci(df)[0]:+.1f}, {ci(df)[1]:+.1f}] |")
    t = "\n".join(out)
    print(t)
    if a.md:
        Path(a.md).write_text(t + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
