"""Phase 35 ③：依 PROTOCOL11 計分。只印統計數字（單據是私人的）。
python -I score35.py <夾：old/、new/> [--out 結果.json]
比對函式從凍結的計分程式取出（先核對 sha256）；整頁的數字另外用原本的程式各算一次，必須完全相同。"""
import argparse
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
from rapidfuzz import fuzz

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path[:0] = [str(HERE), str(PROJ / "webapp")]
from home35 import docs                                   # noqa: E402
from trad import to_trad                                  # noqa: E402

INV, TW, SYS = PROJ / "phase30r_results/score_inv.py", PROJ / "phase23_results/gt_eval.py", PROJ / "phase32_results/score_sys_inv.py"
SHA = {INV: "a5e92306bbe18b713c53ea00f5a8b92704850a75f5fc9bcf449e9c020c1efd09", TW: "3eaacff6a32b57af24da6c9386cf143e964050868437ad6518327d40c066c88a", SYS: "bb1b21f79bd181ed313ba32a15a36d17e194e65e76398c18ea8ece5432afb35b"}
ITEM = {"desc": "品名", "qty": "數量", "price": "單價", "amount": "金額", "spec": "規格", "part": "料號"}


def take(f, names):
    """凍結的程式裡的函式與常數（不執行其他部分）"""
    b = f.read_bytes(); assert hashlib.sha256(b).hexdigest() == SHA[f], f"{f.name} 和凍結的不同"
    ns = {"re": re, "unicodedata": unicodedata, "fuzz": fuzz, "to_trad": to_trad, "Decimal": Decimal, "InvalidOperation": InvalidOperation}
    body = [n for n in ast.parse(b.decode("utf-8")).body if isinstance(n, ast.FunctionDef) and n.name in names or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets)
            or isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and getattr(getattr(n.value.func, "value", None), "id", "") in names]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(f), "exec"), ns); return ns


I = take(INV, {"nfc", "leaves", "nz", "amt", "same", "kn", "key_ok", "match"})
T = take(TW, {"DERIVED", "STAMP", "TITLE", "K_NO", "MAP", "MAPC", "nz", "ns", "num", "MONEY", "is_num_value", "CN_D", "_cn_int", "period_key", "parts_of", "same", "_same1", "readable", "leaves", "kind_of"})


def parts(d):
    """→ (配對 [(標籤, 值, 來源, 可靠度)], 固定欄位 ＋ 品項 [(標籤, 值)])"""
    P, F = [], []
    for pg in d["pages"]:
        sc = pg["schema"]; P += [(p["key"], p["value"], p.get("how"), p.get("score")) for p in sc.get("pairs") or [] if p.get("value") not in (None, "")]
        F += [(s.get("label") or s["key"], s["value"]) for s in sc.get("slots") or [] if s.get("value") is not None] + [(zh, it[k]) for it in sc.get("items") or [] for k, zh in ITEM.items() if it.get(k) not in (None, "")]
    return P, F


def text(d):
    return " ".join(ln["text"] for pg in d["pages"] for ln in ((pg["kv33_lines"] if "kv33_lines" in pg else pg.get("lines")) or []))


def inv(d, gt, sel=lambda p: True):
    """發票樣本：一份 → {"清單": (對上的答案, 答案數, 值對的輸出, 輸出數), "整頁": …}"""
    g = list(I["leaves"](gt)); P, F = parts(d); P = [(k, v) for k, v, *r in P if sel(r)]; ok = lambda L: sum(any(I["same"](v, x) for _, x in g) for _, v in L)      # noqa: E731
    return {"清單": (sum(I["match"](g, P, True)), len(g), ok(P), len(P)), "整頁": (sum(I["match"](g, F + P, True)), len(g), ok(F + P), len(F + P))}


def tw(d, gt, sel=lambda p: True, strict=False):
    """台灣單據：清單 = 只看配對；整頁由原本的程式算（gt_eval.py）"""
    P = [(k, v) for k, v, *r in parts(d)[0] if sel(r)]; L = list(T["leaves"](gt)); n = hit = 0
    for path, v in L:
        if T["kind_of"](path, v) != "kv":
            continue
        n += 1; m = next(((s, kx) for rx, s, kx in T["MAPC"] if rx.search(path)), None) or (([], re.compile(r"品名|數量|單價|金額|單位")) if path.startswith("items[]") else None)
        if m is None:
            continue
        sp = lambda x: (path.endswith("invoice_period") and T["period_key"](v) and T["period_key"](x) == T["period_key"](v)) or (path.endswith("invoice_track") and T["ns"](x).upper().startswith(T["ns"](v).upper())) or (path.endswith("invoice_number") and T["ns"](x).endswith(T["ns"](v)))      # noqa: E731  和原本的程式對固定欄位的放寬相同（發票號碼的字軌與數字、期別）
        hit += any(m[1].search(k) and (T["same"](x, v, strict) or sp(x)) for k, x in P)
    g = [v for path, v in L if T["kind_of"](path, v) != "derived"]
    return (hit, n, sum(any(T["same"](x, y, False) for y in g) for _, x in P), len(P))


def read(d, vals):
    """答案的值出現在讀出來的字裡（去標點；數字比數值）"""
    t = text(d); n, s = T["nz"](t), T["ns"](t); nums = {T["num"](m) for m in re.findall(r"\d[\d,]*(?:\.\d+)?", unicodedata.normalize("NFKC", t))}; k = 0
    for v in vals:
        r = T["readable"](v, n, s, nums); k += bool(r if isinstance(r, bool) else r[0])
    return k, len(vals)


def prf(X):
    a = np.asarray(X, float).reshape(-1, 4).sum(0); r, p = a[0] / max(1, a[1]), a[2] / max(1, a[3]); return np.array([r, p, 2 * p * r / max(1e-9, p + r)]) * 100


def boot(sets, n=10000):
    """sets = [(舊的每份, 新的每份), …]，兩個系統用同一批文件；→ 每一組的 (ΔR, ΔP, ΔF1) 與各組平均的 ΔF1 的 95% 區間"""
    g = np.random.default_rng(20261227); D = np.zeros((n, len(sets), 3))
    for j, (A, B) in enumerate(sets):
        A, B = np.asarray(A, float), np.asarray(B, float); W = g.multinomial(len(A), np.full(len(A), 1 / len(A)), n).astype(float)
        for s, X in ((-1, A), (1, B)):
            a = W @ X; r, p = a[:, 0] / a[:, 1], a[:, 2] / np.maximum(1, a[:, 3]); D[:, j] += s * 100 * np.stack([r, p, 2 * p * r / np.maximum(1e-9, p + r)], 1)
    q = lambda v: [round(float(x), 1) for x in np.percentile(v, [2.5, 97.5])]      # noqa: E731
    return [[q(D[:, j, k]) for k in range(3)] for j in range(len(sets))], q(D[:, :, 2].mean(1))


def frozen(root, name, D):
    """整頁：原本的兩支程式照樣各算一次（輸入檔用它們要的檔名）→ (score_sys_inv 的結果, gt_eval 的結果)"""
    c = root / "cmp" / name
    for t in ("inv", "tw"):
        (c / t).mkdir(parents=True, exist_ok=True)
    for k, t, stem, _, _ in docs():
        f = c / ("inv" if t == "inv" else "tw") / (f"{stem}.json" if t == "inv" else f"{t}__{stem}.json"); f.write_text(json.dumps(D[k], ensure_ascii=False), encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}; run = lambda *a: subprocess.run([sys.executable, "-I", *map(str, a)], check=True, env=env, capture_output=True)      # noqa: E731
    run(SYS, c / "inv", "--names", name, "--out", c / "inv.json"); run(TW, c / "tw", "--out", c / "tw.json")
    return [json.loads((c / x).read_text(encoding="utf-8")) for x in ("inv.json", "tw.json")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--out"); a = ap.parse_args(); root = Path(a.dir).resolve(); load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))      # noqa: E731
    G = {k: load(g) for k, _, _, _, g in docs()}; S = {s: {k: load(root / s / f"{k}.json") for k in G} for s in ("old", "new")}; fz = {s: frozen(root, s, S[s]) for s in S}
    A = [k for k, t, *_ in docs() if t == "inv"]; B = [k for k, t, *_ in docs() if t != "inv"]; nm = {k: (stem if t == "inv" else f"{t}/{stem}") for k, t, stem, *_ in docs()}; O = {}

    def show(tag, k, X):
        """X = {"old": [每份…], "new": […]}"""
        ci = boot([(X["old"], X["new"])])[0][0]; o, n = prf(X["old"]), prf(X["new"]); O.setdefault(tag, {})[k] = {"old": o.round(1).tolist(), "new": n.round(1).tolist(), "ci": ci, "n": [int(sum(x[1] for x in X["old"])), int(sum(x[3] for x in X["old"])), int(sum(x[3] for x in X["new"]))]}
        print(f"{tag:14s} {k:5s} 召回 {o[0]:5.1f} → {n[0]:5.1f} {ci[0]}  精確 {o[1]:5.1f} → {n[1]:5.1f} {ci[1]}  F1 {o[2]:5.1f} → {n[2]:5.1f}（{n[2] - o[2]:+.1f} {ci[2]}）  答案 {O[tag][k]['n'][0]}、輸出 {O[tag][k]['n'][1]} → {O[tag][k]['n'][2]}")
    I2 = {s: [inv(S[s][k], G[k]) for k in A] for s in S}; L1 = {s: [x["清單"] for x in I2[s]] for s in S}; F1 = {s: [x["整頁"] for x in I2[s]] for s in S}; L2 = {s: [tw(S[s][k], G[k]) for k in B] for s in S}
    F2 = {s: [tuple(fz[s][1]["per_doc"][nm[k]].get(x, 0) for x in ("kv_ok", "n_kv", "pp_ok", "pp_n")) for k in B] for s in S}
    for s in S:                                           # 整頁：和原本的程式逐份相同
        d = fz[s][0]["per_doc"]; assert [(d[nm[k]][s]["KV"], d[nm[k]]["n"], d[nm[k]][s]["prec_ok"], d[nm[k]][s]["pairs"]) for k in A] == F1[s], "和 score_sys_inv.py 不同"
        assert [(x[2], x[3]) for x in L2[s]] == [(x[2], x[3]) for x in F2[s]], "和 gt_eval.py 不同"
    print("整頁的數字和原本的兩支程式逐份相同\n")
    show("發票樣本 19", "清單", L1); show("台灣單據 24", "清單", L2); show("發票樣本 19", "整頁", F1); show("台灣單據 24", "整頁", F2)
    m = np.mean([prf(L1["new"])[2] - prf(L1["old"])[2], prf(L2["new"])[2] - prf(L2["old"])[2]]); ci = boot([(L1["old"], L1["new"]), (L2["old"], L2["new"])])[1]
    c1 = ci[0] > 0; c2 = all(O[t]["整頁"]["ci"][2][1] >= 0 for t in O); O["決定"] = {"清單 F1 兩組平均的差": round(float(m), 1), "ci": ci, "條件一": c1, "條件二": c2, "換": c1 and c2}
    print(f"\n清單 F1（兩組平均）的差 {m:+.1f} {ci} → 條件一 {'成立' if c1 else '不成立'}；整頁兩組都沒有確定變差 → 條件二 {'成立' if c2 else '不成立'} → {'換' if c1 and c2 else '不換'}\n\n—— 以下只是描述 ——")
    only = lambda r: r[0] == "kv33"; hi = lambda r: r[0] == "kv33" and r[1] >= 0.8      # noqa: E731
    show("發票：只用新配對", "清單", {"old": L1["old"], "new": [inv(S["new"][k], G[k], only)["清單"] for k in A]}); show("台灣：只用新配對", "清單", {"old": L2["old"], "new": [tw(S["new"][k], G[k], only) for k in B]})
    show("發票：可靠度≥0.8", "清單", {"old": L1["old"], "new": [inv(S["new"][k], G[k], hi)["清單"] for k in A]}); show("台灣：可靠度≥0.8", "清單", {"old": L2["old"], "new": [tw(S["new"][k], G[k], hi) for k in B]})
    big = max(A, key=lambda k: len(S["old"][k]["pages"])); small = [j for j, k in enumerate(A) if k != big]      # 大型報告 = 頁數最多的那一份
    for k, X in (("清單", L1), ("整頁", F1)):
        show("發票：不含大型報告", k, {s: [X[s][j] for j in small] for s in S})
    show("台灣：嚴格比對", "清單", {s: [tw(S[s][k], G[k], strict=True) for k in B] for s in S})
    for t, K, f in (("發票樣本", A, lambda k: [v for _, v in I["leaves"](G[k])]), ("台灣單據", B, lambda k: [v for p, v in T["leaves"](G[k]) if T["kind_of"](p, v) == "kv"])):
        r = {s: np.sum([read(S[s][k], f(k)) for k in K], 0) for s in S}; O[f"讀字 {t}"] = {s: round(100 * float(r[s][0]) / float(r[s][1]), 1) for s in S}; print(f"讀字 {t}：{O[f'讀字 {t}']}")
    O["每份"] = {nm[k]: {"清單 F1": [round(float(prf([X[s][j]])[2]), 1) for s in ("old", "new")], "整頁 F1": [round(float(prf([Y[s][j]])[2]), 1) for s in ("old", "new")]} for K, X, Y in ((A, L1, F1), (B, L2, F2)) for j, k in enumerate(K)}
    b = [v["清單 F1"] for v in O["每份"].values()]; print("每份清單 F1：變好", sum(y > x for x, y in b), "、變差", sum(y < x for x, y in b), "、相同", sum(x == y for x, y in b))
    if a.out:
        Path(a.out).write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
