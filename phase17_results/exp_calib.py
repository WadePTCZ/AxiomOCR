"""p.174 #6 信心度在資料集上校準（國外 4 個資料集的固定欄位；真實師大單據要等第 1 項的新資料）。
python exp_calib.py [系統 E4]
  信心度 = 固定欄位的 conf（規則的經驗值或排序器機率）；正確 = eval_foreign.match。
  2 折交叉配適（與 exp_ranker_more.py 相同的分折）：一折擬合 isotonic 迴歸（conf → P(正確)），另一折評估。
  指標：ECE（10 等寬區間：Σ |區間平均信心 − 區間正確率| × 區間比例）、Brier 分數。
  自動接受：在擬合折上用 fixed-sequence testing 選門檻 λ（由高到低試，每個門檻用 Clopper–Pearson 上界檢查「被接受的錯誤率 ≤ α」，
  第一個不過就停；保證 P(錯誤率 ≤ α) ≥ 1 − δ，δ = 0.05）→ 在另一折量實際的錯誤率與涵蓋率（Jung et al. 2025 Trust or Escalate 的做法）。"""
import json
import sys
import zlib
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "webapp"))
import schema as S                                    # noqa: E402
from fusion import key_text                           # noqa: E402
from scipy.stats import beta                          # noqa: E402
from sklearn.isotonic import IsotonicRegression       # noqa: E402

src = (PROJ / "phase14_results" / "eval_foreign.py").read_text(encoding="utf-8").split("report = {}")[0]
for a in ("W = Path(sys.argv[1]); sys.path.insert(0, str(W))", 'root = Path(sys.argv[2]); S = sys.argv[3] if len(sys.argv) > 3 else "E4"',
          "out_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None"):
    src = src.replace(a, "")
ns = {}
exec(compile(src, "eval_foreign_head", "exec"), ns)
match = ns["match"]
SYS = sys.argv[1] if len(sys.argv) > 1 else "E4"
FATURA_TEST = [50, 7, 32, 39, 2, 12, 4, 49, 10, 25]

pts = []                                             # (資料集, 折, 欄位, conf, 正確)
for ds in ("SROIE", "CORD", "WildReceipt", "FATURA"):
    files = [p for p in sorted((HERE / "runs" / ds).glob("*.json")) if not p.name.endswith(".e5p.json")]   # 先排除疊加檔再編號（否則全部落在同一折）
    for i, p in enumerate(files):
        d = json.loads(p.read_text(encoding="utf-8"))
        if not d["pages"]:
            continue
        gt = {k: [v for v in vs if v] for k, vs in d["slots"].items()}
        fold = (FATURA_TEST.index(int(d["cluster"][1:])) % 2 if ds == "FATURA" else
                zlib.crc32(key_text((gt.get("seller") or [""])[0]).encode("utf-8")) % 2 if ds == "SROIE" else i % 2)
        sc = {s["key"]: s for s in S.extract_schema(d["pages"][0], SYS)["slots"]}
        for slot, gts in gt.items():
            s = sc.get(slot)
            if not gts or not s or s.get("value") is None or s.get("conf") is None:
                continue
            pts.append((ds, fold, slot, float(s["conf"]), int(any(match(slot, s.get("value"), g)[0] for g in gts))))
print(f"有預測值的固定欄位 {len(pts)} 個")


def ece(c, y, bins=10):
    c, y = np.asarray(c), np.asarray(y)
    e = 0.0
    for k in range(bins):
        m = (c >= k / bins) & ((c < (k + 1) / bins) if k < bins - 1 else (c <= 1))
        if m.any():
            e += m.mean() * abs(c[m].mean() - y[m].mean())
    return float(e)


def cp_upper(err, n, delta):
    return 1.0 if n == 0 or err >= n else float(beta.ppf(1 - delta, err + 1, n - err))


def fixed_sequence(c, y, alpha, delta=0.05):
    """由高到低試門檻：被接受的錯誤率的 CP 上界 ≤ α 就繼續放寬，第一個不過就停（每一步用同一個 δ，fixed-sequence 不需要多重比較校正）。"""
    lam = None
    for t in sorted(set(np.round(c, 4)), reverse=True):
        acc = c >= t
        if cp_upper(int((1 - y[acc]).sum()), int(acc.sum()), delta) <= alpha:
            lam = t
        else:
            break
    return lam


out = {}
groups = [("全部", [p for p in pts])] + [(ds, [p for p in pts if p[0] == ds]) for ds in ("SROIE", "CORD", "WildReceipt", "FATURA")]
for name, P in groups:
    r = {"n": len(P)}
    raw_c, cal_c, ys = [], [], []
    acc_rows = {a: {"raw": [], "cal": []} for a in (0.01, 0.05)}
    for f in (0, 1):
        tr = [p for p in P if p[1] != f]; te = [p for p in P if p[1] == f]
        if len(tr) < 20 or not te:
            continue
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit([p[3] for p in tr], [p[4] for p in tr])
        c_te = np.array([p[3] for p in te]); y_te = np.array([p[4] for p in te])
        raw_c += c_te.tolist(); cal_c += iso.predict(c_te).tolist(); ys += y_te.tolist()
        for a in (0.01, 0.05):
            c_tr = np.array([p[3] for p in tr]); y_tr = np.array([p[4] for p in tr])
            lam = fixed_sequence(c_tr, y_tr, a)
            if lam is None:
                acc_rows[a]["raw"].append((0, 0, len(te)))
            else:
                acc = c_te >= lam
                acc_rows[a]["raw"].append((int(acc.sum()), int((1 - y_te[acc]).sum()), len(te)))
    if not ys:
        continue
    raw_c, cal_c, ys = np.array(raw_c), np.array(cal_c), np.array(ys)
    r.update(acc=float(ys.mean()), ece_raw=ece(raw_c, ys), ece_cal=ece(cal_c, ys),
             brier_raw=float(((raw_c - ys) ** 2).mean()), brier_cal=float(((cal_c - ys) ** 2).mean()))
    for a in (0.01, 0.05):
        n_acc = sum(x[0] for x in acc_rows[a]["raw"]); n_err = sum(x[1] for x in acc_rows[a]["raw"]); n = sum(x[2] for x in acc_rows[a]["raw"])
        r[f"auto_accept_alpha{a}"] = {"coverage": n_acc / max(1, n), "error_rate": n_err / max(1, n_acc), "accepted": n_acc, "errors": n_err}
    out[name] = r
    a1, a5 = r["auto_accept_alpha0.01"], r["auto_accept_alpha0.05"]
    print(f"== {name}: n={len(ys)} 正確率 {ys.mean():.1%}；ECE {r['ece_raw']:.3f} → 校準後 {r['ece_cal']:.3f}；Brier {r['brier_raw']:.3f} → {r['brier_cal']:.3f}；"
          f"自動接受 α=1%：涵蓋 {a1['coverage']:.1%}、實際錯誤 {a1['error_rate']:.2%}（{a1['errors']}/{a1['accepted']}）；"
          f"α=5%：涵蓋 {a5['coverage']:.1%}、實際錯誤 {a5['error_rate']:.2%}")
(HERE / f"exp_calib_{SYS}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
