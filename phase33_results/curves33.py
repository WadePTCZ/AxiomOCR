"""Phase 33（256）：訓練曲線。把每一次訓練的記錄檔整理成同一種長表格（CSV）＋一張圖（loss｜acc｜召回、精確、F1）。
python -I curves33.py [--out phase33_results/curves] [--only 名稱,…] [--cols 2]（一列兩張的大字版 → <名稱>_c2.png，給書面報告）
CSV 欄位：run（模型）、x（看過幾份 / 第幾步 / 第幾輪）、x_name、split（train = 訓練當下、val = 驗證頁、check = 沒訓練的檢查行）、set（哪一組資料）、metric、value
  metric：loss/<頭>、acc/<頭>（cut 是 F1，因為幾乎都是 0）、acc_line（整行一字不差）、acc_char（1 − 編輯距離 ÷ 字數）、R / P / F1（配對的嚴格召回 / 精確 / F1，%）、pair（讀得到時的配對，%）、lr
新的訓練（cachetrain33.py、recft33.py）自己寫 curve.jsonl；以前的從 log 解析，當時沒有記的指標就是沒有，圖上會註明。"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")
L33, R33, R32, RF = Path("D:/p33/logs"), Path("D:/p33/runs"), Path("D:/p32/runs"), Path("D:/p33/recft")
HEAD = {"cut": "切段", "role": "角色", "field": "欄位", "prev": "接行", "link": "連結"}
KIND = {"syn": "合成褪色字", "deg": "真實行再褪色", "real": "真實行（KL）", "錯": "公開・原本讀錯", "對": "公開・原本讀對", "自": "自己的・讀錯"}
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]      # 固定順序；相鄰兩色通過色盲檢查（dataviz 的參考色票）
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"


def rows33(log):
    """cachetrain33 / kvllm33 的 log → [(x, split, set, metric, value)…]"""
    out, seen = [], 0
    for l in open(log, encoding="utf-8", errors="replace"):
        l = l.strip()
        m = re.match(r"(微調前|最後|\d+) (\{'.*?\})", l)
        if m:                                              # 驗證：「召回 / 精確 / F1（讀得到時的配對）」
            x = 0 if m[1] == "微調前" else seen if m[1] == "最後" else int(m[1])
            if m[1] == "最後":
                d = re.search(r'"done": (\d+)', l); x = int(d[1]) if d else x
            for s, r, p, f, q in re.findall(r"'(\w+)': '([\d.]+) / ([\d.]+) / ([\d.]+)（([\d.]+)）'", m[2]):
                out += [(x, "val", s, k, float(v)) for k, v in zip(("R", "P", "F1", "pair"), (r, p, f, q))]
            continue
        if not l.startswith("{"):
            continue
        try:
            j = json.loads(l)
        except ValueError:
            continue
        if "seen" not in j:
            continue
        seen = j["seen"]
        if "select" in j:                                  # kvllm33 的每一輪驗證
            for s, q in (j.get("ours") or {}).items():
                out += [(seen, "val", s, k, q[k]) for k in ("R", "P", "F1", "pair")]
            if (j.get("form") or {}).get("content"):
                out += [(seen, "val", "公開資料集", "F1", j["form"]["content"])]
        else:
            out += [(seen, "train", "", f"loss/{k}", j[k]) for k in HEAD if k in j]
    return out


def rows32(name):
    out = []
    for e in json.loads((R32 / name / "log.json").read_text(encoding="utf-8")):
        x = e["epoch"]; out += [(x, "train", "", f"loss/{k[5:]}", e[k]) for k in ("loss_role", "loss_field", "loss_link") if k in e] + ([(x, "train", "", "loss/總和", e["loss"])] if "loss" in e else [])
        for m, n in (("role_acc", "acc/role"), ("link_f1", "F1")):
            v = [q[m] for q in e["val"].values() if q.get(m) is not None]; out.append((x, "val", f"公開資料集平均（{len(v)} 個）", n, round((100 if n == "F1" else 1) * sum(v) / len(v), 4)))
            out += [(x, "val", s, n, (100 if n == "F1" else 1) * q[m]) for s, q in e["val"].items() if q.get(m) is not None]
    return out


def rowsrec(log):
    """recft33 的 log（第一、二、三輪）"""
    out = []; T = {"合成": "合成", "褪色真實": "褪色真實", "真實原樣不變": "真實原樣不變", "有答案、原本讀錯": "有答案、原本讀錯"}
    for l in open(log, encoding="utf-8"):
        m = re.match(r"(\d+)/\d+ \d+s (.*)$", l.strip())
        if m:
            q = m[2].split(); out += [(int(m[1]), "train", "", f"loss/{k}", float(v)) for k, v in zip(q[::2], q[1::2])]
        m = re.match(r"\s*(?:第 (\d+) 步|(原模型))：(.*)$", l.rstrip())
        if m:
            for k, v in re.findall(r"([^｜\s：（]+(?:、[^｜\s]+)?) ([\d.]+)", m[3].split("（")[0]):
                if k in T:
                    out.append((int(m[1] or 0), "check", T[k], "acc_line", float(v)))
    return out


def rowsnew(f):
    out = []
    for j in map(json.loads, open(f, encoding="utf-8")):
        x = j.get("seen", j.get("step")); s = j["split"]
        out += [(x, s, "", f"loss/{k}", v) for k, v in (j.get("loss") or {}).items()] + [(x, s, "", f"acc/{k}", v) for k, v in (j.get("acc") or {}).items()]
        for m in ("acc_line", "acc_char"):
            out += [(x, s, k, m, v) for k, v in (j.get(m) or {}).items()]
        for n, q in (j.get("set") or {}).items():
            out += [(x, s, n, "F1" if k == "F" else k, v) for k, v in q.items()]      # enc33 的紀錄把 F1 叫做 F
        if "lr" in j:
            out.append((x, s, "", "lr", j["lr"]))
    return out


TITLE = {"P33_F3v_rec": "文字辨識模型微調最後一輪（從第二輪接著練，加上自己標過的單據裡讀錯的行）", "P33_E210": "小型純編碼器 EuroBERT-210m 第一階段（全部資料集；沒有 VLM、沒有語言模型）", "P33_E610": "小型純編碼器 EuroBERT-610m 第一階段（全部資料集；沒有 VLM、沒有語言模型）",
         "P33_E210b": "小型純編碼器 EuroBERT-210m 第二階段（自己標的單據＋換標籤）", "P33_E610b": "小型純編碼器 EuroBERT-610m 第二階段（自己標的單據＋換標籤）", "P33_O1_rec": "第二個辨識模型 OpenOCRv2 的微調",
         "P33_E210n": "小型純編碼器 EuroBERT-210m 第二階段（標籤修好之後；訓練也沒有用到語言模型）", "P33_E210d": "小型純編碼器 EuroBERT-210m 第三階段（再加語言模型標的弱標籤：照片池與公開頁）", "P33_E210n_noneg": "EuroBERT-210m 第二階段，第一次重練（標籤沒有反例，國外精確率掉到 52% → 停掉不用）", "P33_L2": "版面編碼器 LiLT（標籤修好之後一次練完）",
         "P33_L1": "版面編碼器 LiLT 第一階段（全部資料集；沒有 VLM、沒有語言模型）", "P33_L1b": "版面編碼器 LiLT 第二階段（自己標的單據＋換標籤）", "P33_L1f": "版面編碼器 LiLT 最後的第二階段", "P33_E210f": "小型純編碼器 EuroBERT-210m 最後的第二階段",
         "P33_E210c": "EuroBERT-210m 第二階段，加照片池的弱標籤（試驗）", "P33_E210h0": "EuroBERT-210m 第二階段，加第一輪單據的前半（對半拆試驗）", "P33_E210h1": "EuroBERT-210m 第二階段，加第一輪單據的後半（對半拆試驗）",
         "P33_L2s": "版面編碼器 LiLT 接著練（弱標籤改用機率當目標）", "P33_L2w": "版面編碼器 LiLT 再接著練（加上網路 PDF、長表格、各國數字寫法、勾選題）", "P33_E210w": "小型純編碼器 EuroBERT-210m 再接著練（加上網路 PDF、長表格、各國數字寫法、勾選題）",
         "P33_MB": "多語編碼器 mmBERT-base（全部資料，一次練完）", "P33_B21": "較大的純編碼器 EuroBERT-2.1B（只訓練 LoRA 與輸出頭）"}
RUNS = {                                                   # 名稱 → (說明, 橫軸, 讀法)
    "P32_NEW_1_LiLT": ("Phase 32 NEW 的第一個模型（LiLT，13 個資料集）", "第幾輪", lambda: rows32("M1")),
    "P32_NEW_2_GeoLayoutLM": ("Phase 32 NEW 的第二個模型（GeoLayoutLM，13 個資料集）", "第幾輪", lambda: rows32("M2")),
    "P33_M1": ("Phase 33 配對模型 M1（Qwen3-VL-4B 文字層＋LoRA，全部資料集）", "看過幾份單據", lambda: rows33(L33 / "M1.log")),
    "P33_R1vg": ("配對模型 R1vg（M1 接著練自己標的單據；沒看過驗證頁）", "看過幾份單據", lambda: rows33(L33 / "R1vg.log")),
    "P33_F1": ("配對模型 F1（S1 接著練，加照片池弱標籤）", "看過幾份單據", lambda: rows33(L33 / "F1.log")),
    "P33_CVG0": ("交叉驗證（V1 一半加進訓練；沒有採用）", "看過幾份單據", lambda: rows33(L33 / "CVG_0.log")),
    "P33_rec1": ("文字辨識模型微調第一輪（會忘記原本的字 → 沒有採用這個做法）", "第幾步", lambda: rowsrec(L33 / "recft_F1.log")),
    "P33_rec2": ("文字辨識模型微調第二輪", "第幾步", lambda: rowsrec(L33 / "recft_F2.log")),
    "P33_rec3": ("文字辨識模型微調第三輪（從第二輪接著練）", "第幾步", lambda: rowsrec(L33 / "recft_F3.log")),
    **{f"P33_{f.parent.name}{'_rec' if f.parent.parent == RF else ''}": (TITLE.get(f"P33_{f.parent.name}{'_rec' if f.parent.parent == RF else ''}", ""), "第幾步" if f.parent.parent == RF else "看過幾份單據", lambda f=f: rowsnew(f)) for f in [*R33.glob("*/curve.jsonl"), *R33.glob("_old/*/curve.jsonl"), *RF.glob("*/curve.jsonl")]},
}


def smooth(v, k=5):
    return [sum(v[max(0, i - k + 1):i + 1]) / len(v[max(0, i - k + 1):i + 1]) for i in range(len(v))]


def draw(name, title, xn, D, path, cols=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft JhengHei"], "axes.unicode_minus": False, "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": SUB, "text.color": INK})
    S = defaultdict(list)
    for x, sp, st, m, v in D:
        S[sp, st, m].append((x, v))
    lab = lambda k: HEAD.get(k, KIND.get(k, k))            # noqa: E731
    order = [*HEAD, *KIND, "總和"]; col = {k: C[i % 8] for i, k in enumerate(k for k in order if ("train", "", f"loss/{k}") in S)}
    A = [(f"{'訓練' if sp == 'train' else '驗證'} loss", [(lab(m[5:]), S[sp, st, m], col.get(m[5:], C[7]), True) for sp_, st, m in sorted(S, key=lambda q: order.index(q[2][5:]) if q[2][5:] in order else 99) if sp_ == sp and m.startswith("loss/")], None) for sp in ("train", "val")]
    A += [(f"{'訓練當下' if sp == 'train' else '驗證頁'}的 acc（每個頭答對的比例）", [(lab(m[4:]), S[sp, st, m], col.get(m[4:], C[1]), sp == "train") for sp_, st, m in sorted(S) if sp_ == sp and m.startswith("acc/") and (not st or st.startswith("公開資料集平均"))], (None, 1.0)) for sp in ("train", "val")]
    for sp, t in (("train", "訓練當下的 acc（整行一字不差）"), ("check", "沒訓練過的行的 acc（整行一字不差）")):
        K = [q for q in S if q[0] == sp and q[2] == "acc_line"]; A.append((t, [(lab(q[1]), S[q], (col.get(q[1]) if sp == "train" else None) or C[i], False) for i, q in enumerate(K)], (None, 1.0)))
    g4 = [k for k in ("國內", "國外", "V1國內", "V1國外") if ("val", k, "F1") in S]
    for st in sorted(dict.fromkeys(q[1] for q in S if q[0] == "val" and q[2] in ("R", "P", "F1") and (q[1] in ("tw", "intl", "合計", "公開資料集", "國內", "國外", "V1國內", "V1國外") or q[1].startswith("公開資料集平均"))), key=lambda k: k == "合計"):
        nm = {"tw": "國內驗證頁", "intl": "國外驗證頁", "合計": f"{'兩' if len(g4) == 2 else '四'}組合計" if ("val", "V1國內", "F1") in S else "驗證頁（國內＋國外）", "國內": "國內驗證頁", "國外": "國外驗證頁", "V1國內": "第一輪驗收的國內單據（沒訓練過）", "V1國外": "第一輪驗收的國外單據（沒訓練過）"}.get(st, st)
        A.append((f"{nm}：配對 %", [(n, S["val", st, m], C[i], False) for i, (m, n) in enumerate((("R", "召回"), ("P", "精確"), ("F1", "F1"))) if ("val", st, m) in S], None))
    A = [(t, s, y) for t, s, y in A if s]; n = len(A); nc = cols or min(n, 4 if n > 6 else 3); nr = -(-n // nc)
    fig, ax = plt.subplots(nr, nc, figsize=(4.3 * nc, (2.9 if cols else 3.45) * nr + 0.55), squeeze=False, facecolor="white")
    for q in ax.flat[n:]:
        q.set_visible(False)
    for q, (t, ss, yl) in zip(ax.flat, A):
        q.set_title(t, fontsize=10.5, loc="left", color=INK); q.grid(axis="y", color=GRID, lw=0.8); q.set_axisbelow(True); q.tick_params(length=0); q.set_xlabel(xn, fontsize=9)
        [q.spines[s].set_visible(False) for s in ("top", "right", "left")]
        ends = []
        for nm, pts, c, sm in ss:
            pts = sorted(pts); x, v = [p[0] for p in pts], [p[1] for p in pts]
            if sm and len(v) > 12:
                q.plot(x, v, color=c, lw=0.8, alpha=0.25); v = smooth(v)
            q.plot(x, v, color=c, lw=2, marker="o" if len(v) <= 12 else None, ms=5, mec="white", mew=0.8, label=nm, solid_capstyle="round"); ends.append([v[-1], nm, x[-1]])
        if yl:
            q.set_ylim(top=1.005 * yl[1])
        if "配對 %" in t and (h := q.get_ylim())[1] - h[0] < 10:      # 百分比的圖至少留 10 個百分點，不把小波動畫得很大
            q.set_ylim(sum(h) / 2 - 5, sum(h) / 2 + 5)
        lo, hi = q.get_ylim(); gap = 0.075 * (hi - lo); ends.sort(); Y, dg = [], 1 if max(abs(z[0]) for z in ends) > 1.5 else 3      # 每條線的尾端直接寫名稱和最後的數字；太近的推開，超出上緣就整串往下
        for e in ends:
            Y.append(e[0] if not Y else max(e[0], Y[-1] + gap))
        for i in reversed(range(len(Y))):
            Y[i] = min(Y[i], hi - 0.02 * (hi - lo) if i == len(Y) - 1 else Y[i + 1] - gap)
        for e, y in zip(ends, Y):
            q.annotate(f"{e[1]} {e[0]:.{dg}f}", (e[2], y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=SUB, annotation_clip=False)
        x0, x1 = q.get_xlim(); q.set_xlim(x0, x1)
        if len(ss) > 1:
            q.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(-0.03, -0.2), ncol=3, handlelength=1.4, columnspacing=1.0)
    miss = [t for t, k in (("loss", any(m.startswith("loss") for _, _, m in S)), ("acc", any(m.startswith("acc") for _, _, m in S)), ("召回、精確", any(m in "RP" for _, _, m in S)), ("F1", any(m == "F1" for _, _, m in S))) if not k]
    miss = [t for t in miss if not (t in ("召回、精確", "F1") and any(sp == "check" for sp, _, _ in S) or t != "acc" and "rec" in name)]      # 文字辨識沒有召回、精確，只有 acc
    fig.suptitle(title or name, x=0.01, ha="left", fontsize=12.5, fontweight="bold"); fig.text(0.01, 0.004, "細線 = 原始記錄，粗線 = 最近 5 點平均。" + (f"當時沒有記錄：{'、'.join(miss)}。" if miss else ""), fontsize=8, color=SUB)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97), w_pad=5.5); fig.savefig(path, dpi=170); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(HERE / "curves")); ap.add_argument("--only", default=""); ap.add_argument("--cols", type=int, default=0); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for n, (t, xn, f) in RUNS.items():
        if a.only and n not in a.only.split(","):
            continue
        D = f()
        if not D:
            print(n, "沒有資料"); continue
        with open(out / f"{n}.csv", "w", encoding="utf-8-sig", newline="") as fo:
            w = csv.writer(fo); w.writerow(["run", "x", "x_name", "split", "set", "metric", "value"]); w.writerows([n, x, xn, sp, st, m, v] for x, sp, st, m, v in D)
        draw(n, t, xn, D, out / (f"{n}_c{a.cols}.png" if a.cols else f"{n}.png"), a.cols); print(n, len(D), "筆", sorted({m.split("/")[0] for *_, m, _ in D}))


if __name__ == "__main__":
    main()
