"""Phase 32（179）：test（PROTOCOL7 §4–§6）—— 模型凍結後只跑一次。
python -I eval32.py predict --model C4|B2|M1|M2 [--split test]   → D:/p32/pred_<split>/<模型>.pt（每頁：p ≥ 0.1 的候選、角色機率、M1 的欄位機率）
python -I eval32.py score [--split test]                          → phase32_results/eval32_<split>.json（各系統 × 資料集、主要比較 1）
段落 = align32 的段落（推論時同一種）；B 類模型的影像 = load_document 的頁面 → 768（geo32.page768）。
連結（完整標註的 10 個：XFUND 7 語、FUNSD、CORD、增值税发票）：文字層級嚴格 F1（同 score30r.match_xf 的嚴格：NFKC ＋ 繁體 ＋ 去空白、key 再去冒號、
  一對一；GT = 資料集原本的 key 實體 → 值實體的文字配對，每份去重）。WildReceipt / FATURA：段落層級、遮罩內的 F1（描述）。
欄位（M1）：段落層級 micro F1（不含 none）。主要比較 1：10 個資料集嚴格 F1 的平均，NEW − D4，各資料集內以文件 bootstrap（10,000 次、種子 20261219）。"""
import argparse
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["predict", "score"])
ap.add_argument("--model", default="")
ap.add_argument("--split", default="test")
ap.add_argument("--data", default="D:/p32/aligned")
ap.add_argument("--runs", default="D:/p32/runs", help="M1 / M2 的 best.pt 在 <runs>/M1、<runs>/M2")
ap.add_argument("--pred", default="")
ap.add_argument("--limit", type=int, default=0)
A = ap.parse_args()
sys.argv = [sys.argv[0], "eval"]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ / "phase30r_results"))
sys.path.insert(0, str(PROJ / "webapp"))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRED = Path(A.pred or f"D:/p32/pred_{A.split}")
COMPLETE = ["xfund_zh", "xfund_ja", "xfund_es", "xfund_fr", "xfund_it", "xfund_de", "xfund_pt", "funsd", "cord", "vat"]
PARTIAL = ["wildreceipt", "fatura"]


def docs_of(split):
    out = []
    for line in open(Path(A.data) / f"{split}.jsonl", encoding="utf-8"):
        out.append(json.loads(line))
    return out


def _cands(P):
    P = P.clone().float()
    P.fill_diagonal_(0)
    ii, jj = torch.nonzero(P >= 0.1, as_tuple=True)
    return {(int(i), int(j)): float(P[i, j]) for i, j in zip(ii.tolist(), jj.tolist())}


# ------------------------------------------------------------------ 預測
def predict():
    import cv2
    import numpy as np
    docs = [d for d in docs_of(A.split) if len(d["segs"]) >= 2]
    if A.limit:
        docs = docs[:A.limit]
    out, t0 = {}, time.time()
    if A.model in ("C4", "B2"):
        import kv_neural as K
        d4 = K.model_dir()
        net = K._C4(d4, DEV) if A.model == "C4" else K._B2(d4, DEV)
    elif A.model == "M1":
        import train32 as T
        net = T.M1(T.LILT).to(DEV)
        net.load_state_dict(torch.load(f"{A.runs}/M1/best.pt", map_location=DEV, weights_only=True))
        net.eval()
        from p30r_lilt import build_inputs, tokenize_doc
    else:
        import geo32
        import p30r_geo as G
        g, _ = G.build("none")
        g.load_state_dict(torch.load(f"{A.runs}/M2/best.pt", map_location="cpu", weights_only=True), strict=True)
        g.to(DEV).eval()
    import geo32 as GE
    for k, d in enumerate(docs):
        segs, W, H = d["segs"], d["W"], d["H"]
        rec = {}
        if A.model == "C4":
            P, ser = net.probs(segs, W, H)
            rec = {"cand": _cands(P), "role": ser.tolist()}
        elif A.model == "B2":
            P, ser = net.probs(segs, W, H, GE.page768(d))
            rec = {"cand": _cands(P), "role": ser.tolist()}
        elif A.model == "M1":
            from kv_neural import norm_box
            doc = {"segs": [{"text": s["text"], "box": norm_box(s["box"], W, H)} for s in segs]}
            st = tokenize_doc(T.tok, doc)
            ids, box, att, own = build_inputs(T.tok, doc, st, list(range(len(segs))), DEV)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                role, fld, S = net(ids, box, att, own, len(segs))
            rec = {"cand": _cands(torch.sigmoid(S[-1].float()).cpu()), "role": torch.softmax(role.float(), -1).cpu().tolist(),
                   "field": torch.softmax(fld.float(), -1).cpu().tolist()}
        else:
            dd = dict(d)
            GE.A.max_segs = 10 ** 6
            dd["blocks"] = [{"gbox": G.blk_box(s["box"], W, H), "words": [(G.word_tokens(GE.tok, t), G.box8(b, W, H))
                                                                          for t, b in GE.seg_words(s["text"], s["box"])]} for s in segs]
            dd["wins"] = G.windows_geo([sum(len(t) for t, _ in b["words"]) for b in dd["blocks"]])
            dd["role"] = [-100] * len(segs)
            dd["links"] = []
            P, ser = GE.doc_probs(g, dd)
            rec = {"cand": _cands(P), "role": ser.tolist()}
        out[f"{d['ds']}|{d['id']}"] = rec
        if (k + 1) % 200 == 0:
            print(f"{k + 1} / {len(docs)}、{time.time() - t0:.0f} s", flush=True)
    PRED.mkdir(parents=True, exist_ok=True)
    torch.save(out, PRED / f"{A.model}.pt")
    print(json.dumps({"model": A.model, "pages": len(out), "sec": round(time.time() - t0, 1)}), flush=True)


# ------------------------------------------------------------------ 計分
def decode(cands, role_src, ser=True, tau=0.5):
    """同 kv_neural.decode（ENS 兩個模型時 p = 平均、沒列的 0.05）；ser=False → 不看角色。"""
    if len(cands) == 1:
        P = dict(cands[0])
    else:
        P = {k: (cands[0].get(k, 0.05) + cands[1].get(k, 0.05)) / 2 for k in set(cands[0]) | set(cands[1])}
    if ser:
        lab = [max(range(4), key=lambda c: row[c]) for row in [[round(float(x), 4) for x in r] for r in role_src]]
        P = {(i, j): p for (i, j), p in P.items() if lab[i] == 2 and lab[j] == 3}
    best = {}
    for (i, j), p in sorted(P.items()):
        if i != j and p > best.get(j, (-1.0, -1))[0]:
            best[j] = (p, i)
    return [(i, j, p) for j, (p, i) in sorted(best.items()) if p >= tau]


def st_v(t):
    from trad import to_trad
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", to_trad(str(t))))


def st_k(t):
    return re.sub(r"[:：]", "", st_v(t))


def gt_text_pairs(item):
    import gt32
    g = gt32.load(item)
    by = {e["id"]: e for e in g["entities"]}
    seen, out = set(), []
    for k, v in g["links"]:
        p = (by[k]["text"].strip(), by[v]["text"].strip())
        if p not in seen:
            seen.add(p); out.append(p)
    return out


def match_strict(gt, sp):
    used, tp = set(), 0
    for gk, gv in gt:
        for j, (k, v) in enumerate(sp):
            if j not in used and st_v(v) == st_v(gv) and st_k(k) == st_k(gk):
                used.add(j); tp += 1
                break
    return tp


SYSTEMS = {                                                # 名稱 → (模型們, 角色來源, +ser)
    "D4": (["C4", "B2"], "C4", True), "NEW": (["M1", "M2"], "M1", True),
    "M1+ser": (["M1"], "M1", True), "M2+ser": (["M2"], "M2", True), "C4+ser": (["C4"], "C4", True), "B2": (["B2"], "B2", False),
    "ENS(M1+B2)+ser": (["M1", "B2"], "M1", True), "ENS(C4+M2)+ser": (["C4", "M2"], "C4", True),
}


def score():
    import gt32
    preds = {m: torch.load(PRED / f"{m}.pt", weights_only=False) for m in ("C4", "B2", "M1", "M2") if (PRED / f"{m}.pt").exists()}
    systems = {k: v for k, v in SYSTEMS.items() if all(m in preds for m in v[0])}
    man = {(it["ds"], it["id"]): it for it in json.loads(Path("D:/p32/manifest.json").read_text(encoding="utf-8"))["items"]}
    docs = docs_of(A.split)
    per = {}                                                # (ds, doc) → {"gt": [...], 系統: [(k, v)…], "seg": {系統: [tp, p, g]}}
    field = {}
    for d in docs:
        key = f"{d['ds']}|{d['id']}"
        doc = d.get("doc") or d["id"]
        r = per.setdefault((d["ds"], doc), {"sys": {s: [] for s in systems}, "seg": {s: [0, 0, 0] for s in systems}})
        if len(d["segs"]) < 2 or any(key not in preds[m] for m in preds):
            continue
        for s, (ms, rsrc, use_ser) in systems.items():
            dec = decode([preds[m][key]["cand"] for m in ms], preds[rsrc][key]["role"], use_ser)
            r["sys"][s] += [(re.sub(r"[\s:：]+$", "", d["segs"][i]["text"]).strip(), d["segs"][j]["text"].strip()) for i, j, _ in dec]
            if d["ds"] in PARTIAL and d["has"]["link"]:
                n = len(d["segs"])
                M = _mask(d, n)
                pred = {(i, j) for i, j, _ in dec if M[i][j]}
                gold = {tuple(x) for x in d["links"]}
                r["seg"][s][0] += len(pred & gold); r["seg"][s][1] += len(pred); r["seg"][s][2] += len(gold)
        if "M1" in preds and d["has"]["field"]:
            f = field.setdefault(d["ds"], [0, 0, 0])
            none = gt32.FIELDS.index("none")
            for gl, row in zip(d["field"], preds["M1"][key]["field"]):
                if gl == -100:
                    continue
                pl = max(range(len(row)), key=lambda c: row[c])
                if pl == gl and gl != none:
                    f[0] += 1
                else:
                    f[1] += pl != none
                    f[2] += gl != none
    for (ds, doc), r in per.items():
        if ds in COMPLETE:
            r["gt"] = gt_text_pairs(man[(ds, doc)])
            r["tp"] = {s: match_strict(r["gt"], r["sys"][s]) for s in systems}
    res = {"systems": list(systems), "datasets": {}}
    for ds in COMPLETE + PARTIAL:
        items = [r for (dd, _), r in per.items() if dd == ds]
        if not items:
            continue
        o = {"docs": len(items)}
        for s in systems:
            if ds in COMPLETE:
                tp = sum(r["tp"][s] for r in items); pr = sum(len(r["sys"][s]) for r in items); g = sum(len(r["gt"]) for r in items)
            else:
                tp = sum(r["seg"][s][0] for r in items); pr = sum(r["seg"][s][1] for r in items); g = sum(r["seg"][s][2] for r in items)
            P, R = tp / max(1, pr), tp / max(1, g)
            o[s] = {"P": P, "R": R, "F1": 2 * P * R / (P + R) if P + R else 0.0, "tp": tp, "pred": pr, "gold": g}
        res["datasets"][ds] = o
    res["field_M1"] = {ds: {"F1": 2 * f[0] / max(1, 2 * f[0] + f[1] + f[2]), "tp": f[0], "fp": f[1], "fn": f[2]} for ds, f in field.items()}
    # 主要比較 1：10 個完整標註資料集的嚴格 F1 平均（各資料集內以文件重抽）
    if all(s in systems for s in ("NEW", "D4")):
        by_ds = {ds: [r for (dd, _), r in per.items() if dd == ds] for ds in COMPLETE}
        by_ds = {k: v for k, v in by_ds.items() if v}

        def mean_f1(sample, s):
            f = []
            for ds, items in sample.items():
                tp = sum(r["tp"][s] for r in items); pr = sum(len(r["sys"][s]) for r in items); g = sum(len(r["gt"]) for r in items)
                f.append(2 * tp / (pr + g) if pr + g else 0.0)
            return sum(f) / len(f)
        rng = random.Random(20261219)
        base = {s: mean_f1(by_ds, s) for s in ("NEW", "D4")}
        deltas = []
        for _ in range(10000):
            smp = {ds: [items[rng.randrange(len(items))] for _ in items] for ds, items in by_ds.items()}
            deltas.append(mean_f1(smp, "NEW") - mean_f1(smp, "D4"))
        deltas.sort()
        res["primary1"] = {"NEW": base["NEW"], "D4": base["D4"], "delta": base["NEW"] - base["D4"], "ci95": [deltas[249], deltas[9749]],
                           "datasets": list(by_ds)}
        print("主要比較 1：", json.dumps(res["primary1"], ensure_ascii=False))
    for ds, o in res["datasets"].items():
        print(f"{ds:12s} " + "  ".join(f"{s} {100 * o[s]['F1']:.1f}" for s in systems))
    print("欄位 M1：", {ds: round(100 * v["F1"], 1) for ds, v in res["field_M1"].items()})
    (HERE / f"eval32_{A.split}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def _mask(d, n):
    COMPLETE_P = ("xfund", "funsd", "vat", "cord")
    er = d["erole"][:n]
    if d["ds"].startswith(COMPLETE_P):
        k = [x != -100 for x in er]
        return [[k[i] and k[j] and i != j for j in range(n)] for i in range(n)]
    fl = d["field"][:n]
    is_k = [x == 2 for x in er]
    is_v = [er[j] == 3 and fl[j] not in (-100, 0) for j in range(n)]
    return [[(is_k[i] or is_v[j]) and i != j for j in range(n)] for i in range(n)]


if __name__ == "__main__":
    predict() if A.cmd == "predict" else score()
