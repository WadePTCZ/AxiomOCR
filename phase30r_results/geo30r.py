"""Phase 30R 方法 B：GeoLayoutLM 原版的評估與微調（依 Phase 30 指南 §6.6、§6.9、§7.1 重寫）。
python -I geo30r.py eval  --init funsd --out RUN [--split val|dev] [--bf16 0]    B0：官方 FUNSD RE 權重，零樣本
python -I geo30r.py train --out RUN [--epochs 20 --eval_every 2 --train_layers 6 --freeze_visual 1 --accum 4 --lr 2e-5]   B1
python -I geo30r.py eval  --ckpt RUN [--split val|dev] [--bf16 1]
→ RUN/eval_<split>.json（no_label / pred_label / gold_label × 門檻 0.3–0.7、ser_acc，格式同 re30r.py）
  ＋ RUN/probs_<split>.pt（每份文件的 P[key, value] 與 SER 4 類機率；集成 D 用）。
B1 超參數（§6.9）：lr 2e-5（全部可訓練參數，原版的單一 AdamW 參數組）；AdamW（wd 0.01、eps 1e-8）；前 10% 線性 warmup、之後線性降到 0；
梯度裁切 1.0；batch = 1 個視窗，累積 4 個；bf16 autocast；凍結影像模組、文字 embedding、底下 18 層；視窗 ≤ 510 token（不裁切）；
gradient checkpointing 關；每 2 輪 dev 評估，選 dev no_label@0.5 F1 最高；種子 20261218。"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "webapp"))
import p30r_geo as G                                                     # noqa: E402
from p30r_lilt import LAB, dev_split, decode                             # noqa: E402
from trad import to_trad                                                 # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["train", "eval"])
ap.add_argument("--init", default="", choices=["", "funsd", "pretrain"])
ap.add_argument("--ckpt")
ap.add_argument("--out")
ap.add_argument("--split", default="val")
ap.add_argument("--bf16", type=int, default=-1, help="評估精度：-1 = 預設（B0 fp32、B1 bf16，同指南）")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--eval_every", type=int, default=2)
ap.add_argument("--train_layers", type=int, default=6)
ap.add_argument("--freeze_visual", type=int, default=1)
ap.add_argument("--grad_ckpt", type=int, default=0)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--seed", type=int, default=20261218)
ap.add_argument("--limit", type=int, default=0)
A = ap.parse_args()
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
X = G.R / "data" / "XFUND"
tok = G.load_tok()
MODES = ("no_label", "pred_label", "gold_label")


def load_split(split, seed=20261218):
    if split == "val":
        return G.load_geo_docs(X / "zh.val.json", to_trad, tok)
    zh = G.load_geo_docs(X / "zh.train.json", to_trad, tok)
    tr, dv = dev_split(len(zh), 20, seed)
    return [zh[i] for i in (dv if split == "dev" else tr)]


@torch.no_grad()
def evaluate(net, docs, thrs=(0.3, 0.4, 0.5, 0.6, 0.7), bf16=False, dump=None):
    net.eval()
    res = {m: {t: [0, 0, 0] for t in thrs} for m in MODES}
    ser_ok = ser_n = 0
    probs = {}
    for d in docs:
        n = len(d["segs"])
        if n < 2:
            continue
        P, ser = G.doc_probs(net, d, tok, DEV, bf16=bf16)
        probs[d["id"]] = {"P": P.float(), "ser": ser.float()}
        yhat = ser.argmax(-1)
        gold_lab = torch.tensor([LAB.get(s["label"], 0) for s in d["segs"]])
        ser_ok += int((yhat == gold_lab).sum()); ser_n += n
        q_p, a_p = (yhat == LAB["question"]).float(), (yhat == LAB["answer"]).float()
        q_g, a_g = (gold_lab == LAB["question"]).float(), (gold_lab == LAB["answer"]).float()
        allows = {"no_label": None, "pred_label": q_p[:, None] * a_p[None, :], "gold_label": q_g[:, None] * a_g[None, :]}
        gold = set(tuple(x) for x in d["links"])
        for m, al in allows.items():
            for t in thrs:
                pred = {(i, j) for i, j, _ in decode(P, t, al)}
                r = res[m][t]
                r[0] += len(pred & gold); r[1] += len(pred); r[2] += len(gold)
    out = {}
    for m, by in res.items():
        out[m] = {}
        for t, (tp, npred, ngold) in by.items():
            p, r = tp / max(1, npred), tp / max(1, ngold)
            out[m][str(t)] = {"P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "pred": npred, "gold": ngold}
    out["ser_acc"] = ser_ok / max(1, ser_n)
    if dump:
        torch.save(probs, dump)
    net.train()
    return out


def summary(ev):
    return {m: {k: round(v, 4) if isinstance(v, float) else v for k, v in ev[m]["0.5"].items()} for m in MODES} | {"ser_acc": round(ev["ser_acc"], 4)}


def train():
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(A), open(out / "args.json", "w"), indent=1)
    random.seed(A.seed); torch.manual_seed(A.seed)
    net, info = G.build("pretrain")
    n_tr, n_all = G.freeze_b1(net, A.train_layers, bool(A.freeze_visual))
    net.backbone_config.gradient_checkpoint = bool(A.grad_ckpt)
    net.to(DEV).train()
    zh = G.load_geo_docs(X / "zh.train.json", to_trad, tok)
    tr_idx, dv_idx = dev_split(len(zh), 20, A.seed)
    tr_docs, dv_docs = [zh[i] for i in tr_idx], [zh[i] for i in dv_idx]
    if A.limit:
        tr_docs, dv_docs = tr_docs[: A.limit], dv_docs[: max(2, A.limit // 4)]
    imgs = {d["id"]: G.load_image(d["img_path"]).to(torch.uint8) for d in tr_docs}       # 0–255 整數，存 uint8 省記憶體
    wins = [(k, a, b) for k, d in enumerate(tr_docs) for a, b in G.windows_geo([G.seg_len(s) for s in d["segs"]])]
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=0.01, eps=1e-8)
    spe = math.ceil(len(wins) / A.accum)
    total = spe * A.epochs
    warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    print(json.dumps({"docs": len(tr_docs), "dev_docs": len(dv_docs), "windows": len(wins), "steps": total, "warmup": warm,
                      "trainable_M": round(n_tr / 1e6, 1), "total_M": round(n_all / 1e6, 1)}), flush=True)
    rng = random.Random(A.seed)
    best, log, step, t0 = -1.0, [], 0, time.time()
    if DEV.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, A.epochs + 1):
        order = list(range(len(wins)))
        rng.shuffle(order)
        tot_loss, nb = 0.0, 0
        for k, wi in enumerate(order):
            di, a, b = wins[wi]
            d = tr_docs[di]
            batch = G.make_batch(d, a, b, imgs[d["id"]].float(), tok, DEV, links=d["links"])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                _, losses = net(batch)
            loss = losses["total_loss"].float()
            (loss / A.accum).backward()
            tot_loss += loss.item(); nb += 1
            if (k + 1) % A.accum == 0 or k + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
        rec = {"epoch": ep, "step": step, "loss": tot_loss / max(1, nb), "sec": round(time.time() - t0, 1)}
        if ep % A.eval_every == 0 or ep == A.epochs:
            ev = evaluate(net, dv_docs, bf16=True)
            f1 = ev["no_label"]["0.5"]["F1"]
            rec |= {"dev_no_label_f1": f1, "dev_pred_label_f1": ev["pred_label"]["0.5"]["F1"],
                    "dev_gold_label_f1": ev["gold_label"]["0.5"]["F1"], "dev_ser_acc": ev["ser_acc"]}
            if f1 > best:
                best = f1
                torch.save(net.state_dict(), out / "best.pt")
                rec["saved"] = True
        log.append(rec)
        print(json.dumps(rec), flush=True)
        json.dump(log, open(out / "log.json", "w"), indent=1)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV.type == "cuda" else 0
    print(json.dumps({"done": True, "best_dev_no_label_f1": best, "sec": round(time.time() - t0, 1), "peak_mem_gb": round(peak, 2)}), flush=True)


def evaluate_ckpt():
    if A.ckpt:
        run = Path(A.ckpt)
        net, info = G.build("none")
        sd = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        res = net.load_state_dict(sd, strict=True)
        info |= {"missing": len(res.missing_keys), "unexpected": len(res.unexpected_keys)}
        bf16 = A.bf16 != 0
    else:
        run = Path(A.out); run.mkdir(parents=True, exist_ok=True)
        net, info = G.build(A.init or "funsd")
        bf16 = A.bf16 == 1
    print(json.dumps({"load": {k: v for k, v in info.items() if k != "invalid"}, "invalid_keys": len(info.get("invalid", [])),
                      "bf16": bf16}), flush=True)
    net.to(DEV)
    docs = load_split(A.split)
    if A.limit:
        docs = docs[: A.limit]
    t0 = time.time()
    ev = evaluate(net, docs, bf16=bf16, dump=run / f"probs_{A.split}.pt")
    ev["sec"] = round(time.time() - t0, 1)
    ev["bf16"] = bf16
    json.dump(ev, open(run / f"eval_{A.split}.json", "w"), indent=1)
    print(json.dumps(summary(ev), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    train() if A.cmd == "train" else evaluate_ckpt()
