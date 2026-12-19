"""Phase 30R：方法 A / C 的訓練與評估（依 Phase 30 指南 §6、§6.9、§7.1 重寫）。
python re30r.py train --head geo|biaffine --out RUN [--epochs 40] [--eval_every 2] [--extra_langs ja,es,fr,it,de,pt]
                      [--nmax 100 --tok_budget 760 --grad_ckpt 1]（指南的 8 GB 妥協；--nmax 1000 --tok_budget 100000 = 不裁切）
python re30r.py eval --ckpt RUN [--split val|dev]       → RUN/eval_<split>.json（no_label / pred_label / gold_label × 門檻 0.3–0.7）
超參數（§6.9）：骨幹 lr 2e-5、頭 1e-4；AdamW（wd 0.01、eps 1e-8）；前 10% 線性 warmup、之後線性降到 0；梯度裁切 1.0；
batch = 1 份文件（含所有視窗），累積 4 份；bf16 autocast；word embeddings 凍結；dev 的 no_label@0.5 F1 最高的 checkpoint；種子 20261218。"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "webapp"))
from p30r_lilt import (R, LAB, load_xfund, dev_split, tokenize_doc, build_inputs, crop, REModel, link_loss, decode, prf, load_tok)   # noqa: E402
from trad import to_trad                                                                                                        # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["train", "eval"])
ap.add_argument("--head", default="geo", choices=["geo", "biaffine"])
ap.add_argument("--out")
ap.add_argument("--ckpt")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--eval_every", type=int, default=2)
ap.add_argument("--extra_langs", default="")
ap.add_argument("--nmax", type=int, default=100)
ap.add_argument("--tok_budget", type=int, default=760)
ap.add_argument("--grad_ckpt", type=int, default=1)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--lr_backbone", type=float, default=2e-5)
ap.add_argument("--lr_head", type=float, default=1e-4)
ap.add_argument("--seed", type=int, default=20261218)
ap.add_argument("--split", default="val")
ap.add_argument("--limit", type=int, default=0)
A = ap.parse_args()
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LILT = R / "models" / "lilt-infoxlm-base"
X = R / "data" / "XFUND"
tok = load_tok(LILT)


def prep(docs):
    for d in docs:
        d["tok"] = tokenize_doc(tok, d)
    return docs


@torch.no_grad()
def evaluate(model, docs, thrs=(0.3, 0.4, 0.5, 0.6, 0.7), dump=None):
    model.eval()
    probs = {}
    res = {m: {t: [0, 0, 0] for t in thrs} for m in ("no_label", "pred_label", "gold_label")}
    ser_ok = ser_n = 0
    for d in docs:
        n = len(d["segs"])
        if n < 2:
            continue
        ids, box, att, own = build_inputs(tok, d, d["tok"], list(range(n)), DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            ser, S = model(ids, box, att, own, n)
        prob = torch.sigmoid(S[-1].float())
        yhat = ser.argmax(-1)
        if dump:
            probs[d["id"]] = {"P": prob.float().cpu(), "ser": torch.softmax(ser.float(), -1).cpu()}
        gold_lab = torch.tensor([LAB.get(s["label"], 0) for s in d["segs"]], device=DEV)
        ser_ok += int((yhat == gold_lab).sum()); ser_n += n
        q_p, a_p = (yhat == LAB["question"]).float(), (yhat == LAB["answer"]).float()
        q_g, a_g = (gold_lab == LAB["question"]).float(), (gold_lab == LAB["answer"]).float()
        allows = {"no_label": None, "pred_label": q_p[:, None] * a_p[None, :], "gold_label": q_g[:, None] * a_g[None, :]}
        gold = [tuple(x) for x in d["links"]]
        for m, al in allows.items():
            for t in thrs:
                pred = [(i, j) for i, j, _ in decode(prob, t, al)]
                tp, npred, ngold, *_ = prf(pred, gold)
                r = res[m][t]
                r[0] += tp; r[1] += npred; r[2] += ngold
    out = {}
    for m, by in res.items():
        out[m] = {}
        for t, (tp, npred, ngold) in by.items():
            p, r = tp / max(1, npred), tp / max(1, ngold)
            out[m][str(t)] = {"P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "pred": npred, "gold": ngold}
    out["ser_acc"] = ser_ok / max(1, ser_n)
    if dump:
        torch.save(probs, dump)                          # 每份文件的 P[key, value] 與 SER 機率（集成 D、統計用）
    model.train()
    return out


def train():
    random.seed(A.seed); torch.manual_seed(A.seed)
    zh = prep(load_xfund(X / "zh.train.json", to_trad))
    tr_idx, dv_idx = dev_split(len(zh), 20, A.seed)
    train_docs = [zh[i] for i in tr_idx]
    dev_docs = [zh[i] for i in dv_idx]
    for lang in [x for x in A.extra_langs.split(",") if x]:
        train_docs += prep(load_xfund(X / f"{lang}.train.json", to_trad))
    if A.limit:
        train_docs, dev_docs = train_docs[:A.limit], dev_docs[:max(2, A.limit // 4)]
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(A), open(out / "args.json", "w"), indent=1)
    model = REModel(LILT, A.head).to(DEV)
    if A.grad_ckpt:
        model.lilt.gradient_checkpointing_enable()
    head_params = list(model.ser.parameters()) + list(model.head.parameters())
    hp = {id(p) for p in head_params}
    bb = [p for p in model.parameters() if p.requires_grad and id(p) not in hp]
    opt = torch.optim.AdamW([{"params": bb, "lr": A.lr_backbone}, {"params": head_params, "lr": A.lr_head}], weight_decay=0.01, eps=1e-8)
    steps_per_epoch = math.ceil(len(train_docs) / A.accum)
    total = steps_per_epoch * A.epochs
    warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    rng = random.Random(A.seed)
    best, log, step, t0 = -1.0, [], 0, time.time()
    model.train()
    for ep in range(1, A.epochs + 1):
        order = list(range(len(train_docs)))
        rng.shuffle(order)
        tot_loss, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for k, di in enumerate(order):
            d = train_docs[di]
            segs = crop(d, d["tok"], A.nmax, A.tok_budget, rng)
            n = len(segs)
            if n < 2:
                continue
            pos = {s: i for i, s in enumerate(segs)}
            Y = torch.zeros(n, n, device=DEV)
            for q, a in d["links"]:
                if q in pos and a in pos:
                    Y[pos[q], pos[a]] = 1.0
            lab = torch.tensor([LAB.get(d["segs"][s]["label"], 0) for s in segs], device=DEV)
            ids, box, att, own = build_inputs(tok, d, d["tok"], segs, DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                ser, S = model(ids, box, att, own, n)
            loss = F.cross_entropy(ser.float(), lab) + sum(link_loss(s.float(), Y) for s in S)
            (loss / A.accum).backward()
            tot_loss += float(loss); nb += 1
            if (k + 1) % A.accum == 0 or k == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        rec = {"epoch": ep, "step": step, "loss": tot_loss / max(1, nb), "sec": round(time.time() - t0, 1)}
        if ep % A.eval_every == 0 or ep == A.epochs:
            ev = evaluate(model, dev_docs, thrs=(0.5,))
            f1 = ev["no_label"]["0.5"]["F1"]
            rec.update(dev_no_label_f1=f1, dev_pred_label_f1=ev["pred_label"]["0.5"]["F1"], dev_gold_label_f1=ev["gold_label"]["0.5"]["F1"],
                       dev_ser=ev["ser_acc"])
            if f1 > best:
                best = f1
                torch.save({k: v for k, v in model.state_dict().items()}, out / "best.pt")
                rec["saved"] = True
        log.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        json.dump(log, open(out / "log.json", "w"), indent=1)
    print(json.dumps({"done": True, "best_dev_no_label_f1": best, "sec": round(time.time() - t0, 1),
                      "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if DEV.type == "cuda" else None}), flush=True)


def evaluate_ckpt():
    run = Path(A.ckpt)
    args = json.load(open(run / "args.json"))
    model = REModel(LILT, args["head"]).to(DEV)
    model.load_state_dict(torch.load(run / "best.pt", map_location=DEV, weights_only=True))
    if A.split == "val":
        docs = prep(load_xfund(X / "zh.val.json", to_trad))
    else:
        zh = prep(load_xfund(X / "zh.train.json", to_trad))
        docs = [zh[i] for i in dev_split(len(zh), 20, args.get("seed", 20261218))[1]]
    ev = evaluate(model, docs, dump=run / f"probs_{A.split}.pt")
    json.dump(ev, open(run / f"eval_{A.split}.json", "w"), indent=1)
    print(json.dumps({m: ev[m]["0.5"] for m in ("no_label", "pred_label", "gold_label")} | {"ser_acc": ev["ser_acc"]}, ensure_ascii=False))


if __name__ == "__main__":
    train() if A.cmd == "train" else evaluate_ckpt()
