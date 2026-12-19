"""Phase 32（178）：M1 = LiLT 多工模型，用全部資料集的 OCR 段落訓練（align32.py 的標籤）。
python -I train32.py train --out D:/p32/runs/M1 [--epochs 8]          訓練（只用 train；每輪在 val 上評估、選最好的 checkpoint）
python -I train32.py eval --ckpt D:/p32/runs/M1 --split val|test       評估（test 只在 PROTOCOL7 定案後跑一次）
模型：lilt-infoxlm-base（從預訓練權重開始，不從 C4）＋ 段落表示（token 平均、跨視窗平均）→
  角色頭（other / header / key / value）、欄位頭（gt32.FIELDS 29 類）、連結頭（GeoLayoutLM 的 CRP ＋ RFE，同 Phase 30R 的方法 C）。
損失（沒有的監督就遮掉，不當成負例）：角色 CE（has.role）＋ 欄位 CE（has.field）＋ 兩個連結 logit 的連結損失（GeoLayoutLM：全部配對 BCE ＋ 正例 BCE ＋ 變異數）。
  連結損失的配對遮罩：XFUND / FUNSD / 增值税发票 / CORD（每段都有角色）= 兩端都有對到實體；WildReceipt / FATURA（只標了部分配對）=
  「i 是有標的 key」或「j 是有標欄位的值」的配對（其他配對不當負例）；SROIE 沒有連結 → 不算。
超參數同 Phase 30R 的 C（骨幹 lr 2e-5、頭 1e-4、AdamW wd 0.01、warmup 10% ＋ 線性遞減、梯度裁切 1、累積 4 份、bf16、word embedding 凍結、
  gradient checkpointing、不裁切）。每輪的取樣：FATURA 隨機 500 份（合成資料不要蓋過其他）、增值税发票 ×4、XFUND-zh ×2（中文）、其他 ×1。
選模型：val 上「每個資料集 × {連結 F1, 欄位 F1}」的平均（連結：每個 value 取機率最大的 key、≥ 0.5，只算遮罩內的配對；欄位：不含 none 的 micro F1）。"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "phase30r_results"))
from p30r_lilt import R, REModel, build_inputs, load_tok, tokenize_doc   # noqa: E402
import gt32                                                               # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["train", "eval"])
ap.add_argument("--out")
ap.add_argument("--ckpt")
ap.add_argument("--data", default="D:/p32/aligned")
ap.add_argument("--split", default="val")
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--lr_backbone", type=float, default=2e-5)
ap.add_argument("--lr_head", type=float, default=1e-4)
ap.add_argument("--grad_ckpt", type=int, default=1)
ap.add_argument("--fatura_per_epoch", type=int, default=500)
ap.add_argument("--seed", type=int, default=20261219)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max_segs", type=int, default=400)
A = ap.parse_args()
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LILT = R / "models" / "lilt-infoxlm-base"
NF = len(gt32.FIELDS)
KEY, VAL = gt32.ROLES.index("key"), gt32.ROLES.index("value")
NONE = gt32.FIELDS.index("none")
COMPLETE = ("xfund", "funsd", "vat", "cord")             # 每一段都有角色 → 連結遮罩 = 兩端都有對到實体
tok = load_tok(LILT)


class M1(REModel):
    def __init__(self, lilt_dir):
        super().__init__(lilt_dir, "geo")
        self.field = nn.Linear(self.lilt.config.hidden_size, NF)

    def forward(self, ids, box, att, own, n):
        h = self.seg_reps(ids, box, att, own, n).float()
        return self.ser(h), self.field(h), self.head(h)


def load(split):
    docs = []
    for line in open(Path(A.data) / f"{split}.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if len(d["segs"]) < 2:
            continue
        if len(d["segs"]) > A.max_segs:                   # 極少數（> 400 段）：只留前 400 段（閱讀順序）
            k = A.max_segs
            d["segs"], d["role"], d["field"], d["erole"] = d["segs"][:k], d["role"][:k], d["field"][:k], d["erole"][:k]
            d["links"] = [x for x in d["links"] if x[0] < k and x[1] < k]
        d["norm"] = [[int(max(0, min(1000, round(1000 * v / max(1, s))))) for v, s in zip(x["box"], (d["W"], d["H"], d["W"], d["H"]))]
                     for x in d["segs"]]
        docs.append(d)
    if A.limit:
        docs = docs[:A.limit]
    for d in docs:
        d["tok"] = tokenize_doc(tok, {"segs": d["segs"]})
    return docs


def link_mask(d, n, device):
    """連結損失 / 評估只算這些配對（見檔頭）。"""
    er = torch.tensor(d["erole"][:n], device=device)
    if not d["has"]["link"]:
        return torch.zeros(n, n, device=device)
    eye = torch.eye(n, device=device)
    if d["ds"].startswith(COMPLETE):
        k = (er != -100).float()
        return k[:, None] * k[None, :] * (1 - eye)
    fl = torch.tensor(d["field"][:n], device=device)
    is_k = (er == KEY).float()
    is_v = ((er == VAL) & (fl != -100) & (fl != NONE)).float()
    return torch.clamp(is_k[:, None] + is_v[None, :], max=1.0) * (1 - eye)


def link_loss_m(S, Y, M):
    bce = F.binary_cross_entropy_with_logits(S, Y, reduction="none")
    l_all = (bce * M).sum() / (M.sum() + 1e-7)
    P = Y * M
    l_pos = (bce * P).sum() / (P.sum() + 1e-7)
    p = torch.sigmoid(S)
    mu = (p * P).sum(1, keepdim=True) / (P.sum(1, keepdim=True) + 1e-7)
    var = (((p - mu) * P) ** 2).sum(1) / (P.sum(1) + 1e-7)
    vm = (P.sum(1) > 1).float()
    return l_all + l_pos + (var * vm).sum() / (vm.sum() + 1e-7)


def forward(model, d):
    n = len(d["segs"])
    ids, box, att, own = build_inputs(tok, {"segs": [{"box": b} for b in d["norm"]]}, d["tok"], list(range(n)), DEV)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
        return model(ids, box, att, own, n)


@torch.no_grad()
def evaluate(model, docs, dump=None):
    model.eval()
    by = {}
    probs = {}
    for d in docs:
        n = len(d["segs"])
        role, fld, S = forward(model, d)
        P = torch.sigmoid(S[-1].float())
        if dump is not None:
            probs[d["id"]] = {"P": P.cpu(), "role": torch.softmax(role.float(), -1).cpu(), "field": torch.softmax(fld.float(), -1).cpu()}
        b = by.setdefault(d["ds"], {"ltp": 0, "lp": 0, "lg": 0, "ftp": 0, "fp": 0, "fn": 0, "rok": 0, "rn": 0})
        if d["has"]["link"]:
            M = link_mask(d, n, DEV)
            Q = (P * M).clone()
            Q.fill_diagonal_(0)
            bp, bi = Q.max(0)
            pred = {(int(i), j) for j, (i, p) in enumerate(zip(bi.tolist(), bp.tolist())) if p >= 0.5}
            gold = {tuple(x) for x in d["links"]}
            b["ltp"] += len(pred & gold); b["lp"] += len(pred); b["lg"] += len(gold)
        if d["has"]["field"]:
            yp = fld.argmax(-1).tolist()
            for g, p in zip(d["field"], yp):
                if g == -100:
                    continue
                if p == g and g != NONE:
                    b["ftp"] += 1
                else:
                    b["fp"] += p != NONE
                    b["fn"] += g != NONE
        if d["has"]["role"]:
            yp = role.argmax(-1).tolist()
            for g, p in zip(d["role"], yp):
                if g != -100:
                    b["rok"] += g == p; b["rn"] += 1
    out, cells = {}, []
    f1 = lambda tp, p, g: (2 * tp / (p + g)) if p + g else None   # noqa: E731
    for ds, b in sorted(by.items()):
        o = {"link_f1": f1(b["ltp"], b["lp"], b["lg"]) if b["lg"] else None,
             "field_f1": f1(b["ftp"], b["ftp"] + b["fp"], b["ftp"] + b["fn"]) if (b["ftp"] + b["fn"]) else None,
             "role_acc": b["rok"] / b["rn"] if b["rn"] else None, **b}
        out[ds] = o
        cells += [v for v in (o["link_f1"], o["field_f1"]) if v is not None]
    out["_select"] = sum(cells) / max(1, len(cells))
    if dump is not None:
        torch.save(probs, dump)
    model.train()
    return out


def train():
    random.seed(A.seed); torch.manual_seed(A.seed)
    tr, va = load("train"), load("val")
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(A) | {"n_train": len(tr), "n_val": len(va)}, open(out / "args.json", "w"), indent=1)
    model = M1(LILT).to(DEV)
    if A.grad_ckpt:
        model.lilt.gradient_checkpointing_enable()
    head = list(model.ser.parameters()) + list(model.field.parameters()) + list(model.head.parameters())
    hp = {id(p) for p in head}
    bb = [p for p in model.parameters() if p.requires_grad and id(p) not in hp]
    opt = torch.optim.AdamW([{"params": bb, "lr": A.lr_backbone}, {"params": head, "lr": A.lr_head}], weight_decay=0.01, eps=1e-8)
    rng = random.Random(A.seed)

    def epoch_docs():
        fat = [d for d in tr if d["ds"] == "fatura"]
        rest = [d for d in tr if d["ds"] != "fatura"]
        ds = rest + rng.sample(fat, min(A.fatura_per_epoch, len(fat)))
        ds += [d for d in tr if d["ds"] == "vat"] * 3 + [d for d in tr if d["ds"] == "xfund_zh"]
        rng.shuffle(ds)
        return ds
    per_epoch = len(epoch_docs())
    total = math.ceil(per_epoch / A.accum) * A.epochs
    warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    best, log, step, t0 = -1.0, [], 0, time.time()
    model.train()
    for ep in range(1, A.epochs + 1):
        docs = epoch_docs()
        tot, nb = {"role": 0.0, "field": 0.0, "link": 0.0}, 0
        opt.zero_grad(set_to_none=True)
        for k, d in enumerate(docs):
            n = len(d["segs"])
            role, fld, S = forward(model, d)
            loss = 0.0
            if d["has"]["role"] and any(x != -100 for x in d["role"]):
                lr_ = F.cross_entropy(role.float(), torch.tensor(d["role"], device=DEV), ignore_index=-100)
                loss = loss + lr_; tot["role"] += float(lr_)
            if d["has"]["field"] and any(x != -100 for x in d["field"]):
                lf = F.cross_entropy(fld.float(), torch.tensor(d["field"], device=DEV), ignore_index=-100)
                loss = loss + lf; tot["field"] += float(lf)
            if d["has"]["link"]:
                M = link_mask(d, n, DEV)
                if M.sum() > 0:
                    Y = torch.zeros(n, n, device=DEV)
                    for i, j in d["links"]:
                        Y[i, j] = 1.0
                    ll = sum(link_loss_m(s.float(), Y, M) for s in S)
                    loss = loss + ll; tot["link"] += float(ll)
            if isinstance(loss, torch.Tensor):
                (loss / A.accum).backward()
            nb += 1
            if (k + 1) % A.accum == 0 or k == len(docs) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if (k + 1) % 500 == 0:
                print(json.dumps({"epoch": ep, "doc": k + 1, "of": len(docs), "sec": round(time.time() - t0)}), flush=True)
        ev = evaluate(model, va)
        rec = {"epoch": ep, "step": step, **{f"loss_{k}": v / max(1, nb) for k, v in tot.items()}, "sec": round(time.time() - t0, 1),
               "val_select": ev["_select"], "val": {ds: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items()
                                                         if k in ("link_f1", "field_f1", "role_acc")} for ds, o in ev.items() if ds != "_select"}}
        if ev["_select"] > best:
            best = ev["_select"]
            torch.save(model.state_dict(), out / "best.pt")
            rec["saved"] = True
        log.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        json.dump(log, open(out / "log.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({"done": True, "best_val_select": best, "sec": round(time.time() - t0, 1),
                      "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if DEV.type == "cuda" else None}), flush=True)


def evaluate_ckpt():
    run = Path(A.ckpt)
    model = M1(LILT).to(DEV)
    model.load_state_dict(torch.load(run / "best.pt", map_location=DEV, weights_only=True))
    ev = evaluate(model, load(A.split), dump=run / f"probs_{A.split}.pt")
    json.dump(ev, open(run / f"eval_{A.split}.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({ds: {k: o[k] for k in ("link_f1", "field_f1", "role_acc")} for ds, o in ev.items() if ds != "_select"}
                     | {"_select": ev["_select"]}, ensure_ascii=False))


if __name__ == "__main__":
    train() if A.cmd == "train" else evaluate_ckpt()
