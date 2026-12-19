"""Phase 32（178）：M2 = GeoLayoutLM-large（全模型 ＋ 影像，同 Phase 30R 的 B2 設定），用全部資料集的 OCR 段落訓練（align32.py 的標籤）。
python -I geo32.py train --out D:/p32/runs/M2 [--epochs 6]
python -I geo32.py eval --ckpt D:/p32/runs/M2 --split val|test
資料轉換同部署的 kv_neural（段落依空白切成 word、框依字元比例；block 框 0–1000；影像 = load_document 的頁面（縮放、切開）→ 768 × 768）。
標籤：BIO（key → QUESTION、value → ANSWER、header → HEADER、other → O；角色不算損失的段落 → −100）；連結 el_labels_blk[value][key]；
連結的遮罩 el_label_blk_mask = train32.link_mask 的轉置（GeoLayoutLM 原版的損失本來就乘這個遮罩：沒標的配對不當負例）。
超參數同 B2：lr 2e-5、AdamW（wd 0.01、eps 1e-8）、warmup 10% ＋ 線性遞減、梯度裁切 1、累積 4 個視窗、bf16；每輪取樣同 train32（FATURA 500、VAT ×4、XFUND-zh ×2）。
選模型：val 上每個有連結的資料集的連結 F1（遮罩內、每個 value 取最大的 key、≥ 0.5）的平均。"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ / "phase30r_results"))
sys.path.insert(0, str(PROJ / "webapp"))
import p30r_geo as G                                      # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["train", "eval"])
ap.add_argument("--out")
ap.add_argument("--ckpt")
ap.add_argument("--data", default="D:/p32/aligned")
ap.add_argument("--split", default="val")
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--fatura_per_epoch", type=int, default=500)
ap.add_argument("--seed", type=int, default=20261219)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max_segs", type=int, default=400)
A = ap.parse_args()
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = G.load_tok()
IMG768 = Path("D:/p32/img768")
ROLE2CLS = {0: "O", 1: "HEADER", 2: "QUESTION", 3: "ANSWER"}
COMPLETE = ("xfund", "funsd", "vat", "cord")
KEY, VAL, NONE = 2, 3, 0


def seg_words(text, box):
    """同 kv_neural.seg_words（依空白切）。"""
    x0, y0, x1, y1 = box
    L = max(1, len(text))
    out, i = [], 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        j = i + 1
        while j < len(text) and not text[j].isspace():
            j += 1
        out.append((text[i:j], [x0 + (x1 - x0) * i / L, y0, x0 + (x1 - x0) * j / L, y1]))
        i = j
    return out or [(text, list(box))]


def page768(d):
    """load_document 的頁面（長邊 ≤ 2400、切開的就裁切）→ 768 × 768（BGR uint8），快取在 D:/p32/img768。"""
    f = IMG768 / f"{d['ds']}__{d['id'].replace('#', '_')}.png"
    if f.exists():
        return cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
    im = cv2.imdecode(np.fromfile(d["image"], np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    s = min(1.0, 2400 / max(h, w))
    if s < 1:
        im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    if d.get("crop"):
        x0, y0, x1, y1 = d["crop"]
        im = im[y0:y1, x0:x1]
    im = cv2.resize(im, (768, 768))
    IMG768.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", im)[1].tofile(str(f))
    return im


def link_mask(d, n):
    er = torch.tensor(d["erole"][:n])
    if not d["has"]["link"]:
        return torch.zeros(n, n)
    eye = torch.eye(n)
    if d["ds"].startswith(COMPLETE):
        k = (er != -100).float()
        return k[:, None] * k[None, :] * (1 - eye)
    fl = torch.tensor(d["field"][:n])
    is_k = (er == KEY).float()
    is_v = ((er == VAL) & (fl != -100) & (fl != NONE)).float()
    return torch.clamp(is_k[:, None] + is_v[None, :], max=1.0) * (1 - eye)


def load(split):
    docs = []
    for line in open(Path(A.data) / f"{split}.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if len(d["segs"]) < 2:
            continue
        k = A.max_segs
        if len(d["segs"]) > k:
            d["segs"], d["role"], d["field"], d["erole"] = d["segs"][:k], d["role"][:k], d["field"][:k], d["erole"][:k]
            d["links"] = [x for x in d["links"] if x[0] < k and x[1] < k]
        W, H = d["W"], d["H"]
        d["blocks"] = [{"gbox": G.blk_box(s["box"], W, H), "words": [(G.word_tokens(tok, t), G.box8(b, W, H)) for t, b in seg_words(s["text"], s["box"])]}
                       for s in d["segs"]]
        d["wins"] = G.windows_geo([sum(len(t) for t, _ in b["words"]) for b in d["blocks"]])
        docs.append(d)
    return docs[:A.limit] if A.limit else docs


def make_batch(d, a, b, image, M=None):
    """p30r_geo.make_batch，改成：BIO 來自對齊的角色（−100 = 不算）、連結遮罩來自 link_mask。"""
    toks, bb4, bblk, rank, inner, bio, first = [], [], [], [], [], [], []
    for li, k in enumerate(range(a, b), start=1):
        s = d["blocks"][k]
        first.append(len(toks) + 1)
        n0 = len(toks)
        for t, b8 in s["words"]:
            t = t[: G.MAX_LEN - 2]
            toks += t
            bb4 += [b8] * len(t)
        span = len(toks) - n0
        bblk += [s["gbox"]] * span
        rank += [li] * span
        inner += ([1] + [2] * (span - 2) + [3]) if span > 1 else [1]
        r = d["role"][k]
        if r == -100:
            bio += [-100] * span
        else:
            c = ROLE2CLS[r]
            bio += [0] * span if c == "O" else [G.BIO.index("B-" + c)] + [G.BIO.index("I-" + c)] * (span - 1)
    if len(toks) > G.MAX_LEN - 2:
        raise ValueError(f"window too long: {len(toks)}")
    nb = b - a
    T = lambda x, dt: torch.tensor(x, dtype=dt, device=DEV).unsqueeze(0)   # noqa: E731
    el = torch.zeros(nb, nb)
    for i, j in d["links"]:
        if a <= i < b and a <= j < b:
            el[j - a, i - a] = 1.0
    mk = M[a:b, a:b].T.contiguous() if M is not None else torch.ones(nb, nb)
    return {"image": image.to(DEV).unsqueeze(0), "input_ids": T([tok.cls_token_id] + toks + [tok.sep_token_id], torch.long),
            "bbox_4p_normalized": T([[0.0] * 8] + bb4 + [[1.0] * 8], torch.float32), "attention_mask": T([1] * (len(toks) + 2), torch.long),
            "first_token_idxes": T(first, torch.long), "block_mask": T([1] * nb, torch.long),
            "bbox": T([[0, 0, 0, 0]] + bblk + [[1000, 1000, 1000, 1000]], torch.long),
            "line_rank_id": T([0] + rank + [0], torch.long), "line_rank_inner_id": T([1] + inner + [1], torch.long),
            "bio_labels": T([-100] + bio + [0], torch.long), "el_labels_blk": el.to(DEV).unsqueeze(0), "el_label_blk_mask": mk.to(DEV).unsqueeze(0)}


def img_tensor(d):
    return torch.from_numpy(page768(d).astype("float32").transpose(2, 0, 1).copy())


@torch.no_grad()
def doc_probs(net, d):
    n = len(d["segs"])
    image = img_tensor(d)
    P, ser, cnt = torch.zeros(n, n), torch.zeros(n, 4), torch.zeros(n)
    m = torch.tensor(G.BIO2SER)
    for a, b in d["wins"]:
        batch = make_batch(d, a, b, image)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            out, _ = net(batch)
        lk = torch.sigmoid(out["logits4linking_list"][-1][0].float()).T.cpu()
        P[a:b, a:b] = torch.maximum(P[a:b, a:b], lk)
        pb = torch.softmax(out["logits4labeling"][0].float(), -1).cpu()[batch["first_token_idxes"][0].cpu()]
        ser[a:b] += torch.zeros(b - a, 4).index_add_(1, m, pb)
        cnt[a:b] += 1
    return P, ser / cnt.clamp(min=1).unsqueeze(1)


@torch.no_grad()
def evaluate(net, docs, dump=None):
    net.eval()
    by, probs = {}, {}
    for d in docs:
        n = len(d["segs"])
        P, ser = doc_probs(net, d)
        if dump is not None:
            probs[d["id"]] = {"P": P, "ser": ser}
        b = by.setdefault(d["ds"], {"tp": 0, "p": 0, "g": 0, "rok": 0, "rn": 0})
        if d["has"]["link"]:
            Q = P * link_mask(d, n)
            Q.fill_diagonal_(0)
            bp, bi = Q.max(0)
            pred = {(int(i), j) for j, (i, p) in enumerate(zip(bi.tolist(), bp.tolist())) if p >= 0.5}
            gold = {tuple(x) for x in d["links"]}
            b["tp"] += len(pred & gold); b["p"] += len(pred); b["g"] += len(gold)
        if d["has"]["role"]:
            for g, p in zip(d["role"], ser.argmax(-1).tolist()):
                if g != -100:
                    b["rok"] += g == p; b["rn"] += 1
    out, cells = {}, []
    for ds, b in sorted(by.items()):
        f1 = (2 * b["tp"] / (b["p"] + b["g"])) if b["g"] else None
        out[ds] = {"link_f1": f1, "role_acc": b["rok"] / b["rn"] if b["rn"] else None, **b}
        if f1 is not None:
            cells.append(f1)
    out["_select"] = sum(cells) / max(1, len(cells))
    if dump is not None:
        torch.save(probs, dump)
    net.train()
    return out


def train():
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    random.seed(A.seed); torch.manual_seed(A.seed)
    tr, va = load("train"), load("val")
    json.dump(vars(A) | {"n_train": len(tr), "n_val": len(va)}, open(out / "args.json", "w"), indent=1)
    for d in tr + va:                                     # 影像先做好（768 × 768 PNG 快取）
        page768(d)
    net, info = G.build("pretrain")
    n_tr, n_all = G.freeze_b1(net, 24, False)             # = B2：24 層 ＋ 影像全部訓練（文字 embedding 凍結）
    net.to(DEV).train()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=A.lr, weight_decay=0.01, eps=1e-8)
    rng = random.Random(A.seed)

    def epoch_wins():
        fat = [d for d in tr if d["ds"] == "fatura"]
        ds = [d for d in tr if d["ds"] != "fatura"] + rng.sample(fat, min(A.fatura_per_epoch, len(fat)))
        ds += [d for d in tr if d["ds"] == "vat"] * 3 + [d for d in tr if d["ds"] == "xfund_zh"]
        w = [(d, a, b) for d in ds for a, b in d["wins"]]
        rng.shuffle(w)
        return w
    per_epoch = len(epoch_wins())
    total = math.ceil(per_epoch / A.accum) * A.epochs
    warm = int(0.1 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    print(json.dumps({"train_docs": len(tr), "val_docs": len(va), "windows_per_epoch": per_epoch, "steps": total,
                      "trainable_M": round(n_tr / 1e6, 1), "total_M": round(n_all / 1e6, 1)}), flush=True)
    best, log, step, t0 = -1.0, [], 0, time.time()
    if DEV.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    masks = {}
    for ep in range(1, A.epochs + 1):
        wins = epoch_wins()
        tot, nb = 0.0, 0
        for k, (d, a, b) in enumerate(wins):
            key = d["ds"] + d["id"]
            if key not in masks:
                masks[key] = link_mask(d, len(d["segs"]))
            batch = make_batch(d, a, b, img_tensor(d), masks[key])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                _, losses = net(batch)
            loss = losses["total_loss"].float()
            if torch.isfinite(loss):
                (loss / A.accum).backward()
                tot += loss.item()
            nb += 1
            if (k + 1) % A.accum == 0 or k + 1 == len(wins):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if (k + 1) % 1000 == 0:
                print(json.dumps({"epoch": ep, "win": k + 1, "of": len(wins), "sec": round(time.time() - t0)}), flush=True)
        ev = evaluate(net, va)
        rec = {"epoch": ep, "step": step, "loss": tot / max(1, nb), "sec": round(time.time() - t0, 1), "val_select": ev["_select"],
               "val": {ds: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k in ("link_f1", "role_acc")}
                       for ds, o in ev.items() if ds != "_select"}}
        if ev["_select"] > best:
            best = ev["_select"]
            torch.save(net.state_dict(), out / "best.pt")
            rec["saved"] = True
        log.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        json.dump(log, open(out / "log.json", "w"), indent=1, ensure_ascii=False)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if DEV.type == "cuda" else 0
    print(json.dumps({"done": True, "best_val_select": best, "sec": round(time.time() - t0, 1), "peak_mem_gb": round(peak, 2)}), flush=True)


def evaluate_ckpt():
    run = Path(A.ckpt)
    net, _ = G.build("none")
    net.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True), strict=True)
    net.to(DEV).eval()
    ev = evaluate(net, load(A.split), dump=run / f"probs_{A.split}.pt")
    json.dump(ev, open(run / f"eval_{A.split}.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({ds: o for ds, o in ev.items()}, ensure_ascii=False))


if __name__ == "__main__":
    train() if A.cmd == "train" else evaluate_ckpt()
