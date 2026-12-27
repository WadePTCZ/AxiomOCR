"""Phase 33（265）：微調投票用的第二個辨識模型 OpenOCRv2（CTC 版，2,200 萬參數，Apache-2.0；不是 VLM、不生成文字）。配方和 recft33.py 相同：
每次更新 = 合成 × 2 ＋ 褪色真實 × 1 ＋ 真實原樣 × 2（KL 綁住原模型）＋ 有標準答案的真實行 × 2（原 PP-OCRv6 讀錯的、讀對的各一批）＋ 自己標的訓練單據裡讀錯的行 × 1，梯度一起算。
總損失 = 平均 CTC(合成) ＋ CTC(褪色真實) ＋ 平均 CTC(有標準答案) ＋ β · 平均 KL(原模型 ‖ 現在的模型)
輸入大小照原模型的規則：寬高比 r = round(寬 / 高)，r ≤ 4 用 64×64、96×48、112×40、128×32，其餘 32·r × 32（r 最大 20）。
python -I recfto33.py train --syn a.npz,b.npz --real real.npz --pub pub_f.npz --own own_f.npz --out D:/p33/recft/O1 --steps 400 [--dev xpu]（建立 <out>/STOP → 存檔停止）
python -I recfto33.py soup --b D:/p33/recft/O1/last.pt --w 0.7 --out <夾>      原權重與微調權重的加權平均 → 可以給 open33.py --rec 用的夾"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np                                        # noqa: E402
import torch                                              # noqa: E402
import torch.nn.functional as F                           # noqa: E402
from PIL import Image                                     # noqa: E402
from recft33 import Set, degrade                          # noqa: E402
from rerec33 import M, load_rec                           # noqa: E402

SMALL = ((64, 64), (48, 96), (40, 112), (32, 128))        # (高, 寬)，r = 1…4


def ratio(x):
    return min(20, max(1, round(x.shape[1] / x.shape[0])))


def batch(X, r):
    h, w = SMALL[r - 1] if r <= 4 else (32, 32 * r); B = np.empty((len(X), 3, h, w), np.float32)
    for i, x in enumerate(X):
        B[i] = np.asarray(Image.fromarray(x[:, :, ::-1]).resize((w, h), Image.BICUBIC)).transpose(2, 0, 1) / 127.5 - 1
    return torch.from_numpy(B)


def rope_on_cpu():
    """原程式在顯示晶片上算 2D RoPE 會用到取編號類的運算（Intel 驅動會出錯）→ 在 CPU 算好、每種大小記住一份"""
    mod, memo = sys.modules["oo_ctc"], {}; f = mod.build_rope_2d

    def g(d, h, w, device, dtype=torch.float32):
        k = (d, h, w, str(device))
        if k not in memo:
            memo[k] = tuple(x.to(device) for x in f(d, h, w, "cpu", torch.float32))
        return tuple(x.to(dtype) for x in memo[k])
    mod.build_rope_2d = g


def train(a):
    from rapidfuzz.distance import Levenshtein as lv
    torch.set_num_threads(a.threads); torch.manual_seed(0); py, rng = random.Random(0), np.random.default_rng(0); dev = a.dev
    net, old = load_rec("ctc"), load_rec("ctc"); rope_on_cpu(); C = net.characters; ix = {c: i for i, c in enumerate(C)}
    if a.b:
        net.load_state_dict(torch.load(a.b, weights_only=True))
    net, old = net.to(dev).eval(), old.to(dev).eval(); [p.requires_grad_(False) for p in old.parameters()]
    logit = lambda m, x: m.model.decoder.fc(m.model.encoder(x.to(dev))).float()                                  # noqa: E731
    S, R, U, O = Set(a.syn.split(",")), Set(a.real.split(",")), Set(a.pub.split(",")), Set(a.own.split(",")); ok = lambda t: bool(t) and all(c in ix for c in t); ns = lambda t: t.replace(" ", "")                        # noqa: E731
    Z = [np.load(f) for f in a.pub.split(",")]; dn, gr = np.concatenate([z["dn"] for z in Z]), [t for z in Z for t in z["greedy"].tolist()]
    good = [ns(t) == ns(g) for t, g in zip(U.t, gr)]; fit = [d >= (-6 * lv.distance(ns(t), ns(g)) if s in ("cord", "funsd", "sroie", "wildreceipt") else -20) for d, t, g, s in zip(dn, U.t, gr, [x for z in Z for x in z["ds"].tolist()])]; od = np.concatenate([np.load(f)["dn"] for f in a.own.split(",")])
    hs, hr = set(py.sample([i for i in range(len(S)) if ok(S.t[i])], 160)), set(py.sample(range(len(R)), 240)); hu = set(py.sample([i for i in range(len(U)) if not good[i] and fit[i] and ok(U.t[i])], 200))

    def sort(D, keep):
        B = {}
        for i in range(len(D)):
            if keep(i):
                B.setdefault(ratio(D[i][0]), []).append(i)
        return B
    G = {"syn": (S, sort(S, lambda i: i not in hs and ok(S.t[i]))), "real": (R, sort(R, lambda i: i not in hr)), "錯": (U, sort(U, lambda i: not good[i] and fit[i] and i not in hu and ok(U.t[i]))), "對": (U, sort(U, lambda i: good[i] and ok(U.t[i]))), "自": (O, sort(O, lambda i: od[i] >= -20 and ok(O.t[i])))}; G["deg"] = G["real"]
    print("行數", {k: sum(map(len, B.values())) for k, (_, B) in G.items()}, flush=True); size = lambda r: max(2, min(24, round(a.bs * 10 / r)))                                                        # noqa: E731

    def grab(k):
        D, B = G[k]; r = py.choices(list(B), [len(v) for v in B.values()])[0]; return [D[i] for i in py.choices(B[r], k=size(r))], r

    def spell(P, I):
        s, last = [], 0
        for p, i in zip(P, I):
            if i and i != last:
                s.append([int(i), float(p)])
            elif i:
                s[-1][1] = max(s[-1][1], float(p))
            last = i
        return s

    @torch.no_grad()
    def read(m, X):
        o, B = [None] * len(X), {}
        for i, x in enumerate(X):
            B.setdefault(ratio(x), []).append(i)
        for r, J in B.items():
            for z in range(0, len(J), size(r)):
                q = J[z:z + size(r)]; P, I = (v.cpu().numpy() for v in logit(m, batch([X[i] for i in q] + [X[q[0]]] * (size(r) - len(q)), r)).softmax(-1).max(-1))
                for i, p, k in zip(q, P, I):
                    o[i] = spell(p, k)
        return o
    txt = lambda s: ns("".join(C[i] for i, _ in s)); hx, rx, ux = [S[i] for i in sorted(hs)], [R[i][0] for i in sorted(hr)], [U[i] for i in sorted(hu)]; t0 = time.time(); tr = read(old, rx)                     # noqa: E731
    keep = [i for i, t in enumerate(tr) if t and min(v for _, v in t) >= 0.8]; g2, p2 = np.random.default_rng(9), random.Random(9); dx = [degrade(rx[i], g2, p2) for i in keep]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    def note(d):
        with open(out / "curve.jsonl", "a", encoding="utf-8") as fo:
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")

    def check(m, st=0):
        Q = {"合成": [(txt(p), ns(t)) for p, (_, t) in zip(read(m, [x for x, _ in hx]), hx)], "褪色真實": [(txt(p), txt(tr[i])) for p, i in zip(read(m, dx), keep)], "真實原樣不變": [(txt(p), txt(tr[i])) for p, i in zip(read(m, [rx[i] for i in keep]), keep)], "有答案、原本讀錯": [(txt(p), ns(t)) for p, (_, t) in zip(read(m, [x for x, _ in ux]), ux)]}
        A = {k: round(float(np.mean([p == t for p, t in q])), 4) for k, q in Q.items()}; note({"split": "check", "step": st, "acc_line": A, "acc_char": {k: round(1 - sum(lv.distance(p, t) for p, t in q) / max(1, sum(len(t) for _, t in q)), 4) for k, q in Q.items()}}); return "｜".join(f"{k} {v:.3f}" for k, v in A.items())
    print("原模型：", check(old), f"（真實有把握的 {len(keep)} 行）{time.time() - t0:.0f}s", flush=True)
    wd = [p for p in net.parameters() if p.dim() > 1]; nd = [p for p in net.parameters() if p.dim() <= 1]; opt = torch.optim.AdamW([{"params": wd, "weight_decay": 0.01}, {"params": nd, "weight_decay": 0}], lr=a.lr); acc = {k: [] for k in ("syn", "deg", "real", "錯", "對", "自")}; hit = {k: [] for k in acc}
    for st in range(1, a.steps + 1):
        lr = a.lr * min(1, st / 40) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * st / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for kind in ("syn", "deg", "real", "syn", "real", "錯", "對", "自"):
            Q, r = grab(kind)
            if kind in ("deg", "real"):
                with torch.no_grad():
                    T = logit(old, batch([x for x, _ in Q], r)).log_softmax(-1)
            if kind == "real":
                y = logit(net, batch([x for x, _ in Q], r)).log_softmax(-1); loss = (T.exp() * (T - y)).sum(-1).mean(); w = a.beta / 2
            else:
                if kind == "deg":
                    P, I = (v.cpu().numpy() for v in T.max(-1)); q = [spell(np.exp(P[k]), I[k]) for k in range(len(Q))]; K = [(degrade(x, rng, py), [i for i, _ in t]) for (x, _), t in zip(Q, q) if t and min(v for _, v in t) >= 0.8]
                    if len(K) < 2:
                        continue
                    K = (K * len(Q))[:len(Q)]
                else:
                    K = [(degrade(x, rng, py) if kind == "自" and py.random() < 0.3 else x, [ix[c] for c in t]) for x, t in Q]
                lp = logit(net, batch([x for x, _ in K], r)).log_softmax(-1).cpu().transpose(0, 1)
                loss = F.ctc_loss(lp, torch.tensor([i for _, t in K for i in t]), torch.full((len(K),), lp.shape[0]), torch.tensor([len(t) for _, t in K]), zero_infinity=True); w = 1.0 if kind == "deg" else 0.5
                hit[kind] += [[c for c, q in zip(z, [-1, *z[:-1]]) if c and c != q] == t for z, (_, t) in zip(lp.detach().argmax(-1).transpose(0, 1).tolist(), K)]
            (loss * w).backward(); acc[kind].append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=False); opt.step()
        if dev == "xpu" and st % 10 == 0:
            torch.xpu.empty_cache()
        if st % 25 == 0 or st in (1, 2, 4, 8):
            note({"split": "train", "step": st, "sec": round(time.time() - t0), "lr": lr, "loss": {k: round(float(np.mean(v[-50:])), 4) for k, v in acc.items() if v}, "acc_line": {k: round(float(np.mean(v[-400:])), 4) for k, v in hit.items() if v}})
            print(f"{st}/{a.steps} {time.time() - t0:.0f}s " + " ".join(f"{k} {np.mean(v[-50:]):.4f}" for k, v in acc.items() if v), flush=True)
        stop = Path(a.out, "STOP").exists()
        if st % 100 == 0 or st == a.steps or stop:
            print(f"   第 {st} 步：", check(net, st), flush=True); torch.save({k: p.detach().cpu() for k, p in net.state_dict().items()}, out / "last.pt")
            if stop:
                break
    print("完成", f"{time.time() - t0:.0f}s", flush=True)


def soup(a):
    import shutil
    from safetensors.torch import load_file, save_file
    A, B = load_file(M / "rec_ctc" / "model.safetensors"), torch.load(a.b, weights_only=True); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); k0 = next(iter(A)); pre = "" if k0 in B else "model."; assert all(pre + k in B for k in A), k0
    save_file({k: ((1 - a.w) * v.float() + a.w * B[pre + k].float()).contiguous() if v.is_floating_point() else v for k, v in A.items()}, out / "model.safetensors"); shutil.copy(M / "rec_ctc" / "config.json", out / "config.json"); print(out, len(A))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "soup"]); ap.add_argument("--out", required=True); ap.add_argument("--b", default="")
    for k in ("syn", "real", "pub", "own"):
        ap.add_argument(f"--{k}", default="")
    ap.add_argument("--steps", type=int, default=400); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--beta", type=float, default=3.0); ap.add_argument("--w", type=float, default=0.7); ap.add_argument("--dev", default="xpu"); ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(_a[1:]); {"train": train, "soup": soup}[a.cmd](a)
