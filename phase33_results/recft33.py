"""Phase 33（245）：微調辨識模型 PP-OCRv6 medium rec，讓它看得懂褪色的點陣字 / 熱感字（onnxnet.py 用 PyTorch 執行同一個 ONNX 圖）。
資料三種（每批各佔一份）：
  syn  合成行（dotgen33.py）＋ 正確文字 → CTC 損失 L = −ln Σ_{路徑 π → 文字} Π_t p_t(π_t)
  deg  真實行（模型很有把握的）人工弄褪色 / 點化 / 縮小 → 標籤 = 原模型在清楚版上的讀法 → CTC
  real 真實行原樣 → 每一格的分布要和原模型一樣：L = −Σ_c q_t(c) ln p_t(c)（q = 原模型），避免忘掉原本會的
最後權重 = (1 − w) · 原權重 ＋ w · 微調後（w 用標過的訓練單據選）→ 寫回 ONNX。
python -I recft33.py syn  --out D:/p33/recft/syn0.npz --n 8000 --seed 0 --corpus <文字檔>
python -I recft33.py real --pages a.jsonl,b.jsonl --out D:/p33/recft/real.npz --max 12000
python -I recft33.py train --syn …,… --real … --out D:/p33/recft/F1 --steps 1500 [--dev xpu]
python -I recft33.py soup --a <原 onnx> --b <pt> --w 0.5 --out <onnx>"""
import argparse
import io
import json
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp")); sys.path.insert(0, "D:/p33")
sys.stdout.reconfigure(encoding="utf-8")
import cv2                                                # noqa: E402
import numpy as np                                        # noqa: E402

ONNX = (HERE.parent / "onnx/PP-OCRv6_medium_rec.onnx").as_posix()
YML = HERE.parent / "output/E1_fullpage_ocr/PP-OCRv6_medium_rec/inference.yml"


def chars():
    import yaml
    c = yaml.safe_load(YML.read_text(encoding="utf-8"))["PostProcess"]["character_dict"]
    return ["blank", *c, " "]


def h48(im):
    return cv2.resize(im, (int(np.clip(round(im.shape[1] * 48 / im.shape[0]), 16, 960)), 48), interpolation=cv2.INTER_AREA if im.shape[0] > 48 else cv2.INTER_CUBIC)


def pack(L, out, **k):
    """影像存成 JPEG（品質 97），省空間"""
    b = [cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 97])[1].ravel() for x, _ in L]; Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, data=np.concatenate(b), off=np.cumsum([0] + [len(x) for x in b]), text=np.array([t for _, t in L]), **k)


def syn(a):
    from dotgen33 import line, receipt
    py, rng = random.Random(a.seed), np.random.default_rng(a.seed); C = set(chars()); T = [t for l in open(a.corpus, encoding="utf-8") if 1 < len(t := l.rstrip("\n").strip()) <= 34 and all(c in C for c in t)]; L = []; t0 = time.time()
    while len(L) < a.n:
        t = receipt(py) if py.random() < 0.42 else py.choice(T)
        if not t.strip() or any(c not in C for c in t):
            continue
        cj = re.search("[㐀-鿿]", t); st = py.choice(["dot16"] * 5 + ["dot24", "thermal", "thermal"]) if cj else py.choice(["dot16"] * 3 + ["dot9"] * 3 + ["dot24"] + ["thermal"] * 3); im = line(t, st, rng, py, T)
        if im is not None:
            L.append((h48(im), t))
    pack(L, a.out); print(a.out, len(L), f"{time.time() - t0:.0f} s")


def degrade(im, rng, py):
    """真實的一行（BGR）→ 褪色 / 點化 / 低解析度"""
    x = im.astype(np.float32); h, w = x.shape[:2]; paper = cv2.GaussianBlur(cv2.dilate(x, np.ones((max(3, h // 3),) * 2)), (0, 0), h / 4); D = x - paper; a = py.uniform(0.22, 0.75)
    from dotgen33 import smooth
    f = 1 - py.choice([0, 0, 0.4, 0.7]) * smooth(h, w, max(3, w // (2 * h) + 2), rng)
    if py.random() < 0.45:                                 # 點化：16–24 列的網格
        n = py.choice([14, 16, 18, 24]); p = h / n; yy, xx = np.mgrid[:h, :w]; g = (0.5 + 0.5 * np.cos(2 * np.pi * yy / p + py.uniform(0, 6))) * (0.5 + 0.5 * np.cos(2 * np.pi * xx / (p * py.uniform(0.8, 1.1)))); f = f * (1 - py.uniform(0.5, 0.95) * (1 - g)); a = min(1.0, a * 1.6)
    x = paper + D * (f * a)[..., None]
    k = py.uniform(15, 40) / h
    if py.random() < 0.6 and k < 1:
        x = cv2.resize(cv2.resize(x, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    if py.random() < 0.4:
        x = cv2.GaussianBlur(x, (0, 0), py.uniform(0.4, 1.3))
    x = (x + rng.normal(0, py.uniform(0, 5), x.shape)).clip(0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, py.randint(35, 95)])[1], 1)


def real(a):
    from rerec33 import page_image
    from second33 import crop
    py = random.Random(0); R = [json.loads(l) for f in a.pages.split(",") for l in open(f, encoding="utf-8")]; py.shuffle(R); L, t0 = [], time.time(); C = set(chars())
    for r in R:
        if len(L) >= a.max:
            break
        try:
            im = page_image(r)
        except Exception:                                  # noqa: BLE001
            continue
        q = [l for l in r["lines"] if l.get("poly") and not l.get("src") and len(l["text"].strip()) >= 2]; py.shuffle(q)
        for l in q[:28]:
            c = crop(im, l)
            if min(c.shape[:2]) >= 10 and c.shape[1] / c.shape[0] < 20:
                L.append((h48(np.ascontiguousarray(c)), l["text"]))
    pack(L, a.out); print(a.out, len(L), "行", len(R), "頁", f"{time.time() - t0:.0f} s")


def batch(L, W=0):
    W = W or (max(max(x.shape[1] for x in L), 64) + 31) // 32 * 32; B = np.zeros((len(L), 3, 48, W), np.float32)
    for i, x in enumerate(L):
        B[i, :, :, :x.shape[1]] = x.transpose(2, 0, 1) / 127.5 - 1
    return B


class Set:
    def __init__(s, files):
        Z = [np.load(f) for f in files]; s.b = [(z["data"], z["off"]) for z in Z]; s.t = [t for z in Z for t in z["text"].tolist()]; s.i = [(k, j) for k, z in enumerate(Z) for j in range(len(z["text"]))]

    def __len__(s):
        return len(s.i)

    def __getitem__(s, i):
        k, j = s.i[i]; d, o = s.b[k]; return cv2.imdecode(d[o[j]:o[j + 1]], 1), s.t[i]


BW = (160, 320, 480, 704, 960)                            # 固定 5 種寬度：每種新形狀都要重新編譯運算核心（慢、又佔記憶體）


def flt(a):
    """有標準答案的行：原模型覺得標籤有多不可能 → Δ = ln P(標籤) − ln P(原模型自己的讀法)，存進檔案（dn）；訓練時太負的不用（多半是標註錯或框切掉一半）"""
    import torch
    import torch.nn.functional as F
    from onnxnet import OnnxNet
    torch.set_num_threads(a.threads); net = OnnxNet(ONNX).to(a.dev).eval(); C = chars(); ix = {c: i for i, c in enumerate(C)}; S = Set(a.syn.split(",")); dn, gr = np.zeros(len(S), np.float32), [""] * len(S); t0 = time.time(); X = [S[i] for i in range(len(S))]
    for k, W in enumerate(BW):
        J = [i for i, (x, _) in enumerate(X) if next(z for z, w in enumerate(BW) if x.shape[1] <= w) == k]; bs = max(2, round(a.bs * 320 / W))
        for z in range(0, len(J), bs):
            q = J[z:z + bs]
            with torch.no_grad():
                y = net(torch.from_numpy(batch([X[i][0] for i in q] + [X[q[0]][0]] * (bs - len(q)), W)).to(a.dev), logits=True).float().log_softmax(-1)[:len(q)].cpu()
            R = [[int(c) for c, p in zip(r, [-1, *r[:-1]]) if c and c != p] for r in y.argmax(-1).tolist()]; N = []
            for T in ([[ix[c] for c in X[i][1]] for i in q], R):
                N.append(F.ctc_loss(y.transpose(0, 1), torch.tensor([c for t in T for c in t]), torch.full((len(q),), y.shape[1]), torch.tensor([len(t) for t in T]), reduction="none"))
            for i, d, r in zip(q, (N[1] - N[0]).tolist(), R):
                dn[i] = max(d, -999) if np.isfinite(d) else -999; gr[i] = "".join(C[c] for c in r)
    Z = np.load(a.syn); np.savez(a.out, **{k: Z[k] for k in Z.files if k not in ("dn", "greedy")}, dn=dn, greedy=np.array(gr)); print(a.out, len(S), "行", f"{time.time() - t0:.0f} s", "Δ 的分位數（讀錯的行）", np.percentile(dn[Z["hard"] == 1], [5, 10, 25, 50, 75, 90]).round(1).tolist())


def pl(a):
    """沒標註的頁面 → 辨識模型的弱標籤（只收兩個讀者互相支持的行）：b = 第二讀者（reread33.py）、f = 微調過的辨識模型（--b，混合比例 --w）、o = 原模型的讀法。
    b 與 f 去空白後相同，或 b 每改 f 一個字 Δ = ln P(b) − ln P(f) ≥ −3 → 標籤 = b（轉成繁體；空白照 f）；和 o 不同的才有新的資訊（hard = 1）"""
    import torch
    import torch.nn.functional as F
    from onnxnet import OnnxNet
    from rapidfuzz.distance import Levenshtein as lv
    from recpub33 import merge
    from rerec33 import page_image
    from second33 import crop
    from trad import to_trad
    torch.set_num_threads(a.threads); net = OnnxNet(ONNX); W = torch.load(a.b, weights_only=True)
    with torch.no_grad():
        for k, p in net.P.items():
            p.mul_(1 - a.w).add_(W[k] * a.w)
    net = net.to(a.dev).eval(); C = chars(); ix = {c: i for i, c in enumerate(C)}; ns = lambda t: t.replace(" ", ""); X = []                      # noqa: E731
    for r in map(json.loads, open(a.pages, encoding="utf-8")):
        V = json.loads((Path(a.real) / (r["id"].replace("#", "_") + ".json")).read_text(encoding="utf-8")); im = page_image(r)
        for l, v in zip(r["lines"], V):
            if v["t"] and l.get("poly") and not l.get("src"):
                c = crop(im, l)
                if min(c.shape[:2]) >= 9 and c.shape[1] / c.shape[0] < 20:
                    X.append((h48(np.ascontiguousarray(c)), l["text"], to_trad(v["t"].strip()), r["doc"]))
    L, n = [], [0, 0, 0]
    for k, wd in enumerate(BW):
        J = [i for i, x in enumerate(X) if next(z for z, w in enumerate(BW) if x[0].shape[1] <= w) == k]; bs = max(2, round(a.bs * 320 / wd))
        for z in range(0, len(J), bs):
            q = J[z:z + bs]
            with torch.no_grad():
                y = net(torch.from_numpy(batch([X[i][0] for i in q] + [X[q[0]][0]] * (bs - len(q)), wd)).to(a.dev), logits=True).float().log_softmax(-1)[:len(q)].cpu()
            for j, i in enumerate(q):
                g = [int(c) for c, p in zip(y[j].argmax(-1).tolist(), [-1, *y[j].argmax(-1).tolist()[:-1]]) if c and c != p]; f = to_trad("".join(C[c] for c in g)); b = X[i][2]; n[0] += 1
                if not b or not f or any(c not in ix for c in b):
                    continue
                m = merge(f, b) if ns(b) != ns(f) else f; ll = [-float(F.ctc_loss(y[j][:, None], torch.tensor([t]), torch.tensor([y.shape[1]]), torch.tensor([len(t)]))) * len(t) for t in (g, [ix[c] for c in m])]
                if any(c not in ix for c in m) or ns(b) != ns(f) and ll[1] - ll[0] < -3 * lv.distance(ns(b), ns(f)):
                    n[1] += 1; continue
                h = ns(m) != ns(X[i][1]); n[2] += h; L.append((X[i][0], m, h, X[i][3], X[i][1]))
    L = [x for x in L if x[2]] + random.Random(0).sample([x for x in L if not x[2]], min(sum(x[2] for x in L), sum(not x[2] for x in L)))
    pack([(x, m) for x, m, *_ in L], a.out, hard=np.array([int(x[2]) for x in L]), ds=np.array([x[3] for x in L]), old=np.array([x[4] for x in L]), dn=np.zeros(len(L), np.float32), greedy=np.array([x[4] for x in L])); print(a.out, "候選", n[0], "兩個讀者不一致、丟掉", n[1], "和原模型不同（有新資訊）", n[2], "存", len(L)); print([(x[4], x[1]) for x in L if x[2]][:80])


def train(a):
    """每次更新 = 合成 × 2、褪色真實 × 1、真實原樣 × 2、有標準答案的真實行 × 2（一批原模型讀錯的、一批讀對的；recpub33.py）的梯度一起算（分開更新會互相拉扯：第一次試跑學習率 6e-5、輪流更新 → 有把握的真實行 14% 被改掉）。
    總損失 = 平均 CTC(合成) ＋ CTC(褪色真實) ＋ 平均 CTC(有標準答案) ＋ β · 平均 KL(原模型 ‖ 現在的模型)（真實原樣，每一格）"""
    import torch
    import torch.nn.functional as F
    from onnxnet import OnnxNet
    torch.set_num_threads(a.threads); torch.manual_seed(0); py, rng = random.Random(0), np.random.default_rng(0); dev = a.dev
    net = OnnxNet(ONNX); old = OnnxNet(ONNX).to(dev).eval()
    if a.b:                                                # 接著另一次微調的權重練（KL 綁住的還是原模型）
        W = torch.load(a.b, weights_only=True)
        with torch.no_grad():
            for k, p in net.P.items():
                p.copy_(W[k])
    net = net.to(dev)
    for p in old.parameters():
        p.requires_grad_(False)
    C = chars(); ix = {c: i for i, c in enumerate(C)}; S, R = Set(a.syn.split(",")), Set(a.real.split(",")); U = Set(a.pub.split(",")) if a.pub else None
    if U:                                                  # 標籤和影像對得上才用（flt）：公開資料每改一個字 Δ ≥ −6（抽看：再低多半是標註自己打錯），自己標的整行 ≥ −20；原模型在這張裁圖上已經讀對的歸「對」
        from rapidfuzz.distance import Levenshtein as lv
        Z = [np.load(f) for f in a.pub.split(",")]; dn, gr = np.concatenate([z["dn"] for z in Z]), [t for z in Z for t in z["greedy"].tolist()]; ns = lambda t: t.replace(" ", "")                                                                       # noqa: E731
        good = [ns(t) == ns(g) for t, g in zip(U.t, gr)]; fit = [d >= (-6 * lv.distance(ns(t), ns(g)) if s_ in ("cord", "funsd", "sroie", "wildreceipt") else -20) for d, t, g, s_ in zip(dn, U.t, gr, [x for z in Z for x in z["ds"].tolist()])]
    wd = [p for p in net.parameters() if p.dim() > 1]; nd = [p for p in net.parameters() if p.dim() <= 1]; opt = torch.optim.AdamW([{"params": wd, "weight_decay": 0.01}, {"params": nd, "weight_decay": 0}], lr=a.lr)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0 = time.time(); acc = {"syn": [], "deg": [], "real": [], "錯": [], "對": [], "自": []}; hit = {k: [] for k in acc}
    BW, BN = (160, 320, 480, 704, 960), [max(2, round(a.bs * 320 / w)) for w in (160, 320, 480, 704, 960)]      # 固定 5 種形狀：每種新形狀都要重新編譯運算核心（慢、又佔記憶體）
    slot = lambda x: next(k for k, w in enumerate(BW) if x.shape[1] <= w)                                        # noqa: E731
    hs, hr = set(py.sample(range(len(S)), 160)), set(py.sample(range(len(R)), 240))                              # 檢查用的行：不訓練

    def sort(D, skip):                                     # 每一行依寬度放進 5 格
        B = [[] for _ in BW]
        for i in range(len(D)):
            if i not in skip:
                B[slot(D[i][0])].append(i)
        return B
    G = {id(S): sort(S, hs), id(R): sort(R, hr)}
    if U:
        O = Set(a.own.split(",")) if a.own else None        # 自己的單據（國內發票）裡讀錯的行：每步多一批，三成的機會再弄褪色一點
        if O:
            od = np.concatenate([np.load(f)["dn"] for f in a.own.split(",")]); G["自"] = sort(O, {i for i in range(len(O)) if od[i] < -20})
        hu = set(py.sample([i for i in range(len(U)) if not good[i] and fit[i]], 200)); G["錯"] = sort(U, {i for i in range(len(U)) if good[i] or not fit[i]} | hu); G["對"] = sort(U, {i for i in range(len(U)) if not good[i]}); ux = [U[i] for i in sorted(hu)]
    print("合成", len(S), "真實", len(R), "有答案", {k: sum(map(len, B)) for k, B in G.items() if isinstance(k, str)}, "各寬度的行數", {w: (len(G[id(S)][k]), len(G[id(R)][k]), BN[k]) for k, w in enumerate(BW)}, flush=True)

    def grab(D, key=None):
        B = G[key or id(D)]; k = py.choices(range(len(BW)), [len(b) for b in B])[0]; return [D[i] for i in py.choices(B[k], k=BN[k])], BW[k]

    def spell(P, I):                                       # 一行每格的最大機率與字 → [[字, 機率]…]
        s, last = [], 0
        for p, i in zip(P, I):
            if i and i != last:
                s.append([int(i), float(p)])
            elif i:
                s[-1][1] = max(s[-1][1], float(p))
            last = i
        return s

    def read(m, X):
        o = [None] * len(X)
        for k, W in enumerate(BW):
            J = [i for i in range(len(X)) if slot(X[i]) == k]
            for z in range(0, len(J), BN[k]):
                q = J[z:z + BN[k]]
                with torch.no_grad():
                    P, I = (v.cpu().numpy() for v in m(torch.from_numpy(batch([X[i] for i in q] + [X[q[0]]] * (BN[k] - len(q)), W)).to(dev)).max(-1))
                for i, p_, i_ in zip(q, P, I):
                    o[i] = spell(p_, i_)
        return o
    txt = lambda s: "".join(C[i] for i, _ in s).replace(" ", "")                                                  # noqa: E731
    hx = [S[i] for i in sorted(hs)]; rx = [R[i][0] for i in sorted(hr)]; tr = read(old, rx); keep = [i for i, t in enumerate(tr) if t and min(v for _, v in t) >= 0.8]; g2, p2 = np.random.default_rng(9), random.Random(9); dx = [degrade(rx[i], g2, p2) for i in keep]

    from rapidfuzz.distance import Levenshtein as ed

    def note(d):                                           # 訓練曲線：一行一個 json（curves33.py 畫圖）
        with open(out / "curve.jsonl", "a", encoding="utf-8") as fo:
            fo.write(json.dumps(d, ensure_ascii=False) + "\n")

    def check(m, st=0):
        a_, b_, c_ = read(m, [x for x, _ in hx]), read(m, dx), read(m, [rx[i] for i in keep])
        Q = {"合成": [(txt(p), t.replace(" ", "")) for p, (_, t) in zip(a_, hx)], "褪色真實": [(txt(p), txt(tr[i])) for p, i in zip(b_, keep)], "真實原樣不變": [(txt(p), txt(tr[i])) for p, i in zip(c_, keep)]}
        if U:
            Q["有答案、原本讀錯"] = [(txt(p), t.replace(" ", "")) for p, (_, t) in zip(read(m, [x for x, _ in ux]), ux)]
        A = {k: round(float(np.mean([p == t for p, t in q])), 4) for k, q in Q.items()}      # 整行一字不差的比例；char = 1 − 編輯距離 ÷ 總字數
        note({"split": "check", "step": st, "acc_line": A, "acc_char": {k: round(1 - sum(ed.distance(p, t) for p, t in q) / max(1, sum(len(t) for _, t in q)), 4) for k, q in Q.items()}})
        return "｜".join(f"{k} {v:.3f}" for k, v in A.items())
    print("原模型：", check(old), f"（合成 {len(hx)}、真實有把握的 {len(keep)} 行）{time.time() - t0:.0f}s", flush=True)
    for st in range(1, a.steps + 1):
        lr = a.lr * min(1, st / 40) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * st / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for kind in ("syn", "deg", "real", "syn", "real", *(("錯", "對") if U else ()), *(("自",) if a.own else ())):
            Q, W = grab(O, kind) if kind == "自" else grab(U, kind) if kind in "錯對" else grab(S if kind == "syn" else R)
            if kind in ("deg", "real"):
                with torch.no_grad():
                    T = old(torch.from_numpy(batch([x for x, _ in Q], W)).to(dev), logits=True).float().log_softmax(-1)
            if kind == "real":
                y = net(torch.from_numpy(batch([x for x, _ in Q], W)).to(dev), logits=True).float().log_softmax(-1); loss = (T.exp() * (T - y)).sum(-1).mean(); w = a.beta / 2
            else:
                if kind == "deg":                          # 標籤 = 原模型在清楚版上的讀法（每個字都 ≥ 0.8 才用）
                    P, I = (v.cpu().numpy() for v in T.max(-1)); q = [spell(np.exp(P[k]), I[k]) for k in range(len(Q))]; K = [(degrade(x, rng, py), [i for i, _ in t]) for (x, _), t in zip(Q, q) if t and min(v for _, v in t) >= 0.8]
                    if len(K) < 2:
                        continue
                    K = (K * len(Q))[:len(Q)]              # 份數固定（不夠的重複）
                else:
                    K = [(degrade(x, rng, py) if kind == "自" and py.random() < 0.3 else x, [ix[c] for c in t]) for x, t in Q]
                y = net(torch.from_numpy(batch([x for x, _ in K], W)).to(dev), logits=True).float(); lp = y.log_softmax(-1).cpu().transpose(0, 1); tl = torch.tensor([len(t) for _, t in K]); il = torch.full((len(K),), lp.shape[0])
                loss = F.ctc_loss(lp, torch.tensor([i for _, t in K for i in t]), il, tl, zero_infinity=True); w = 1.0 if kind == "deg" else 0.5
                g = lp.detach().argmax(-1).transpose(0, 1).tolist(); hit[kind] += [[c for c, q in zip(z, [-1, *z[:-1]]) if c and c != q] == t for z, (_, t) in zip(g, K)]      # 這一批整行讀對幾行
            (loss * w).backward(); acc[kind].append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=False); opt.step()
        if dev == "xpu" and st % 10 == 0:
            torch.xpu.empty_cache()
        if st % 25 == 0 or st in (1, 2, 4, 8):
            note({"split": "train", "step": st, "sec": round(time.time() - t0), "lr": lr, "loss": {k: round(float(np.mean(v[-50:])), 4) for k, v in acc.items() if v}, "acc_line": {k: round(float(np.mean(v[-400:])), 4) for k, v in hit.items() if v}})
            print(f"{st}/{a.steps} {time.time() - t0:.0f}s " + " ".join(f"{k} {np.mean(v[-50:]):.4f}" for k, v in acc.items() if v), flush=True)
        stop = Path(a.out, "STOP").exists()
        if st % 50 == 0 or st == a.steps or stop:
            print(f"   第 {st} 步：", check(net, st), flush=True); torch.save({k: p.detach().cpu() for k, p in net.P.items()}, out / "last.pt")
            if stop:
                break
    print("完成", f"{time.time() - t0:.0f}s", flush=True)


def soup(a):
    import torch
    from onnxnet import OnnxNet
    n = OnnxNet(a.a or ONNX); B = torch.load(a.b, weights_only=True)
    with torch.no_grad():
        for k, p in n.P.items():
            p.mul_(1 - a.w).add_(B[k] * a.w)
    n.save(a.out); print(a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--out"); ap.add_argument("--n", type=int, default=8000); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--corpus"); ap.add_argument("--pages"); ap.add_argument("--max", type=int, default=12000)
    ap.add_argument("--syn"); ap.add_argument("--pub", default=""); ap.add_argument("--own", default=""); ap.add_argument("--real"); ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--beta", type=float, default=3.0); ap.add_argument("--dev", default="xpu"); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--a", default=""); ap.add_argument("--b"); ap.add_argument("--w", type=float, default=0.5)
    a = ap.parse_args(); {"syn": syn, "real": real, "flt": flt, "pl": pl, "train": train, "soup": soup}[a.cmd](a)
