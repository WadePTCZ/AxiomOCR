"""Phase 33（300）：下一版的配對流程。讀字完成的工作夾 → 每個純編碼器各自的機率（4 個視角）→ 平均（切分機率先平均、段落固定後再平均角色／前一段／連結）→ 驗證器 → 配對與可靠度 q。
執行時沒有 VLM、沒有語言模型。
python -I pair34.py --work <sys34.sh 的工作夾> --ds tw|intl --models L2,E210d --verifier <verify34.py fit 的模型> [--dev cpu|xpu|cuda] [--threads 6]
輸出：<工作夾>/pairs34.json（或 --out 的檔名；{頁 id: [{key, value, kb, vb, page, p, q}]}）；中間檔 z_<模型>.pt、raw_<模型>.pt、one_<模型>.pt、raw_mix_<模型…>.pt、pc_mix_<模型…>.pt
whole：整行只有一個用空格當千分位的數字（196 900.00、5 197.83 CZK）→ 數字中間不切（平均與單一模型都是；訓練標籤裡這種行 98% 是一個數字）。沒有小數也沒有幣別的「6 157」分不清是不是兩格，由模型決定
mix ：python -I pair34.py --mix L2,E210d --z <L2 的特徵.pt>,<E210d 的特徵.pt> --out <前綴>          只做平均（開發資料用）→ <前綴>.pt、<前綴>_pc.pt"""
import argparse
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "webapp")]
_a, sys.argv = sys.argv, sys.argv[:1]
import torch                                              # noqa: E402
import kvllm33 as K                                       # noqa: E402
from enc33 import heads                                   # noqa: E402


CUR = r"(?:Kč|CZK|zł|PLN|kr\.?|SEK|NOK|DKK|€|EUR|Ft|HUF|руб\.?|₽|лв\.?|BGN|lei|RON|USD|US\$|\$|£|GBP|CHF)"
WHOLE = [re.compile(rf"[^\w]*(?:{CUR} ?)?[-+]?(\d{{1,3}}(?: \d{{3}})+[.,]\d{{1,2}}|\d{{1,3}}(?: \d{{3}}){{2,}})\s*(?:{CUR})?[^\w]*"), re.compile(rf"[^\w]*(\d{{1,3}}(?: \d{{3}})+) ?{CUR}[^\w]*"), re.compile(rf"[^\w]*{CUR} ?(\d{{1,3}}(?: \d{{3}})+)[^\w]*")]


def whole(r, cut):
    """切分機率：整行只有一個帶千分位空格的數字 → 數字中間的位置改成 0"""
    N = {l: m.span(1) for l, q in enumerate(r["lines"]) for w in WHOLE for m in [w.fullmatch(q["text"])] if m}
    return {(l, c): 0.0 if l in N and N[l][0] < c < N[l][1] else p for (l, c), p in cut.items()} if N else cut


def union(A):
    """各模型看到的段不一樣（字太多的頁：詞表不同 → 截斷的位置不同）→ 取聯集，每一格只平均看得到它的模型"""
    end = {}
    for _, o in A:
        for l, a, b in o["segs"]: end[l, a] = max(end.get((l, a), 0), b)
    S = sorted(end); at = {k: i for i, k in enumerate(S)}; n = len(S); out = {"segs": [[l, a, end[l, a]] for l, a in S]}
    for q in A[0][1]:
        if q == "segs": continue
        x = torch.zeros(n, n + 1 if q in ("prev", "link") else A[0][1][q].size(1)); t = x.clone()
        for w, o in A:
            i = torch.tensor([at[l, a] for l, a, _ in o["segs"]]); j = torch.cat([i, torch.tensor([n])]) if q in ("prev", "link") else torch.arange(x.size(1)); x[i[:, None], j[None]] += w * o[q].float(); t[i[:, None], j[None]] += w
        x = x / t.clamp(min=1e-9); out[q] = (x / x.sum(1, keepdim=True).clamp(min=1e-9)).half()
    return out


@torch.no_grad()
def mix(models, files):
    """→ ({頁: 平均後的機率}, {頁: {(行, 字): 平均切分機率}})；和 enc33.fuse 相同（權重相同），多回傳切分機率"""
    M = []
    for m, f in zip(models, files):
        d = defaultdict(list)
        for x in torch.load(f, weights_only=False):
            d[x["k"]].append((x["r"], x["e"], x["z"].float()))
        M.append((heads(m), d))
    out, PC = {}, {}
    for k in M[0][1]:
        P, see = [], [set(d[k][0][1]["tl"]) for _, d in M]
        for H, d in M:
            e = d[k][0][1]; pc = torch.stack([torch.sigmoid(H.cut_logits(z)) for _, _, z in d[k]]).mean(0).tolist(); P.append(dict(reversed([((l, c), p) for l, c, p, f in zip(e["tl"], e["ta"], pc, e["first"]) if not f])))
        cut = {q: sum(p[q] for p in V) / len(V) for q in set().union(*P) for V in [[p for p, s in zip(P, see) if q[0] in s]] if all(q in p for p in V)}; cut = PC[k] = whole(M[0][1][k][0][0], cut); A = []
        for H, d in M:
            for r, e, z in d[k]:
                A.append((1 / len(M) / len(d[k]), K.infer(H, r, e, z, pc=[cut.get(q, 0.0) if q != p else 0.0 for p, q in zip([None, *zip(e["tl"], e["ta"])], zip(e["tl"], e["ta"]))])))
        out[k] = {"segs": A[0][1]["segs"], **{q: sum(w * a[q] for w, a in A).half() for q in A[0][1] if q != "segs"}} if len({len(a["segs"]) for _, a in A}) == 1 else union(A)
    return out, PC


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work"); ap.add_argument("--ds"); ap.add_argument("--models"); ap.add_argument("--verifier"); ap.add_argument("--dev", default="cpu"); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--mix"); ap.add_argument("--z"); ap.add_argument("--out"); ap.add_argument("--more", help="沒選上的候選另外存一個檔（verify34.py）"); ap.add_argument("--judge", help="E5：決策模型的題目另外存一個資料夾（judge34.py）")
    a = ap.parse_args(_a[1:]); sys.stdout.reconfigure(encoding="utf-8")
    if a.mix:
        o, pc = mix(a.mix.split(","), a.z.split(",")); torch.save(o, a.out + ".pt"); torch.save(pc, a.out + "_pc.pt"); print("平均", a.mix, len(o), "頁"); return
    w, ms, run = Path(a.work), a.models.split(","), lambda *x: subprocess.run([sys.executable, "-I", *map(str, x)], check=True, cwd=HERE)
    for m in ms:
        if not (w / f"z_{m}.pt").exists():
            run("enc39.py" if a.dev == "cuda" else "enc34.py", "predict", "--run", m, "--data", w / "pages_f.jsonl", "--out", w / f"raw_{m}.pt", "--z", w / f"z_{m}.pt", "--views", 4, "--dev", a.dev, "--threads", a.threads)
    n = "mix_" + "_".join(ms); o, pc = mix(ms, [w / f"z_{m}.pt" for m in ms]); torch.save(o, w / f"raw_{n}.pt"); torch.save(pc, w / f"pc_{n}.pt")
    if len(ms) > 1: [torch.save(mix([m], [w / f"z_{m}.pt"])[0], w / f"one_{m}.pt") for m in ms]          # 各模型自己的解碼（投票用）
    run("verify34.py", "apply", "--model", a.verifier, "--work", w, "--ds", a.ds, "--pc", w / f"pc_{n}.pt", "--src", f"mix={w / f'raw_{n}.pt'}", *[x for m in ms if len(ms) > 1 for x in ("--src", f"{m}={w / f'one_{m}.pt'}")], "--out", w / a.out if a.out else w / "pairs34.json", *(["--more", w / a.more] if a.more else []), *(["--judge", w / a.judge] if a.judge else []))


if __name__ == "__main__":
    main()
