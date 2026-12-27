"""Phase 33（317）：外文重音修正的第二步，接在 page33.py fix 之後（lexfix33.lang_fix 的規則不動，這裡只補它漏掉的）。
讀到的詞 w、去掉重音後相同的常用寫法 v（這一頁語言的詞頻表 lang33）。貝氏：ln P(v | 影像) − ln P(w | 影像) ≈ Δ ＋ ln(v 的詞頻 ÷ w 的詞頻)
  Δ = ln P_ctc(換過的整行) − ln P_ctc(原來的)（讀者 A、有的話加讀者 O，取平均）；w 不在詞頻表 → 當作 1e-8
  條件：v 的重音比 w 多（只補不拿掉；w 不是任何常用詞的時候，也可以換成同樣數目的重音，這時總分要 ≥ 0：ODBÉRATEL → ODBĚRATEL）、Δ ≥ −6.6、Δ ＋ ln(詞頻比) ≥ −3。讀字測試的 52 頁（真文字 = PDF 的文字層）：符合的 23 個全對；V1＋V2 國外 2 個（都對）
  整個大寫、整頁的大寫字都沒有重音 → 紙上多半本來就不印 → 不補（土耳其文的 İ 例外）；法、西、葡、義文的大寫字母常常不印重音（Electricité、PLANEACION）→ 大寫字母不補
土耳其文的大小寫：i ↔ İ、ı ↔ I（lexfix33 用英文的大小寫，İSTİSNA 會漏掉）
python -I accent34.py --pages <pages_f.jsonl> --ctc <夾> [--open <OpenOCRv2 的機率夾>] --out <jsonl> [--th 0]"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "webapp")]
_a, sys.argv = sys.argv, sys.argv[:1]
import lang33 as la                                       # noqa: E402
import lexfix33 as lf                                     # noqa: E402
from vote33 import scorer                                 # noqa: E402

TH, LOW, ROM = -3.0, -6.6, ("fr", "es", "pt", "it", "ca")
low = lambda w, g: (w.replace("İ", "i").replace("I", "ı") if g == "tr" else w).lower()                                                 # noqa: E731
up = lambda w, g: (w.replace("i", "İ").replace("ı", "I") if g == "tr" else w).upper()                                                 # noqa: E731
like = lambda w, v, g: up(v, g) if w.isupper() else up(v[0], g) + v[1:] if w[0].isupper() else v                                      # noqa: E731
marks = lambda w: sum(a != b for a, b in zip(w, la.bare(w)))                                                                          # noqa: E731


def page(L, C, O=None, th=TH, log=None):
    """L = 行、C = 讀者 A 每一行的（字表, 機率）、O = 讀者 O 的（可以沒有）→ 改過的行"""
    S = la.languages([l["text"] for l in L])
    if not S or S[0][2] < 6 or S[0][0] < -6.6 or S[0][1] == "en" or len(C) != len(L):
        return L
    g, out = S[0][1], []; D = la.data()[g]; W = [w for l in L for w in re.findall(r"[^\W\d_]{3,}", l["text"])]; cap = any(w.isupper() and marks(w) for w in W)
    for i, l in enumerate(L):
        t = l["text"]
        for m in reversed(list(re.finditer(r"[^\W\d_]{3,}", t))) if not l.get("src") and len(C[i][1]) else ():
            w = m[0]; z = low(w, g); o = D.get(la.bare(z)) or []; f = dict(o)
            if not o or w.isupper() and (len(w) < 5 or not cap and g != "tr"):      # 三、四個大寫字母多半是縮寫
                continue
            n = marks(like(w, z, g)); V = [(v, p) for v, p in o if (marks(like(w, v, g)) > n or z not in f and marks(like(w, v, g)) == n > 0 and v != z) and p > f.get(z, 0) and not (g in ROM and any(a.isupper() and a != b for a, b in zip(like(w, v, g), w)))]; R = [r for q in (C, O) if q and i < len(q) and len(q[i][1]) and (r := scorer(*q[i])) and r(t) > -3 * len(t)]      # 平均每個字的 ln P 太低 = 這一行的機率對不上（行重排過）→ 不用
            if not V or not R:
                continue
            d, v, p = max((sum(max(r(t[:m.start()] + like(w, v, g) + t[m.end():]) - r(t), -30) for r in R) / len(R), v, p) for v, p in V); s = d + math.log(p / max(f.get(z, 0), 1e-8))
            if log is not None:
                log.append((round(d, 1), round(s, 1), w, like(w, v, g), t, g))
            if d >= LOW and s >= (th if marks(like(w, v, g)) > n else max(th, 0)):      # 換重音的要更有把握
                t = t[:m.start()] + like(w, v, g) + t[m.end():]
        out.append(l if t == l["text"] else dict(l, text=t))
    return out


def main():
    ap = argparse.ArgumentParser(); [ap.add_argument(f"--{x}") for x in ("pages", "ctc", "open", "out")]; ap.add_argument("--th", type=float, default=TH); a = ap.parse_args(_a[1:]); sys.stdout.reconfigure(encoding="utf-8")
    R, n, X = [json.loads(l) for l in open(a.pages, encoding="utf-8")], 0, []
    for r in R:
        o = Path(a.open or "") / (r["id"].replace("#", "_") + ".npz"); L = page(r["lines"], lf.load_probs(a.ctc, r["id"]), lf.load_probs(a.open, r["id"]) if a.open and o.exists() else None, a.th, X); n += sum(x["text"] != y["text"] for x, y in zip(L, r["lines"])); r["lines"] = L
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R), encoding="utf-8"); print("重音", len(R), "頁、改了", n, "行"); return X


if __name__ == "__main__":
    main()
