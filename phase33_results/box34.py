"""Phase 33（306）：勾選方塊。辨識模型會讀出空的「□」，但塗黑的「■」、打勾的方塊常常漏掉（或整個不在框裡）→ 分不出選了哪一個。這裡直接看影像：
① 找方塊：二值化之後、邊長約 0.45–1.25 個字高、接近正方形的輪廓；實心 → 勾；四邊都有線、中間空的 → 空；四邊都有線、中間有筆畫 → 勾
② 對到文字行：在行首左邊、或在行裡面 → 補上或改成「□」「☑」（訓練資料裡最常見的兩種寫法）；上下疊在一起、被讀成一行的兩個選項（性別 ■男 □女）→ 依方塊的位置各補各的
字在影像上的位置：讀字時存的 CTC 機率（第幾格 → 第幾像素）。不用任何模型。
python -I box34.py --pages <pages_f.jsonl> --ctc <ctc 夾> --out <新的 jsonl>        （--show <夾>：把找到的方塊畫出來）"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]
import cv2                                                 # noqa: E402
import numpy as np                                         # noqa: E402
from lexfix33 import load_probs                           # noqa: E402
from post33 import xs_of                                   # noqa: E402

GLY, LOOK = "□■☐☑☒▢◻◼✓✔√", "口日曰回田目囗國国園圓四品"      # 本來就是方塊的符號；長得像方塊的字（那個位置讀出這些字 → 不是方塊）
BUL = GLY + "●○◎◆◇▲△▼★☆※•·▪▶►❖*＊"                     # 標籤前面的項目符號：不是標籤的一部分（PROTOCOL10 的約定）
S = 2                                                     # 影像放大倍率（150 dpi 的方塊只有 12 像素左右）


def squares(g, h):
    """灰階圖（已放大 S 倍）、字高 h（放大後）→ [(x0, y0, x1, y1, 0 空、1 裡面有筆畫、2 實心)]"""
    b = cv2.adaptiveThreshold(cv2.GaussianBlur(g, (3, 3), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 2 * int(1.5 * h) + 1, 12); b |= ((g < 90) * 255).astype(np.uint8)      # 第二項：大塊實心的中間
    C, H = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); out = []
    for c, q in zip(C, H[0] if H is not None else []):
        x, y, w, t = cv2.boundingRect(c)
        if q[3] >= 0 or not (0.45 * h <= w <= 1.25 * h and 0.45 * h <= t <= 1.25 * h and 0.78 <= w / t <= 1.28) or cv2.contourArea(c) < 0.84 * w * t:
            continue
        p = b[y:y + t, x:x + w] > 0; m = max(1, round(0.14 * min(w, t))); edge = min(p[:2 * m].max(0).mean(), p[-2 * m:].max(0).mean(), p[:, :2 * m].max(1).mean(), p[:, -2 * m:].max(1).mean()); k = 2 * m; i = p[k:-k, k:-k]; f = i.mean() if i.size else 1.0
        if edge >= 0.95 or edge >= 0.9 and not 0.12 < f < 0.9:       # 粗體字的筆畫塊：面積比多半 < 0.75、四邊不完整
            out.append((x, y, x + w, y + t, 0 if f <= 0.12 else 2 if f >= 0.9 else 1))
    return out


def centers(l, c, M):
    """這一行每個字的中心 x：CTC 貪婪路徑的格子 × 8 像素（辨識時高度縮到 48；太長的行會被壓扁 → 照總格數）→ 對到最後的文字（投票、修字可能換過幾個字）；沒有機率的行用字寬估"""
    from difflib import SequenceMatcher
    t, (x0, y0, x1, y1) = l["text"], l["box"]; xs = xs_of(t, l["box"]); X = [(a + b) / 2 for a, b in zip(xs, xs[1:])]; P, last = [], 0
    for k, j in enumerate(M.argmax(1) if len(M) else ()):
        if j and j != last: P.append((str(c[j - 1]) if len(c) == M.shape[1] - 1 else str(c[j]), x0 + (k + 0.5) * max((y1 - y0) / 6, (x1 - x0) / len(M))))
        last = j
    fit = {b + z: P[a + z][1] for a, b, n in SequenceMatcher(None, "".join(q[0] for q in P), t, autojunk=False).get_matching_blocks() for z in range(n)}
    if len(fit) < 0.6 * len(t.replace(" ", "")): return X
    k = sorted(fit); return [fit[i] if i in fit else float(np.interp(i, k, [fit[j] for j in k])) for i in range(len(t))]


def page(r, probs):
    """→ (新的行, 補了幾個)"""
    im = cv2.imdecode(np.fromfile(r["image"], np.uint8), cv2.IMREAD_GRAYSCALE); L = r["lines"]
    if im is None or len(L) < 3:
        return L, 0, []
    sc = r["W"] / im.shape[1]; g = cv2.resize(im, None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC); hs = sorted(l["box"][3] - l["box"][1] for l in L); h = hs[len(hs) // 2]
    Q = [([v * sc / S for v in q[:4]], q[4]) for q in squares(g, h * S / sc)]; out, n, used = [], 0, set(); z = [(b[2] - b[0] + b[3] - b[1]) / 2 for b, _ in Q]
    k = any(c in l["text"] for l in L for c in GLY); Q = [q for q, s in zip(Q, z) if sum(abs(s / u - 1) < 0.12 for u in z) >= (2 if k else 3)]      # 表單的選項：同樣大小的方塊不只一個（商標、項目符號也是方塊）
    if not k and not any(on == 0 for _, on in Q): Q = []   # 整頁一個方塊符號都沒讀到、也沒有空的方塊 → 不是選項
    for li, l in enumerate(L):
        t, (x0, y0, x1, y1) = l["text"], l["box"]; lh = y1 - y0
        A = [k for k, (b, _) in enumerate(Q) if k not in used and y0 - 0.15 * h <= (b[1] + b[3]) / 2 <= y1 + 0.15 * h and x0 - 1.5 * h <= b[0] and b[2] <= x1 + 0.3 * h]
        if not A or not t.strip():
            out.append(l); continue
        left = sorted([k for k in A if Q[k][0][2] <= x0 + 0.35 * h], key=lambda k: Q[k][0][1]); rows = max(len(left), round(lh / (1.3 * h)))
        if left and rows >= 2 and lh > 1.5 * h and len(t) % rows == 0 and not any(c in GLY for c in t):      # 「男女」：上下兩個選項被讀成一行 → 照高度找各自的方塊（行數不變：驗證器的特徵照行號對 CTC 機率）
            c, d, T = len(t) // rows, lh / rows, []
            for j in range(rows):
                k = next((k for k in left if y0 + j * d <= (Q[k][0][1] + Q[k][0][3]) / 2 < y0 + (j + 1) * d), None); T.append(("" if k is None else "□☑"[Q[k][1] > 0]) + t[j * c:(j + 1) * c]); n += k is not None
            out.append({**l, "text": " ".join(T), "box": [min(x0, *(Q[k][0][0] for k in left)), *l["box"][1:]]}); used |= set(left); continue
        X = centers(l, *probs[li]); cen = lambda k: (Q[k][0][0] + Q[k][0][2]) / 2; side = lambda k: (Q[k][0][2] - Q[k][0][0] + Q[k][0][3] - Q[k][0][1]) / 2; G = {}      # noqa: E731
        for d, i, k in sorted((abs(X[i] - cen(k)), i, k) for i, c in enumerate(t) if c in GLY for k in A):      # 已經讀出來的符號 ↔ 最近的方塊
            if d < 0.8 * h and i not in G and k not in G.values(): G[i] = k
        ins = [(i, Q[k][1] > 0, True) for i, k in G.items()]
        for k in A:
            b, on = Q[k]
            if k in G.values(): continue
            i = sum(x < cen(k) for x in X)                 # 行裡面第幾個字的前面
            if i == 0 or b[2] <= x0 + 0.35 * h:            # 行首
                if t[0] not in GLY and t[0] not in LOOK and not any(i == 0 for i, *_ in ins): ins.append((0, on > 0, False)); l = {**l, "box": [min(x0, b[0]), *l["box"][1:]]}; used.add(k)
            elif G and i < len(t) and not any(c in LOOK for c in t[i - 1:i + 1]) and any(abs(side(k) / side(g) - 1) < 0.15 for g in G.values()) and min(abs(X[j] - cen(k)) for j in (i - 1, i)) > 0.45 * h:
                ins.append((i, on > 0, False)); used.add(k)      # 行裡面漏掉的：同一行要有讀出來的方塊、大小一樣，而且那個位置沒有字（粗體字的筆畫塊也像方塊）
        used |= set(G.values())
        for i, on, rep in sorted(ins, key=lambda z: -z[0]):
            c = "□☑"[on]; n += t[i:i + 1] != c if rep else 1; t = t[:i] + c + t[i + rep:]
        out.append({**l, "text": t})
    return out, n, Q


BLANK = re.compile(r"(?=.*年\s*月|.*月\s*日)(中華|民國|西元|公元|自|起|至|訖|止|迄|[年月日時分秒,，、：:/／.\-—_＿~～()（）\s])+")      # 還沒填的日期範本：中華民國 年 月 日


def tidy(k, v):
    """輸出前整理：標籤去掉前面的項目符號、連字號；值去掉前面的「/」「:」（中英對照的欄名後面常有一條斜線）；值裡有方塊符號 → 只留有勾的選項、去掉符號。→ (標籤, 值)；選項都沒勾、還沒填的日期範本、只有貨幣符號（標籤不是「幣別」）→ 值是空字串（不輸出）"""
    if BLANK.fullmatch(v) or re.fullmatch(r"\s*((R|NT|US|HK|S|A|C)?\$|[€£¥￥])\s*", v) and not re.search(r"moeda|moneda|monnaie|valut|devi[sz]|currency|w[äa]hrung|m[ěe]na|waluta|p[ée]nznem|birimi|幣|币|通貨", k.lower()): return k, ""
    if any(c in GLY for c in v):
        z = re.split(f"([{GLY}])", v); v = " ".join(x for x in [z[0].strip(), *(s.strip(" 　、,/") for g, s in zip(z[1::2], z[2::2]) if g not in "□☐▢◻")] if x)
    return k.lstrip(BUL + " 　-–—") or k, re.sub(r"^[/|:：;,、\s]+(?=\w)", "", v)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pages", required=True); ap.add_argument("--ctc", required=True); ap.add_argument("--out", required=True); ap.add_argument("--show"); a = ap.parse_args(_a[1:]); N = P = 0
    with open(a.out + ".tmp", "w", encoding="utf-8") as f:
        for r in map(json.loads, open(a.pages, encoding="utf-8")):
            L, n, Q = page(r, load_probs(a.ctc, r["id"])); N += n; P += n > 0
            if a.show and Q:
                from PIL import Image, ImageDraw
                im = Image.open(r["image"]).convert("RGB"); s = im.width / r["W"]; D = ImageDraw.Draw(im); [D.rectangle([v * s for v in b], outline="#e02020" if on else "#1f6fe0", width=2) for b, on in Q]; Path(a.show).mkdir(parents=True, exist_ok=True); im.save(Path(a.show) / f"{r['id']}.png")
            if n: print(r["id"], n, "｜", " ／ ".join(l["text"][:40] for l in L if re.search(f"[{GLY}]", l["text"]))[:400])
            f.write(json.dumps({**r, "lines": L}, ensure_ascii=False) + "\n")
    Path(a.out + ".tmp").replace(a.out); print(f"{a.out}：{P} 頁補了 {N} 個方塊")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
