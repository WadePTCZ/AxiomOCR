"""Phase 33（199）：讀字修正 —— 常見標籤錯一兩個字時，用標籤字典 ＋ 辨識器自己的 CTC 機率改回來（不用 VLM）。
問題：國內 val 沒讀對的配對多半是印刷標籤錯一個字（發票金額 → 登票金額、總計 → 總言計、找零 → 找本、單價 → 單佰）。
已部署的 key_fuzzy 只處理行首、同長度、59 個詞；這裡：任何位置、可以多一個 / 少一個字、詞典來自訓練資料的標籤。
作法：對每一行 X（重新辨識得到每一格的字元機率 P[t, c]，簡繁合併）：
  1. 詞典裡的詞 w（≥ 2 個中文字）與行裡的一段 t[i:j] 的編輯距離 d ≤ D(|w|)（2–3 字：1；4–7 字：1；≥ 8 字：2），而且 w 沒有出現在這一行、t[i:j] 不是詞典裡的另一個詞；
  2. 換掉以後整行的 CTC 對數機率差 Δ = ln P(t[:i] ＋ w ＋ t[j:] | X) − ln P(t | X)（P = 所有對齊路徑的機率和，前向演算法）；
  3. Δ ≥ −τ(|w|) 才換。詞越長、錯的比例越小，先驗越強：τ = τ0 · (|w| − d)。τ0 只在第一、二批（訓練資料）上訂。
python -I lexfix33.py probs --data <aligned.jsonl> --out <dir>                 每頁的每一行重新辨識，存 CTC 機率（CPU）
python -I lexfix33.py tune  --probs <dir> --gt b1=…,b2=… [--gt-val b3=…]       掃 τ0，看「一字不差」的讀字率與改錯的行數"""
import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(PROJ / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np                                        # noqa: E402
from rapidfuzz.distance import Levenshtein                 # noqa: E402

CJKF = Path(os.environ.get("P33", "D:/p33")) / "tw/cjk_words.json"                  # lexicon() 的結果；有這個檔就不需要訓練資料
SEPF = Path(os.environ.get("P33", "D:/p33")) / "tw/seps.json"; SEPT = tuple(json.loads(SEPF.read_text())) if SEPF.exists() else (-6.0, -1.5, math.inf)      # seps 的門檻 [習慣用逗號的語言, 其他, 自己的證據強過多少就不跟著整份改]：跟著讀字模型校準，模型資料夾有寫就用它的（Phase 41）
GT = {"b1": "phase21_results/commons_test/gt.json", "b2": "phase22_results/commons_test2/gt.json", "b3": "phase23_results/unseen/commons3/gt.json"}
TOPK = 24


def cjk(c):
    return "㐀" <= c <= "鿿"


def lexicon():
    """詞典：訓練資料（第一、二批）GT 的標籤 ＋ 合成單據的標籤 ＋ 已部署的 CANON ＋ types33 的單據類型詞彙（訓練頁逐份留一 90.59 → 90.73）；只取 ≥ 2 個字、全是中文的詞（標籤裡的英文 / 標點切開）。"""
    if CJKF.exists():
        return json.loads(CJKF.read_text(encoding="utf-8"))
    import re
    from collections import Counter
    from key_fuzzy import CANON
    from metric33 import nv
    from types33 import words
    gt, syn = Counter(), Counter()
    for b in ("b1", "b2"):
        for d in json.loads((PROJ / GT[b]).read_text(encoding="utf-8"))["docs"].values():
            for p in d["pairs"]:
                gt.update(re.findall(r"[㐀-鿿]{2,}", nv(p["key"])))
    f = Path("D:/p33/extra/synth_tw/train.jsonl")
    if f.exists():
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            for s in r["spans"]:
                if s[3] == 2:
                    syn.update(re.findall(r"[㐀-鿿]{2,}", nv(r["lines"][s[0]]["text"][s[1]:s[2]])))
    keep = set(gt) | set(CANON) | {w for t in words() for w in re.findall(r"[㐀-鿿]{2,}", nv(t))}
    # 合成資料故意加了 OCR 錯字 → 只留常見的、而且不是某個更常見的詞錯一個字的
    for w, n in syn.items():
        if n >= 8 and not any(m >= 5 * n and abs(len(v) - len(w)) <= 1 and Levenshtein.distance(v, w, score_cutoff=1) <= 1 for v, m in syn.items() if v != w):
            keep.add(w)
    keep |= {w.replace(a, b) for w in keep for a, b in ("台臺", "臺台") if a in w}      # 新台幣 / 新臺幣：兩種都有人印 → 都算對，不互改
    return sorted(keep, key=lambda w: (-len(w), w))


def logp(P, ids):
    """CTC 前向：ln P(標籤序列 | X)。P = [T, 1 + K]（第 0 欄 = 空白），ids = 每個字在 P 的欄位。"""
    T, n = P.shape[0], len(ids)
    ext = [0]
    for i in ids:
        ext += [i, 0]
    S = len(ext)
    E = np.log(np.maximum(P[:, ext], 1e-12))
    a = np.full(S, -np.inf); a[0] = E[0, 0]
    if S > 1:
        a[1] = E[0, 1]
    skip = np.array([s >= 2 and ext[s] != 0 and ext[s] != ext[s - 2] for s in range(S)])
    for t in range(1, T):
        b = np.logaddexp(a, np.r_[-np.inf, a[:-1]])
        b = np.where(skip, np.logaddexp(b, np.r_[-np.inf, -np.inf, a[:-2]]), b)
        a = b + E[t]
    return float(np.logaddexp(a[-1], a[-2])) if S > 1 else float(a[-1])


def compact(P, chars, trad):
    """完整的機率 [T, C] → (字表, [T, 1 + K])：每一格留前 TOPK 名、簡繁合併、機率相加。"""
    top = np.unique(np.argpartition(-P, TOPK, axis=1)[:, :TOPK])
    names, col = {}, []
    for j in top:
        j = int(j)
        if j == 0 or j >= len(chars):
            continue
        c = trad(chars[j])
        if c not in names:
            names[c] = len(col); col.append(P[:, j].astype(np.float32).copy())
        else:
            col[names[c]] += P[:, j]
    M = np.stack([P[:, 0].astype(np.float32)] + col, 1)
    return "".join(names) if all(len(c) == 1 for c in names) else list(names), M


def probs(a):
    import os
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    import cv2
    import runner
    runner.torch_before_paddle()
    from runner import Pipeline
    from trad import to_trad
    from rerec33 import page_image
    pipe = Pipeline(); pipe.ensure_engine(lambda m: None); eng = pipe.engine
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    k, n = map(int, a.shard.split("/"))
    for r in R[k::n]:
        f = out / (r["id"].replace("#", "_") + ".npz")
        if f.exists():
            continue
        im = page_image(r)
        cr = []
        for l in r["lines"]:
            x0, y0, x1, y1 = [int(v) for v in l["box"]]
            c = im[max(0, y0 - 2):min(im.shape[0], y1 + 2), max(0, x0 - 2):min(im.shape[1], x1 + 2)]
            cr.append(c if c.size and min(c.shape[:2]) >= 4 else np.full((32, 32, 3), 255, np.uint8))
        d = {}
        for i, o in enumerate(eng.rec_only(cr)):
            names, M = compact(o["probs"], eng.chars, to_trad)
            d[f"c{i}"], d[f"p{i}"] = np.array(list(names)), M.astype(np.float16)
        np.savez_compressed(str(f), **d)
    print("完成", len(R[k::n]), "頁")


def dist_max(n):
    return 1 if n < 8 else 2


def candidates(t, words, wset):
    """→ [(w, i, j, d)]：行裡與詞典的詞差 ≤ D 個字的一段（同一個詞留最小的 d、最短的一段）"""
    out, ts = [], set(t)
    for w in words:
        n, D = len(w), dist_max(len(w))
        if n > len(t) + D or w in t or sum(c in ts for c in w) < n - D:
            continue
        best = None
        for L in range(max(2 if n == 2 else n - D, 1), n + D + 1):
            for i in range(0, len(t) - L + 1):
                s = t[i:i + L]
                if s in wset or not (cjk(s[0]) and cjk(s[-1])):
                    continue
                d = Levenshtein.distance(s, w, score_cutoff=D)
                if d <= D and (best is None or (d, abs(L - n)) < (best[3], abs(best[2] - best[1] - n))):
                    best = (w, i, i + L, d)
        if best and (n > 2 or best[3] == 1 and best[2] - best[1] <= 3):
            out.append(best)
    return out


def fix(t, names, M, words, wset, tau0, raw=None):
    """一行文字 → 修正後的文字；raw = 收集 (Δ, w, 原段, d) 供訂門檻用"""
    ix = {c: k + 1 for k, c in enumerate(names)}
    s = "".join(t.split())
    if len(s) < 2 or not any(cjk(c) for c in s):
        return t
    cand = [x for x in candidates(s, words, wset) if all(c in ix for c in x[0])]
    if not cand or any(c not in ix for c in s):            # 原本的字不在候選裡（行重組過、對不齊）→ 用極小的機率代替，不放棄
        if not cand:
            return t
    M = np.concatenate([M.astype(np.float64), np.full((len(M), 1), 1e-9)], 1)
    ids = lambda x: [ix.get(c, M.shape[1] - 1) for c in x]        # noqa: E731
    base = logp(M, ids(s))
    acc = []
    for w, i, j, d in cand:
        dl = logp(M, ids(s[:i] + w + s[j:])) - base
        if raw is not None:
            raw.append((dl, w, s[i:j], d))
        if dl >= -tau0 * (len(w) - d):
            acc.append((dl + tau0 * (len(w) - d), w, i, j))
    used = []
    for sc, w, i, j in sorted(acc, reverse=True):
        if all(j <= a or i >= b for a, b, _ in used):
            used.append((i, j, w))
    if not used:
        return t
    for i, j, w in sorted(used, reverse=True):             # 換掉的位置對回原文（含空白）
        pos = [k for k, c in enumerate(t) if not c.isspace()]
        t = t[:pos[i]] + w + t[pos[j - 1] + 1:]
    return t


LAT = "A-Za-zÀ-ÖØ-öø-ÿĀ-žȘ-ț"                              # 含波蘭、捷克、匈牙利、土耳其、羅馬尼亞的字母


def bare(t):
    """去掉重音符號"""
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", t.translate(BARE)) if not unicodedata.combining(c))


BARE = str.maketrans("łŁøØđĐı", "lLoOdDi")
BW = {}                                                   # 詞 → 去掉重音的寫法
LATF = Path(os.environ.get("P33", "D:/p33")) / "tw/lat_words.json"


def lat_lexicon():
    """外文：words = 訓練資料的標籤裡、出現在 ≥ 5 份文件的詞（≥ 3 個字母）；known = 任何文字裡、出現在 ≥ 3 份文件的詞（本來就是正常的詞 → 不動）。兩者都加上 types33 的拉丁文詞。"""
    import re
    import types33
    ty = {w.lower() for t in types33.words() for w in re.findall(f"[{LAT}]{{3,}}", t)}
    if LATF.exists():
        x = json.loads(LATF.read_text(encoding="utf-8"))
        return sorted(ty | set(x["words"])), ty | set(x["known"])
    from collections import defaultdict
    K, A = defaultdict(set), defaultdict(set)
    for f in ("D:/p33/aligned/train.jsonl", "D:/p33/extra/kvp10k/aligned/train.jsonl", "D:/p33/extra/sibr/aligned/train.jsonl"):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l); d = f"{r['ds']}|{str(r['doc'])[:14]}"
            for x in r["lines"]:
                for w in re.findall(f"[{LAT}]{{3,}}", x["text"]):
                    A[w.lower()].add(d)
            for q in r["spans"]:
                if q[3] == 2:
                    for w in re.findall(f"[{LAT}]{{3,}}", r["lines"][q[0]]["text"][q[1]:q[2]]):
                        K[w.lower()].add(d)
    words = sorted(w for w, d in K.items() if len(d) >= 5)
    known = sorted(w for w, d in A.items() if len(d) >= 3)
    LATF.write_text(json.dumps({"words": words, "known": known}, ensure_ascii=False), encoding="utf-8")
    return sorted(ty | set(words)), ty | set(known)


def lat_fix(t, names, M, words, known, tau1, raw=None):
    """外文標籤錯一兩個字母（Amcunt → Amount、Te1 → Tel）：不在 known 的詞，換成編輯距離 1（≥ 8 個字母：2）的標籤詞；
    整行的 CTC 對數機率差 Δ ≥ −tau1 · (|w| − d) 才換；大小寫取 CTC 機率最高的寫法。
    不動：超過 8 個詞的長句、只差頭尾一個數字的詞（CASHIER2）、3 個字母而且沒有混進數字的詞（QUS）。"""
    import re
    if len(t.split()) > 8:
        return t
    ix = {c: k + 1 for k, c in enumerate(names)}
    P = None
    for m in reversed(list(re.finditer(f"[{LAT}0-9]{{3,}}", t))):
        q = m.group(); lq = q.lower()
        if lq in known or lq.strip("0123456789") in known or sum(c.isalpha() for c in q) < max(2, 0.6 * len(q)):
            continue
        best = None; lb = bare(lq); na = sum(a != b for a, b in zip(lq, lb))
        for w in words:
            D = 1 if len(w) < 8 else 2
            if abs(len(w) - len(q)) > (D if len(w) > 3 else 0) or len(w) == 3 and q.isalpha() and w.isascii():
                continue
            wb = BW.get(w) or BW.setdefault(w, bare(w)); d = Levenshtein.distance(lb, wb, score_cutoff=D)
            if d > D or d == 0 and (w == lq or sum(a != b for a, b in zip(w, wb)) < na):          # 只差重音 → 只補不拿掉（incluído 不改成 incluido）
                continue
            d = max(1, Levenshtein.distance(lq, w))
            if P is None:
                P = np.concatenate([M.astype(np.float64), np.full((len(M), 1), 1e-9)], 1)
                ids = lambda x: [ix.get(c, P.shape[1] - 1) for c in "".join(x.split())]        # noqa: E731
                base = logp(P, ids(t))
            for v in {w, w.upper(), w.capitalize()}:
                sc = logp(P, ids(t[:m.start()] + v + t[m.end():])) - base
                if len(v) < len(q) and q.isalpha() and sc < -2.5:      # 辨識很少多讀一個字母：刪字母要影像證據夠強（沒標註的 1,000 頁：Δ < −2.5 的多半是把複數、專有名詞改錯）
                    continue
                if raw is not None:
                    raw.append((sc, v, q, d))
                sc += tau1 * (len(w) - d)
                if best is None or sc > best[0]:
                    best = (sc, v)
        if best and best[0] >= 0:
            t = t[:m.start()] + best[1] + t[m.end():]; P = None
    return t


ALPHA = (("cs", "[řěůŘĚŮ]|Kč|DPH", "ćśźżńüöä", "čšžžňúóá"), ("pl", "[łŁąęĄĘ]|PTU|PLN", "čšžňěöü", "ćśżńęóu"))


def rtl(t, lab):
    """由右往左印的一行（印花稅總繳的章：人責負｜林 ○ ○、司公限有份股…）：整行都是中文，倒過來的開頭是 ≥ 3 個字的標籤（或含「有限公司」）、正著讀不是 → 倒過來。
    手上所有頁面 146,684 行只改到 3 種，全部正確"""
    s = re.sub(r"\s", "", t); f = lambda z: "有限公司" in z or any(z[:n] in lab for n in range(3, min(len(z), 9) + 1))      # noqa: E731
    return t[::-1] if len(s) >= 3 and re.fullmatch("[㐀-鿿]+", s) and f(s[::-1]) and not f(s) else t


def alpha(ls):
    """捷克文、波蘭文的單據：辨識器常把 č 讀成 ć（DIĆ、IĆO）→ 那種語言沒有的字母換成同一個底字的字母；大寫詞裡的小寫重音字母（PSć）換成大寫。→ (新的行, 是哪一種語言)"""
    import re
    T = "\n".join(l["text"] for l in ls); g = next((x for x in ALPHA if len(re.findall(x[1], T)) >= 2), None)
    if not g:
        return ls, None
    mp = str.maketrans(g[2] + g[2].upper(), g[3] + g[3].upper()); up = lambda t: re.sub(r"(?<=[A-ZÀ-ÞĀ-Ž]{2})[čćšśžżňńřěęů](?![a-zß-ÿ])", lambda m: m[0].upper(), t.translate(mp))        # noqa: E731
    return [l if up(l["text"]) == l["text"] else dict(l, text=up(l["text"])) for l in ls], g[0]


def unmix(t, known):
    """字母中間夾了數字 0 / 1（Inc1.、ST0P、Seria1）：換成 o / l / i（全大寫的詞換成 O / I）後是已知的詞（≥ 4 個字）→ 換。
    照片池與訓練頁約 1,100 頁裡這樣的詞 13 個，換的結果全部正確；夾別的數字（USD4）不換"""
    import re
    from itertools import product

    def one(m):
        w = m[0]; a = [c for c in w if c.isalpha()]
        if len(w) < 4 or len(a) < 3 or not re.search("[01]", w) or re.search("[2-9]", w) or w[0] == "1" or w.lower() in known:
            return w
        up = all(c.isupper() for c in a)
        for q in product(*(("O" if up else "o",) if c == "0" else (("I",) if up else ("l", "i")) if c == "1" else (c,) for c in w)):
            if "".join(q).lower() in known:
                return ("O" if w[0] == "0" else q[0]) + "".join(q[1:])          # 詞首的 0 是大寫 O（0pening → Opening）
        return w
    return re.sub(f"[{LAT}0-9]+", one, t)


def single(t, names, M):
    """收銀機發票的單字標籤（序 機 員 店 頁 站 桌 號）錯成別的字（丙:1 → 頁:1、樓：003 → 機：003）：單獨一個中文字後面接數字，
    辨識器在同一格給某個單字標籤的機率 ≥ 0.03、而且 ≥ 原來那個字的 5% → 換。訓練頁與照片池 8 處，看得到答案的 2 處都對"""
    import re
    ix = {c: k + 1 for k, c in enumerate(names)}; M = np.asarray(M, np.float32)
    for m in re.finditer(r"(?<![㐀-鿿A-Za-z0-9])([㐀-鿿])(?=\s*[:：.]?\s*[A-Z]?\d)", t):
        if m[1] in "序機員店頁站桌號" or m[1] not in ix:
            continue
        a = M[int(M[:, ix[m[1]]].argmax())]; p, w = max((float(a[ix[c]]) if c in ix else 0.0, c) for c in "序機員店頁站桌號")
        if p >= 0.03 and p >= 0.05 * float(a[ix[m[1]]]):
            t = t[:m.start(1)] + w + t[m.end(1):]
    return t


def taxid(t, names, M):
    """統一編號：檢查碼 Σ 數位和(dᵢ·wᵢ)，w = 1 2 1 2 1 2 4 1，要能被 5 整除（第 7 位是 7 時差 1 也算）。標籤後面的 8 位數不合 → 只換一位、換完合的候選裡，
    辨識器機率最高的那個：Δln P ≥ −3、而且比第二名多 ≥ 1 → 換；沒有這種候選就不動（端末機編號、日期等不是統編的數字，候選都在 −10 以下）"""
    import re

    def ok(d):
        z = sum(sum(divmod(int(c) * w, 10)) for c, w in zip(d, (1, 2, 1, 2, 1, 2, 4, 1)))
        return z % 5 == 0 or d[6] == "7" and z % 5 == 4
    m = re.search(r"(?:統一編號|統編|賣方|買方|買受人|^NO\.?)[\s:：.]{0,4}(\d{8})(?!\d)", t)
    if not m or not len(M) or ok(m[1]):
        return t
    ix = {c: k + 1 for k, c in enumerate(names)}; P = np.concatenate([np.asarray(M, np.float64), np.full((len(M), 1), 1e-9)], 1)
    lp = lambda x: logp(P, [ix.get(c, P.shape[1] - 1) for c in "".join(x.split())])      # noqa: E731
    C = [m[1][:k] + c + m[1][k + 1:] for k in range(8) for c in "0123456789" if c != m[1][k]]; b = lp(t)
    C = sorted(((lp(t[:m.start(1)] + d + t[m.end(1):]) - b, d) for d in C if ok(d)), reverse=True)
    return t[:m.start(1)] + C[0][1] + t[m.end(1):] if C[0][0] >= -3 and C[0][0] - C[1][0] >= 1 else t


def seps(ls, C):
    """同一份單據的小數點只有一種寫法（標過的 99 份有小數的單據，答案沒有一份混用）→ 整份的證據決定，讀成另一種的跟著改。
    證據 e = ln P_ctc(這一行寫成「,」) − ln P_ctc(寫成「.」)，每個兩位小數一個；整份平均 > −1.5 → 用「,」（標過的單據：用逗號的平均 ≥ 0.3、用句點的 ≤ −2.8，只有一份例外）。
    「11:00」「60:08」這種冒號：不是合法的時間、或和 ≥ 2 個小數右邊對齊（金額欄）而且影像不排斥（Δ ≥ −6）→ 也改成小數點
      （收據的時間也常靠右對齊；沒標註的照片裡被誤改的 6 個時間 Δ 都 ≤ −13，標過的金額是 −1.4）。
    語言習慣用逗號的單據（lang33.comma）門檻放寬到 −6：沒標註的 108 頁這種語言的單據，證據是雙峰的（句點約 −10、逗號約 +4 以上），谷底在 −8 ~ −4。
    千分位「1.000」：同一份別的地方有同樣數字寫成「1,000」→ 跟著改；「0.615」不可能是千分位 → 也跟著整份的寫法。ls 的文字是修正後的；C = 每行的 (字表, CTC 機率)"""
    import re
    import lang33 as la
    D = re.compile(r"(?<![\d.,:/\-])((?:\d{1,3}(?:[.,' ]\d{3})+|\d+))([.,])(\d{2})(?!\d|[:/]|[.,\-]\d)"); W = re.compile(r"(?<![\d.,:/\-])(\d{1,4})(:)(\d{2})(?![\d:/]|[.,\-]\d)")
    clock = lambda m: int(re.sub(r"\D", "", m[1])) < 24 and int(m[3]) < 60 and (re.search(r"\d{1,4}[/.\-]\d{1,2}[/.\-]\d{2,4}\D{1,3}$", m.string[:m.start()]) or re.match(r"\s*(?:[ap]\.?m\b|uhr|u\b|hrs?\b|h\b|godz|hod)", m.string[m.end():], re.I) or re.search(r"\b(?:at|alle|ore|um|uhr|kl\.?|klo|às|às|til|bis|godz\.?|om)\s*$", m.string[:m.start()], re.I))      # noqa: E731（05/10/2022 18.05、10.35 Uhr、closes at 6.35 = 時間）
    hit = [(i, m) for i, l in enumerate(ls) for m in D.finditer(l["text"]) if not clock(m)]; E, own = [], {}
    for i, m in hit:
        names, M = C[i]
        if len(M) and not ls[i].get("src"):
            ix = {c: k + 1 for k, c in enumerate(names)}; P = np.concatenate([np.asarray(M, np.float64), np.full((len(M), 1), 1e-7)], 1); t = ls[i]["text"]
            a, b = (logp(P, [ix.get(c, P.shape[1] - 1) for c in "".join((t[:m.start(2)] + z + t[m.end(2):]).split())]) for z in ",.")
            E.append(a - b); own[i, m[0]] = a - b
    T = [l["text"] for l in ls]; tri = {m[0] for t in T for m in re.finditer(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d,]|\.\d)", t)}
    if len(E) >= 2:
        z = "," if sum(E) / len(E) > SEPT[not la.comma(la.languages([l["text"] for l in ls]))] else "."; keep = {k for k, e in own.items() if e * (1 if z == "." else -1) > SEPT[2]}; keep = keep if len(keep) >= (SEPT[3:] or (1,))[0] else set(); right = [ls[i]["box"][2] for i, m in hit if m.end() == len(ls[i]["text"].rstrip())]
        for i, l in enumerate(ls):
            h = l["box"][3] - l["box"][1]

            def fw(m, x=l["box"][2], h=h, e=len(l["text"].rstrip()), i=i):
                ok = int(m[1]) > 23 or int(m[3]) > 59 or m.end() == e and sum(abs(x - r) < 0.6 * h for r in right) >= 2 and len(C[i][1]) and (f := ratio(m.string, *C[i])) and f(m.string[:m.start(2)] + z + m.string[m.end(2):]) >= -6
                return m[1] + z + m[3] if ok and len(hit) >= 4 and re.fullmatch(r"\s*(?:[A-Z]{1,3}\s+)?\d{1,4}:\d{2}\s*(?:[A-Z]{1,3}|€)?\s*", l["text"]) else m[0]
            T[i] = D.sub(lambda m: m[1] + z + m[3] if m[2] != z and z not in m[1] and not clock(m) and (i, m[0]) not in keep else m[0], W.sub(fw, T[i]))
            T[i] = re.sub(r"(?<![\d.,])0[.,](\d{3})(?![\d.,])", lambda m: f"0{z}{m[1]}", T[i])
    T = [re.sub(r"(?<![\d.,])\d{1,3}\.\d{3}(?![\d.,])", lambda m: m[0].replace(".", ",") if m[0].replace(".", ",") in tri else m[0], t) for t in T]
    return [l if l["text"] == t else dict(l, text=t) for l, t in zip(ls, T)]


def ratio(t, names, M):
    """→ f(文字) = ln P_ctc(文字) − ln P_ctc(t)；對不齊（這一行的機率寫不出來）→ None"""
    ix = {c: k + 1 for k, c in enumerate(names)}; P = np.concatenate([np.asarray(M, np.float64), np.full((len(M), 1), 1e-7)], 1)
    lp = lambda x: (lambda z: logp(P, [ix.get(c, P.shape[1] - 1) for c in z]) if 0 < len(z) <= len(P) else -np.inf)("".join(x.split()))      # noqa: E731
    b = lp(t); return (lambda x: lp(x) - b) if np.isfinite(b) else None


def like(w, b):
    return b.upper() if w.isupper() else b.capitalize() if w[0].isupper() else b


_NEAR, _ZH = {}, {}


def near(g, b):
    """語言 g 的常用詞（詞頻 ≥ 1e-6、≥ 5 個字母，不看重音）裡，和 b 差一個字母的"""
    import lang33
    from collections import defaultdict
    if g not in _NEAR:
        I = _NEAR[g] = defaultdict(list)
        for w, o in lang33.data()[g].items():
            if len(w) >= 5 and o[0][1] >= 1e-6:
                for z in {w} | {w[:i] + w[i + 1:] for i in range(len(w))}:
                    I[z].append(w)
    return {w for z in {b} | {b[:i] + b[i + 1:] for i in range(len(b))} for w in _NEAR[g].get(z, ()) if Levenshtein.distance(w, b) == 1}


FISCAL = {g: {"ico": "ičo", "dic": "dič", "psc": "psč"} for g in ("cs", "sk")}      # 捷克、斯洛伐克單據上的法定縮寫（公司編號、稅籍編號、郵遞區號）：詞頻表太少見，另外列


def lang_fix(ls, C):
    """外文單據，語言由整頁的詞決定（lang33）。Δ = ln P_ctc(換過的整行) − ln P_ctc(原來的)：
      只差重音：換成這種語言最常見的寫法（Zpúsob → Způsob），只補不拿掉，詞頻 ≥ 10 倍，Δ ≥ −5.5（印的時候就沒有重音的 CAFE、GENERAL 都在 −6 以下）；整個大寫而且沒有任何重音的詞常常本來就不印 → Δ ≥ −2；
      讀到的詞有重音、但這種寫法不是這種語言的詞（ÚHRADÉ → ÚHRADĚ）→ 紙上一定有重音，只是認錯哪一種 → Δ ≥ −9；法定縮寫 FISCAL（ICO → IČO）→ Δ ≥ −4
      26 種語言都沒有的詞（≥ 5 個字母）→ 差一個字母的常用詞（ONTUANGEN → ONTVANGEN），Δ ≥ −7.5（標過的單據：≥ −7.5 的 14 個全對，錯的都在 −9.2 以下）"""
    import re
    import lang33 as la
    S = la.languages([l["text"] for l in ls])
    if not S or S[0][2] < 6 or S[0][0] < -6.6:
        return ls
    g = S[0][1]; D, known, out = la.data()[g], la.common(), []
    for l, (names, M) in zip(ls, C):
        t = l["text"]
        if not l.get("src") and len(M):
            for m in reversed(list(re.finditer(r"[^\W\d_]{3,}", t))):
                w = m[0]; b = la.bare(w.lower()); o = D.get(b); c, gate = [], 0
                if (z := FISCAL.get(g, {}).get(b)) and z != w.lower():
                    c, gate = [z], -4.0
                elif o and g != "en" and o[0][0] != w.lower() and o[0][1] >= max(1e-6, 10 * next((f for v, f in o if v == w.lower()), 0)) and sum(x != y for x, y in zip(o[0][0], b)) >= sum(x != y for x, y in zip(w.lower(), b)):
                    c, gate = [o[0][0]], -2.0 if w.isupper() and w.isascii() else -5.5 if w.isascii() or any(v == w.lower() for v, _ in o) else -9.0
                elif not o and b not in known and len(w) >= 5:
                    c, gate = [D[z][0][0] for z in near(g, b)], -7.5
                if c and (f := ratio(t, names, M)):
                    d, v = max((f(t[:m.start()] + like(w, v) + t[m.end():]), v) for v in c)
                    if d >= (max(gate, -4.2) if len(v) < len(w) else gate):      # 刪一個字母：Δ ≥ −4.2（沒標註的照片：以上 20 對 5 錯、以下 6 對 7 錯）
                        t = t[:m.start()] + like(w, v) + t[m.end():]
        out.append(l if t == l["text"] else dict(l, text=t))
    return out


def zh_fix(t, names, M, lab):
    """單獨一段 2–3 個中文字，不是中文的詞（wordfreq）、也不是任何標籤的一部分（座稅、隨收、綜計、單佰）→ 換成只差一個字的標籤裡影像證據最高的，Δ ≥ −6.5。
    標過的國內單據：換的看得到答案的都對；下一個錯的在 −7.7"""
    import re
    from collections import defaultdict
    if not _ZH:
        import lang33
        I = defaultdict(list); Z = [w for w in lab if re.fullmatch("[㐀-鿿]{2,12}", w)]
        for w in Z:
            for i in range(len(w)) if len(w) <= 3 else ():
                I[w[:i] + "?" + w[i + 1:]].append(w)
        _ZH.update(I=I, known=lang33.data()["zh"] | {w[i:i + n] for w in Z for n in (2, 3) for i in range(len(w) - n + 1)})
    for m in reversed(list(re.finditer("(?<![㐀-鿿])[㐀-鿿]{2,3}(?![㐀-鿿])", t))):
        w = m[0]; c = [] if w in _ZH["known"] else sorted({z for j in range(len(w)) for z in _ZH["I"].get(w[:j] + "?" + w[j + 1:], ())})
        if c and len(M) and (f := ratio(t, names, M)):
            d, v = max((f(t[:m.start()] + v + t[m.end():]), v) for v in c)
            if d >= -6.5:
                t = t[:m.start()] + v + t[m.end():]
    return t


def load_probs(d, rid):
    z = np.load(str(Path(d) / (rid.replace("#", "_") + ".npz")))
    return [(list(z[f"c{i}"]), z[f"p{i}"]) for i in range(len(z.files) // 2)]


def tune(a):
    from accept33 import doc
    words = lexicon(); wset = set(words)
    print("詞典", len(words), "個詞")
    import re
    D = {}
    for pre in a.sets.split(","):
        docs = json.loads((PROJ / GT[pre]).read_text(encoding="utf-8"))["docs"]
        for l in open(f"D:/p33/tw/{pre}v3.jsonl", encoding="utf-8"):
            r = json.loads(l)
            did = re.sub(r"#p\d+$", "", r["id"])[len(pre) + 1:]
            if (Path(a.probs) / (r["id"].replace("#", "_") + ".npz")).exists():
                D[(pre, did)] = (docs[did]["pairs"], r["lines"], load_probs(a.probs, r["id"]))
    raws = []
    for tau0 in [None] + [float(x) for x in a.taus.split(",")]:
        res = {}
        for (pre, did), (pairs, L, Q) in D.items():
            L2 = L if tau0 is None else [dict(l, text=fix(l["text"], q[0], q[1], words, wset, tau0)) for l, q in zip(L, Q)]
            d = doc(pairs, L2)
            z = res.setdefault(pre, [0, 0, 0, 0, 0])
            z[0] += len(d["gt"]); z[1] += sum(d["k"]); z[2] += sum(d["v"]); z[3] += sum(x and y for x, y in zip(d["k"], d["v"]))
            ch = [(x["text"], y["text"]) for x, y in zip(L, L2) if x["text"] != y["text"]]
            z[4] += len(ch)
            if tau0 is not None:
                raws += [(tau0, pre, did, *c) for c in ch]
        print("不修" if tau0 is None else f"τ0 = {tau0}", " ".join(f"{p}：key {100 * z[1] / z[0]:.1f} 值 {100 * z[2] / z[0]:.1f} 兩者 {100 * z[3] / z[0]:.1f}（改 {z[4]} 行）" for p, z in res.items()))
    if a.show:
        for x in [x for x in raws if x[0] == a.show]:
            print("  ", x[1], x[2], x[3], "→", x[4])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probs", "tune"])
    ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--probs"); ap.add_argument("--sets", default="b1,b2,b3"); ap.add_argument("--taus", default="0.5,1,1.5,2,3,4,6"); ap.add_argument("--show", type=float, default=0)
    a = ap.parse_args(); sys.argv = sys.argv[:1]
    {"probs": probs, "tune": tune}[a.cmd](a)
