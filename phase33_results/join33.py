"""Phase 33（199）：OCR 把標籤切在字中間 → 接回來（只動文字行的切法，不改字）。
三聯式發票的表頭字距很寬，偵測框常切成「品｜名｜數量單｜價金｜額」，每一欄的欄名都壞掉 → 整欄的值都配錯。
  1. 同一列、相鄰、只有中文字的幾塊接成一串，用標籤字典重新切；整串都切得開（每一段 = 字典標籤，或原本就是完整的一塊），而且至少有一個標籤跨過原本的斷點 → 換成新的切法
  2. 一塊只有 1–2 個中文字、不是標籤，接上右邊那塊的開頭剛好是標籤（電｜話(02)3366…、日｜期2015/06/26），間隔 ≤ 2 個字高 → 併成一行
python -I join33.py <ocr 資料夾> [檔名開頭,…]      只印會改的地方"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
GAP, MAXK = 2.0, 8


def cjk(t):
    return bool(t) and all("㐀" <= c <= "鿿" for c in t)


def rows(ls):
    """→ [[行的索引（由左到右）]…]：垂直重疊 ≥ 較矮那行的一半、字高差不到一倍"""
    out = []
    for i in sorted(range(len(ls)), key=lambda i: ls[i]["box"][0]):
        b = ls[i]["box"]
        for r in out:
            p = ls[r[-1]]["box"]; h = min(p[3] - p[1], b[3] - b[1])
            if min(p[3], b[3]) - max(p[1], b[1]) > 0.5 * h and max(p[3] - p[1], b[3] - b[1]) < 2 * h and b[0] >= p[2] - 0.6 * h:
                r.append(i); break
        else:
            out.append([i])
    return out


def unstack(ls):
    """上下幾列的單一數字被框成一個直的窄框（數量 2 ／ 1 → 「21」）→ 照列拆開：n 個數字、框寬 ≤ 0.95 個子列高、子列高是一般字高的 0.6–1.9 倍，而且每個子列在同一高度都有別的行。
    照片池與訓練頁 1,900 頁：單據上命中的 4 頁全部正確（其他命中的是月曆、看板）"""
    H = sorted(x["box"][3] - x["box"][1] for x in ls); mh, out = H[len(H) // 2] if H else 0, []
    for x in ls:
        t = re.sub(r"\s+", "", x["text"]); x0, y0, x1, y1 = x["box"]; n = len(t); s = (y1 - y0) / max(1, n)
        if len(ls) >= 6 and 2 <= n <= 6 and re.fullmatch(r"\d+", t) and x1 - x0 <= 0.95 * s and 0.6 * mh <= s <= 1.9 * mh and all(any(y is not x and abs((y["box"][1] + y["box"][3]) / 2 - y0 - (k + 0.5) * s) < 0.45 * s and y["box"][3] - y["box"][1] < 1.7 * s for y in ls) for k in range(n)):
            for k, c in enumerate(t):
                a, b = round(y0 + k * s, 1), round(y0 + (k + 1) * s, 1); out.append(dict({q: v for q, v in x.items() if q != "box0"}, text=c, box=[x0, a, x1, b], poly=[[x0, a], [x1, a], [x1, b], [x0, b]]))
        else:
            out.append(x)
    return out


def rejoin(ls, L):
    """ls = [{"text","box",…}]（會照原樣複製，只換掉改過的行）、L = 標籤字典（metric33.nk 之後的文字）→ 新的行"""
    from metric33 import nk
    T = [re.sub(r"\s", "", l["text"]) for l in ls]
    drop, add = set(), []
    for r in rows(ls):
        n = 0
        while n < len(r):
            m = n
            while m < len(r) and cjk(T[r[m]]):
                m += 1
            run, n = r[n:m], max(m, n + 1)
            if len(run) < 2:
                continue
            s, xs, cut, whole, keep = "", [], {0}, set(), set()
            for i in run:
                b, t = ls[i]["box"], T[i]
                xs += [(b[0] + (b[2] - b[0]) * k / len(t), b[0] + (b[2] - b[0]) * (k + 1) / len(t)) for k in range(len(t))]
                whole.add((len(s), len(s) + len(t))); s += t; cut.add(len(s))
            q = [nk(T[i]) in L for i in run]; k = 0
            for i, a, b in zip(run, q, q[1:]):             # 兩塊本來就各是一個標籤（交易日期｜時間）→ 不接
                k += len(T[i])
                if a and b:
                    keep.add(k)
            best = {0: (0, None)}                          # 位置 → (段數, 前一個位置)；段數最少的切法
            for j in range(1, len(s) + 1):
                c = [(best[i][0] + 1, i) for i in range(max(0, j - MAXK), j) if i in best and j - i >= 2 and (nk(s[i:j]) in L or (i, j) in whole) and not any(i < k < j for k in keep)]
                if c:
                    best[j] = min(c)
            if len(s) not in best:
                continue
            seg, j = [], len(s)
            while j:
                seg.append((best[j][1], j)); j = best[j][1]
            if not any(k in cut for a, b in seg for k in range(a + 1, b)):
                continue
            drop |= set(run)
            y = [min(ls[i]["box"][1] for i in run), max(ls[i]["box"][3] for i in run)]
            add += [{"text": s[a:b], "box": [round(xs[a][0], 1), y[0], round(xs[b - 1][1], 1), y[1]]} for a, b in seg[::-1]]
        for i, j in zip(r, r[1:]):
            a, b = ls[i]["box"], ls[j]["box"]
            if i in drop or j in drop or not cjk(T[i]) or len(T[i]) > 2 or nk(T[i]) in L or b[0] - a[2] > GAP * (a[3] - a[1]):
                continue
            if any(cjk(T[j][:k]) and nk(T[i] + T[j][:k]) in L for k in range(1, 4)):
                drop |= {i, j}
                add.append({"text": T[i] + ls[j]["text"], "box": [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]})
    return [l for i, l in enumerate(ls) if i not in drop] + add


if __name__ == "__main__":
    d, pre = Path(sys.argv[1]), tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("",)
    sys.argv = sys.argv[:1]; sys.stdout.reconfigure(encoding="utf-8")
    from post33 import labels
    L, n = labels(), 0
    for f in sorted(d.glob("*.json")):
        if f.name.startswith(pre):
            for p in json.loads(f.read_text(encoding="utf-8"))["pages"]:
                n += 1; ls = [l for l in p["lines"] if l["text"].strip()]; q = rejoin(ls, L)
                A, B = [l["text"] for l in ls], [l["text"] for l in q]
                if A != B:
                    print(f.stem[:24], [t for t in A if t not in B], "→", [t for t in B if t not in A])
    print(n, "頁")
