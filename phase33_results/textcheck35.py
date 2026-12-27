"""第三輪答案的第二遍核對（輔助）：把我看圖抄的答案和原始 PDF 自帶的文字層比對，找出「可能抄錯」與「可能漏列」的地方。
文字層不是我們系統的輸出（系統只看圖）；有出入的一律回去看圖決定，不直接照文字層改。掃描檔沒有文字層，或文字層是別人的 OCR → 另外整份放大核對。
textcheck35.py sum                     每份：文字層字數、整頁是不是一張圖、對不上的字串數
textcheck35.py show <id 開頭> …        列出對不上的標籤／值，和「文字層裡有數字、答案裡沒有」的字串"""
import glob, json, re, sys, unicodedata
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
SAME = {**dict.fromkeys("’‘‛´`′", "'"), **dict.fromkeys("“”„‟«»″", '"'), **dict.fromkeys("–—−‐‑", "-"), **dict.fromkeys("・•‧˙", "·")}
nz = lambda t: re.sub(r"\s+", "", unicodedata.normalize("NFKC", "".join(SAME.get(c, c) for c in str(t))))


def page(i):
    import pypdfium2 as P
    f = glob.glob(f"D:/p33/web/spdf/v3/*/{i.split('_', 1)[1]}.pdf"); q = P.PdfDocument(f[0]); p = q[0]; w, h = p.get_size(); t = p.get_textpage().get_text_range(); big = 0
    for o in p.get_objects(filter=[3], max_depth=3):
        try: x0, y0, x1, y1 = o.get_pos(); big = max(big, (min(x1, w) - max(x0, 0)) * (min(y1, h) - max(y0, 0)) / (w * h))
        except Exception: pass      # noqa: BLE001
    return t, big


def miss(x, T, words):
    """整串找得到 → []；找不到 → 用空白切開，回傳找不到的那幾段"""
    if nz(x) in T: return []
    return [w for w in str(x).split() if nz(w) not in T] or (["（順序或斷行不同）"] if words else [])


def doc(i, g):
    t, big = page(i); T = nz(t); P = [(p["key"], p["value"] or "") for p in g["pairs"]]; M = [(k, v, m) for k, v in P for m in [[*miss(k.replace("□", " "), T, False), *miss(v.replace("□", " "), T, False)]] if m]
    A = "".join(nz(k + v) + " " for k, v in P); R = [w for l in t.splitlines() for w in l.split() if re.search(r"\d", w) and nz(w).strip(".,;:()") not in A.replace(" ", "") and len(nz(w)) > 1]
    return len(T), big, M, R


D = {}
for s in ("tw", "intl"): D.update(json.load(open(f"D:/p33/V3/{s}.gt.json", encoding="utf-8"))["docs"])
if sys.argv[1] == "sum":
    for i, g in D.items():
        n, big, M, R = doc(i, g); print(f"{i:18s} 文字 {n:5d}  圖佔 {big:4.2f}  組 {len(g['pairs']):3d}  對不上 {len(M):3d}  沒列到的數字 {len(R):3d}")
else:
    for i, g in D.items():
        if any(i.startswith(a) for a in sys.argv[2:]):
            n, big, M, R = doc(i, g); print(f"\n### {i} 文字 {n} 圖佔 {big:.2f}")
            for k, v, m in M: print("  ✗", k, "→", v[:90], " | 找不到:", m[:6])
            print("  沒列到的:", " ".join(dict.fromkeys(R))[:900])
