"""Phase 23：找出 E1 的「字距被拆開的標籤」：同一列上，左邊是 1–3 個漢字的短框（沒有冒號、沒有數字），
右邊緊接（間距 ≤ 4 個字高）一個以「1–3 個漢字 ＋ 冒號」開頭、或本身就是 1–3 個漢字的框。
python -I spaced_scan.py <快取資料夾 ...>"""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
CJK = r"[一-鿿豈-﫿]"


def bb(l):
    if "box" in l:
        return l["box"]
    xs = [p[0] for p in l["poly"]]; ys = [p[1] for p in l["poly"]]
    return [min(xs), min(ys), max(xs), max(ys)]


n = 0
for d in sys.argv[1:]:
    for f in sorted(Path(d).glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        for pi, pg in enumerate(data.get("pages", [data])):
            L = [(bb(l), l["text"].strip()) for l in pg.get("lines") or []]
            for b, t in L:
                if not re.fullmatch(CJK + "{1,3}", t):
                    continue
                h = b[3] - b[1]
                w = b[2] - b[0]
                if h > 1.5 * w * max(1, len(t)):            # 直框另外處理
                    continue
                for b2, t2 in L:
                    if b2 is b:
                        continue
                    h2 = b2[3] - b2[1]
                    ov = min(b[3], b2[3]) - max(b[1], b2[1])
                    gap = b2[0] - b[2]
                    if ov >= 0.7 * min(h, h2) and 0.7 <= h2 / max(1, h) <= 1.4 and 0 < gap <= 4 * h \
                            and re.match(CJK + r"{1,3}\s*[:：]", t2):
                        n += 1
                        print(f"{f.stem[:38]} p{pi}: {t!r} + {t2[:24]!r}  gap={gap:.0f}px = {gap / h:.1f}h")
print("字距被拆開的標籤：", n)
