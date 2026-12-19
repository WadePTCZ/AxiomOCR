"""Phase 23：找出 E1 整頁偵測的「跨列直框」（橫書頁面上，一個直框的每個字各自對齊不同的橫向文字行 → 偵測把上下兩列的字黏成一框）。
python -I vmerge_scan.py <快取資料夾 ...>
判定：框高 h ≥ 1.5 寬 w、2–6 個字；頁面多數行是橫的；把框等分成 n 個字列，
      若 ≥ 2 個字列各自與一條橫向行（寬 ≥ 高、字高與字列高相近 0.6–1.6 倍）的 y 範圍重疊 ≥ 60%，且那條行在框的左右 8 個字高以內 → 跨列直框。"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


def bb(l):
    if "box" in l:
        return l["box"]
    xs = [p[0] for p in l["poly"]]; ys = [p[1] for p in l["poly"]]
    return [min(xs), min(ys), max(xs), max(ys)]


def scan(lines):
    boxes = [(bb(l), l["text"]) for l in lines]
    horiz = [(b, t) for b, t in boxes if b[2] - b[0] >= b[3] - b[1]]
    out = []
    if len(horiz) < 0.6 * max(1, len(boxes)):
        return out                                          # 不是橫書為主的頁面
    for b, t in boxes:
        w, h = b[2] - b[0], b[3] - b[1]
        n = len(t.replace(" ", ""))
        if not (h >= 1.5 * w and 2 <= n <= 6):
            continue
        ch = h / n
        rows = []
        for k in range(n):
            y0, y1 = b[1] + k * ch, b[1] + (k + 1) * ch
            hit = None
            for hb, ht in horiz:
                hh = hb[3] - hb[1]
                if not (0.6 * ch <= hh <= 1.6 * ch):
                    continue
                ov = min(y1, hb[3]) - max(y0, hb[1])
                gap = max(hb[0] - b[2], b[0] - hb[2])
                if ov >= 0.6 * min(ch, hh) and gap <= 8 * ch:
                    hit = ht
                    break
            rows.append(hit)
        if sum(r is not None for r in rows) >= 2:
            out.append({"box": [int(v) for v in b], "text": t, "rows": rows})
    return out


tot = pages = 0
for d in sys.argv[1:]:
    for f in sorted(Path(d).glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        for pi, pg in enumerate(data.get("pages", [data])):
            pages += 1
            hits = scan(pg.get("lines") or [])
            for h in hits:
                tot += 1
                print(f"{f.stem[:40]} p{pi}: {h['text']!r} {h['box']} → 各字列的橫向行：{h['rows']}")
print(f"跨列直框 {tot} 個／{pages} 頁")
