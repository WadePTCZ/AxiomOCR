"""p.174 #2 手寫日期偵測補框（可行性）：低門檻偵測只「補」預設偵測沒有的框（不改既有的框），在日期列上與印刷標籤合併後重讀。
python exp_date_det.py [doc,…]（預設師大 10 張）
步驟：預設偵測的文字行（存檔）＋ 低門檻偵測（thresh 0.2、box 0.3、unclip 2.0）→ 新框 = 與既有框重疊 < 30%；
      日期錨點 = 含「中華民國 / 民國 / 年 / 月」的行或單獨的「年 / 月 / 日」標籤；同一列（垂直重疊 ≥ 0.5）、水平距離 ≤ 4 倍字高的新框與標籤 → 合併框；
      合併框 rec-only（PP-OCRv6 ＋ RepSVTR）→ 日期文法（年月日都有、合理）驗證。"""
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
import numpy as np                                  # noqa: E402
from runner import load_document                    # noqa: E402
from ocr_core import PaddleEngine                   # noqa: E402
from model_paths import model_dir                   # noqa: E402
from trad import to_trad                            # noqa: E402

ANCHOR = re.compile(r"中\s*華\s*民\s*國|民\s*國|\d\s*年|年\s*\d|月")
LABEL = re.compile(r"^\s*[年月日]\s*$")
DATE = re.compile(r"(\d{2,3})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")


def box_of(poly):
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]


def cover(a, b):                                    # a 被 b 蓋住的比例
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def yov(a, b):
    return max(0, min(a[3], b[3]) - max(a[1], b[1])) / max(1, min(a[3] - a[1], b[3] - b[1]))


def trim(b, old):
    """低門檻的框常把手寫日期和旁邊既有的框（例：買方統編）連成一個 → 切掉同一列既有框蓋住的 x 區間，留最寬的一段沒被蓋住的。"""
    segs = [(b[0], b[2])]
    h = b[3] - b[1]
    for o in old:
        cy = (o[1] + o[3]) / 2                      # 同一行：既有框的垂直中心在低門檻框的中間一半（下一行的小標籤不算）
        if yov(b, o) < 0.5 or not (b[1] + 0.25 * h <= cy <= b[3] - 0.25 * h):
            continue
        nxt = []
        for a, c in segs:
            if o[2] <= a or o[0] >= c:
                nxt.append((a, c)); continue
            if o[0] > a:
                nxt.append((a, o[0]))
            if o[2] < c:
                nxt.append((o[2], c))
        segs = nxt
    if not segs:
        return None
    if segs == [(b[0], b[2])]:                      # 沒被切：原樣保留（n07 手寫的「1」只是一筆，框很窄）
        return b
    a, c = max(segs, key=lambda s: s[1] - s[0])
    return [a, b[1], c, b[3]] if c - a >= max(10, 0.25 * h) else None


PERIOD = re.compile(r"([〇○零一二三四五六七八九\d]{2,3})年([一二三四五六七八九十\d]{1,2})[、,，\-~]?([一二三四五六七八九十\d]{1,2})月")
CN = {c: i for i, c in enumerate("〇一二三四五六七八九")}
CN.update({"○": 0, "零": 0})


def cn_num(s):
    """國字 / 數字 → 整數（「一〇〇」→ 100、「十一」→ 11、「十二」→ 12）。"""
    if s.isdigit():
        return int(s)
    if "十" in s:
        a, _, b = s.partition("十")
        return (CN.get(a, 1) if a else 1) * 10 + (CN.get(b, 0) if b else 0)
    return int("".join(str(CN.get(c, 0)) for c in s))


def per_ok(d, per):
    m = re.match(r"(\d+)年(\d+)月", d)
    return m and int(m.group(1)) == per[0] and int(m.group(2)) in per[1]


def valid(m):
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return 80 <= y <= 130 and 1 <= mo <= 12 and 1 <= d <= 31


eng = PaddleEngine("ch")
from paddleocr import TextDetection                 # noqa: E402
from ocr_core import nbest_constrained              # noqa: E402
from trad import ProbMerger                         # noqa: E402
merger = ProbMerger(eng.chars)
date_mask = np.array([c.isdigit() or c in "年月日中華民國华国" for c in eng.chars])
date_mask[0] = True                                 # CTC blank
det_low = TextDetection(model_name="PP-OCRv6_medium_det", model_dir=model_dir("PP-OCRv6_medium_det"), device=eng.device,
                        thresh=0.2, box_thresh=0.3, unclip_ratio=2.0)
docs = sys.argv[1].split(",") if len(sys.argv) > 1 else [f"n{i:02d}" for i in range(1, 11)]
out = {}
for did in docs:
    run = json.loads((HERE / "runs" / "NTNU" / f"{did}.json").read_text(encoding="utf-8"))
    gt_dates = [g["v"] for g in run["values"] if g["k"] == "date"]
    for pi, img in enumerate(load_document(Path(run["image"]))):
        pg = run["pages"][pi]
        H, W = img.shape[:2]
        old = [ln["box"] for ln in pg["lines"]]
        low = [box_of(p) for r in det_low.predict(img) for p in r["dt_polys"]]
        new = [t for t in (trim(b, old) for b in low) if t and all(cover(t, o) < 0.3 for o in old)]
        anchors = [ln for ln in pg["lines"] if ANCHOR.search(ln["text"]) or LABEL.match(ln["text"])]
        found = []
        seeds = [a["box"] for a in anchors] + [b for b in new]          # 沒有錨點的頁（n02 / n03）：新框自己當種子
        tried = set()
        groups = [[b] for b in new]                                    # (1) 每個新框單獨讀
        for s in seeds:                                                # (2) 同一列的鄰居（錨點 / 新框）合併，但合併後不能跨行
            hgt = s[3] - s[1]
            row = [b for b in new + [ln["box"] for ln in anchors] if yov(b, s) >= 0.5 and
                   min(abs(b[0] - s[2]), abs(s[0] - b[2]), 0 if (b[0] <= s[2] and s[0] <= b[2]) else 1e9) <= 4 * max(hgt, 10)]
            g = row + [s]
            span = max(b[3] for b in g) - min(b[1] for b in g)
            if any(b in new for b in g) and span <= 1.5 * max(b[3] - b[1] for b in g):   # 至少一個新框；合併後高度 ≤ 1.5 倍最高的框
                groups.append(g)
        def reads(u, pads=(0.15, 0.0)):
            """一個框的讀值：PP-OCRv6、RepSVTR、日期字元集的 CTC N-best（依分數排序）；高的框多留邊會讀到上下行 → 兩種留邊都讀。"""
            out = []
            for pr in pads:
                ph = max(3, int(pr * (u[3] - u[1])))
                crop = img[max(0, u[1] - ph):min(H, u[3] + ph), max(0, u[0] - ph):min(W, u[2] + ph)]
                rr = eng.rec_only([crop])[0]
                r2 = to_trad(eng.rec2_only([crop])[0][0]) if eng.rec2 is not None else ""
                # 日期字元集的 CTC 解碼（手寫 6 讀成 b、1 讀成「)」：限定字元集後不可能出現）
                nb, _ = nbest_constrained(merger(rr["probs"]), eng.chars, date_mask, k=8)
                out += [to_trad(rr["text"]), r2] + [to_trad(t) for t, _ in nb]
            return out

        def join(a, b):                              # 「…100年」＋「年6月15日」→ 接縫處重複的字只留一個
            return a + b[1:] if a and b and a[-1] == b[0] else a + b
        for g in groups:
            u = [min(b[0] for b in g), min(b[1] for b in g), max(b[2] for b in g), max(b[3] for b in g)]
            key = tuple(u)
            if key in tried:
                continue
            tried.add(key)
            cand = reads(u)
            g = [b for b in g if not any(o is not b and cover(b, o) >= 0.7 for o in g)]     # 被組內別的框包住的不重複讀
            if len(g) > 1:                           # 同一列分開讀再依 x 串接（合併框一起讀時，手寫的 6 會被丟掉：n02）
                parts = [reads(b, (0.15,))[:3] for b in sorted(g, key=lambda b: b[0])]
                for k in range(3):
                    s = ""
                    for p in parts:
                        s = join(s, p[min(k, len(p) - 1)].replace(" ", ""))
                    cand.append(s)
            if os.environ.get("DEBUG"):
                print(f"   try {u}: {cand[:3]!r} … 串接 {cand[-3:] if len(g) > 1 else []!r}")
            for t in cand:
                m = DATE.search(t.replace(" ", ""))
                if m and valid(m):
                    found.append({"box": u, "text": t, "date": f"{int(m.group(1))}年{int(m.group(2))}月{int(m.group(3))}日"})
        e4_dates = [f["values"]["E4"] for f in pg["fields"] if f["values"].get("E4") and DATE.search((f["values"]["E4"] or "").replace(" ", ""))]
        # 選擇：(1) 與期別一致（統一發票的期別 = 雙月：「一〇〇年五、六月份」→ 100 年 5 或 6 月；K2 的知識）；(2) 讀值票數最多；(3) 先出現的
        votes = {}
        for x in found:
            votes.setdefault(x["date"], [0, len(votes)])[0] += 1
        per = None
        for f in pg["fields"]:
            m = PERIOD.search((f["values"].get("E4") or "").replace(" ", ""))
            if m:
                per = (cn_num(m.group(1)), {cn_num(m.group(2)), cn_num(m.group(3))})
                break
        cands = sorted(votes, key=lambda d: (-votes[d][0], votes[d][1]))
        if per and any(per_ok(d, per) for d in cands):
            cands = [d for d in cands if per_ok(d, per)]
        pick = cands[0] if cands else None
        print(f"{did} p{pi}: GT {gt_dates}；E4 已有完整日期 {e4_dates[:1]}；期別 {per}；補框候選 {[(d, votes[d][0]) for d in votes]} → 選 {pick}")
        out[f"{did}_p{pi}"] = {"gt": gt_dates, "e4": e4_dates, "n_new": len(new), "found": found, "votes": votes, "period": [per[0], sorted(per[1])] if per else None,
                               "pick": pick}
(HERE / "exp_date_det.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
