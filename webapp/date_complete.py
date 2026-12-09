"""[Phase 17] 手寫日期偵測補框（簡報 p.174 下一步 #2）：預設偵測漏掉手寫日期（師大 n02 / n03 / n07）時，
用低門檻偵測「只補」預設偵測沒有的框（不改既有的框），在日期列上與印刷標籤分開讀、依 x 串接，再用日期文法 ＋ 期別驗證。
  Phase 14 的偵測參數掃描：整頁換低門檻 → 既有的框也跟著變（合併 / 切開）→ 師大 95.6% → 86.8%；所以只補、不換。
  何時做：E4K 沒有完整的「年 月 日」日期，而頁面上有中文日期的印刷字（中華民國 / 民國 / 期別「…年…月份」/ 單獨的「日」）。
  步驟：低門檻偵測（thresh 0.2、box 0.3、unclip 2.0）→ 新框 = 切掉同一行既有框蓋住的部分後、與既有框重疊 < 30%；
        每個新框單獨讀 ＋ 同一列（錨點 / 新框）合併後讀 ＋ 分開讀再依 x 串接；每次讀：PP-OCRv6、RepSVTR、日期字元集的 CTC N-best；
        候選要合日期文法（民國 80–130 年、1–12 月、1–31 日）；選擇：與期別一致（雙月）→ 票數最多 → 先出現。
  師大 10 張（開發集）：n02 / n03 / n07 的手寫日期都補回；其他 7 張沒有加錯的日期（phase17_results/exp_date_det.py）。"""
import re
from typing import Any, Dict, List, Optional

import numpy as np

from ocr_core import nbest_constrained
from trad import to_trad, ProbMerger

ANCHOR = re.compile(r"中\s*華\s*民\s*國|民\s*國|\d\s*年|年\s*\d|月")
LABEL = re.compile(r"^\s*[年月日]\s*$")
TRIGGER = re.compile(r"中\s*華\s*民\s*國|民\s*國|年.{0,6}月\s*份|^\s*日\s*$")
DATE = re.compile(r"(\d{2,3})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")
PERIOD = re.compile(r"([〇○零一二三四五六七八九\d]{2,3})年([一二三四五六七八九十\d]{1,2})[、,，\-~]?([一二三四五六七八九十\d]{1,2})月")
CN = {c: i for i, c in enumerate("〇一二三四五六七八九")}
CN.update({"○": 0, "零": 0})


def _yov(a, b):
    return max(0, min(a[3], b[3]) - max(a[1], b[1])) / max(1, min(a[3] - a[1], b[3] - b[1]))


def _cover(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def _trim(b, old):
    """低門檻的框常把手寫日期和同一行既有的框（例：買方統編）連成一個 → 切掉既有框蓋住的 x 區間，留最寬的一段。"""
    segs, h = [(b[0], b[2])], b[3] - b[1]
    for o in old:
        cy = (o[1] + o[3]) / 2                       # 同一行：既有框的垂直中心在低門檻框的中間一半（下一行的小標籤不算）
        if _yov(b, o) < 0.5 or not (b[1] + 0.25 * h <= cy <= b[3] - 0.25 * h):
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
    if segs == [(b[0], b[2])]:                       # 沒被切：原樣保留（手寫的「1」只是一筆，框很窄）
        return b
    a, c = max(segs, key=lambda s: s[1] - s[0])
    return [a, b[1], c, b[3]] if c - a >= max(10, 0.25 * h) else None


def _cn_num(s):
    if s.isdigit():
        return int(s)
    if "十" in s:
        a, _, b = s.partition("十")
        return (CN.get(a, 1) if a else 1) * 10 + (CN.get(b, 0) if b else 0)
    return int("".join(str(CN.get(c, 0)) for c in s))


def _valid(m):
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return 80 <= y <= 130 and 1 <= mo <= 12 and 1 <= d <= 31


def needed(res, s="E4") -> bool:
    """E4K 沒有完整的年月日日期，而頁面上有中文日期的印刷字。"""
    if any(DATE.search((f["values"].get(s) or "").replace(" ", "")) and _valid(DATE.search((f["values"].get(s) or "").replace(" ", "")))
           for f in res["fields"]):
        return False
    return any(TRIGGER.search(ln["text"]) for ln in res.get("lines") or [])


def complete_date(img: np.ndarray, res: Dict[str, Any], eng, s: str = "E4") -> Optional[Dict[str, Any]]:
    """回傳 {"date", "box", "votes", "period"}；找不到 → None。"""
    if getattr(eng, "_det_low", None) is None:
        from paddleocr import TextDetection
        from model_paths import paddle_dir
        d = paddle_dir("PP-OCRv6_medium_det")
        eng._det_low = TextDetection(model_name="PP-OCRv6_medium_det", device=eng.device, thresh=0.2, box_thresh=0.3, unclip_ratio=2.0,
                                     **({"model_dir": d} if d else {}))
        if hasattr(eng, "ov_patch"):                    # [Phase 18] 沒有 NVIDIA GPU 時同樣用 OpenVINO 推論
            eng.ov_patch(eng._det_low.paddlex_predictor, "PP-OCRv6_medium_det", "det")
        eng._merger = ProbMerger(eng.chars)
        m = np.array([c.isdigit() or c in "年月日中華民國华国" for c in eng.chars]); m[0] = True
        eng._date_mask = m
    H, W = img.shape[:2]
    lines = res.get("lines") or []
    old = [ln["box"] for ln in lines]
    low = []
    for r in eng._det_low.predict(img):
        for p in r["dt_polys"]:
            xs, ys = [q[0] for q in p], [q[1] for q in p]
            low.append([int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))])
    new = [t for t in (_trim(b, old) for b in low) if t and all(_cover(t, o) < 0.3 for o in old)]
    if not new:
        return None
    anchors = [ln["box"] for ln in lines if ANCHOR.search(ln["text"]) or LABEL.match(ln["text"])]

    def reads(u, pads=(0.15, 0.0)):
        out = []
        for pr in pads:
            ph = max(3, int(pr * (u[3] - u[1])))
            crop = img[max(0, u[1] - ph):min(H, u[3] + ph), max(0, u[0] - ph):min(W, u[2] + ph)]
            rr = eng.rec_only([crop])[0]
            r2 = to_trad(eng.rec2_only([crop])[0][0]) if eng.rec2 is not None else ""
            nb, _ = nbest_constrained(eng._merger(rr["probs"]), eng.chars, eng._date_mask, k=8)
            out += [to_trad(rr["text"]), r2] + [to_trad(t) for t, _ in nb]
        return out

    def join(a, b):
        return a + b[1:] if a and b and a[-1] == b[0] else a + b

    groups = [[b] for b in new]
    for sd in anchors + new:
        hgt = sd[3] - sd[1]
        row = [b for b in new + anchors if _yov(b, sd) >= 0.5 and
               min(abs(b[0] - sd[2]), abs(sd[0] - b[2]), 0 if (b[0] <= sd[2] and sd[0] <= b[2]) else 1e9) <= 4 * max(hgt, 10)]
        g = row + [sd]
        if any(b in new for b in g) and max(b[3] for b in g) - min(b[1] for b in g) <= 1.5 * max(b[3] - b[1] for b in g):
            groups.append(g)
    votes: Dict[str, List[Any]] = {}
    tried = set()
    for g in groups:
        u = [min(b[0] for b in g), min(b[1] for b in g), max(b[2] for b in g), max(b[3] for b in g)]
        if tuple(u) in tried:
            continue
        tried.add(tuple(u))
        cand = reads(u)
        g = [b for b in g if not any(o is not b and _cover(b, o) >= 0.7 for o in g)]
        if len(g) > 1:
            parts = [reads(b, (0.15,))[:3] for b in sorted(g, key=lambda b: b[0])]
            for k in range(3):
                t = ""
                for p in parts:
                    t = join(t, p[min(k, len(p) - 1)].replace(" ", ""))
                cand.append(t)
        for t in cand:
            m = DATE.search(t.replace(" ", ""))
            if m and _valid(m):
                d = f"{int(m.group(1))}年{int(m.group(2))}月{int(m.group(3))}日"
                v = votes.setdefault(d, [0, len(votes), u])
                v[0] += 1
    if not votes:
        return None
    per = None
    for f in res["fields"]:
        m = PERIOD.search((f["values"].get(s) or "").replace(" ", ""))
        if m:
            per = (_cn_num(m.group(1)), {_cn_num(m.group(2)), _cn_num(m.group(3))})
            break
    ok = lambda d: per is not None and re.match(r"(\d+)年(\d+)月", d) and int(d.split("年")[0]) == per[0] and \
        int(d.split("年")[1].split("月")[0]) in per[1]
    cands = sorted(votes, key=lambda d: (-votes[d][0], votes[d][1]))
    if per and any(ok(d) for d in cands):
        cands = [d for d in cands if ok(d)]
    d = cands[0]
    return {"date": d, "box": votes[d][2], "votes": {k: v[0] for k, v in votes.items()},
            "period": [per[0], sorted(per[1])] if per else None}
