"""Phase 21 ②：台灣 15 張（開發集）裡「GT 的 key 沒被認出來」的錯誤分析。
對每一組 GT「key → value」（值不是空的），如果我們的配對裡沒有 key 相似（ratio ≥ 70）的，就列出 OCR 行裡最像這個 key 的文字
（單一行或同一列相鄰的 2–4 個短框合起來），看是「讀錯字」「缺字」還是「拆成單字框」。
python -I key_miss.py → 印出清單（不改任何檔案）"""
import json
import os
import re
import sys
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / os.environ.get("WEBAPP", "webapp")))
os.environ.setdefault("KV_MODE", "conf")
from schema import extract_schema                        # noqa: E402
from trad import to_trad                                 # noqa: E402

GT = json.loads((PROJ / "phase20_results" / "tw_gt.json").read_text(encoding="utf-8"))["docs"]
RUNS = PROJ / "phase20_results" / "tw_runs"


def nz(t):
    t = unicodedata.normalize("NFKC", to_trad(str(t or ""))).replace("臺", "台")
    return re.sub(r"[\s:：,，.。()（）\-－/]", "", t).lower()


def yov(a, b):
    ov = min(a[3], b[3]) - max(a[1], b[1])
    return ov / max(1, min(a[3] - a[1], b[3] - b[1]))


n_miss = 0
for did, g in GT.items():
    f = RUNS / f"{did}.json"
    if not f.exists():
        continue
    pages = json.loads(f.read_text(encoding="utf-8"))["pages"]
    pairs = [p for pg in pages for p in (extract_schema(pg, "E4").get("pairs") or [])]
    lines = [ln for pg in pages for ln in pg.get("lines") or []]
    for gp in g.get("pairs") or []:
        if gp.get("value") in (None, "") or "□" in str(gp["value"]) or len(str(gp["value"])) > 40:
            continue
        k = nz(gp["key"])
        if any(fuzz.ratio(nz(p["key"]), k) >= 70 for p in pairs if p.get("value")):
            continue
        n_miss += 1
        cands = []
        for i, a in enumerate(lines):
            cands.append((fuzz.partial_ratio(k, nz(a["text"])), a["text"]))
            row = sorted([b for b in lines if b is not a and yov(a["box"], b["box"]) >= 0.5 and 0 <= b["box"][0] - a["box"][2] <= 8 * (a["box"][3] - a["box"][1])],
                         key=lambda b: b["box"][0])
            txt = a["text"]
            for b in row[:3]:
                txt += "｜" + b["text"]
                cands.append((fuzz.ratio(k, nz(txt.replace("｜", ""))), txt))
        cands.sort(key=lambda x: -x[0])
        print(f"{did:<12} GT key「{gp['key']}」→「{gp['value']}」  最像的 OCR：" + "；".join(f"{t}（{s:.0f}）" for s, t in cands[:3]))
print("沒認出 key 的組數：", n_miss)
