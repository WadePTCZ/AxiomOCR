"""Phase 33（191）：國內四批 Commons 影像的「原圖」。先前四批都用標準縮圖寬度（500 / 960 / 1280 / 1920）下載 → 810 × 1440 的原圖變成 500 × 889，
字高只剩六成，OCR 讀錯變多；使用者實際上傳的是原圖。只下載 GT 有收錄、而且縮圖真的損失解析度的文件：
  OCR 管線先把長邊縮到 ≤ 2400，所以比的是 min(2400, 原圖長邊) / 縮圖長邊 ≥ 1.1；其他的直接沿用縮圖（複製過去）。
伺服器對原圖的限流很嚴（429、Retry-After 600 秒）→ 每 45 秒一張，429 就照 Retry-After 等。
python -I commons_orig.py b4 b3 b1 b2   → D:/p33/commons_orig/<批>/<同檔名>，並檢查長寬與 manifest 的原圖尺寸相同。
      v2 = 第二輪驗收集的候選（commons_v2.py；近似複本不抓；只下載、不看）
      intl = 國外驗收集每層 rank 1–60 全部（還沒看圖，不知道會收哪幾張；PROTOCOL9 補充 g），照 rank 順序下載。"""
import io
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "phase21_results"))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
import commons_sample as cs                              # noqa: E402
from PIL import Image                                     # noqa: E402

SRC = {"b1": (PROJ / "phase21_results/commons_test/manifest.json", PROJ / "phase21_results/commons_test/gt.json"),
       "b2": (PROJ / "phase22_results/commons_test2/manifest2.json", PROJ / "phase22_results/commons_test2/gt.json"),
       "b3": (PROJ / "phase23_results/unseen/commons3/manifest3.json", PROJ / "phase23_results/unseen/commons3/gt.json"),
       "b4": (Path("D:/p33/commons4/manifest4.json"), Path("D:/p33/commons4/gt.json")), "intl": (Path("D:/p33/intl/manifest.json"), None),
       "v2": (Path("D:/p33/v2/manifest.json"), None)}
import shutil                                              # noqa: E402
import urllib.error                                       # noqa: E402
import urllib.request                                     # noqa: E402

IMG = {"b1": PROJ / "phase21_results/commons_test/img", "b2": PROJ / "phase22_results/commons_test2/img", "b3": PROJ / "phase23_results/unseen/commons3/img", "b4": Path("D:/p33/commons4/img"), "intl": Path("D:/p33/intl/img"), "v2": Path("D:/p33/v2/img")}


def fetch(u):
    while True:
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": cs.UA}), timeout=90) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503):
                raise
            w = int(e.headers.get("Retry-After") or 600)
            print("  ", e.code, "等", w, "秒", flush=True)
            time.sleep(w + 5)


for b in _a[1:]:
    man, gt = (json.loads(p.read_text(encoding="utf-8")) if p else None for p in SRC[b])
    use = {d["file"] for d in gt["docs"].values()} if gt else {x["file"] for L in man["strata"].values() for x in L if x.get("file") and not (b == "v2" and x.get("dup"))}
    if b == "intl" and (w := Path("D:/p33/V/want.txt")).exists():      # 看過縮圖總覽之後：只補可能會收的
        use &= set(w.read_text(encoding="utf-8").split())
    out = Path("D:/p33/commons_orig") / b
    out.mkdir(parents=True, exist_ok=True)
    n = bad = copied = 0
    for L in [sorted((x for L in man["strata"].values() for x in L), key=lambda x: x["rank"])]:
        for x in L:
            f = x.get("file")
            if f not in use or (out / f).exists():
                continue
            with Image.open(IMG[b] / f) as im:
                tw, th = im.size
            if min(2400, max(x["w"], x["h"])) / max(tw, th) < 1.1:
                shutil.copy(IMG[b] / f, out / f); copied += 1
                continue
            data = fetch(x["url"].split("?")[0])
            bad += Image.open(io.BytesIO(data)).size != (x["w"], x["h"])
            (out / f).write_bytes(data)
            n += 1
            print(b, f, (tw, th), "→", (x["w"], x["h"]), flush=True)
            time.sleep(45)
    print(b, "收錄", len(use), "下載原圖", n, "沿用縮圖", copied, "尺寸不符", bad, "資料夾", len(list(out.iterdir())), flush=True)
