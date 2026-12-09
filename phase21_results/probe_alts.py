"""Phase 21 ②：探測 —— 讀錯的 key（早價、全額、統一編就…）在辨識模型裡，正確的字有沒有機率？
對台灣 15 張的指定框：裁切 → rec_only（CTC 機率）→ 每個輸出字在它最高峰的那一格，列出前 5 名的字與機率。
python -I probe_alts.py"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "webapp"))
from ocr_core import PaddleEngine                         # noqa: E402

TW = PROJ / "參考資料" / "台灣發票收據"
RUNS = PROJ / "phase20_results" / "tw_runs"
WANT = {"統一發票三聯式": ["早價", "統一號", "總", "計", "品", "名", "銷", "凱", "合", "金", "額", "數量"],
        "統一發票二聯式": ["全", "額", "地", "計", "單價", "數量", "品", "名", "中華民周109年10月25日"],
        "台師大免用發票收據": ["統一編就", "統一編號："]}


def peaks(P, chars):
    idx = P.argmax(-1)
    out, prev = [], -1
    for t, i in enumerate(idx):
        i = int(i)
        if i != 0 and i != prev:
            top = np.argsort(-P[t])[:5]
            out.append([("∅" if j == 0 else (chars[j] if j < len(chars) else "?"), round(float(P[t, j]), 3)) for j in top])
        prev = i
    return out


eng = PaddleEngine()
chars = eng.chars
print("charset", len(chars), "first", chars[:3])
for did, wants in WANT.items():
    run = json.loads((RUNS / f"{did}.json").read_text(encoding="utf-8"))
    img = cv2.imdecode(np.fromfile(str(TW / Path(run["image"]).name), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = min(1.0, 2400 / max(h, w))
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    lines = run["pages"][0]["lines"]
    for want in wants:
        for ln in lines:
            if ln["text"] == want:
                x0, y0, x1, y1 = [int(v) for v in ln["box"]]
                crop = img[max(0, y0):y1, max(0, x0):x1]
                r = eng.rec_only([crop])[0]
                print(f"{did} 「{want}」 rec_only→「{r['text']}」 {r['score']:.2f}")
                for k, alts in enumerate(peaks(r["probs"], chars)):
                    print("     ", " ".join(f"{c}{p:.3f}" for c, p in alts))
                break
