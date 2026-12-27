"""Phase 33（237）：第二次偵測用的「墨色」影像 —— 彩色底紋（便利商店浮水印）、紅章變淡，褪色的字變深。
  V(x) = max(R, G, B)：有顏色的東西至少有一個通道很亮 → 變淺；黑色 / 深紫色墨水三個通道都暗 → 留著
  B(x) = 紙張的局部亮度（V 縮小後做閉運算 ＋ 中值，視窗約 3% 的長邊）
  I(x) = clip((V/B − lo) / (hi − lo), 0, 1)，lo = 整張 V/B 的第 1 百分位（最深的墨）、hi = 0.97（紙）；lo 至少比 hi 小 0.25，避免把雜訊放大成字
python -I ink33.py <pages.jsonl> <輸出資料夾>      每頁一張 <id>.png ＋ list.json（給 ocr33.py）"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def ink(im):
    V = im.max(axis=2).astype(np.float32); h, w = V.shape; s = min(1.0, 800 / max(h, w))
    a = cv2.resize(V, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); k = max(9, int(0.03 * max(a.shape)) | 1)
    B = cv2.medianBlur(cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), min(k, 255))
    R = V / np.maximum(cv2.resize(B, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32), 30)
    hi = 0.97; lo = min(float(np.percentile(R, 1)), hi - 0.25)
    return cv2.cvtColor((np.clip((R - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); L = []
    sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "webapp"))
    for l in open(sys.argv[1], encoding="utf-8"):
        r = json.loads(l); n = r["id"].replace("#", "_"); f = out / f"{n}.png"
        if not f.exists():
            im = cv2.imdecode(np.fromfile(r["image"], np.uint8), cv2.IMREAD_COLOR)                     # 已套用 EXIF 方向
            if im.shape[1] != r["W"]:
                im = cv2.resize(im, (r["W"], r["H"]), interpolation=cv2.INTER_AREA)
            cv2.imencode(".png", ink(im))[1].tofile(str(f))
        L.append({"id": n, "image": str(f).replace("\\", "/")})
    (out / "list.json").write_text(json.dumps(L, ensure_ascii=False), encoding="utf-8"); print(len(L), "頁")
