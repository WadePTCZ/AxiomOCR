"""Phase 32（171a）：PaddleOCR-VL-1.8（PaddleOCR 3.8.0 的預設文件解析產線：PP-DocLayoutV4 ＋ PaddleOCR-VL-1.8-0.9B，Apache-2.0）當「第二讀者」，
量它讀出來的字。要在有 GPU 版 Paddle 的環境跑（部署包的 runtime/py312gpu）：
  output/runtime/py312gpu/python.exe -I vl18_run.py --list <清單 json：[{"id", "image"}]> --out <資料夾>
每份文件：load_document 的每一頁（同網頁的頁面）→ pipeline.predict → 所有版面區塊的文字（JSON 的 parsing_res_list；包含 Markdown 會略掉的頁首 / 頁尾 / 頁碼）。
輸出 {"image", "pages": [{"blocks": [{"label", "bbox", "content"}], "text", "sec"}], "sec"}。只印秒數（使用者的樣本含個資）。"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--list", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--site", default="D:/p32/vl18/site", help="paddlex[ocr] 缺的套件另外裝在這裡（不改部署包的 runtime）")
A = ap.parse_args()
if A.site:
    sys.path.append(A.site)
sys.path.insert(0, str(PROJ / "webapp"))
from runner import load_document                          # noqa: E402（不載入 OCR 引擎，只用讀檔 / 切頁）
from paddleocr import PaddleOCRVL                         # noqa: E402

items = json.loads(Path(A.list).read_text(encoding="utf-8"))
OUT = Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
from paddlex.inference import load_pipeline_config         # noqa: E402
cfg = load_pipeline_config("PaddleOCR-VL-1.8")             # 官方設定，只改：權重的位置、VL 辨識的批次（預設 −1 = 一頁的所有區塊一起 → 16 GB 佔滿）
cfg["SubModules"]["VLRecognition"]["model_dir"] = "D:/p32/vl18/PaddleOCR-VL-1.8"   # 權重自己下載、sha256 與 Hugging Face 相同（dl_vl18.py）
cfg["SubModules"]["VLRecognition"]["batch_size"] = 8
pipe = PaddleOCRVL(paddlex_config=cfg)
print(f"載入 {time.time() - t0:.1f} s；{len(items)} 份", flush=True)


def blocks_of(res):
    j = res.json if hasattr(res, "json") else res
    j = j.get("res", j) if isinstance(j, dict) else {}
    out = []
    for b in j.get("parsing_res_list") or []:
        out.append({"label": b.get("block_label") or b.get("label"), "bbox": b.get("block_bbox") or b.get("bbox"),
                    "content": b.get("block_content") or b.get("content") or ""})
    return out


for it in items:
    dst = OUT / f"{it['id']}.json"
    if dst.exists():
        continue
    t = time.time()
    pages = []
    try:
        for im in load_document(Path(it["image"])):
            tp = time.time()
            res = list(pipe.predict(im))
            bl = [b for r in res for b in blocks_of(r)]
            pages.append({"blocks": bl, "text": "\n".join(b["content"] for b in bl if b["content"]), "sec": round(time.time() - tp, 2)})
        dst.write_text(json.dumps({"image": it["image"], "pages": pages, "sec": round(time.time() - t, 2)}, ensure_ascii=False, default=str),
                       encoding="utf-8")
        print(f"{it['id'][:24]}: {len(pages)} 頁、{time.time() - t:.1f} s", flush=True)
    except Exception as e:                                # noqa: BLE001
        print(f"{it['id'][:24]}: 失敗 {type(e).__name__}: {str(e)[:300]}", flush=True)
print(f"完成 {time.time() - t0:.0f} s", flush=True)
