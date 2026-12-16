"""Phase 22 ③：決策模型重新評估 —— 在有 GT 的真實單據上比較 E4 / E5 / E6 / E6w / P。
python decider_eval.py <資料集名稱,…> <輸出資料夾> --stage A|B|C

系統（全部用同一份程式、同一張影像）：
  E4   零 VLM（PaddleOCR ＋ 約束 ＋ 知識層）
  E5   決策模型 H2O-Lightning-4B 只在 OCR 的候選裡選（現行版本，知識層優先）
  E6   現行部署：OCRia-1 整頁轉錄 → 只「補抓」漏掉的段落（E6_CROPS=none，不改 OCR 的值），以 E5 為底
  E6w  OCRia-1 重讀「沒把握」的欄位（conf < 0.9 或閘門不接受）→ 規則融合（fusion.decide），以 E4 為底
  P    使用者的設計：OCRia-1 先讀（整頁 ＋ 沒把握的欄位）→ OCR（E4）沒把握、而且 VLM 讀的值不同的欄位
       → 多模態決策模型看裁切圖，在「OCR 的值 / VLM 的值」之間選（選項順序輪換後平均）；OCR 沒有值時用 verify 決定要不要用 VLM 的值；
       其他欄位 = E4。不補抓（只有仲裁）。
Stage A（決策模型）：E1–E4 → E5（decide_page）→ <輸出>/<資料集>/A/<id>.json
Stage B（OCRia-1）：E6（none）與 E6w（weak）；整頁轉錄同一頁只跑一次（快取）→ E6/、E6w/
Stage C（決策模型）：P → P/（E6w 的頁面加上 values["P"]）；每個仲裁記在 f["arb"]
只印每張的秒數與計數，不印內容。
"""
import argparse
import copy
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
import runner                                            # noqa: E402
runner.torch_before_paddle()
from runner import Pipeline, load_document               # noqa: E402

DATASETS = {
    "ntnu": (PROJ / "phase11_results" / "gt_ntnu.json", PROJ / "參考資料" / "國立臺灣師範大學"),
    "tw15": (PROJ / "phase20_results" / "tw_gt.json", PROJ / "參考資料" / "台灣發票收據"),
    "etr": (HERE / "etr" / "etr_gt.json", PROJ / "參考資料" / "20261216"),
    "test40": (PROJ / "phase21_results" / "commons_test" / "gt.json", PROJ / "phase21_results" / "commons_test" / "img"),
    "test2": (HERE / "commons_test2" / "gt.json", HERE / "commons_test2" / "img"),
}
ETR_FILE = "清華科技檢驗股份有限公司歐陸環境檢驗報告.pdf"

ap = argparse.ArgumentParser()
ap.add_argument("datasets")
ap.add_argument("out")
ap.add_argument("--stage", required=True, choices=["A", "B", "C"])
A = ap.parse_args()
OUT = Path(A.out)


def find_file(src: Path, f: str) -> Path:
    """檔名可能用了 CJK 相容字（例如「聯」U+F997）：GT 寫的是標準字 → 比對 NFC 正規化後的檔名。"""
    p = src / f
    if p.exists():
        return p
    want = unicodedata.normalize("NFC", f)
    for q in src.iterdir():
        if unicodedata.normalize("NFC", q.name) == want:
            return q
    return p


def docs_of(name):
    gt, src = DATASETS[name]
    docs = json.loads(gt.read_text(encoding="utf-8"))["docs"]
    for did, g in sorted(docs.items()):
        f = ETR_FILE if name == "etr" else g["file"]
        yield did, find_file(src, f)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, default=str), encoding="utf-8")


def nv(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s or "")))


pipe = Pipeline()
log = lambda m: None                                     # noqa: E731
t_all = time.time()
for name in A.datasets.split(","):
    for did, img_path in docs_of(name):
        t = time.time()
        a_path = OUT / name / "A" / f"{did}.json"
        try:
            if A.stage == "A":
                if a_path.exists():
                    continue
                pages = []
                for img in load_document(img_path):
                    res, _ = pipe.process_page(img, True, log)    # 與網頁相同：E1–E4 → E5（放大過的頁面也用放大的影像）
                    pages.append(res)
                save(a_path, {"image": str(img_path), "pages": pages})
                print(f"A {name}/{did}: {len(pages)} 頁、E5 改了 {sum(p['summary'].get('e5_changed') or 0 for p in pages)} 欄、{time.time() - t:.0f} s", flush=True)
            elif A.stage == "B":
                b6, bw = OUT / name / "E6" / f"{did}.json", OUT / name / "E6w" / f"{did}.json"
                if b6.exists() and bw.exists():
                    continue
                pages = json.loads(a_path.read_text(encoding="utf-8"))["pages"]
                pipe.ensure_vlm(log)
                if not getattr(pipe.vlm, "_p22_cache", None):
                    orig = pipe.vlm.read_page
                    cache = {}

                    def cached(bgr, progress=lambda m: None, _o=orig, _c=cache):
                        k = hashlib.md5(bgr.tobytes()).hexdigest()
                        if k not in _c:
                            _c[k] = _o(bgr, progress)
                        return _c[k]
                    pipe.vlm.read_page = cached
                    pipe.vlm._p22_cache = cache
                out6, outw, n_rep = [], [], 0
                for img, res in zip(load_document(img_path), pages):
                    if res.get("upscale"):
                        img = runner.upscale_image(img, res["upscale"])
                    r6 = copy.deepcopy(res)
                    os.environ["E6_CROPS"] = "none"
                    pipe.fuse_page(img, r6, True, log)            # 現行部署：以 E5 為底、只補抓
                    n_rep += getattr(pipe.vlm, "last_repeat_removed", 0) or 0
                    rw = copy.deepcopy(res)
                    os.environ["E6_CROPS"] = "weak"
                    pipe.fuse_page(img, rw, False, log)           # 以 E4 為底、沒把握的欄位裁切重讀 ＋ 規則融合
                    out6.append(r6)
                    outw.append(rw)
                pipe.vlm._p22_cache.clear()
                save(b6, {"image": str(img_path), "pages": out6})
                save(bw, {"image": str(img_path), "pages": outw})
                print(f"B {name}/{did}: 補抓 {sum(p['summary'].get('n_vlm_gap') or 0 for p in out6)}、重讀 {sum(p['summary'].get('n_vlm_crops') or 0 for p in outw)} 欄、"
                      f"重複刪 {n_rep} 行、{time.time() - t:.0f} s", flush=True)
            else:
                from ocr_core import canon, decider_crop
                p_path = OUT / name / "P" / f"{did}.json"
                if p_path.exists():
                    continue
                pages = json.loads((OUT / name / "E6w" / f"{did}.json").read_text(encoding="utf-8"))["pages"]
                pipe.ensure_decider(log)
                n_arb = n_vlm = n_ver = 0
                for img, res in zip(load_document(img_path), pages):
                    if res.get("upscale"):
                        img = runner.upscale_image(img, res["upscale"])
                    for f in res["fields"]:
                        if f.get("group") == "vlm":
                            f["values"]["P"] = f["canon"]["P"] = None
                            continue
                        o = f["values"].get("E4")
                        f["values"]["P"], f["canon"]["P"] = o, f["canon"].get("E4")
                        vl = f.get("vlm") or {}
                        c = vl.get("text")
                        if vl.get("why") in (None, "agree_page", "page_only") or not c or f.get("roi") is None:
                            continue
                        if o is not None and nv(c) == nv(o):
                            continue
                        crop = decider_crop(img, f["roi"])
                        if o in (None, ""):
                            pv, _ = pipe.decider.verify(crop, f["key"], f["type"], c)
                            f["arb"] = {"kind": "verify", "vlm": c, "p_true": round(pv, 4)}
                            n_ver += 1
                            if pv >= 0.5:
                                f["values"]["P"], f["canon"]["P"] = c, (canon(f["type"], c) if f["type"] != "text" else c)
                                n_vlm += 1
                            continue
                        probs, _, mass = pipe.decider.choose(crop, f["key"], f["type"], [o, c])
                        f["arb"] = {"kind": "choose", "ocr": o, "vlm": c, "p_ocr": round(float(probs[0]), 4),
                                    "p_vlm": round(float(probs[1]), 4), "mass": round(mass, 4),
                                    "ocr_conf": (f.get("conf") or {}).get("E4")}
                        n_arb += 1
                        if probs[1] > probs[0]:
                            f["values"]["P"], f["canon"]["P"] = c, (canon(f["type"], c) if f["type"] != "text" else c)
                            n_vlm += 1
                save(p_path, {"image": str(img_path), "pages": pages})
                print(f"C {name}/{did}: 仲裁 {n_arb}、verify {n_ver}、用 VLM 的值 {n_vlm}、{time.time() - t:.0f} s", flush=True)
        except Exception as e:                           # noqa: BLE001
            import traceback
            print(f"{A.stage} {name}/{did}: 失敗 {type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}", flush=True)
print(f"合計 {time.time() - t_all:.0f} s")
