"""Phase 32（171d）：PaddleOCR 的印章文字辨識（SealRecognition：PP-DocLayout-L 找章 → PP-OCRv4_server_seal_det 彎曲文字偵測 → 辨識）沒用過 →
量它能不能讀出章上的字。台灣 24 份（Phase 23 的使用者 GT）裡「章 / 簽名 / 手寫」類的 31 個值（gt_eval.kind_of = stamp），現行（E4、含環狀章展開）讀得到 15 個。
文件前處理關掉（A/B 顯示會變差）；辨識用部署的 PP-OCRv6 medium rec。
  output/runtime/py312gpu/python.exe -I seal_eval.py run   → D:/p32/seal/<id>.json（每頁的章文字）
  python -I seal_eval.py score                              → seal_eval.json：章類 GT 值讀得到（現行 vs 現行 ∪ 印章辨識）"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
OUT = Path("D:/p32/seal_nolayout" if "--no-layout" in sys.argv else "D:/p32/seal")
LIST = Path("D:/p32/vl18/lists/tw24.json")


def run():
    sys.path.append("D:/p32/vl18/site")
    sys.path.insert(0, str(PROJ / "webapp"))
    import time
    from model_paths import paddle_dir
    from runner import load_document
    from paddleocr import SealRecognition
    pipe = SealRecognition(use_doc_orientation_classify=False, use_doc_unwarping=False,
                           use_layout_detection="--no-layout" not in sys.argv,          # 探索（事後）：不找章區、整頁跑印章文字偵測
                           text_recognition_model_name="PP-OCRv6_medium_rec", text_recognition_model_dir=paddle_dir("PP-OCRv6_medium_rec"))
    OUT.mkdir(parents=True, exist_ok=True)
    for it in json.loads(LIST.read_text(encoding="utf-8")):
        f = OUT / f"{it['id']}.json"
        if f.exists():
            continue
        t = time.time()
        pages = []
        for im in load_document(Path(it["image"])):
            for r in pipe.predict(im):
                j = r.json.get("res", r.json)
                texts = [x for s in j.get("seal_res_list") or [] for x in (s.get("rec_texts") or [])]
                pages.append({"seals": len(j.get("seal_res_list") or []), "texts": texts})
        f.write_text(json.dumps({"pages": pages, "sec": round(time.time() - t, 2)}, ensure_ascii=False), encoding="utf-8")
        print(f"{it['id'][:20]}: 章 {sum(p['seals'] for p in pages)}、{time.time() - t:.1f} s", flush=True)


def score():
    """現行 = gt_eval（Phase 23 的評分器）在 D4 關的台灣開發集輸出上的「讀得到」（tw_dev_off.json 的 per_field）；
    ＋ 印章辨識 = 現行讀得到，或（正規化同 gt_eval.nz）出現在印章辨識的文字裡。"""
    import re
    import unicodedata
    sys.path.insert(0, str(PROJ / "webapp"))
    from trad import to_trad

    def nz(t):                                              # = gt_eval.nz
        t = unicodedata.normalize("NFKC", to_trad(str(t or ""))).replace("臺", "台")
        return re.sub(r"[\s:：,，.。()（）\-－/·・、]", "", t).lower()

    def leaves(x, pth=""):                                  # = gt_eval.leaves
        if isinstance(x, dict):
            for k, v in x.items():
                yield from leaves(v, f"{pth}.{k}" if pth else k)
        elif isinstance(x, list):
            for v in x:
                yield from leaves(v, pth + "[]")
        elif x not in (None, ""):
            yield pth, x
    gts = {"ntnu": PROJ / "參考資料" / "國立臺灣師範大學" / "GT", "tw": PROJ / "參考資料" / "台灣發票收據" / "GT"}
    base = json.loads((HERE / "tw_dev_off.json").read_text(encoding="utf-8"))
    seal = {}
    for it in json.loads(LIST.read_text(encoding="utf-8")):
        sf = OUT / f"{it['id']}.json"
        if sf.exists():
            stem = unicodedata.normalize("NFC", Path(it["gt"]).stem)
            seal[stem] = nz(" ".join(t for pg in json.loads(sf.read_text(encoding="utf-8"))["pages"] for t in pg["texts"]))
    n = r0 = r1 = 0
    for pf in base["per_field"]:
        if pf["kind"] != "stamp":
            continue
        tag, stem = pf["doc"].split("/", 1)
        if stem not in seal:
            continue
        gt = json.loads(next(f for f in gts[tag].glob("*.json") if unicodedata.normalize("NFC", f.stem) == stem).read_text(encoding="utf-8"))
        v = list(leaves(gt))[pf["i"]][1]
        a = bool(pf["read"])
        b = a or (bool(nz(v)) and nz(v) in seal[stem])
        n += 1; r0 += a; r1 += b
    res = {"n_stamp_values": n, "current": r0, "with_seal": r1, "docs_with_seal_output": len(seal)}
    print(json.dumps(res, ensure_ascii=False))
    (HERE / ("seal_eval_nolayout.json" if "--no-layout" in sys.argv else "seal_eval.json")).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    run() if "run" in sys.argv[1:] else score()
