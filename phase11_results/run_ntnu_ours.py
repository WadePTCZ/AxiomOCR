"""師大 10 張單據跑我們的 webapp 管線（與網頁相同：load_document 會把並排的兩聯切開），存每張的結果 JSON 與 units。
python run_ntnu_ours.py <webapp_dir> <ntnu_dir（n01.png…）> <out_dir> [E4|E5|E6|E6d]
  E6 = E4 ＋ OCRia-1 雙讀者融合；E6d = E5（決策模型）＋ 融合。兩階段：先全部跑 E1–E5，再載入 OCRia-1 全部融合（每個模型只載入一次）。
units = 每個欄位顯示給使用者的值（依輸出順序），給 score_ntnu.py 評分。"""
import json, os, sys, time
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE"); os.environ.setdefault("FLAGS_use_mkldnn", "0")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, sys.argv[1])
from runner import Pipeline, load_document

src, out = Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
method = sys.argv[4] if len(sys.argv) > 4 else "E4"
use_dec, use_vlm = method in ("E5", "E6d"), method.startswith("E6")
show = "E6" if use_vlm else method
pipe = Pipeline()
times, docs = {}, {}
for p in sorted(src.glob("n[0-9][0-9].png")):
    t = time.perf_counter()
    pages = load_document(p)
    ph1 = out / f"{p.stem}.phase1.json"                 # 第一階段結果先存檔：第二階段失敗時可以直接續跑
    if ph1.exists():
        docs[p.stem] = (pages, json.loads(ph1.read_text(encoding="utf-8")))
        times[p.stem] = {"E1-E5": None}
        continue
    docs[p.stem] = (pages, [pipe.process_page(img, use_dec, lambda m: None)[0] for img in pages])
    ph1.write_text(json.dumps(docs[p.stem][1], ensure_ascii=False), encoding="utf-8")
    times[p.stem] = {"E1-E5": round(time.perf_counter() - t, 1)}
    print(f"{p.stem}: {len(pages)} 頁, E1–E5 {times[p.stem]['E1-E5']} s", flush=True)
if use_vlm:
    for d, (pages, res_all) in docs.items():
        t = time.perf_counter()
        for img, res in zip(pages, res_all):
            pipe.fuse_page(img, res, use_dec, lambda m: None)
        times[d]["E6"] = round(time.perf_counter() - t, 1)
        print(f"{d}: E6 {times[d]['E6']} s, 補抓 {sum(r['summary'].get('n_vlm_gap', 0) for r in res_all)}", flush=True)
base = "E5" if use_dec else "E4"
for d, (pages, res_all) in docs.items():
    units = [f["values"][show] for r in res_all for f in r["fields"] if f["values"].get(show)]
    (out / f"{d}.json").write_text(json.dumps(res_all, ensure_ascii=False), encoding="utf-8")
    (out / f"{d}.units.json").write_text(json.dumps(units, ensure_ascii=False, indent=0), encoding="utf-8")
    if use_vlm:                                    # 同一次執行也存融合前（E4 / E5）的結果，分開評分
        ob = out.parent / f"{out.name}_{base}"; ob.mkdir(exist_ok=True)
        ub = [f["values"][base] for r in res_all for f in r["fields"] if f["values"].get(base)]
        (ob / f"{d}.units.json").write_text(json.dumps(ub, ensure_ascii=False, indent=0), encoding="utf-8")
(out / "_times.json").write_text(json.dumps(times, ensure_ascii=False), encoding="utf-8")
