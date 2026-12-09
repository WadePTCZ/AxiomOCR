"""師大 10 張用 Phase 17 的程式跑 E1–E5（E5 知識層優先 ＋ 手寫日期補框）＋ E6（OCRia-1），與網頁相同的兩階段：
先全部頁面 E1–E5（決策模型在 GPU），再關掉決策模型、載入 OCRia-1 全部融合。量換模型的時間，評分 E4 / E5 / E6。
python run_ntnu_e6.py <out_dir>"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "webapp")); sys.path.insert(0, str(PROJ / "phase11_results"))
from runner import Pipeline, load_document      # noqa: E402
import score_ntnu as SN                         # noqa: E402

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
gt = json.loads((PROJ / "phase11_results" / "gt_ntnu.json").read_text(encoding="utf-8"))
pipe = Pipeline()
docs, t_all = {}, time.time()
for did in gt["docs"]:
    pages = load_document(PROJ / "phase11_results" / "ntnu_images" / f"{did}.png")
    t = time.perf_counter()
    docs[did] = (pages, [pipe.process_page(img, True, lambda m: None)[0] for img in pages])
    print(f"{did}: E1–E5 {time.perf_counter() - t:.1f} s", flush=True)
t = time.perf_counter()
pipe.ensure_vlm(lambda m: None)                 # 關掉決策模型 worker → 載入 OCRia-1（含編譯）
swap_to_vlm = time.perf_counter() - t
print(f"換模型（決策模型 → OCRia-1，含載入 ＋ 編譯）：{swap_to_vlm:.1f} s", flush=True)
for did, (pages, res_all) in docs.items():
    t = time.perf_counter()
    for img, res in zip(pages, res_all):
        pipe.fuse_page(img, res, True, lambda m: None)
    print(f"{did}: E6 {time.perf_counter() - t:.1f} s", flush=True)
t = time.perf_counter()
pipe.ensure_decider(lambda m: None)             # 換回決策模型（下一份文件的 E5）
swap_to_dec = time.perf_counter() - t
print(f"換模型（OCRia-1 → 決策模型）：{swap_to_dec:.1f} s", flush=True)
summ = {"swap_to_vlm_s": round(swap_to_vlm, 1), "swap_to_decider_s": round(swap_to_dec, 1), "total_min": round((time.time() - t_all) / 60, 1)}
rows = {s: [] for s in ("E4", "E5", "E6")}
for did, (pages, res_all) in docs.items():
    (out / f"{did}.json").write_text(json.dumps(res_all, ensure_ascii=False), encoding="utf-8")
    for s in rows:
        units = [f["values"][s] for r in res_all for f in r["fields"] if f["values"].get(s)]
        rows[s] += [r for r in SN.score_doc(gt["docs"][did]["fields"], units)]
for s, rs in rows.items():
    c = SN.summarize(rs)["certain"]
    summ[s] = {"n": c["n"], "exact": c["exact"], "cover": c["cover"], "char": c["char"]}
    print(f"{s}: 確定欄位 {c['n']}：exact {c['exact']:.2%}  cover {c['cover']:.2%}  char {c['char']:.2%}")
(HERE / "ntnu_e6_p17.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
