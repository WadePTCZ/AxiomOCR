"""Phase 22 ③：決策模型重評的評分（decider_eval.py 的輸出）。
python -I dec_eval.py <dec 資料夾> <輸出.json>
系統：E4（A, E4）、E5（A, E5）、E6（E6, E6）、E6w（E6w, E6）、P（P, P）
- 師大 10 張：核銷固定欄位（值對且放對欄位；phase14_results/eval_schema.py）＋ 原本的「值出現在輸出裡」（score_ntnu.py 的 exact）
- 台灣 15 / 環境檢驗報告 / 測試集 40（已看過）：strict_eval.py（配對、核銷欄位；寬鬆與嚴格）
- 每個系統對 E4 的逐項成對比較（McNemar 精確檢定）；P 的仲裁統計；每頁時間。
schema 用現在的程式（webapp/）重算：比較的是「值」，同一份 schema 程式。"""
import json
import os
import re
import subprocess
import sys
from math import comb
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
DEC = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
ONLY = sys.argv[3].split(",") if len(sys.argv) > 3 else ["tw15", "etr", "test40", "ntnu"]
PY = sys.executable
SYS = {"E4": ("A", "E4"), "E5": ("A", "E5"), "E6": ("E6", "E6"), "E6w": ("E6w", "E6"), "P": ("P", "P")}
GT = {"tw15": PROJ / "phase20_results" / "tw_gt.json", "etr": HERE / "etr" / "etr_gt.json",
      "test40": PROJ / "phase21_results" / "commons_test" / "gt.json", "test2": HERE / "commons_test2" / "gt.json"}
env = dict(os.environ, WEBAPP=str(PROJ / "webapp"), PYTHONIOENCODING="utf-8")


def mcnemar(a, b):
    ks = [k for k in a if k in b]
    B = sum(a[k] and not b[k] for k in ks)
    C = sum(b[k] and not a[k] for k in ks)
    n = B + C
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(B, C) + 1)) / 2 ** n) if n else 1.0
    return {"n": len(ks), "base": sum(a[k] for k in ks), "new": sum(b[k] for k in ks), "broken": B, "fixed": C, "p": p}


res = {}
# ---- 台灣 15 / 環境檢驗報告 / 測試集 40
for ds, gt in GT.items():
    if ds not in ONLY:
        continue
    res[ds] = {}
    for name, (sub, sysk) in SYS.items():
        d = DEC / ds / sub
        if not d.is_dir():
            continue
        o = DEC / "_eval" / f"{ds}_{name}.json"
        o.parent.mkdir(exist_ok=True)
        subprocess.run([PY, "-I", str(HERE / "strict_eval.py"), f"{ds}_{name}", "--gt", str(gt), "--runs", str(d), "--sys", sysk,
                        "--out", str(o)], env=env, capture_output=True)
        r = json.loads(o.read_text(encoding="utf-8"))
        res[ds][name] = {k: r[k] for k in ("pairs", "sys_pairs", "fields", "pair_recall_lenient", "pair_recall_strict",
                                           "pair_precision_strict", "field_lenient", "field_strict", "docs_pairs_all_strict")}
        res[ds][name]["_items"] = r["items"]
    base = res[ds]["E4"]["_items"]
    for name in res[ds]:
        it = res[ds][name]["_items"]
        res[ds][name]["vs_E4_pairs"] = mcnemar({k: v for k, v in base.items() if "|pair|" in k}, {k: v for k, v in it.items() if "|pair|" in k})
        res[ds][name]["vs_E4_fields"] = mcnemar({k: v for k, v in base.items() if "|field|" in k}, {k: v for k, v in it.items() if "|field|" in k})
    for name in res[ds]:
        res[ds][name].pop("_items")

# ---- 師大 10 張
items = {}
for name, (sub, sysk) in (SYS.items() if "ntnu" in ONLY else []):
    res.setdefault("ntnu", {})
    src = DEC / "ntnu" / sub
    if not src.is_dir():
        continue
    ld = DEC / "_eval" / "ntnu_list" / name
    ud = DEC / "_eval" / "ntnu_units" / name
    ld.mkdir(parents=True, exist_ok=True)
    ud.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.glob("n*.json")):
        pages = json.loads(p.read_text(encoding="utf-8"))["pages"]
        (ld / p.name).write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
        units = [f["values"][sysk] for r in pages for f in r["fields"] if f["values"].get(sysk)]
        (ud / f"{p.stem}.units.json").write_text(json.dumps(units, ensure_ascii=False), encoding="utf-8")
    so = DEC / "_eval" / f"ntnu_slots_{name}.json"
    subprocess.run([PY, "-I", str(PROJ / "phase14_results" / "eval_schema.py"), str(PROJ / "webapp"), str(ld),
                    str(PROJ / "phase11_results" / "gt_ntnu.json"), sysk, str(so)], env=env, capture_output=True)
    uo = DEC / "_eval" / f"ntnu_units_{name}.json"
    subprocess.run([PY, "-I", str(PROJ / "phase11_results" / "score_ntnu.py"), str(PROJ / "phase11_results" / "gt_ntnu.json"), str(ud),
                    str(uo)], env=env, capture_output=True)
    sl = json.loads(so.read_text(encoding="utf-8"))
    un = json.loads(uo.read_text(encoding="utf-8"))
    tot = sl["total"]
    n = sum(tot.values())
    items[name] = {f"{r[0]}|{r[1]}": r[5] == "ok" for r in sl["rows"] if r[5] != "n/a"}
    res["ntnu"][name] = {"slots_ok": tot["ok"], "slots_n": n, "slots_acc": tot["ok"] / max(1, n),
                         "units_exact": un["summary"]["certain"]["exact"], "units_n": un["summary"]["certain"]["n"]}
for name in res.get("ntnu", {}):
    res["ntnu"][name]["vs_E4_slots"] = mcnemar(items["E4"], items[name])

# ---- P 的仲裁統計、時間
arb = {"choose": 0, "verify": 0, "used_vlm": 0, "p_vlm_hist": []}
timing = {"E5": [], "E6_none": [], "E6w": []}
for ds in ONLY:
    for p in sorted((DEC / ds / "P").glob("*.json")):
        for pg in json.loads(p.read_text(encoding="utf-8"))["pages"]:
            for f in pg["fields"]:
                a = f.get("arb")
                if not a:
                    continue
                arb[a["kind"]] += 1
                if a["kind"] == "choose":
                    arb["p_vlm_hist"].append(a["p_vlm"])
                    arb["used_vlm"] += a["p_vlm"] > a["p_ocr"]
                else:
                    arb["used_vlm"] += a["p_true"] >= 0.5
    for p in sorted((DEC / ds / "A").glob("*.json")):
        for pg in json.loads(p.read_text(encoding="utf-8"))["pages"]:
            timing["E5"].append(pg["summary"]["timing"].get("E5 決策模型") or 0)
    for sub, key in (("E6", "E6_none"), ("E6w", "E6w")):
        for p in sorted((DEC / ds / sub).glob("*.json")):
            for pg in json.loads(p.read_text(encoding="utf-8"))["pages"]:
                timing[key].append(pg["summary"]["timing"].get("E6 OCRia-1 重讀 + 整頁") or 0)
med = lambda v: sorted(v)[len(v) // 2] if v else None     # noqa: E731  上中位數（與 measure.py 相同）
res["arbitration"] = {k: v for k, v in arb.items() if k != "p_vlm_hist"}
res["timing_median_s"] = {k: med(v) for k, v in timing.items()}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

if "test2" in res:                                       # 簡報用的句子（第二批）
    t = res["test2"]
    res["bullets"] = [f"核銷欄位（嚴格）：E4 {t['E4']['field_strict'] * 100:.1f}%；P（使用者的設計）{t['P']['field_strict'] * 100:.1f}%"
                      f"（+{t['P']['vs_E4_fields']['fixed']} / −{t['P']['vs_E4_fields']['broken']}，p = {t['P']['vs_E4_fields']['p']:.2g}）；"
                      f"E6 {t['E6']['field_strict'] * 100:.1f}%、E6w {t['E6w']['field_strict'] * 100:.1f}%、E5 {t['E5']['field_strict'] * 100:.1f}%",
                      "配對：五個系統" + ("完全相同" if len({round(t[k]['pair_recall_strict'], 6) for k in t}) == 1 else "略有不同") + "（連結在 E1 的文字行上做）",
                      f"P 仲裁 {res['arbitration']['choose']} 次、改用 VLM 的值 {res['arbitration']['used_vlm']} 次；每頁 E6 中位數 {res['timing_median_s']['E6_none']} s"]
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
for ds in ONLY:
    print(f"== {ds}")
    for name, r in res.get(ds, {}).items():
        if ds == "ntnu":
            v = r["vs_E4_slots"]
            print(f"  {name:4s} 固定欄位 {r['slots_ok']}/{r['slots_n']} = {r['slots_acc']:.1%}｜值出現在輸出 {r['units_exact']:.1%}（{r['units_n']}）"
                  f"｜vs E4：改好 {v['fixed']} 改壞 {v['broken']} p = {v['p']:.3g}")
        else:
            v, w = r["vs_E4_pairs"], r["vs_E4_fields"]
            print(f"  {name:4s} 配對 嚴格 {r['pair_recall_strict']:.1%}（寬鬆 {r['pair_recall_lenient']:.1%}）精確率 {r['pair_precision_strict']:.1%}｜"
                  f"核銷欄位 嚴格 {r['field_strict']:.1%}｜vs E4 配對 +{v['fixed']}/−{v['broken']} p={v['p']:.3g}、欄位 +{w['fixed']}/−{w['broken']} p={w['p']:.3g}")
print("仲裁：", res["arbitration"], "｜每頁時間中位數（秒）：", res["timing_median_s"])
