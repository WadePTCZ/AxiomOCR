"""用目前 webapp/fusion.py 的規則（與 runner.fuse_page 相同的流程），對已存的 E6 結果（含 OCRia-1 原始讀值、信心度與
整頁 markdown）重新融合，不必重跑模型。python refuse.py <webapp_dir> <e6_dir（n01.json…）> <out_dir>"""
import json, re, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, sys.argv[1])
from ocr_core import canon, fmt_ok                                                               # noqa: E402
from fusion import clean_vlm, strip_neighbors, decide, gap_units, md_units, key_text, fix_text_money, page_agrees  # noqa: E402
from layout import LABEL_VOCAB                                                                    # noqa: E402

src, out = Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
stats = {}
for p in sorted(src.glob("n[0-9][0-9].json")):
    pages = json.loads(p.read_text(encoding="utf-8"))
    units = []
    for res in pages:
        fields = [f for f in res["fields"] if f["group"] != "vlm"]
        base = next((f["vlm"]["base"] for f in fields if f.get("vlm")), "E4")
        for f in fields:
            if f["type"] == "text" and f["values"].get(base):
                f["values"][base] = fix_text_money(f["values"][base])
        pu = md_units(res.get("vlm_markdown", ""))
        page_ref = key_text("".join(pu))
        others = [f["values"].get(base) for f in fields if f["values"].get(base)]
        final = []
        for f in fields:
            o = f["values"].get(base)
            if f.get("vlm") and page_agrees(o, (f.get("conf") or {}).get(base) or 0.0, pu):
                v, why = o, "agree_page"                     # 與 runner.fuse_page 相同：整頁轉錄已確認 → 不看裁切讀值
            elif f.get("vlm"):
                c = strip_neighbors(clean_vlm(f["vlm"]["raw"]), o or "", [x for x in others if x != o])
                v, why = decide(f["type"], f["key"], o, c, (f.get("conf") or {}).get(base) or 0.0, f["vlm"]["conf"],
                                (f.get("flags") or {}).get(base) or {}, page_ref, canon, fmt_ok)
                if why.startswith("vlm") and f["type"] != "text":
                    cv = canon(f["type"], v)
                    v = f"{int(cv):,}" if f["type"] in ("int", "money") and cv and re.fullmatch(r"\d+", cv) else (cv or v)
                if f["type"] == "text":
                    v = fix_text_money(v)
            else:
                v, why = o, "geometric"
            stats[why] = stats.get(why, 0) + 1
            if v:
                final.append(v)
        gaps = gap_units(pu, final, label_vocab=LABEL_VOCAB)
        stats["gap"] = stats.get("gap", 0) + len(gaps)
        units += final + gaps
    (out / f"{p.stem}.units.json").write_text(json.dumps(units, ensure_ascii=False, indent=0), encoding="utf-8")
print(stats)
