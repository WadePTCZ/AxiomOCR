"""離線模擬 E6 雙讀者融合（使用 webapp/fusion.py 的同一套規則）：
我們的欄位值（E4）＋ OCRia-1 逐欄位裁切重讀（crops.json）＋（可選）OCRia-1 整頁轉錄補漏。
python fuse_sim.py <webapp_dir> <ours_dir> <crops.json> <ocria_page_dir> <out_dir> <ours|vlm|fuse|fusegap>"""
import json, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, sys.argv[1])
from ocr_core import canon, fmt_ok                                   # noqa: E402
from fusion import DESC, strip_neighbors, fuse_value, gap_units     # noqa: E402

ours_dir, crops, page_dir, out = Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")), \
    Path(sys.argv[4]), Path(sys.argv[5])
mode = sys.argv[6]
out.mkdir(parents=True, exist_ok=True)
stats = {}
for d, items in crops.items():
    pages = json.loads((ours_dir / f"{d}.json").read_text(encoding="utf-8"))
    fmap = {(pi, f["id"]): f for pi, pg in enumerate(pages) for f in pg["fields"]}
    others = [f["values"]["E4"] for pg in pages for f in pg["fields"] if f["values"]["E4"]]
    units = []
    for it in items:
        f = fmap[(it["page"], it["id"])]
        o = f["values"]["E4"] or ""
        c = "" if len(DESC.findall(it["vlm"])) >= 2 else it["vlm"]
        c = strip_neighbors(c, o, [x for x in others if x != o])
        conf = f["tracks"][0]["score"] if f["tracks"] else 0.0
        if mode == "ours":
            v, why = o, "ours"
        elif mode == "vlm":
            v, why = (c or o), "vlm"
        else:
            v, why = fuse_value(f["type"], f["key"], o, c, canon, fmt_ok, conf)
        stats[why] = stats.get(why, 0) + 1
        if v:
            units.append(v)
    if mode == "fusegap":
        pu = json.loads((page_dir / f"{d}.units.json").read_text(encoding="utf-8"))
        g = gap_units(pu, units)
        stats["gap"] = stats.get("gap", 0) + len(g)
        units += g
    (out / f"{d}.units.json").write_text(json.dumps(units, ensure_ascii=False, indent=0), encoding="utf-8")
print(mode, stats)
