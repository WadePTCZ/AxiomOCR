"""某個資料集上 A 對、B 錯的項目（看退步是什麼）：python losses.py <runs/資料集> [A=E4] [B=E5p]"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "webapp")); sys.path.insert(0, str(PROJ / "phase11_results"))
ds_dir = Path(sys.argv[1]); A = sys.argv[2] if len(sys.argv) > 2 else "E4"; B = sys.argv[3] if len(sys.argv) > 3 else "E5p"
import score_ntnu as SN                                # noqa: E402
from schema import extract_schema                     # noqa: E402
import re                                             # noqa: E402

src = (PROJ / "phase14_results" / "eval_foreign.py").read_text(encoding="utf-8").split("report = {}")[0]
for a in ("W = Path(sys.argv[1]); sys.path.insert(0, str(W))", 'root = Path(sys.argv[2]); S = sys.argv[3] if len(sys.argv) > 3 else "E4"',
          "out_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None"):
    src = src.replace(a, "")
ns = {}
exec(compile(src, "h", "exec"), ns)
match = ns["match"]
DOT = re.compile(r"(?<![\d.])(\d{1,3})((?:\.\d{3})+)(?![\d.])")
dots = lambda s: DOT.sub(lambda m: m.group(1) + m.group(2).replace(".", ""), s or "")
for p in sorted(ds_dir.glob("*.json")):
    if p.name.endswith(".e5p.json"):
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    ov = json.loads(p.with_name(p.stem + ".e5p.json").read_text(encoding="utf-8"))
    for i, pg in enumerate(d["pages"]):
        for f in pg["fields"]:
            f["values"]["E5p"] = f["values"].get("E4"); f["canon"]["E5p"] = f["canon"].get("E4")
            if (f.get("kb_info") or {}).get("E4") is not None:
                f["kb_info"]["E5p"] = f["kb_info"]["E4"]
        for fid, ch in ov["pages"][i].items():
            pg["fields"][int(fid)]["values"]["E5p"] = ch["value"]
    units = {s: [dots(f["values"][s]) for pg in d["pages"] for f in pg["fields"] if f["values"].get(s)] for s in (A, B)}
    gt = [{"k": k, "v": dots(v), "src": "P"} for k, v in d["values"]]
    ra, rb = SN.score_doc(gt, units[A]), SN.score_doc(gt, units[B])
    for x, y in zip(ra, rb):
        if x["exact"] and not y["exact"]:
            print(f"[values] {p.stem} {x['k']}: GT={x['v']!r}  {B} 最接近={y['best']!r}")
    if d["slots"] and d["pages"]:
        sa = {s["key"]: s.get("value") for s in extract_schema(d["pages"][0], A)["slots"]}
        sb = {s["key"]: s.get("value") for s in extract_schema(d["pages"][0], B)["slots"]}
        for slot, vs in d["slots"].items():
            vs = [v for v in vs if v]
            if vs and any(match(slot, sa.get(slot), v)[0] for v in vs) and not any(match(slot, sb.get(slot), v)[0] for v in vs):
                print(f"[slots]  {p.stem} {slot}: GT={vs[0]!r}  {A}={sa.get(slot)!r}  {B}={sb.get(slot)!r}")
