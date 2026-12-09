"""兩次師大執行的 E4 比較（加速後端 vs 參考）：182 個確定欄位的 exact、逐欄差異、每份時間。
python cmp_runs.py <參考 runs/NTNU> <比較 runs/NTNU> [系統 E4]"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "phase11_results"))
import score_ntnu as SN                                      # noqa: E402

A, B = Path(sys.argv[1]), Path(sys.argv[2]); S = sys.argv[3] if len(sys.argv) > 3 else "E4"
tot = {"A": 0, "B": 0, "n": 0}
a_only, b_only, diff_fields, nf, secs = [], [], 0, 0, []
for pa in sorted(A.glob("n??.json")):
    pb = B / pa.name
    if not pb.exists():
        continue
    da, db = json.loads(pa.read_text(encoding="utf-8")), json.loads(pb.read_text(encoding="utf-8"))
    secs.append(db["sec"])
    ua = [f["values"][S] for pg in da["pages"] for f in pg["fields"] if f["values"].get(S)]
    ub = [f["values"][S] for pg in db["pages"] for f in pg["fields"] if f["values"].get(S)]
    ra, rb = SN.score_doc(da["values"], ua), SN.score_doc(db["values"], ub)
    for x, y in zip(ra, rb):
        if x["flags"]:
            continue
        tot["n"] += 1; tot["A"] += x["exact"]; tot["B"] += y["exact"]
        if x["exact"] and not y["exact"]:
            a_only.append((pa.stem, x["k"], x["v"]))
        if y["exact"] and not x["exact"]:
            b_only.append((pa.stem, x["k"], x["v"]))
    va = {(pi, f["key"]): f["values"].get(S) for pi, pg in enumerate(da["pages"]) for f in pg["fields"]}
    vb = {(pi, f["key"]): f["values"].get(S) for pi, pg in enumerate(db["pages"]) for f in pg["fields"]}
    nf += len(set(va) | set(vb))
    diff_fields += sum(va.get(k) != vb.get(k) for k in set(va) | set(vb))
print(f"182 欄：參考 {tot['A']}/{tot['n']} = {tot['A'] / tot['n']:.2%}；比較 {tot['B']}/{tot['n']} = {tot['B'] / tot['n']:.2%}；"
      f"參考對比較錯 {a_only}；比較對參考錯 {b_only}")
print(f"所有欄位的 {S} 值不同：{diff_fields} / {nf}；比較的時間 平均 {sum(secs) / len(secs):.1f} s / 份（第一份含載入 {secs[0]:.1f} s）")
