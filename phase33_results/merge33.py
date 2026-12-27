"""Phase 33（193）：兩個系統的配對合併（A 為主；B 只補「值的位置 A 沒有用到」的配對）。只在 val 上比較，選中的方式寫進 PROTOCOL8 §G。
python -I merge33.py --a A.json --b B.json --out C.json [--ds tw]（--ds 以外的資料集照用 A）"""
import argparse
import json
from pathlib import Path


def inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def hit(bs, cs, th=0.3):
    """bs 的面積有 ≥ th 落在 cs（框的清單）裡"""
    t = sum(max(1.0, (b[2] - b[0]) * (b[3] - b[1])) for b in bs)
    return sum(max((inter(b, c) for c in cs), default=0.0) for b in bs) / t >= th


def merge(A, B):
    out = list(A)
    for q in B:
        used = [c for p in out if p["page"] == q["page"] for c in p["vb"]]
        keys = [c for p in A if p["page"] == q["page"] for c in p["kb"]]
        if not hit(q["vb"], used) and not hit(q["vb"], keys):
            out.append(q)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ds", default="")
    a = ap.parse_args()
    A, B = (json.loads(Path(f).read_text(encoding="utf-8")) for f in (a.a, a.b))
    C = {k: merge(A.get(k, []), B.get(k, [])) if not a.ds or k.split("|")[0] in a.ds.split(",") else A.get(k, []) for k in {*A, *B}}
    Path(a.out).write_text(json.dumps(C, ensure_ascii=False), encoding="utf-8")
