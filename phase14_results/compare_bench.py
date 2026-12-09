"""比較兩個 bench_paddle.py 的輸出：整頁 OCR 的行數 / 文字是否相同、rec_only 的文字與分數差異。
python compare_bench.py <a.json> <b.json>"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
A = json.load(open(sys.argv[1], encoding="utf-8"))
B = json.load(open(sys.argv[2], encoding="utf-8"))
print("A", A["config"], "\nB", B["config"])
for k in A["images"]:
    if k not in B["images"]:
        continue
    a, b = A["images"][k], B["images"][k]
    ta = [t for t, _ in a["lines"]]; tb = [t for t, _ in b["lines"]]
    same_lines = sum(x == y for x, y in zip(ta, tb))
    ra = [r[0] for r in a["recs"]]; rb = [r[0] for r in b["recs"]]
    same_rec = sum(x == y for x, y in zip(ra, rb))
    dsc = [abs(x[1] - y[1]) for x, y in zip(a["recs"], b["recs"])]
    print(f"{k}: 行數 {len(ta)} / {len(tb)}；整頁文字相同 {same_lines}/{min(len(ta), len(tb))}；"
          f"rec 文字相同 {same_rec}/{min(len(ra), len(rb))}；分數差 最大 {max(dsc or [0]):.4f} 平均 {sum(dsc) / max(1, len(dsc)):.5f}；"
          f"時間 整頁 {a['page_s']} → {b['page_s']} s、rec {a['rec_s']} → {b['rec_s']} s")
    for x, y in zip(ta, tb):
        if x != y:
            print("   整頁不同:", repr(x), "→", repr(y))
    for x, y in zip(ra, rb):
        if x != y:
            print("   rec 不同:", repr(x), "→", repr(y))
