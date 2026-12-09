"""真實文件的全文字元準確率：每個 GT 文字項目，找辨識結果中最接近的一個欄位值（編輯距離最小），
字元準確率 = max(0, 1 − 編輯距離 / GT 字數)；另外統計完全相同的項目數。
比較前去掉空白、全形括號轉半形、簡體轉繁體不做（看的是使用者實際看到的字）。
python score_text.py <gt_text.json> <result.json> [<result.json> ...]"""
import json
import sys
from rapidfuzz.distance import Levenshtein

sys.stdout.reconfigure(encoding="utf-8")


def norm(s):
    return (s or "").replace(" ", "").replace("（", "(").replace("）", ")").replace("√", "V").replace("✓", "V")


gt = json.load(open(sys.argv[1], encoding="utf-8"))["items"]
for path in sys.argv[2:]:
    res = json.load(open(path, encoding="utf-8"))
    res = res["pages"][0] if "pages" in res else res
    systems = [s for s in ("E1", "E1b", "E2", "E3", "E4", "E5") if any(f["values"].get(s) for f in res["fields"])]
    print(f"== {path}")
    rows = {s: [] for s in systems}
    for name, g in gt:
        gn = norm(g)
        line = []
        for s in systems:
            vals = [norm(f["values"].get(s)) for f in res["fields"] if f["values"].get(s)]
            best = min(vals, key=lambda v: Levenshtein.distance(v, gn), default="")
            acc = max(0.0, 1 - Levenshtein.distance(best, gn) / len(gn))
            rows[s].append((acc, best == gn))
            line.append(f"{s}={acc:.2f}{'✓' if best == gn else ''}")
        print(f"   {name:<8} {g[:22]:<24} " + " ".join(line))
    for s in systems:
        accs = [a for a, _ in rows[s]]
        print(f"   {s}: 字元準確率 {100 * sum(accs) / len(accs):.1f}%  完全正確 {sum(e for _, e in rows[s])}/{len(accs)}")
