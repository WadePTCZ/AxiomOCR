"""Phase 21 ①：把兩個標註子代理的 GT（gt_s1s2.json、gt_s3s4.json）合併成 commons_test/gt.json（格式同 phase20_results/tw_gt.json：
docs 以檔名主幹為 key）。只印數量，不印內容（評測前不看測試集的值）。
python -I merge_gt.py"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parent / "commons_test"
docs, excluded, notes = {}, [], []
for name in ("gt_s1s2.json", "gt_s3s4.json"):
    g = json.loads((D / name).read_text(encoding="utf-8"))
    for d in g["docs"]:
        stem = Path(d["file"]).stem
        assert stem not in docs, stem
        docs[stem] = d
    excluded += g.get("excluded") or []
    if g.get("note"):
        notes.append(f"{g.get('labeler')}: {g['note']}")
    assert not any((g.get("short") or {}).values()), (name, g.get("short"))
out = {"note": "Phase 21 測試集（Wikimedia Commons 台灣單據，標準縮圖）。規則：PROTOCOL.md；標註者只看圖。" + (" 標註者說明：" + " ／ ".join(notes) if notes else ""),
       "docs": dict(sorted(docs.items())), "excluded": excluded}
(D / "gt.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("docs", len(docs), dict(Counter(d["stratum"] for d in docs.values())))
print("excluded", len(excluded), dict(Counter(e.get("stratum") for e in excluded)))
print("pairs", sum(len(d.get("pairs") or []) for d in docs.values()),
      "scored pairs (value 非空、無 □、≤ 40 字)", sum(1 for d in docs.values() for p in d.get("pairs") or []
                                                if p.get("value") not in (None, "") and "□" not in str(p["value"]) and len(str(p["value"])) <= 40))
print("fields", sum(len(d.get("fields") or {}) for d in docs.values()))
print("doc_type", dict(Counter(d.get("doc_type") for d in docs.values())))
