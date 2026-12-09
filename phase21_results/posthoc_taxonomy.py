"""事後（測試集評分之後）：Phase 21 版 356 組配對的分類，與 eval_tw21.py 的對錯一致（items）。
python -I taxonomy2.py <phase21_results> <out.json>"""
import json, sys, os, re, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
P = Path(sys.argv[1])
sys.path.insert(0, str(P / "frozen" / "p21_webapp"))
os.environ.setdefault("KV_MODE", "conf")
from schema import extract_schema
from trad import to_trad
from rapidfuzz import fuzz
GT = json.loads((P / "commons_test" / "gt.json").read_text(encoding="utf-8"))["docs"]
E = json.loads((P / "eval_test.json").read_text(encoding="utf-8"))
ITEMS = E["test_p21"]["items"]
DEV = json.loads((P / "eval_tw21.json").read_text(encoding="utf-8"))["tw15_cb"]
def nz(t):
    t = unicodedata.normalize("NFKC", to_trad(str(t or ""))).replace("臺", "台")
    t = re.sub(r"[(（]\s*股\s*[)）]", "股份有限", t)
    return re.sub(r"[\s:：,，.。()（）\-－/]", "", t).lower()
cat = defaultdict(Counter); ex = defaultdict(list)
for did, g in sorted(GT.items()):
    st = g.get("stratum", did[:2])
    d = json.loads((P / "test_runs" / "p21" / f"{Path(g['file']).stem}.json").read_text(encoding="utf-8"))
    pairs = [p for pg in d["pages"] for p in (extract_schema(pg, "E4").get("pairs") or [])]
    lines = [nz(ln["text"]) for pg in d["pages"] for ln in pg.get("lines") or []]
    for j, gp in enumerate(g.get("pairs") or []):
        v = gp.get("value")
        if v in (None, "") or "□" in str(v) or len(str(v)) > 40:
            continue
        ok = ITEMS[f"{did}|pair|{j}|{gp['key']}"]
        k, vv = nz(gp["key"]), nz(v)
        anyk = [p for p in pairs if fuzz.ratio(nz(p["key"]), k) >= 70]
        hit = [p for p in anyk if p.get("value")]
        if ok:
            c = "正確"
        elif hit:
            c = "key 找到、值錯"
        elif anyk:
            c = "key 有、值被清空"
        elif any(k in ln and vv in ln for ln in lines):
            c = "沒配對：key 與值在同一行"
        elif any(k in ln for ln in lines):
            c = "沒配對：值在別行"
        else:
            c = "沒配對：key 不在 OCR 文字裡"
        cat[st][c] += 1
        if c != "正確" and len(ex[c]) < 12:
            ex[c].append(f"{did}:{gp['key']}={v}")
tot = sum((c for c in cat.values()), Counter())
r = E["test_p21"]
res = {"note": "事後分析：看了測試輸出之後；不改變預先登記的結果", "by_stratum": {k: dict(v) for k, v in cat.items()}, "total": dict(tot),
       "examples": ex,
       "readable": {"test_value": r["pair_value_readable"], "test_key": r["pair_key_found"], "test_ok": r["pair_ok"],
                    "dev_value": DEV["pair_value_readable"], "dev_key": DEV["pair_key_found"], "dev_ok": DEV["pair_ok"]}}
Path(sys.argv[2]).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("TOTAL", dict(tot), sum(tot.values()))
for st, c in sorted(cat.items()):
    print(st, dict(c))
