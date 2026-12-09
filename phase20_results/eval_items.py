"""Phase 20（119）：明細（品項）的評估 —— CORD test 的 menu GT vs schema 的 items（E4）。
GT：每個 menu 群組（group_id）的品名（menu.nm）、數量（menu.cnt）、金額（menu.price）。
預測：extract_schema(page, "E4")["items"]：part / desc / spec（品名）、qty、amount（或 price）。
比對（貪婪，一對一）：品名相似（rapidfuzz ratio ≥ 80，去空白小寫）→ 品名找到；再加金額數值相同（印尼的 45.000 = 45000）→ 完全對。
python -I eval_items.py [標籤] → phase20_results/eval_items.json"""
import glob
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

from rapidfuzz import fuzz

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "webapp"))
from schema import extract_schema                         # noqa: E402

TAG = sys.argv[1] if len(sys.argv) > 1 else "base"
nz = lambda t: re.sub(r"[^0-9a-z]", "", (t or "").lower())


def num(t):
    t = re.sub(r"[^\d.,]", "", str(t or ""))
    if not t:
        return None
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", t):          # 千分位（45.000、1,250）
        return float(re.sub(r"[.,]", "", t))
    t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return None


os.environ.setdefault("KV_MODE", "conf")
gtj = {Path(j).stem: j for j in glob.glob(str(PROJ / "dataset" / "CORD A Consolidated Receipt Dataset for Post-OCR Parsing" / "CORD-1k-00*" /
                                               "CORD" / "test" / "json" / "*.json"))}
agg = defaultdict(int)
examples = []
for p in sorted((PROJ / "phase17_results" / "runs" / "CORD").glob("*.json")):
    if p.name.endswith(".e5p.json") or p.stem not in gtj or not json.loads(p.read_text(encoding="utf-8"))["pages"]:
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    g = json.loads(Path(gtj[p.stem]).read_text(encoding="utf-8"))
    groups = defaultdict(dict)
    for ln in g["valid_line"]:
        if ln["category"] in ("menu.nm", "menu.cnt", "menu.price"):
            k = ln["category"].split(".")[1]
            groups[ln["group_id"]][k] = (groups[ln["group_id"]].get(k, "") + " " + " ".join(w["text"] for w in ln["words"])).strip()
    gts = [x for x in groups.values() if x.get("nm")]
    items = extract_schema(d["pages"][0], "E4").get("items") or []
    preds = [{"nm": " ".join(str(x) for x in (it.get("part"), it.get("desc"), it.get("spec")) if x), "amt": it.get("amount") or it.get("price"),
              "qty": it.get("qty")} for it in items]
    used = set()
    agg["gt"] += len(gts); agg["pred"] += len(preds)
    for gi in gts:
        best = max(((fuzz.ratio(nz(gi["nm"]), nz(pi["nm"])), j) for j, pi in enumerate(preds) if j not in used), default=(0, -1))
        if best[0] >= 80:
            used.add(best[1]); agg["name"] += 1
            ok = num(gi.get("price")) is not None and num(gi.get("price")) == num(preds[best[1]]["amt"])
            agg["name_price"] += ok
            if not ok and len(examples) < 10:
                examples.append({"doc": p.stem, "gt": gi, "pred": preds[best[1]]})
        elif len(examples) < 10:
            examples.append({"doc": p.stem, "gt": gi, "pred": None})
    agg["docs"] += 1
n = max(1, agg["gt"])
r = {"docs": agg["docs"], "gt_items": agg["gt"], "pred_items": agg["pred"], "name_found": agg["name"] / n, "name_and_amount": agg["name_price"] / n,
     "precision_name": agg["name"] / max(1, agg["pred"])}
print(f"CORD 明細（{TAG}；{agg['docs']} 份、GT {agg['gt']} 項、預測 {agg['pred']} 項）：品名找到 {r['name_found']:.1%}；品名 ＋ 金額都對 {r['name_and_amount']:.1%}；"
      f"預測的品項裡品名對 {r['precision_name']:.1%}")
out = Path(__file__).with_name("eval_items.json")
old = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
old[TAG] = r | {"examples": examples}
out.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
