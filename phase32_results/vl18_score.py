"""Phase 32（171a）：PaddleOCR-VL-1.8 vs 部署的 PP-OCRv6（E1 整頁文字）—— 「讀得到」上限：GT 值（正規化後）有沒有出現在讀出來的全部文字裡。
正規化 = 凍結的 score_inv.py 的 nz（同 30R 的 OCR 上限）；VLM 的輸出先去掉 HTML 標籤（表格）與 Markdown 符號。
三組：inv（Phase 30 發票 19 份，GT 葉節點）、tw24（Phase 23 的師大 ＋ 台灣 24 份，GT 葉節點，含推論值 → 兩個讀者一樣讀不到）、
xfzh（XFUND-zh val 50 份，每個實體的文字）。成對：McNemar 精確；另報兩個讀者的聯集。只印統計。
python -I vl18_score.py → phase32_results/vl18_score.json"""
import ast
import hashlib
import json
import re
import sys
import unicodedata
from math import comb
from pathlib import Path

from rapidfuzz import fuzz

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
R30 = PROJ / "phase30r_results"
sys.path.insert(0, str(PROJ / "webapp"))
from trad import to_trad                                  # noqa: E402

SRC = (R30 / "score_inv.py").read_bytes()
assert hashlib.sha256(SRC).hexdigest() == "a5e92306bbe18b713c53ea00f5a8b92704850a75f5fc9bcf449e9c020c1efd09"
_ns = {"re": re, "unicodedata": unicodedata, "fuzz": fuzz, "to_trad": to_trad}
_t = ast.parse(SRC.decode("utf-8"))
exec(compile(ast.Module(body=[n for n in _t.body if isinstance(n, ast.FunctionDef) and n.name in {"nfc", "leaves", "nz"}], type_ignores=[]),
             "score_inv", "exec"), _ns)
nfc, leaves, nz = _ns["nfc"], _ns["leaves"], _ns["nz"]
VL = Path("D:/p32/vl18/out")


def vl_text(f):
    d = json.loads(f.read_text(encoding="utf-8"))
    t = "\n".join(p["text"] for p in d["pages"])
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"[#*|`]+", " ", t)


def lines_text(pages):
    return "\n".join(ln["text"] for pg in pages for ln in pg.get("lines") or [])


def mcnemar(a, b):
    x = sum(1 for p, q in zip(a, b) if q and not p)
    y = sum(1 for p, q in zip(a, b) if p and not q)
    n = x + y
    return x, y, (min(1.0, 2 * sum(comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1.0)


res = {}
sets = {}
# inv：GT = 參考資料/20261218/發票樣本/GT；PP-OCR = 目前網頁 E4 的整頁行（sys_inv/off）
inv = json.loads((R30 / "inv_index.json").read_text(encoding="utf-8"))["docs"]
gt_dir = PROJ / "參考資料" / "20261218" / "發票樣本" / "GT"
rows = []
for doc in inv:
    gf = next((f for f in gt_dir.glob("*.json") if nfc(f.stem) == nfc(doc)), None)
    pf, vf = Path(f"D:/p32/sys_inv/off/{doc}.json"), VL / "inv" / f"{doc}.json"
    if gf and pf.exists() and vf.exists():
        rows.append((doc, [g for _, g in leaves(json.loads(gf.read_text(encoding="utf-8")))],
                     lines_text(json.loads(pf.read_text(encoding="utf-8"))["pages"]), vl_text(vf)))
sets["inv"] = rows
rows = []
for it in json.loads(Path("D:/p32/vl18/lists/tw24.json").read_text(encoding="utf-8")):
    pf, vf = Path(f"D:/p32/vl18/ppocr_tw24/{it['id']}.json"), VL / "tw24" / f"{it['id']}.json"
    if pf.exists() and vf.exists():
        rows.append((it["id"], [g for _, g in leaves(json.loads(Path(it["gt"]).read_text(encoding="utf-8")))],
                     lines_text(json.loads(pf.read_text(encoding="utf-8"))["pages"]), vl_text(vf)))
sets["tw24"] = rows
rows = []
gx = {d["id"]: d for d in json.loads(Path("D:/p30r/data/XFUND/zh.val.json").read_text(encoding="utf-8"))["documents"]}
for k in range(50):
    did = f"zh_val_{k}"
    pf, vf = Path(f"D:/p32/ocr/test/xfund_zh__{did}.json"), VL / "xfzh" / f"{did}.json"
    if pf.exists() and vf.exists():
        rows.append((did, [e["text"] for e in gx[did]["document"] if (e.get("text") or "").strip()],
                     lines_text(json.loads(pf.read_text(encoding="utf-8"))["pages"]), vl_text(vf)))
sets["xfzh"] = rows
for name, rows in sets.items():
    a, b = [], []
    for _, gvals, tp, tv in rows:
        sp, sv = nz(tp), nz(tv)
        for g in gvals:
            n = nz(g)
            if not n:
                continue
            a.append(n in sp); b.append(n in sv)
    x, y, p = mcnemar(a, b)
    vlsec = [json.loads((VL / name / f"{d}.json").read_text(encoding="utf-8"))["sec"] for d, *_ in rows]
    res[name] = {"docs": len(rows), "values": len(a), "ppocr": sum(a) / max(1, len(a)), "vl18": sum(b) / max(1, len(b)),
                 "union": sum(p or q for p, q in zip(a, b)) / max(1, len(a)), "vl_only": x, "ppocr_only": y, "p_mcnemar": p,
                 "vl_sec_median": sorted(vlsec)[len(vlsec) // 2] if vlsec else None}
    print(f"{name:5s} 份 {len(rows):3d} 值 {len(a):5d}  PP-OCRv6 {100 * res[name]['ppocr']:.1f}%  VL-1.8 {100 * res[name]['vl18']:.1f}%  "
          f"聯集 {100 * res[name]['union']:.1f}%  只有 VL {x} / 只有 PP-OCR {y}（p = {p:.2g}）  VL 每份中位數 {res[name]['vl_sec_median']} s")
(HERE / "vl18_score.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
