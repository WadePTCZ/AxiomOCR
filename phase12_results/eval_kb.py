"""離線評估領域知識層（knowledge.py）：套用到已存的結果 JSON（不重跑 OCR / 模型）。
python eval_kb.py <webapp_dir> <src_dir（n01.json…，含 E4 與 OCRia-1 讀值）> <out_dir> [rules，例如 K1,K2,…；預設全部]
輸出：
  <out_dir>/E4K/<id>.units.json  E4 + 知識層（零 VLM）
  <out_dir>/E6K/<id>.units.json  以 E4 + 知識層為讀者 A 重新融合 E6（與 refuse.py / runner.fuse_page 相同流程，用存下的 OCRia-1 讀值）
  <out_dir>/changes.json         每個修改（方法, 欄位, 原值, 新值, 規則）"""
import copy
import json
import os
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
W = Path(sys.argv[1]); sys.path.insert(0, str(W))
import knowledge as K                                                              # noqa: E402
from ocr_core import canon, fmt_ok                                                 # noqa: E402
from fusion import clean_vlm, strip_neighbors, decide, gap_units, md_units, key_text, fix_text_money, page_agrees  # noqa: E402
from layout import LABEL_VOCAB                                                     # noqa: E402

SYSTEMS = ["E1", "E1b", "E2", "E3", "E4", "E5", "E6"]
src, out = Path(sys.argv[2]), Path(sys.argv[3])
only = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None
(out / "E4K").mkdir(parents=True, exist_ok=True); (out / "E6K").mkdir(parents=True, exist_ok=True)

if only:                                                  # 消融：只開某些規則
    names = {"K7": "k7_labeled_taxid", "K4": "k4_registry", "K5": "k5_known_buyer", "K1": "k1_lexicon",
             "K2": "k2_dates", "K3": "k3_arith", "K6": "k6_words", "K8": "k8_copies"}
    for k, fn in names.items():
        if k not in only:
            if k == "K3":
                setattr(K, fn, lambda res, s, log: None)
            else:
                setattr(K, fn, lambda *a, **kw: None)

all_changes = {}
for p in sorted(src.glob("n[0-9][0-9].json")):
    pages = json.loads(p.read_text(encoding="utf-8"))
    u4, u6, ch = [], [], []
    for res in pages:
        res = copy.deepcopy(res)
        res["fields"] = [f for f in res["fields"] if f["group"] != "vlm"]
        base = os.environ.get("KB_BASE") or next((f["vlm"]["base"] for f in res["fields"] if f.get("vlm")), "E4")
        for f in res["fields"]:
            if f["type"] == "text" and f["values"].get(base):
                f["values"][base] = fix_text_money(f["values"][base])
        ch += K.apply_knowledge(res, [base], SYSTEMS)
        for f in res["fields"]:
            if f.get("kb_conf", {}).get(base) is not None:
                f.setdefault("conf", {})[base] = f["kb_conf"][base]
        u4 += [f["values"][base] for f in res["fields"] if f["values"].get(base)]
        # E6 重新融合
        pu = md_units(res.get("vlm_markdown", ""))
        page_ref = key_text("".join(pu))
        others = [f["values"].get(base) for f in res["fields"] if f["values"].get(base)]
        final = []
        for f in res["fields"]:
            o = f["values"].get(base)
            pa = (f.get("conf") or {}).get(base) or 0.0
            if f.get("vlm") and page_agrees(o, pa, pu):
                v = o
            elif f.get("vlm"):
                c = strip_neighbors(clean_vlm(f["vlm"]["raw"]), o or "", [x for x in others if x != o])
                v, why = decide(f["type"], f["key"], o, c, pa, f["vlm"]["conf"], (f.get("flags") or {}).get(base) or {},
                                page_ref, canon, fmt_ok)
                if why.startswith("vlm") and f["type"] != "text":
                    cv = canon(f["type"], v)
                    v = f"{int(cv):,}" if f["type"] in ("int", "money") and cv and re.fullmatch(r"\d+", cv) else (cv or v)
                if f["type"] == "text":
                    v = fix_text_money(v)
            else:
                v = o
            if v:
                final.append(v)
        u6 += final + gap_units(pu, final, label_vocab=LABEL_VOCAB)
    (out / "E4K" / f"{p.stem}.units.json").write_text(json.dumps(u4, ensure_ascii=False, indent=0), encoding="utf-8")
    (out / "E6K" / f"{p.stem}.units.json").write_text(json.dumps(u6, ensure_ascii=False, indent=0), encoding="utf-8")
    all_changes[p.stem] = ch
    for c in ch:
        print(p.stem, c)
(out / "changes.json").write_text(json.dumps(all_changes, ensure_ascii=False, indent=1), encoding="utf-8")
