"""離線模擬 E6 的設計選項（用 Phase 11 存下的 OCRia-1 讀值，不重跑模型）：
python sim_e6.py <webapp_dir> <src_dir（n01.json…）> <out_dir>
環境變數：
  NO_PAGE_REF=1  不用整頁轉錄當第三讀者（page_ref = ""）
  NO_GAP=1       不做 VLM 補抓（整頁轉錄裡有、欄位裡沒有的段落）
  ONLY=規則       只重讀符合條件的欄位（其餘保留 E4K）：weak = 閘門未自動接受或信心 < 0.9；hand = 手寫 / 章（依 GT 對不到，用 group）
整頁轉錄確認過、所以當時沒有裁切重讀的欄位（why = agree_page）：沒有整頁轉錄時假設裁切重讀也一致（保留 E4K 值）。"""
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
src, out = Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
no_ref, no_gap, only = os.environ.get("NO_PAGE_REF") == "1", os.environ.get("NO_GAP") == "1", os.environ.get("ONLY", "")
no_crops = os.environ.get("NO_CROPS") == "1"          # 完全不裁切重讀：欄位保留 E4K，只用整頁轉錄補抓
stats = {"crop_reads": 0, "fields": 0}
for p in sorted(src.glob("n[0-9][0-9].json")):
    pages = json.loads(p.read_text(encoding="utf-8"))
    u6 = []
    for res in pages:
        res = copy.deepcopy(res)
        res["fields"] = [f for f in res["fields"] if f["group"] != "vlm"]
        base = "E4"
        for f in res["fields"]:
            if f["type"] == "text" and f["values"].get(base):
                f["values"][base] = fix_text_money(f["values"][base])
        K.apply_knowledge(res, [base], SYSTEMS)
        for f in res["fields"]:
            if f.get("kb_conf", {}).get(base) is not None:
                f.setdefault("conf", {})[base] = f["kb_conf"][base]
        pu = md_units(res.get("vlm_markdown", ""))
        page_ref = "" if no_ref else key_text("".join(pu))
        others = [f["values"].get(base) for f in res["fields"] if f["values"].get(base)]
        final = []
        for f in res["fields"]:
            o = f["values"].get(base)
            pa = (f.get("conf") or {}).get(base) or 0.0
            stats["fields"] += 1
            weak = pa < 0.9 or not (f.get("gate") or {}).get(base, {}).get("accept", False)
            sel = (only == "") or (only == "weak" and weak) or (only == "hand" and f["group"] in ("stamp",) or
                                                               (only == "hand" and weak))
            if not f.get("vlm") or not sel or no_crops:
                v = o
            elif f["vlm"].get("why") == "agree_page" or not f["vlm"].get("raw"):
                v = o                                         # 整頁轉錄確認（沒有裁切讀值）→ 視為一致
            elif not no_ref and page_agrees(o, pa, pu):
                v = o
            else:
                stats["crop_reads"] += 1
                c = strip_neighbors(clean_vlm(f["vlm"]["raw"]), o or "", [x for x in others if x != o])
                v, why = decide(f["type"], f["key"], o, c, pa, f["vlm"]["conf"], (f.get("flags") or {}).get(base) or {},
                                page_ref, canon, fmt_ok)
                if why.startswith("vlm") and f["type"] != "text":
                    cv = canon(f["type"], v)
                    v = f"{int(cv):,}" if f["type"] in ("int", "money") and cv and re.fullmatch(r"\d+", cv) else (cv or v)
                if f["type"] == "text":
                    v = fix_text_money(v)
            if v:
                final.append(v)
        u6 += final + ([] if no_gap else gap_units(pu, final, label_vocab=LABEL_VOCAB))
    (out / f"{p.stem}.units.json").write_text(json.dumps(u6, ensure_ascii=False, indent=0), encoding="utf-8")
print(out.name, stats)
