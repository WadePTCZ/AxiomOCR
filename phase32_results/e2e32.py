"""Phase 32（179）：M1 / M2 在 Phase 30R 的端到端快取上的預測，格式同 e2e30r.py（D:/p30r/pred/<模型>_<資料>.json），
讓 score30r.py 直接算 E4full[rules+ENS(M1+M2)+ser@0.5]（與 D4 同一份 OCR、同一份頁面影像、同一個計分器）。
python -I e2e32.py --model M1|M2 --ds invoices|xfund_val [--run D:/p32/runs/<模型>] [--out D:/p30r/pred/<模型>_<ds>.json]
M1 另外存每段的欄位機率（"field"），給 typed（沒有 key 的值 → 標準欄位名稱）用。精度同評估：GPU bf16。"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
P30 = PROJ / "phase30r_results"
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["M1", "M2"])
ap.add_argument("--ds", required=True, choices=["invoices", "xfund_val"])
ap.add_argument("--run")
ap.add_argument("--out")
ap.add_argument("--pmin", type=float, default=0.1)
A = ap.parse_args()
sys.argv = [sys.argv[0], "eval"]                          # train32 / geo32 在 import 時解析參數 → 給一個無害的
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(P30))
sys.path.insert(0, str(PROJ / "webapp"))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUN = Path(A.run or f"D:/p32/runs/{A.model}")
CACHE = {"invoices": P30 / "runs_inv" / "p22", "xfund_val": Path("D:/p30r/ocr/xfund_val")}[A.ds]
PAGES = Path("D:/p30r/pages") / A.ds
from kv_neural import page_segments, norm_box, seg_words, box8, blk_box   # noqa: E402（推論時同一份段落 / 轉換）


def m1_runner():
    import train32 as T
    model = T.M1(T.LILT).to(DEV)
    model.load_state_dict(torch.load(RUN / "best.pt", map_location=DEV, weights_only=True))
    model.eval()
    from p30r_lilt import build_inputs, tokenize_doc

    @torch.no_grad()
    def run(segs, W, H, png):
        doc = {"segs": [{"text": s["text"], "box": norm_box(s["box"], W, H)} for s in segs]}
        st = tokenize_doc(T.tok, doc)
        ids, box, att, own = build_inputs(T.tok, doc, st, list(range(len(segs))), DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            role, fld, S = model(ids, box, att, own, len(segs))
        return torch.sigmoid(S[-1].float()).cpu(), torch.softmax(role.float(), -1).cpu(), torch.softmax(fld.float(), -1).cpu()
    return run


def m2_runner():
    import p30r_geo as G
    net, _ = G.build("none")
    net.load_state_dict(torch.load(RUN / "best.pt", map_location="cpu", weights_only=True), strict=True)
    net.to(DEV).eval()
    tok = G.load_tok()

    def run(segs, W, H, png):
        im = cv2.imdecode(np.fromfile(str(png), np.uint8), cv2.IMREAD_COLOR)
        image = torch.from_numpy(cv2.resize(im, (768, 768)).astype("float32").transpose(2, 0, 1).copy())
        doc = {"segs": [{"text": s["text"], "label": "other", "gbox": blk_box(s["box"], W, H),
                         "words": [(G.word_tokens(tok, t), box8(b, W, H)) for t, b in seg_words(s["text"], s["box"])]} for s in segs]}
        P, ser = G.doc_probs(net, doc, tok, DEV, image=image, bf16=True)
        return P, ser, None
    return run


def main():
    run = m1_runner() if A.model == "M1" else m2_runner()
    meta = json.loads((PAGES / "pages.json").read_text(encoding="utf-8"))
    out = {"model": A.model, "ds": A.ds, "run": str(RUN), "pmin": A.pmin, "docs": {}}
    t0 = time.time()
    for cf in sorted(CACHE.glob("*.json")):
        c = json.loads(cf.read_text(encoding="utf-8"))
        pages = []
        for k, pg in enumerate(c["pages"]):
            segs = page_segments(pg.get("lines") or [])
            rec = {"segs": [{"text": s["text"], "box": [round(v, 1) for v in s["box"]], **({"inline": True} if s.get("inline") else {}),
                             **({"inline_value": True} if s.get("inline_value") else {})} for s in segs], "cand": [], "ser": []}
            if len(segs) >= 2:
                P, ser, fld = run(segs, pg["width"], pg["height"], PAGES / meta[f"{cf.stem}|{k}"]["png"])
                P.fill_diagonal_(0)
                ii, jj = torch.nonzero(P >= A.pmin, as_tuple=True)
                rec["cand"] = [[int(i), int(j), float(P[i, j])] for i, j in zip(ii.tolist(), jj.tolist())]
                rec["ser"] = [[round(float(x), 4) for x in row] for row in ser]
                if fld is not None:
                    rec["field"] = [[round(float(x), 4) for x in row] for row in fld]
            pages.append(rec)
        out["docs"][cf.stem] = {"pages": pages}
    out["sec"] = round(time.time() - t0, 1)
    dst = Path(A.out) if A.out else Path("D:/p30r/pred") / f"{A.model}_{A.ds}.json"
    dst.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"model": A.model, "ds": A.ds, "docs": len(out["docs"]), "sec": out["sec"]}), flush=True)


if __name__ == "__main__":
    main()
