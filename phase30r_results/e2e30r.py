"""Phase 30R 端到端推論（指南 §7.2）：OCR 文字行 → kv_learned.segments（凍結 P22：「X：Y」切成 key 段 ＋ 值段，框依字元比例切）
→ 閱讀順序（p30r_lilt.reading_order）→ 模型 → 每頁存 cand（所有 p ≥ 0.1 的配對 [i, j, p]；i = key 段、j = value 段）與 ser（段落類型機率）。
python -I e2e30r.py --model C2 --ds invoices|xfund_val [--out D:/p30r/pred/<model>_<ds>.json] [--bf16 -1]
模型：A1 / A2 / C1 / C2 / C3（LiLT，D:/p30r/runs/<名>/best.pt）、B0（官方 FUNSD RE 權重）、B1（runs/B1/best.pt）。
方法 B 要影像：pages30r.py 產生的頁面 PNG；OCR 段落切成 word（中日韓字一個字一個 word、其他連續字元一個 word；框依字元比例），同 XFUND 的 word 粒度。
精度同 gold 段落評估：LiLT bf16 autocast；B0 fp32、B1 bf16。"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
P22 = PROJ / "phase23_results" / "frozen" / "p22head" / "webapp"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(P22))                             # kv_learned.segments 用凍結的 P22（= Phase 30 的現行）
import kv_learned                                        # noqa: E402
from p30r_lilt import R, norm_box, reading_order        # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ds", required=True, choices=["invoices", "xfund_val"])
ap.add_argument("--out")
ap.add_argument("--bf16", type=int, default=-1)
ap.add_argument("--pmin", type=float, default=0.1)
ap.add_argument("--words", default="space", choices=["char", "seg", "space"],
                help="方法 B 的 word 切法（指南沒寫；用固定權重的 B0 校準 → space 最接近指南）：char = 中日韓字一字一個；seg = 整段一個；space = 依空白切")
A = ap.parse_args()
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE = {"invoices": HERE / "runs_inv" / "p22", "xfund_val": R / "ocr" / "xfund_val"}[A.ds]
PAGES = R / "pages" / A.ds
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")


def page_segs(pg):
    lines = [{"box": ln["box"], "text": ln["text"]} for ln in pg.get("lines") or [] if ln.get("box") and ln.get("text")]
    segs = kv_learned.segments(lines)
    return [segs[i] for i in reading_order(segs)]


def seg_words(text, box):
    """OCR 段落 → word：中日韓字一個字一個 word、其他連續的非空白字元一個 word；框依字元位置比例。"""
    if A.words == "seg":
        return [(text, list(box))]
    x0, y0, x1, y1 = box
    L = max(1, len(text))
    out, i = [], 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        j = i + 1
        if A.words == "space":
            while j < len(text) and not text[j].isspace():
                j += 1
        elif not CJK.match(text[i]):
            while j < len(text) and not text[j].isspace() and not CJK.match(text[j]):
                j += 1
        out.append((text[i:j], [x0 + (x1 - x0) * i / L, y0, x0 + (x1 - x0) * j / L, y1]))
        i = j
    return out or [(text, list(box))]


def load_png(path):
    import cv2
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    return torch.from_numpy(cv2.resize(im, (768, 768)).astype("float32").transpose(2, 0, 1).copy())


def lilt_runner(name):
    from p30r_lilt import REModel, build_inputs, load_tok, tokenize_doc
    run = R / "runs" / name
    args = json.load(open(run / "args.json"))
    model = REModel(R / "models" / "lilt-infoxlm-base", args["head"]).to(DEV)
    model.load_state_dict(torch.load(run / "best.pt", map_location=DEV, weights_only=True))
    model.eval()
    tok = load_tok(R / "models" / "lilt-infoxlm-base")
    bf16 = A.bf16 != 0

    @torch.no_grad()
    def run_page(segs, W, H, png):
        doc = {"segs": [{"text": s["text"], "box": norm_box(s["box"], W, H)} for s in segs]}
        n = len(segs)
        st = tokenize_doc(tok, doc)
        ids, box, att, own = build_inputs(tok, doc, st, list(range(n)), DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and DEV.type == "cuda"):
            ser, S = model(ids, box, att, own, n)
        return torch.sigmoid(S[-1].float()).cpu(), torch.softmax(ser.float(), -1).cpu()
    return run_page, {"head": args["head"], "bf16": bf16}


def geo_runner(name):
    import p30r_geo as G
    if name == "B0":
        net, info = G.build("funsd")
        bf16 = A.bf16 == 1
    else:
        net, info = G.build("none")
        res = net.load_state_dict(torch.load(R / "runs" / name / "best.pt", map_location="cpu", weights_only=True), strict=True)
        info |= {"missing": len(res.missing_keys), "unexpected": len(res.unexpected_keys)}
        bf16 = A.bf16 != 0
    net.to(DEV).eval()
    tok = G.load_tok()

    def run_page(segs, W, H, png):
        doc = {"segs": [{"text": s["text"], "label": "other", "gbox": G.blk_box(s["box"], W, H),
                         "words": [(G.word_tokens(tok, t), G.box8(b, W, H)) for t, b in seg_words(s["text"], s["box"])]} for s in segs]}
        return G.doc_probs(net, doc, tok, DEV, image=load_png(png), bf16=bf16)
    return run_page, {k: v for k, v in info.items() if k != "invalid"} | {"bf16": bf16}


def main():
    run_page, info = geo_runner(A.model) if A.model.startswith("B") else lilt_runner(A.model)
    meta = json.loads((PAGES / "pages.json").read_text(encoding="utf-8")) if PAGES.exists() else {}
    out = {"model": A.model, "ds": A.ds, "info": info | {"words": A.words}, "pmin": A.pmin, "docs": {}}
    t0 = time.time()
    for cf in sorted(CACHE.glob("*.json")):
        c = json.loads(cf.read_text(encoding="utf-8"))
        pages = []
        for k, pg in enumerate(c["pages"]):
            segs = page_segs(pg)
            rec = {"segs": [{"text": s["text"], "box": [round(v, 1) for v in s["box"]], **({"inline": True} if s.get("inline") else {}),
                             **({"inline_value": True} if s.get("inline_value") else {})} for s in segs], "cand": [], "ser": []}
            if len(segs) >= 2:
                png = PAGES / meta[f"{cf.stem}|{k}"]["png"] if A.model.startswith("B") else None
                P, ser = run_page(segs, pg["width"], pg["height"], png)
                P.fill_diagonal_(0)
                ii, jj = torch.nonzero(P >= A.pmin, as_tuple=True)
                rec["cand"] = [[int(i), int(j), float(P[i, j])] for i, j in zip(ii.tolist(), jj.tolist())]
                rec["ser"] = [[round(float(x), 4) for x in row] for row in ser]
            pages.append(rec)
        out["docs"][cf.stem] = {"pages": pages}
    out["sec"] = round(time.time() - t0, 1)
    dst = Path(A.out) if A.out else R / "pred" / f"{A.model}_{A.ds}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    n_pages = sum(len(d["pages"]) for d in out["docs"].values())
    n_cand = sum(len(p["cand"]) for d in out["docs"].values() for p in d["pages"])
    print(json.dumps({"model": A.model, "ds": A.ds, "docs": len(out["docs"]), "pages": n_pages, "cand": n_cand, "sec": out["sec"], "info": info},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
