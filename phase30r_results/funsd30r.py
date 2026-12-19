"""Phase 30R：驗證 GeoLayoutLM 的移植（Phase 30 指南 §12 第 8 點；PROTOCOL6 §5，跑之前寫定）。
python -I funsd30r.py [--device cpu|cuda] [--root D:/p30r/data/FUNSD/dataset]
官方 FUNSD RE 權重（B0）→ FUNSD testing_data 50 份。前處理照 preprocess/funsd_el/preprocess.py（空白實體 / 空白 word 略過、block 依標註順序、
relation = linking 裡 link[0] 是自己的那些）、批次照 vie_dataset._getitem_geo（在 512 token 截斷、最多 150 個 block）、
評分照 geolayoutlm_vie_module 的 linking（max_prob_as_father：機率 ≥ 0.5、每個 son 取最大機率的 father，差 1e-3 以內都算；兩端的 gold 類別都不是 O）。
預期 ≈ 89.23（checkpoint 檔名）。FUNSD 是非商用研究授權；資料放在 D:/p30r（不進 git）。"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p30r_geo as G                                     # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--root", default="D:/p30r/data/FUNSD/dataset")
ap.add_argument("--out", default="D:/p30r/runs/B0/funsd_test.json")
A = ap.parse_args()
DEV = torch.device(A.device)


def load_doc(jf: Path, tok):
    """原版前處理 ＋ _getitem_geo 的截斷 → (doc, links[(from 塊, to 塊)], 邊界情況數)。"""
    from PIL import Image
    forms = json.loads(jf.read_text(encoding="utf-8"))["form"]
    img = jf.parent.parent / "images" / (jf.stem + ".png")
    W, H = Image.open(img).size
    segs, fid2blk, odd = [], {}, 0
    for f in forms:
        if not f["text"].strip():
            continue
        words = [(G.word_tokens(tok, w["text"]), G.box8(w["box"], W, H)) for w in f["words"] if len(w["text"]) != 0]
        if not words:
            odd += 1                                     # 原版的邊界情況：實體有字、word 全空 → 不成 block（relation 會指到下一個 block；這裡直接略過）
            continue
        lab = f["label"].lower()
        fid2blk[f["id"]] = len(segs)
        segs.append({"text": f["text"], "label": lab if lab in G.XF2CLS else "other", "words": words, "gbox": G.blk_box(f["box"], W, H)})
    links = sorted({(fid2blk[a], fid2blk[b]) for f in forms for a, b in f.get("linking") or []
                    if a == f["id"] and a in fid2blk and b in fid2blk})
    # _getitem_geo：word 依序累加，加了會超過 510 個 token 就停（之後的 word 全丟）；block 只留第一個 token 還在範圍內的；最多 150 個
    kept, tot = [], 0
    for s in segs:
        ws = []
        for t, b in s["words"]:
            if tot + len(t) > G.MAX_LEN - 2:
                break
            ws.append((t, b)); tot += len(t)
        if ws:
            kept.append({**s, "words": ws})
        if len(ws) < len(s["words"]):
            break
    kept = kept[: G.MAX_BLK]
    nb = len(kept)
    links = [(i, j) for i, j in links if i < nb and j < nb]
    return {"segs": kept, "img_path": str(img), "W": W, "H": H}, links, odd, len(segs) - nb


@torch.no_grad()
def main():
    net, info = G.build("funsd")
    net.to(DEV).eval()
    tok = G.load_tok()
    files = sorted(Path(A.root, "testing_data", "annotations").glob("*.json"))
    tp = npred = ngold = 0
    odd_all = cut_all = 0
    t0 = time.time()
    per = {}
    for jf in files:
        doc, links, odd, cut = load_doc(jf, tok)
        odd_all += odd; cut_all += cut
        nb = len(doc["segs"])
        batch = G.make_batch(doc, 0, nb, G.load_image(doc["img_path"]), tok, DEV, links=links)
        out, _ = net(batch)
        prob = torch.sigmoid(out["logits4linking_list"][-1][0].float()).cpu()            # [son = to, father = from]
        pred = torch.where(prob >= 0.5, prob, torch.zeros_like(prob))
        non_o = [G.XF2CLS[s["label"]] != "O" for s in doc["segs"]]
        gold = {(i, j) for i, j in links if non_o[i] and non_o[j]}
        thr = (pred.max(1).values - 1e-3) * (pred.max(1).values > 0.5).float()
        pr = {(f, s) for s in range(nb) for f in range(nb) if pred[s, f] != 0 and pred[s, f] > thr[s] and non_o[s] and non_o[f]}
        c = len(gold & pr)
        tp += c; npred += len(pr); ngold += len(gold)
        per[jf.stem] = [c, len(pr), len(gold)]
    p, r = tp / max(1, npred), tp / max(1, ngold)
    res = {"docs": len(files), "P": p, "R": r, "F1": 2 * p * r / (p + r) if p + r else 0.0, "tp": tp, "pred": npred, "gold": ngold,
           "edge_forms": odd_all, "blocks_cut": cut_all, "load": {k: v for k, v in info.items() if k != "invalid"}, "device": A.device,
           "sec": round(time.time() - t0, 1), "per_doc": per}
    Path(A.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_doc"}))


if __name__ == "__main__":
    main()
