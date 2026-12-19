"""Phase 32（173a）：部署的 kv_neural.py 與 Phase 30R 的 D4 是不是同一個東西 —— 同樣的輸入（30R 的發票 OCR 快取 ＋ 頁面 PNG），
比對段落、兩個模型的候選（p ≥ 0.1）、ENS+ser 解碼後的配對。30R 的預測：D:/p30r/pred/{C4,B2}_invoices.json（GPU、bf16）。
python -I verify_d4_port.py [--device cuda|cpu] → phase32_results/verify_d4_port_<device>.json；只印統計（發票含個資，不印文字）。"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda")
ap.add_argument("--model", default="D4", choices=["D4", "NEW"], help="D4：比 30R 存的 C4 / B2；NEW：比 e2e32.py 存的 M1 / M2")
A = ap.parse_args()
os.environ["KV_NEURAL_DEVICE"] = A.device
os.environ["KV_NEURAL_MODEL"] = A.model
MC, MB = ("C4", "B2") if A.model == "D4" else ("M1", "M2")
sys.path.insert(0, str(PROJ / "webapp"))
import kv_neural as K                                     # noqa: E402

pred = K.Predictor(K.model_dir())
print("裝置", pred.dev, "載入", pred.load_s, "s", flush=True)
CACHE = PROJ / "phase30r_results" / "runs_inv" / "p22"
PAGES = Path("D:/p30r/pages/invoices")
meta = json.loads((PAGES / "pages.json").read_text(encoding="utf-8"))
saved = {m: json.loads(Path(f"D:/p30r/pred/{m}_invoices.json").read_text(encoding="utf-8"))["docs"] for m in (MC, MB)}
saved["C4"], saved["B2"] = saved[MC], saved[MB]                 # 下面的程式用 C4 / B2 代表「LiLT 那一個 / GeoLayoutLM 那一個」
st = {"model": A.model, "pages": 0, "segs_same": 0, "cand_keys_same": {"C4": 0, "B2": 0}, "max_dp": {"C4": 0.0, "B2": 0.0}, "ser_argmax_same": 0,
      "pairs_30r": 0, "pairs_now": 0, "pairs_same_ij": 0, "pages_pairs_identical": 0, "max_dp_pair": 0.0}
for cf in sorted(CACHE.glob("*.json")):
    c = json.loads(cf.read_text(encoding="utf-8"))
    for k, pg in enumerate(c["pages"]):
        rc, rb = saved["C4"][cf.stem]["pages"][k], saved["B2"][cf.stem]["pages"][k]
        segs = K.page_segments([ln for ln in pg.get("lines") or []])
        st["pages"] += 1
        same_segs = [s["text"] for s in segs] == [s["text"] for s in rc["segs"]]
        st["segs_same"] += same_segs
        if len(segs) < 2:
            continue
        im = cv2.imdecode(np.fromfile(str(PAGES / meta[f"{cf.stem}|{k}"]["png"]), np.uint8), cv2.IMREAD_COLOR)
        img768 = cv2.resize(im, (K.IMG, K.IMG))
        Pc, ser_c = pred.c4.probs(segs, pg["width"], pg["height"])
        Pb, _ = pred.b2.probs(segs, pg["width"], pg["height"], img768)
        now = {"C4": K._cands(Pc), "B2": K._cands(Pb)}
        for m, r in (("C4", rc), ("B2", rb)):
            old = {(i, j): p for i, j, p in r["cand"]}
            st["cand_keys_same"][m] += set(old) == set(now[m])
            common = set(old) & set(now[m])
            if common:
                st["max_dp"][m] = max(st["max_dp"][m], max(abs(old[x] - now[m][x]) for x in common))
        st["ser_argmax_same"] += [int(np.argmax(r)) for r in rc["ser"]] == [int(np.argmax(r)) for r in ser_c.tolist()]
        d30 = K.decode({(i, j): p for i, j, p in rc["cand"]}, {(i, j): p for i, j, p in rb["cand"]}, rc["ser"])
        dnow = K.decode(now["C4"], now["B2"], ser_c.tolist())
        st["pairs_30r"] += len(d30)
        st["pairs_now"] += len(dnow)
        a, b = {(i, j): p for i, j, p in d30}, {(i, j): p for i, j, p in dnow}
        st["pairs_same_ij"] += len(set(a) & set(b))
        st["pages_pairs_identical"] += set(a) == set(b)
        if set(a) & set(b):
            st["max_dp_pair"] = max(st["max_dp_pair"], max(abs(a[x] - b[x]) for x in set(a) & set(b)))
print(json.dumps(st, ensure_ascii=False, indent=1))
(HERE / (f"verify_d4_port_{A.device}.json" if A.model == "D4" else f"verify_new_port_{A.device}.json")).write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
