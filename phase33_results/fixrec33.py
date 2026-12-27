"""Phase 33（199）：把讀字修正套到訓練 / 驗證的頁面，再用 GT 重新對齊（行的文字變了，標籤的字元位置要重算）。
修正 = 中文標籤字典 ＋ 外文標籤字典（lexfix33）＋ 第二讀者 PaddleOCR-VL-1.8 的仲裁（reread33.arbit；λ、τ1 只在訓練頁選）。
python -I fixrec33.py --sets b1v6=ctc:rr_vl,b2v6=ctc:rr_vl,b3v6=ctc:rr_vl,b3o=ctc_o:rr_vl_o,intl_train=ctc_intl:rr_vl,intl_val=ctc_intl:rr_vl --lam 0.5 --tau1 0
  → D:/p33/tw/<set>f.jsonl（id 不變，影像 / 格線快取照用）；驗證用的 OCR 檔 → D:/p33/tw/ocr_f/<前綴>_<id>.json"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
import lexfix33 as lf                                      # noqa: E402
from anno33 import build                                   # noqa: E402
from reread33 import arbit                                 # noqa: E402
from vlm33 import TW                                       # noqa: E402

PROJ = HERE.parent


def gt_pairs():
    """記錄 id → GT 配對（含 null 與 □，對齊要用）"""
    G = {}
    for pre, f in lf.GT.items():
        for did, x in json.loads((PROJ / f).read_text(encoding="utf-8"))["docs"].items():
            G[f"{pre}_{did}"] = [p for p in x["pairs"] if p.get("key")]
    for s in ("train", "val"):
        for did, x in json.loads((TW / f"intl_{s}.gt.json").read_text(encoding="utf-8"))["docs"].items():
            G[did] = x["pairs"]
    return G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", required=True); ap.add_argument("--lam", type=float, default=0.5); ap.add_argument("--tau1", type=float, default=0.0); ap.add_argument("--suffix", default="f")
    a = ap.parse_args(_a[1:])
    words = lf.lexicon(); wset = set(words); lat = lf.lat_lexicon(); G = gt_pairs()
    (TW / "ocr_f").mkdir(exist_ok=True)
    for s in a.sets.split(","):
        name, src = s.split("="); cp, rr = src.split(":")
        n = ch = n_all = n_ok = 0
        with open(TW / f"{name}{a.suffix}.jsonl", "w", encoding="utf-8") as fo:
            for l in open(TW / f"{name}.jsonl", encoding="utf-8"):
                r = json.loads(l); f = r["id"].replace("#", "_")
                C = lf.load_probs(TW / cp, r["id"]); q = json.loads((TW / rr / f"{f}.json").read_text(encoding="utf-8"))
                assert len(C) == len(q) == len(r["lines"]), r["id"]
                L = [dict(x, text=arbit(x["text"], y, c[0], c[1], words, wset, 2.5, a.lam, a.tau1, lat)) for x, y, c in zip(r["lines"], q, C)]
                ch += sum(x["text"] != y["text"] for x, y in zip(L, r["lines"])); n += len(L)
                did = re.sub(r"#p\d+$", "", r["id"])
                r["lines"] = L
                r["spans"], r["links"], ok, k = build(G[did if did in G else r["doc"]], L)
                n_all += k; n_ok += ok
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                pre = "" if r["ds"] == "tw" else "intl_"
                (TW / "ocr_f" / f"{name}_{pre}{did}.json").write_text(json.dumps({"pages": [{"width": r["W"], "height": r["H"], "lines": L}]}, ensure_ascii=False), encoding="utf-8")
        print(f"{name}：{n} 行改了 {ch} 行；配對 {n_all}，對到 {n_ok}（{100 * n_ok / max(1, n_all):.1f}%）", flush=True)


if __name__ == "__main__":
    main()
