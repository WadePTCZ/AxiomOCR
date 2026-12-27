"""Phase 33（259）：不用 VLM 的第二讀者 = OpenOCRv2 的 CTC 辨識模型（Apache-2.0，2,200 萬參數；純視覺編碼器 ＋ CTC 頭，不生成文字）。
重讀 PP-OCRv6 切好的每一行（同一張拉正的裁切圖），存每一格的字元機率（格式同 lexfix33：每行 c<i> = 字表、p<i> = [格數, 1 ＋ 字數]，第 0 欄 = 空白）→ 任何字串 t 都能算 ln P(t | 影像)。
python -I open33.py --data <pages.jsonl> --out <夾> [--threads 6]   做過的頁跳過"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np                                        # noqa: E402
import torch                                              # noqa: E402


def main():
    from lexfix33 import compact
    from rerec33 import load_rec, page_image
    from second33 import crop
    from trad import to_trad
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--rec", default=os.environ.get("OPENOCR_REC", ""), help="微調後的權重夾（recfto33.py soup）"); a = ap.parse_args(_a[1:])
    torch.set_num_threads(a.threads); m = load_rec("ctc", a.rec); C = m.characters; batches = sys.modules["oo_ctc"].recognition_batches; cfg = m.config.preprocess_config; out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0, n = time.time(), 0
    for r in map(json.loads, open(a.data, encoding="utf-8")):
        f = out / (r["id"].replace("#", "_") + ".npz")
        if f.exists():
            continue
        im = page_image(r); J = [(i, c) for i, l in enumerate(r["lines"]) if not l.get("src") for c in [crop(im, l)] if c.size and min(c.shape[:2]) >= 4]
        d = {k: v for i in range(len(r["lines"])) for k, v in ((f"c{i}", np.array([], dtype="<U1")), (f"p{i}", np.zeros((0, 1), np.float16)))}
        with torch.no_grad():
            for ix, b in batches([np.ascontiguousarray(c) for _, c in J], cfg, 32):
                P = m(pixel_values=torch.from_numpy(b)).numpy()
                for k, p in zip(ix, P):
                    names, M = compact(p, C, to_trad); d[f"c{J[k][0]}"], d[f"p{J[k][0]}"] = np.array(list(names)), M.astype(np.float16)
        np.savez_compressed(str(f), **d); n += len(J)
    print("完成", n, "行", f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
