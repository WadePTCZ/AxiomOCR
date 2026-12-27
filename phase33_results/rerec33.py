"""Phase 33（193）：第二個辨識器（OpenOCRv2，Apache-2.0，非 VLM）重讀 PP-OCRv6 的每一個文字行 → 在 OCR json 加 "alt"（文字）、"alt_score"。
python -I rerec33.py --data a.jsonl[,b.jsonl] --ds tw,funsd --out D:/p33/rerec/val_ctc.json [--head ctc|ar] [--threads 8] [--shard k/n]
輸入 = align33 的紀錄（行的文字 ＋ 框、影像路徑）；輸出 {"<ds>|<id>": [[文字, 信心]…]}（與紀錄的行同順序）。模型的程式碼逐檔看過（只有張量運算、沒有網路 / 檔案操作）。"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
import cv2                                                # noqa: E402
import numpy as np                                        # noqa: E402
import torch                                              # noqa: E402

M = Path(os.environ.get("P33", "D:/p33")) / "models/openocrv2"


def load_rec(head, rec=""):                                # rec = 微調後的權重夾（recfto33.py soup）；空的 = 原版
    D = Path(rec) if rec else M / f"rec_{head}"
    import importlib.util
    from safetensors.torch import load_file
    spec = importlib.util.spec_from_file_location("oo_" + head, M / f"modeling_openocrv2_rec_{head}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules["oo_" + head] = mod
    spec.loader.exec_module(mod)
    cfg = mod.OpenOCRv2RecConfig(**{k: v for k, v in json.loads((D / "config.json").read_text(encoding="utf-8")).items() if k not in ("architectures", "model_type", "auto_map", "torch_dtype")})
    m = getattr(mod, "OpenOCRv2RecCTCModel" if head == "ctc" else "OpenOCRv2RecARModel")(cfg)
    miss = m.load_state_dict(load_file(D / "model.safetensors"), strict=False)
    print("missing", len(miss.missing_keys), "unexpected", len(miss.unexpected_keys), flush=True)
    return m.eval()


def page_image(r):
    im = cv2.imdecode(np.fromfile(r["image"], np.uint8), cv2.IMREAD_COLOR)
    h, w = im.shape[:2]
    s = min(1.0, 2400 / max(h, w))
    if s < 1:
        im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    if r.get("crop"):
        x0, y0, x1, y1 = r["crop"]
        im = im[y0:y1, x0:x1]
    return cv2.resize(im, (r["W"], r["H"]), interpolation=cv2.INTER_CUBIC) if im.shape[:2] != (r["H"], r["W"]) else im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--ds", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--head", default="ctc"); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--shard", default="0/1"); ap.add_argument("--dev", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    m = load_rec(a.head).to(a.dev)
    only, (k, n) = set(a.ds.split(",")) - {""}, map(int, a.shard.split("/"))
    recs = [json.loads(l) for f in a.data.split(",") for l in open(f, encoding="utf-8")]
    recs = [r for r in recs if not only or r["ds"] in only][k::n]
    out, t0, nl = {}, time.time(), 0
    for i, r in enumerate(recs):
        im = page_image(r)
        cr = []
        for l in r["lines"]:
            x0, y0, x1, y1 = l["box"]
            p = 0.06 * (y1 - y0)
            cr.append(im[max(0, int(y0 - p)):max(int(y0) + 2, int(y1 + p + 1)), max(0, int(x0 - p)):max(int(x0) + 2, int(x1 + p + 1))])
        res = m.recognize(cr, micro_batch_size=32)
        out[f"{r['ds']}|{r['id']}"] = [[t, round(float(s), 4) if s == s else 0.0] for t, s in res]
        nl += len(cr)
        if i % 25 == 24:
            print(i + 1, "頁", nl, "行", round(time.time() - t0), "s", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("完成", len(out), "頁", nl, "行", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
