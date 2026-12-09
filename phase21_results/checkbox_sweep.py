"""Phase 21 ④：勾選框偵測在開發集上的「誤報」盤點 —— 沒有勾選框的單據不該出現「有勾」的框。
用已有的快取（E1 行）＋ load_document 重新產生的頁面影像（座標一致）。
python -I checkbox_sweep.py [每個國外資料集幾份 = 20；0 = 全部] → 印出每個資料集的方框組數、有勾的框（含選項文字）、
  接上 key 之後真正改變的配對數（schema.kv_pairs 有 / 沒有勾選框；選項型 key 的保護之後）"""
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / os.environ.get("WEBAPP", "webapp")))
import checkbox                                          # noqa: E402
from runner import load_document                         # noqa: E402
from schema import kv_pairs                              # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20


def local(p):
    p = Path(p)
    if p.exists():
        return p
    parts = p.parts
    k = next((i for i, x in enumerate(parts) if x == "OCR experiment"), None)
    return PROJ.joinpath(*parts[k + 1:]) if k is not None else p


def sources():
    yield "TW15", sorted((PROJ / "phase20_results" / "tw_runs").glob("*.json")), None
    yield "NTNU", sorted((PROJ / "phase19_results" / "ntnu_pages").glob("*.json")), PROJ / "phase11_results" / "ntnu_images"
    for ds in ("VAT", "SROIE", "CORD", "WildReceipt"):
        fs = [f for f in sorted((PROJ / "phase17_results" / "runs" / ds).glob("*.json")) if not f.name.endswith(".e5p.json")]
        yield ds, (fs if ds == "VAT" or N <= 0 else random.Random(21).sample(fs, min(N, len(fs)))), None


for ds, files, img_dir in sources():
    n_pages = n_groups = n_boxes = n_checked = n_changed = 0
    ex = []
    t0 = time.time()
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        pages = d if isinstance(d, list) else d.get("pages") or []
        img_path = next(iter(sorted(img_dir.glob(f.stem + ".*"))), None) if img_dir else local(d["image"])
        if not img_path or not img_path.exists():
            continue
        imgs = load_document(img_path)
        if len(imgs) != len(pages):
            continue
        for img, pg in zip(imgs, pages):
            lines = [{"box": ln["box"], "text": ln["text"]} for ln in pg.get("lines") or [] if ln.get("box") and ln.get("text")]
            cbs = checkbox.detect(img, lines)
            n_pages += 1
            n_groups += len({c["group"] for c in cbs})
            n_boxes += len(cbs)
            for c in cbs:
                if c["checked"]:
                    n_checked += 1
                    ex.append(f"{f.stem}: {c['how']} {c['box']} 「{c['label'][:24]}」")
            if any(c["checked"] for c in cbs):
                base = {**pg, "checkboxes": None}
                for p0, p1 in zip(kv_pairs(base), kv_pairs({**pg, "checkboxes": cbs})):
                    if (p0["value"], p0["how"]) != (p1["value"], p1["how"]):
                        n_changed += 1
                        ex.append(f"{f.stem}: 配對改變 {p0['key']} : {p0['value']} → {p1['value']}")
    print(f"{ds:12s} 頁 {n_pages:4d}  方框組 {n_groups:3d}  方框 {n_boxes:4d}  有勾 {n_checked:3d}  配對改變 {n_changed:3d}  "
          f"({time.time() - t0:.0f}s)", flush=True)
    for e in ex[:15]:
        print("    ", e)
