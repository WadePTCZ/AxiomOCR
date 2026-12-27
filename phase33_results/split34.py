"""Phase 33（292）：一張圖裡有多張單據（或正反兩面拼在一起）→ 先切成獨立的圖，後面每一步都當成一般的一頁。
以前：讀字切成多頁之後，補讀其他文字系統（script33）、墨色影像（ink33）都跳過這種圖，page33 又只留面積最大的一頁 → 其他頁的答案全部漏掉。
切法和讀字用的一樣（webapp/layout.py 的 split_documents，長邊縮到 ≤ 2400 的影像上找分界）；切原解析度的圖。計分時 final33 會把 <id>#p0、#p1… 合併回同一份文件。
python -I split34.py --list <list.json> --out <夾>        → <夾>/list.json（沒有切的照原樣）、<夾>/<id>_p<k>.png"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--list", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); sys.argv = sys.argv[:1]
    import cv2
    import numpy as np
    from layout import split_documents
    out, O = Path(a.out), []; out.mkdir(parents=True, exist_ok=True)
    for x in json.loads(Path(a.list).read_text(encoding="utf-8")):
        im = None if x.get("pdf") else cv2.imdecode(np.fromfile(x["image"], np.uint8), cv2.IMREAD_COLOR)      # PDF 的一頁 = 一份，不切（清單裡寫 pdf: true）
        if im is None:
            O.append(x); continue
        h, w = im.shape[:2]; s = min(1.0, 2400 / max(h, w)); R = split_documents(cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else im)
        if len(R) < 2:
            O.append(x); continue
        for k, r in enumerate(R):
            x0, y0, x1, y1 = [int(round(v / s)) for v in r]; f = out / f"{x['id']}_p{k}.png"
            cv2.imencode(".png", im[y0:min(h, y1), x0:min(w, x1)])[1].tofile(str(f)); O.append({**x, "id": f"{x['id']}#p{k}", "image": f.as_posix()})
        print(x["id"], (h, w), "→", len(R), "張")
    (out / "list.json").write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8"); print(len(O), "張影像")


if __name__ == "__main__":
    main()
