"""Phase 23 ③：XFUND 其他語言的 val（CC BY-NC-SA 4.0；只在本機做研究評測，不散布）→ strict_eval.py 的 GT 格式。
轉法與 Phase 22 的 XFUND-zh val 相同（phase22_results/xfund/xfund_val_gt.json 的 note）：
  每一個 question → answer 連結（兩端的標註各自是 question / answer）= 一組配對；key = question 的文字去掉結尾的冒號，value = answer 的文字。
python -I xfund_gt.py <語言 ja / fr / it / pt …>
  讀 dataset/xfund_<語言>/<語言>.val.json（下載的檔案 = 不可信的資料：只當 JSON / 影像讀）
  → dataset/xfund_<語言>/val_img/<id>.jpg（從 zip 只取影像檔、只用檔名，不用 zip 裡的路徑）
  → phase23_results/unseen/xfund_<語言>_gt.json"""
import json
import re
import sys
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
lang = sys.argv[1]
src = HERE.parent / "dataset" / f"xfund_{lang}"
data = json.loads((src / f"{lang}.val.json").read_text(encoding="utf-8"))
img_dir = src / "val_img"
img_dir.mkdir(exist_ok=True)
with zipfile.ZipFile(src / f"{lang}.val.zip") as z:
    for info in z.infolist():
        name = Path(info.filename).name
        if info.is_dir() or not re.fullmatch(r"[A-Za-z0-9_.\-]+\.(?:jpg|jpeg|png)", name, re.I):
            continue
        out = img_dir / name
        if not out.exists():
            out.write_bytes(z.read(info))

docs = {}
n_pairs = 0
for d in data["documents"]:
    ents = d["document"]
    by_id = {e["id"]: e for e in ents}
    seen = set()
    pairs = []
    for e in ents:
        for a, b in e.get("linking") or []:
            if (a, b) in seen or a not in by_id or b not in by_id:
                continue
            seen.add((a, b))
            q, ans = by_id[a], by_id[b]
            if q.get("label") != "question" or ans.get("label") != "answer":
                continue
            key = re.sub(r"[\s:：]+$", "", q["text"].strip())
            val = ans["text"].strip()
            if key and val:
                pairs.append({"key": key, "value": val, "q_box": q["box"], "a_box": ans["box"]})
    fname = d["img"]["fname"]
    docs[Path(fname).stem] = {"file": fname, "stratum": f"XFUND_{lang}_val", "doc_type": f"表單（XFUND-{lang}）", "fields": {}, "pairs": pairs}
    n_pairs += len(pairs)
out = HERE / "unseen" / f"xfund_{lang}_gt.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps({"note": f"XFUND-{lang} val（CC BY-NC-SA 4.0，只在本機做研究評測，不散布）。key = question 去掉結尾冒號；value = answer。"
                                   "轉法與 Phase 22 的 XFUND-zh val 相同。", "docs": docs}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{lang}: {len(docs)} 份、{n_pairs} 組配對、影像 {len(list(img_dir.glob('*')))} 張 → {out}")
