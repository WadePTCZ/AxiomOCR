"""網頁管線的 E5（E5_MODE=kfirst）與離線 E5p（apply_e5p.py）是否一致：python test_kfirst.py <doc，例 n05>"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "webapp"))
from runner import Pipeline, load_document    # noqa: E402

did = sys.argv[1]
run = json.loads((HERE / "runs" / "NTNU" / f"{did}.json").read_text(encoding="utf-8"))
ov = json.loads((HERE / "runs" / "NTNU" / f"{did}.e5p.json").read_text(encoding="utf-8"))
pipe = Pipeline()
for pi, img in enumerate(load_document(Path(run["image"]))):
    res, _ = pipe.process_page(img, True, lambda m: None)
    s = res["summary"]
    print(f"p{pi}: e5_mode={s.get('e5_mode')} 改了 {s.get('e5_changed')} 個；E5 {s['timing'].get('E5 決策模型')} s、前向 {s['timing'].get('E5 前向傳播次數')} 次")
    old = run["pages"][pi]
    d4 = sum(a["values"]["E4"] != b["values"]["E4"] for a, b in zip(res["fields"], old["fields"]))
    want = {int(k): v["value"] for k, v in ov["pages"][pi].items()}
    got = {f["id"]: f["values"]["E5"] for f in res["fields"] if f["values"].get("E5") != f["values"].get("E4")}
    print(f"   E4 與存檔不同的欄位 {d4}；E5 改動：網頁 {len(got)}、離線 {len(want)}、相同 {sum(got.get(k) == v for k, v in want.items())}")
    for k in sorted(set(got) | set(want)):
        if got.get(k) != want.get(k):
            print(f"   ✗ 欄位 {k}: 網頁 {got.get(k)!r} / 離線 {want.get(k)!r}")
    acc = [f for f in res["fields"] if (f.get("decider") or {}).get("accepted")]
    for f in acc[:3]:
        print(f"   例：{f['key']} E4={f['values']['E4']!r} → E5={f['values']['E5']!r} gate={f['gate'].get('E5')} conf={f['conf'].get('E5')}")
