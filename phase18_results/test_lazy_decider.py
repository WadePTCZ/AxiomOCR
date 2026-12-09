"""Phase 18：決策模型「第一個選擇題才載入」（runner._LazyDecider）的機制測試，用假的決策模型（不用等 CPU 上的 4B 模型）。
- 沒有選擇題的頁（po_047）：完全不載入；E5 = E4。
- 有選擇題的頁（n06）：第一題才載入、只載入一次；前向計算次數 = 這一頁實際的次數（不含之前累積的）。
python -I test_lazy_decider.py <專案資料夾>"""
import os
import sys
from pathlib import Path

os.environ.update(OCR_DEVICE="cpu", OCR_ACCEL="openvino", PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True", E5_MODE="kfirst")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.stdout.reconfigure(encoding="utf-8")
P = Path(sys.argv[1])
sys.path.insert(0, str(P / "webapp"))
from runner import Pipeline, load_document               # noqa: E402


class FakeDecider:
    def __init__(self):
        self.n_calls = 100                                # 模擬之前已經累積的次數
        self.loaded = True

    def choose(self, img, key, ftype, shown):
        self.n_calls += len(shown)                        # 每種排列一次前向計算
        p = [1.0 / len(shown)] * len(shown)              # 沒有把握 → 不會改值
        return p, p, 1.0                                  # probs、第一種排列的機率、選項字母的機率總和


pipe, loads = Pipeline(), []


def fake_ensure(progress):
    if pipe.decider is None:
        loads.append(1)
        pipe.decider = FakeDecider()


pipe.ensure_decider = fake_ensure
ok = True
for img_path in (P / "webapp" / "samples" / "po_047.png", P / "phase11_results" / "ntnu_images" / "n06.png"):
    img = load_document(img_path)[0]
    res, _ = pipe.process_page(img, False, lambda m: None)
    pipe.decider, loads[:] = None, []
    asked = []
    pipe.decide_page(img, res, lambda m: asked.append(m) if "選擇題" in m else None)
    s = res["summary"]
    n_fwd = s["timing"]["E5 前向傳播次數"]
    same = all(f["values"].get("E5") == f["values"].get("E4") for f in res["fields"])
    good = (len(loads) == (1 if asked else 0)) and (n_fwd == (pipe.decider.n_calls - 100 if asked else 0)) and same
    ok &= good
    print(f"{img_path.name}: 選擇題 {len(asked)}、載入 {len(loads)} 次、前向計算 {n_fwd}、E5 = E4：{same}  {'OK' if good else 'FAIL'}")
print("結果：" + ("全部通過" if ok else "有項目失敗"))
