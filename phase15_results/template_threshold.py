"""版型記憶的相似度門檻：只用 FATURA 的「訓練版型」（40 個版型 × 4 張）決定，不看評測的 10 個版型。
python template_threshold.py <webapp_dir> <訓練資料夾/FATURA>
輸出：同版型 / 不同版型的相似度分布 → 門檻 = 兩者之間的中點（同版型的 1 百分位與不同版型的 99.9 百分位）。"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
W = Path(sys.argv[1]); sys.path.insert(0, str(W))
import template_memory as T          # noqa: E402

root = Path(sys.argv[2])
sig, tid = [], []
for gp in sorted(root.glob("T*_I*.json")):
    if gp.name.endswith(".gt.json"):
        continue
    m = re.match(r"T(\d+)_I(\d+)", gp.stem)
    sig.append(T.signature(json.loads(gp.read_text(encoding="utf-8"))[0])); tid.append(int(m.group(1)))
S = np.stack(sig); S = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-9)
C = S @ S.T
same, diff = [], []
for i in range(len(tid)):
    for j in range(i + 1, len(tid)):
        (same if tid[i] == tid[j] else diff).append(C[i, j])
same, diff = np.array(same), np.array(diff)
lo, hi = float(np.percentile(same, 1)), float(np.percentile(diff, 99.9))
print(f"訓練版型 {len(set(tid))} 個、{len(tid)} 張：同版型 平均 {same.mean():.3f}、最小 {same.min():.3f}、1 百分位 {lo:.3f}；"
      f"不同版型 平均 {diff.mean():.3f}、最大 {diff.max():.3f}、99.9 百分位 {hi:.3f}")
print(f"建議門檻（中點）：{(lo + hi) / 2:.3f}；min(同) > max(不同)：{same.min() > diff.max()}")
(Path(__file__).parent / "template_threshold.json").write_text(json.dumps(
    {"n_templates": len(set(tid)), "n_docs": len(tid), "same_mean": float(same.mean()), "same_min": float(same.min()), "same_p1": lo,
     "diff_mean": float(diff.mean()), "diff_max": float(diff.max()), "diff_p999": hi, "threshold": (lo + hi) / 2}, indent=1), encoding="utf-8")
