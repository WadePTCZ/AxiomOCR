"""Phase 33（226）：兩個從同一個起點微調出來的模型，權重取加權平均（WiSE-FT）：θ = (1 − α)·θ_A ＋ α·θ_B，θ = 每一個訓練過的權重（LoRA ＋ 頭），α 預設 0.5。
python -I soup33.py <A> <B> <新名稱> [α]      （都是 D:/p33/runs 裡的名稱；S1 = M1 ＋ R1t、S2 = S1 ＋ F1）"""
import json
import shutil
import sys
from pathlib import Path

import torch

A, B, new, a, root = *sys.argv[1:4], float(sys.argv[4]) if len(sys.argv) > 4 else 0.5, Path("D:/p33/runs")
x, y = (torch.load(root / n / "best.pt", map_location="cpu", weights_only=True) for n in (A, B))
assert x.keys() == y.keys(), x.keys() ^ y.keys()
z = {k: ((1 - a) * x[k].float() + a * v.float()).to(v.dtype) if v.is_floating_point() else v for k, v in y.items()}
(root / new).mkdir(exist_ok=True)
shutil.copy(root / B / "cfg.json", root / new / "cfg.json")
torch.save(z, root / new / "best.pt")
(root / new / "args.json").write_text(json.dumps({"soup": [A, B], "alpha": a}), encoding="utf-8")
print(new, len(z), "個權重張量")
