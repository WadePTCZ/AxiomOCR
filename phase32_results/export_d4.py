"""Phase 32（172）：把 Phase 30R 的 D4 = ENS(C4+B2)+ser 匯出成網頁用的模型資料夾（不重新訓練、權重逐位元相同，fp32 safetensors）。
python -I export_d4.py [--out <專案>/output/E4_constraint_solver/kv_neural_D4]
內容：C4.safetensors（LiLT ＋ GeoLayoutLM 關係頭 ＋ SER）、B2.safetensors（GeoLayoutLM-large VIE）、lilt-infoxlm-base/（config ＋ tokenizer，不含預訓練權重）、
bert-base-uncased/（詞表 ＋ config）、manifest.json（設定、來源、sha256）、MODEL_CARD.md。"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
R = Path("D:/p30r")
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(PROJ / "output" / "E4_constraint_solver" / "kv_neural_D4"))
A = ap.parse_args()
OUT = Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


models = {}
for name in ("C4", "B2"):
    src = R / "runs" / name / "best.pt"
    sd = torch.load(src, map_location="cpu", weights_only=True)
    sd = {k: v.detach().clone().contiguous() for k, v in sd.items()}        # 共用記憶體的張量分開（safetensors 不收共用）
    assert all(v.dtype == torch.float32 for v in sd.values() if v.is_floating_point()), f"{name} 不是 fp32"
    dst = OUT / f"{name}.safetensors"
    save_file(sd, str(dst), metadata={"source": str(src), "phase": "30R"})
    back = load_file(str(dst))
    assert back.keys() == sd.keys() and all(torch.equal(back[k], sd[k]) for k in sd), f"{name} 寫回不一致"
    args = json.loads((R / "runs" / name / "args.json").read_text(encoding="utf-8"))
    ev = json.loads((R / "runs" / name / "eval_val.json").read_text(encoding="utf-8"))
    models[name] = {"file": dst.name, "sha256": sha(dst), "source_sha256": sha(src), "params": sum(v.numel() for v in sd.values()),
                    "train_args": {k: v for k, v in args.items() if k not in ("out", "cmd")}, "eval_val_keys": sorted(ev)[:12]}
    print(name, models[name]["params"], models[name]["sha256"][:12], flush=True)

for sub, files in (("lilt-infoxlm-base", ("config.json", "tokenizer.json", "special_tokens_map.json", "tokenizer_config.json")),
                   ("bert-base-uncased", ("config.json", "tokenizer_config.json", "vocab.txt"))):
    (OUT / sub).mkdir(exist_ok=True)
    for f in files:
        shutil.copy2(R / "models" / sub / f, OUT / sub / f)

manifest = {
    "name": "D4", "system": "ENS(C4+B2)+ser@0.5", "use": "rules+D4（規則配對先放，D4 只補規則沒用到的 key / 值）",
    "tau": 0.5, "pmin": 0.1, "ens_missing": 0.05, "ser_from": "C4", "b_words": "space",
    "models": models,
    "results_phase30r": {"invoices_E4full_rules+D4_KV": 0.4126, "invoices_current_KV": 0.2896, "xfund_zh_val_e2e_strict_F1_D4": 0.5461},
    "license": "非商業：XFUND（CC BY-NC-SA 4.0）微調；LiLT（MIT）、GeoLayoutLM 程式與預訓練權重（Apache-2.0）、bert-base-uncased 詞表（Apache-2.0）",
}
(OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
(OUT / "MODEL_CARD.md").write_text("""# kv_neural_D4：學習的 key → value 連結器（Phase 30R 的 D4，Phase 32 部署）

- 用途：`webapp/kv_neural.py`。OCR 文字行 → 段落（「X：Y」切成 key ＋ 值）→ 兩個模型各算每一對 (key, value) 的機率 → 平均 → 只留 C4 判成
  question → answer 的配對 → 每個 value 取機率最大的 key（≥ 0.5）→ **規則沒用到的 key / 值才補**（rules+D4）。
- C4：LiLT（SCUT-DLVCLab/lilt-infoxlm-base，MIT）＋ GeoLayoutLM 的關係頭（CRP ＋ RFE）＋ 4 類段落類型；XFUND 7 語 train 的標註實體訓練 24 輪。
- B2：GeoLayoutLM-large（AlibabaResearch，Apache-2.0）全模型微調（24 層 ＋ 影像），XFUND-zh train 20 輪。
- Phase 30R 的成績：使用者的 19 份發票 E4full KV 41.3%（現行 29.0%；與 D′ 41.4% 沒有差別）；XFUND-zh val 端到端嚴格 F1 54.6（D′ 51.6）。
- **非商業用途**：訓練資料 XFUND 是 CC BY-NC-SA 4.0。
- 權重 = Phase 30R 訓練完的 best.pt，逐位元相同（fp32；manifest.json 有 sha256）。GPU：bf16 autocast（同評估）；CPU：fp32。
""", encoding="utf-8")
print("→", OUT, sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 2**30, "GB")
