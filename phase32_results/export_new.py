"""Phase 32（180）：依 PROTOCOL7 的部署規則把 NEW = ENS(M1+M2)+ser 匯出成網頁用的模型資料夾（權重逐位元同 D:/p32/runs/M1、M2 的 best.pt，fp32 safetensors）。
python -I export_new.py [--out <專案>/output/E4_constraint_solver/kv_neural_NEW]
同時在 D4 的 manifest 補上 c_model / b_model（kv_neural 依 manifest 找權重檔）。"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
import gt32                                               # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(PROJ / "output" / "E4_constraint_solver" / "kv_neural_NEW"))
A = ap.parse_args()
OUT = Path(A.out)
OUT.mkdir(parents=True, exist_ok=True)
D4 = PROJ / "output" / "E4_constraint_solver" / "kv_neural_D4"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


models = {}
for name in ("M1", "M2"):
    src = Path("D:/p32/runs") / name / "best.pt"
    sd = torch.load(src, map_location="cpu", weights_only=True)
    sd = {k: v.detach().clone().contiguous() for k, v in sd.items()}
    dst = OUT / f"{name}.safetensors"
    save_file(sd, str(dst), metadata={"source": str(src), "phase": "32"})
    back = load_file(str(dst))
    assert back.keys() == sd.keys() and all(torch.equal(back[k], sd[k]) for k in sd), f"{name} 寫回不一致"
    log = json.loads((Path("D:/p32/runs") / name / "log.json").read_text(encoding="utf-8"))
    args = json.loads((Path("D:/p32/runs") / name / "args.json").read_text(encoding="utf-8"))
    models[name] = {"file": dst.name, "sha256": sha(dst), "source_sha256": sha(src), "params": sum(v.numel() for v in sd.values()),
                    "best_val_select": max(r["val_select"] for r in log), "epochs": len(log),
                    "train_args": {k: v for k, v in args.items() if k not in ("out", "cmd", "ckpt")}}
    print(name, models[name]["params"], models[name]["sha256"][:12], flush=True)
for sub in ("lilt-infoxlm-base", "bert-base-uncased"):                    # tokenizer / config 與 D4 相同
    shutil.copytree(D4 / sub, OUT / sub, dirs_exist_ok=True)
ev = json.loads((HERE / "eval32_test.json").read_text(encoding="utf-8"))
ty = json.loads((HERE / "score_typed.json").read_text(encoding="utf-8"))
manifest = {
    "name": "NEW", "system": "ENS(M1+M2)+ser@0.5", "use": "rules+NEW（規則配對先放，NEW 只補規則沒用到的 key / 值）",
    "c_model": "M1.safetensors", "b_model": "M2.safetensors", "tau": 0.5, "pmin": 0.1, "ens_missing": 0.05, "ser_from": "M1", "b_words": "space",
    "fields": gt32.FIELDS, "typed": False, "models": models,
    "results_phase32_test": {"primary1_mean_strict_F1": {"NEW": ev["primary1"]["NEW"], "D4": ev["primary1"]["D4"], "ci95": ev["primary1"]["ci95"]},
                             "invoices_E4full_KV": {"rules+NEW": ty["systems"]["rules+NEW"]["KV"], "rules+D4": ty["systems"]["rules+D4"]["KV"],
                                                    "ci95": ty["primary2"]["ci95"]}},
    "license": "非商業：訓練資料含 XFUND（CC BY-NC-SA 4.0）、FUNSD（非商業研究）、SROIE（研究用途）、增值税发票（未附授權）；"
               "CORD / FATURA 是 CC BY 4.0；LiLT（MIT）、GeoLayoutLM 程式與預訓練權重（Apache-2.0）",
}
(OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
(OUT / "MODEL_CARD.md").write_text(f"""# kv_neural_NEW：全部資料集訓練的 key → value 連結器（Phase 32）

- 用途：`webapp/kv_neural.py`（預設；D4 仍可用 `KV_NEURAL_MODEL=D4` 切回）。規則的配對先放，NEW 只補規則沒用到的 key / 值。
- M1：LiLT（lilt-infoxlm-base，MIT）＋ 角色頭 ＋ 欄位頭（29 類，部署時沒用到）＋ GeoLayoutLM 關係頭；M2：GeoLayoutLM-large（Apache-2.0）。
- 訓練資料：13 個資料集 / 語言的 **OCR 段落**（推論時同一種段落）：XFUND 7 語、FUNSD、CORD、WildReceipt、SROIE、FATURA、增值税发票
  （train 4,699 份；切分與標籤轉移見 phase32_results/manifest32.py、align32.py；PROTOCOL7 在訓練前寫定）。使用者的樣本沒有用來訓練或選模型。
- test（只跑一次）：10 個完整標註 test 的嚴格 F1 平均 NEW {100 * ev['primary1']['NEW']:.1f} vs D4 {100 * ev['primary1']['D4']:.1f}
  （+{100 * ev['primary1']['delta']:.1f}；表單 D4 稍好、收據 / 發票 NEW 大幅較好）；使用者的 19 份發票 E4full KV {100 * ty['systems']['rules+NEW']['KV']:.1f}%
  vs D4 {100 * ty['systems']['rules+D4']['KV']:.1f}%（區間含 0）。
- **非商業用途**（訓練資料的授權）。權重 = 訓練完的 best.pt，逐位元相同（fp32；sha256 在 manifest.json）。
""", encoding="utf-8")
d4m = json.loads((D4 / "manifest.json").read_text(encoding="utf-8"))
d4m.setdefault("c_model", "C4.safetensors")
d4m.setdefault("b_model", "B2.safetensors")
(D4 / "manifest.json").write_text(json.dumps(d4m, ensure_ascii=False, indent=1), encoding="utf-8")
print("→", OUT, round(sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 2**30, 2), "GB")
