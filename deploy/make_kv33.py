"""[Phase 34] 把 Phase 33 第三輪的主系統打包成 output/E4_constraint_solver/kv_phase33/（和 kv_neural_NEW/ 一樣，跟著 E4 模型庫發佈）。
python -I deploy/make_kv33.py <來源資料夾>        （2026-12-27 用 D:/p33 做過一次；來源的 .pt 已經清掉，張量和這裡的 .safetensors 逐位元相同）
資料夾的排法 = phase33_results 的程式用的環境變數 P33：runs/（兩個編碼器）、nb/（驗證器）、recft/final/（讀字模型）、tw/（欄位名稱表與字典）、models/（底模，要自己下載）。
2026-12-29（Phase 42）起資料夾裡是第四輪驗收的版本：runs/B21/model.safetensors（用同樣的資料再練 24,000 份）與 nb/ver_final.pkl 直接換上，其他檔案不變；這支程式只記錄原本的打包方式。
權重只換容器（.pt → .safetensors），每個張量逐位元相同；cfg.json 的底模改成相對路徑；cjk_words.json = lexfix33.lexicon() 的結果（原本要讀不公開的訓練答案）。"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1])
OUT = PROJ / "output" / "E4_constraint_solver" / "kv_phase33"
BASE = {"mmBERT-base": ("jhu-clsp/mmBERT-base", "MIT"), "EuroBERT-2.1B": ("EuroBERT/EuroBERT-2.1B", "Apache-2.0")}
COPY = ["nb/ver_final.pkl", "recft/final/PP-OCRv6_medium_rec.onnx", "recft/final/PP-OCRv6_medium_det.onnx", "recft/final/ch_RepSVTR_rec.onnx", "tw/labels33.json", "tw/lat_words.json"]
sys.stdout.reconfigure(encoding="utf-8")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def main():
    import torch
    from safetensors.torch import load_file, save_file
    man = {"name": "Phase 33 第三輪的主系統（MB＋B21，純編碼器）", "files": {}, "source": {}, "base": {f"models/{k}": {"repo": r, "license": l} for k, (r, l) in BASE.items()}}
    man["base"]["models/openocrv2"] = {"repo": "Yesianrohn/OpenOCRv2", "license": "Apache-2.0", "need": ["rec_ctc/", "modeling_openocrv2_rec_ctc.py"]}
    for m in ("MB", "B21"):
        s, d = SRC / "runs" / m, OUT / "runs" / m; d.mkdir(parents=True, exist_ok=True)
        x = torch.load(s / "best.pt", map_location="cpu", weights_only=True); save_file({k: v.contiguous() for k, v in x.items()}, str(d / "model.safetensors"))
        y = load_file(str(d / "model.safetensors")); assert set(x) == set(y) and all(torch.equal(x[k], y[k]) for k in x), m
        c = json.loads((s / "cfg.json").read_text(encoding="utf-8")); c["model"] = "models/" + Path(c["model"]).name; assert Path(c["model"]).name in BASE
        (d / "cfg.json").write_text(json.dumps(c, indent=1), encoding="utf-8"); man["source"][f"runs/{m}/model.safetensors"] = {"best.pt": sha(s / "best.pt"), "tensors": len(x), "params": sum(v.numel() for v in x.values())}
    for f in COPY:
        d = OUT / f; d.parent.mkdir(parents=True, exist_ok=True); d.unlink(missing_ok=True); os.link(SRC / f, d)
    r = subprocess.run([sys.executable, "-I", "-c", "import json,sys; sys.path[:0]=sys.argv[1:3]; sys.argv=sys.argv[:1]; import lexfix33; sys.stdout.write(json.dumps(lexfix33.lexicon(), ensure_ascii=False))", str(PROJ / "phase33_results"), str(PROJ / "webapp")], capture_output=True, check=True)
    (OUT / "tw/cjk_words.json").write_bytes(r.stdout); assert len(json.loads(r.stdout)) > 1000
    (OUT / "MODEL_CARD.md").write_text((PROJ / "deploy" / "kv_phase33_card.md").read_text(encoding="utf-8"), encoding="utf-8")
    for f in sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "manifest.json" and p.relative_to(OUT).parts[0] != "models" and p.name != "lang33.pkl"):
        man["files"][f.relative_to(OUT).as_posix()] = {"sha256": sha(f), "bytes": f.stat().st_size}
    (OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    [print(v["sha256"][:16], v["bytes"], k) for k, v in man["files"].items()]; print("合計", round(sum(v["bytes"] for v in man["files"].values()) / 1e6), "MB")


if __name__ == "__main__":
    main()
