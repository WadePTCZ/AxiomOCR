"""Download nielsr/lilt-xlm-roberta-base (MIT) into phase20_results/lilt/models/ (safetensors only, pinned commit, no token).
python -I download_ckpt.py"""
import json
import os
from pathlib import Path

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
from huggingface_hub import snapshot_download  # noqa: E402

REPO, SHA = "nielsr/lilt-xlm-roberta-base", "39325597c4aa6698a50323f444013287bae52e67"
OUT = Path(__file__).resolve().parent / "models"
p = snapshot_download(REPO, revision=SHA, local_dir=str(OUT), token=False,
                      allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
                                      "special_tokens_map.json", "README.md"])
for f in sorted(Path(p).iterdir()):
    if f.is_file():
        print(f.name, f.stat().st_size)
print(json.dumps(json.loads((OUT / "config.json").read_text(encoding="utf-8")), indent=1))
print((OUT / "tokenizer_config.json").read_text(encoding="utf-8"))
print((OUT / "special_tokens_map.json").read_text(encoding="utf-8"))
print((OUT / "README.md").read_text(encoding="utf-8"))
