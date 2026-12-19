"""Phase 23：凍結要比較的版本（未見測試只跑一次之前）。
python -I freeze.py <來源 webapp> <目的資料夾> → 複製 .py / static / data（不含 log、uploads、__pycache__、.venv）＋ <目的>.sha256（每個檔一行）。"""
import hashlib
import shutil
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
SKIP_DIRS = {"__pycache__", "uploads", ".venv", "samples"}
SKIP_SUF = {".log", ".pid"}
if dst.exists():
    sys.exit(f"{dst} 已經存在：凍結的版本不能覆寫")
lines = []
for p in sorted(src.rglob("*")):
    rel = p.relative_to(src)
    if p.is_dir() or any(part in SKIP_DIRS for part in rel.parts) or p.suffix in SKIP_SUF:
        continue
    if rel.parts[0].startswith(("measure_", "test_po_")):
        continue
    q = dst / rel
    q.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, q)
    lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {rel.as_posix()}")
(dst.parent / f"{dst.name}.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{len(lines)} 個檔 → {dst}；sha256 → {dst.parent / (dst.name + '.sha256')}")
