"""部署包「搬到別的資料夾」測試：用硬連結把 output/ 鏡像到另一個路徑（不佔磁碟空間），驗證 runtime / .bat 沒有寫死路徑。
python mirror_bundle.py <來源 output> <目的資料夾> [--only 項目,項目,...]（目的資料夾必須不存在或是空的）
--only：只放這些最上層的檔案 / 資料夾（runtime 底下可寫 runtime/py312），用來驗證「必要」項目的最小部署包。"""
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
refresh = "--refresh" in sys.argv          # 重新連結已經存在的檔案（make_bundle 重寫了 output 的檔案，舊的硬連結還指向舊內容）
if dst.exists() and any(dst.iterdir()) and not refresh:
    sys.exit(f"目的資料夾不是空的：{dst}")
t, n = time.time(), 0
for f in src.rglob("*"):
    if f.is_file():
        rel = f.relative_to(src)
        if rel.parts[0] == "webapp" and (rel.name in ("server.pid",) or rel.suffix == ".log"):
            continue
        if only is not None and not any(rel.as_posix() == o or rel.as_posix().startswith(o + "/") for o in only):
            continue
        d = dst / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        if refresh:
            d.unlink(missing_ok=True)
        os.link(f, d)
        n += 1
print(f"{n} 個檔案（硬連結）→ {dst}，{time.time() - t:.0f} 秒")
