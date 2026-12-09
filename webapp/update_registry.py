"""更新財政部營業登記資料（Phase 15，下一步 #4）：下載最新的 BGMOPEN1.zip → 重建 data/registry.sqlite → 更新 output/ 的硬連結。
用法：python update_registry.py            （約 66 MB 下載 ＋ 1–2 分鐘建檔；財政部每日更新）
- 下載到新的空資料夾（下載檔視為不受信任的資料：只解壓縮 CSV、不執行任何內容）
- 建檔成功才替換舊檔（build_registry.py 先寫 .tmp 再改名）
- output/E4_constraint_solver/knowledge/registry.sqlite 是硬連結，新檔是新的檔案 → 重新連結，否則 output/ 會停在舊資料"""
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

URL = "https://eip.fia.gov.tw/data/BGMOPEN1.zip"
HERE = Path(__file__).parent


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    work = Path(tempfile.mkdtemp(prefix="bgmopen1_"))
    z = work / "BGMOPEN1.zip"
    t = time.time()
    print(f"下載 {URL} …", flush=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "registry-updater"})
    with urllib.request.urlopen(req, timeout=600) as r, open(z, "wb") as fh:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b)
    print(f"  {z.stat().st_size / 2**20:.0f} MB，{time.time() - t:.0f} s", flush=True)
    with zipfile.ZipFile(z) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise SystemExit("zip 裡沒有 CSV")
        csv_path = work / Path(names[0]).name
        with zf.open(names[0]) as src, open(csv_path, "wb") as dst:
            while True:
                b = src.read(1 << 20)
                if not b:
                    break
                dst.write(b)
    dst = HERE / "data" / "registry.sqlite"
    subprocess.run([sys.executable, "-I", str(HERE / "build_registry.py"), str(csv_path), str(dst)], check=True)
    # [Phase 15] K9 街道表由登記地址整理而來 → 一起重建
    subprocess.run([sys.executable, "-I", str(HERE / "build_streets.py"), str(dst), str(HERE / "data" / "streets.json")], check=True)
    link = HERE.parent / "output" / "E4_constraint_solver" / "knowledge" / "registry.sqlite"
    if link.parent.exists():
        if link.exists():
            link.unlink()
        try:
            os.link(dst, link)
            print("output/ 的硬連結已更新", flush=True)
        except OSError as e:
            print(f"output/ 的硬連結沒有更新（{e}）；可重跑 phase12_results/make_output.py", flush=True)
    for p in work.iterdir():
        p.unlink()
    work.rmdir()


if __name__ == "__main__":
    main()
