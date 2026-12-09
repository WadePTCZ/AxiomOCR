"""[Phase 16] 把 output/ 做成可以整個複製到另一台電腦的部署包（模型已由 phase12_results/make_output.py 放好）。
python deploy/make_bundle.py <專案資料夾> [--uv <uv.exe>] [--no-torch-wheel] [--no-runtime]
放進 output/：
  webapp/            網頁程式 ＋ 資料的快照（registry.sqlite 等大檔用硬連結）＋ 互動報告用的圖（webapp/report/）
  start.bat / stop.bat / status.bat / setup.bat / allow_lan.bat    [Phase 18] 純 cmd（deploy/bundle/），不用 PowerShell
  runtime/           [Phase 18] 可攜的 Python 3.12 ＋ 套件（py312、py312gpu；硬連結）→ 另一台電腦不用安裝、不用連網
  onnx/              [Phase 18] OpenVINO 加速用的 PaddleOCR ONNX（沒有 NVIDIA GPU 時 CPU 快約 10 倍）
  setup/             verify_env.py、套件清單（由 webapp/requirements-*.txt 產生）、bin/uv.exe、wheels/（torch CUDA wheel，硬連結）
  docker/            Dockerfile.web、Dockerfile.vlm、docker-compose.yml、requirements-web-common.txt；output/.dockerignore
  部署說明.md
程式是「快照」：webapp/ 改了之後重新執行這個腳本即可（幾秒；不碰模型）。使用者在部署包裡產生的資料（版型記憶、已知賣方）不會被覆蓋。"""
import argparse
import os
import re
import shutil
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("project")
ap.add_argument("--uv", default=None, help="uv.exe（放進 setup/bin/，讓新電腦不用先下載 uv）")
ap.add_argument("--no-torch-wheel", action="store_true", help="不附 torch CUDA wheel（1.9 GB）")
ap.add_argument("--no-runtime", action="store_true", help="不放可攜的 Python 執行環境 runtime/（另一台電腦就要先執行 setup.bat 安裝）")
a = ap.parse_args()
PROJ = Path(a.project).resolve()
OUT, DEP, WEB = PROJ / "output", PROJ / "deploy", PROJ / "webapp"
if not (OUT / "E1_fullpage_ocr").is_dir():
    sys.exit("output/ 還沒有模型：先執行 python phase12_results/make_output.py <專案資料夾>")
LINK_MIN = 5 * 2**20                                     # ≥ 5 MB 的資料檔用硬連結（同一顆磁碟不佔空間；複製到別台時變成真的檔案）
KEEP_USER = {"template_memory.json"}                     # 使用者在部署包裡產生的資料：已存在就不覆蓋
n = {"copied": 0, "linked": 0, "kept": 0}


def put(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.name in KEEP_USER:
            n["kept"] += 1
            return
        dst.unlink()
    if src.stat().st_size >= LINK_MIN:
        try:
            os.link(src, dst); n["linked"] += 1
            return
        except OSError:
            pass
    shutil.copy2(src, dst); n["copied"] += 1


def put_tree(src: Path, dst: Path, skip=lambda p: False):
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        if f.is_file() and not skip(rel):
            put(f, dst / rel)


# 1. 網頁程式與資料（快照）；[Phase 18] 部署包的 .bat 是純 cmd → 不放 PowerShell 腳本（server_ctl.ps1 只給專案資料夾用）
SKIP_DIRS = {"uploads", "__pycache__", ".venv", "report"}
SKIP_FILE = re.compile(r"^(test_.*|debug_.*|.*\.log|server\.pid|.*\.ps1|measure_.*\.(?:json|txt))$")   # [Phase 21] 量測結果不放進部署包
for stale in (OUT / "webapp" / "server_ctl.ps1", OUT / "setup" / "setup.ps1"):    # 以前的部署包留下的 PowerShell 腳本
    stale.unlink(missing_ok=True)
put_tree(WEB, OUT / "webapp", skip=lambda r: bool(set(r.parts[:-1]) & SKIP_DIRS) or r.parts[0] in SKIP_DIRS or bool(SKIP_FILE.match(r.name)))
for url_dir, src in (("figs", PROJ / "presentation" / "figs"), ("phase5_results", PROJ / "phase5_results"), ("images", PROJ / "images")):
    put_tree(src, OUT / "webapp" / "report" / url_dir)    # 互動報告（/）用的圖：app.py 找不到 ../presentation/figs 時用這裡

# 2. 啟動 / 關閉 / 檢查 / 區網防火牆：[Phase 18] 純 cmd（deploy/bundle/*.bat，不呼叫 PowerShell；中文訊息由 webapp/ctl.py 印）
for f in ("start.bat", "stop.bat", "status.bat", "setup.bat", "allow_lan.bat", "measure.bat"):    # [Phase 21] measure.bat：速度 / 記憶體量測
    # 一律寫成 CRLF：cmd 讀只有 LF 的批次檔時，goto / call 找標籤可能跨過 512 位元組的緩衝而找不到（時好時壞）
    (OUT / f).unlink(missing_ok=True)
    (OUT / f).write_bytes((DEP / "bundle" / f).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    n["copied"] += 1
for f in ("verify_env.py", "requirements-vlm.txt"):
    put(DEP / "setup" / f, OUT / "setup" / f)
# [Phase 18] OpenVINO 加速用的 ONNX（PaddleOCR det / rec / RepSVTR 轉換而來，phase18_results/convert_onnx.md）
for f in sorted((PROJ / "onnx").glob("*.onnx")):
    put(f, OUT / "onnx" / f.name)
lock = (WEB / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()
base = [ln for ln in lock if not re.match(r"^\s*(torch|torchvision)\b", ln)]        # torch 由 setup.bat 依 GPU / CPU 另外裝
hdr = "# 由 deploy/make_bundle.py 從 webapp/requirements-lock.txt 產生（開發機實際可用的版本）；--no-deps 安裝\n"
(OUT / "setup" / "requirements-base.txt").write_text(hdr + "\n".join(base) + "\n", encoding="utf-8")
put(WEB / "requirements-gpu.txt", OUT / "setup" / "requirements-paddle-gpu.txt")
common = [ln for ln in base if not re.match(r"^\s*paddlepaddle\b", ln)]                # Docker：paddle 本身另外裝（CPU / GPU）
(OUT / "docker").mkdir(exist_ok=True)
(OUT / "docker" / "requirements-web-common.txt").write_text(
    "# 由 deploy/make_bundle.py 產生：requirements-lock.txt 去掉 torch / torchvision / paddlepaddle（Dockerfile 另外裝）\n"
    + "\n".join(common) + "\n", encoding="utf-8")
uv = a.uv or shutil.which("uv") or str(Path(os.environ.get("LOCALAPPDATA", "")) / "ocr-experiment" / "uv" / "uv.exe")
if uv and Path(uv).exists():
    put(Path(uv), OUT / "setup" / "bin" / "uv.exe")
else:
    print("注意：沒有找到 uv.exe → 新電腦的 setup 會從網路下載 uv")
if not a.no_torch_wheel:
    for w in (Path(os.environ.get("LOCALAPPDATA", "")) / "ocr-experiment" / "wheels").glob("torch-*+cu130-*.whl"):
        put(w, OUT / "setup" / "wheels" / w.name)

# 3. Docker 與說明
for f in ("Dockerfile.web", "Dockerfile.vlm", "docker-compose.yml"):
    put(DEP / "docker" / f, OUT / "docker" / f)
put(DEP / "docker" / "dockerignore.txt", OUT / ".dockerignore")
put(DEP / "部署說明.md", OUT / "部署說明.md")

size = sum(f.stat().st_size for f in (OUT / "webapp").rglob("*") if f.is_file())
print(f"部署包：{OUT}；檔案 複製 {n['copied']}、硬連結 {n['linked']}、保留使用者資料 {n['kept']}；webapp/ {size / 2**20:.0f} MB")


# 4. [Phase 18] 可攜的 Python 執行環境 runtime/：另一台電腦不用安裝、不用連網，start.bat 直接用
#    = uv 管理的 Python 3.12（python-build-standalone，整個資料夾可以搬）＋ 開發機環境的 site-packages（版本與測過的完全相同）。
#    開發機上全部用硬連結（不多佔空間）；複製到別台電腦時才變成真的檔案（py312 約 4.2 GB、py312gpu 約 5.1 GB）。
def link_tree(src: Path, dst: Path, skip=lambda rel: False) -> int:
    k = 0
    for f in src.rglob("*"):
        rel = f.relative_to(src)
        if not f.is_file() or skip(rel):
            continue
        t = dst / rel
        t.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(f, t)
        except OSError:
            shutil.copy2(f, t)
        k += 1
    return k


if not a.no_runtime:
    envs = Path(os.environ["OCR_ENV_DIR"]) if os.environ.get("OCR_ENV_DIR") else Path(os.environ.get("LOCALAPPDATA", "")) / "ocr-experiment"
    for name in ("py312", "py312gpu"):
        env = envs / name
        cfg = env / "pyvenv.cfg"
        if not cfg.exists():
            print(f"注意：沒有 {env}（不放 runtime/{name}）")
            continue
        home = Path(re.search(r"^home\s*=\s*(.+)$", cfg.read_text(encoding="utf-8"), re.M).group(1).strip())
        dst = OUT / "runtime" / name
        if dst.exists():
            shutil.rmtree(dst)                              # 重建（環境可能升級 / 移除過套件）
        k = link_tree(home, dst, skip=lambda rel: rel.parts[:2] == ("Lib", "site-packages") or rel.parts[0] == "Scripts")
        k += link_tree(env / "Lib" / "site-packages", dst / "Lib" / "site-packages")
        (dst / "Lib" / "EXTERNALLY-MANAGED").unlink(missing_ok=True)
        gb = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file()) / 2**30
        print(f"runtime/{name}：{k} 個檔案（{gb:.1f} GB，硬連結）← {home.name} ＋ {env}")
