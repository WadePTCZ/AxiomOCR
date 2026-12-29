"""[Phase 16] 模型放在哪裡：部署包（output/）裡的模型優先，不靠這台電腦的下載快取。
每個模型的搜尋順序：
  1. 環境變數（OCR_DET_DIR、OCR_REC_DIR、OCR_REC2_DIR、DECIDER_PATH、VLM_PATH）
  2. MODELS_DIR（環境變數）、webapp 的上一層（部署包：output/）、上一層的 output/（專案資料夾）底下的 E*/<模型名稱>/
  3. 找不到 → None：PaddleX / Hugging Face 的預設快取（沒有就下載）
模型資料夾要有該模型的必要檔案才算（PaddleX：inference.json ＋ inference.pdiparams；Hugging Face：config.json）。"""
import os
from pathlib import Path
from typing import List, Optional

HERE = Path(__file__).parent
ENV = {"PP-OCRv6_medium_det": "OCR_DET_DIR", "PP-OCRv6_medium_rec": "OCR_REC_DIR", "ch_RepSVTR_rec": "OCR_REC2_DIR",
       "H2O-Lightning-4B": "DECIDER_PATH", "OCRia-1": "VLM_PATH"}
NEED = {"paddle": ("inference.json", "inference.pdiparams"), "hf": ("config.json",)}


def _kind(name: str) -> str:
    return "hf" if name in ("H2O-Lightning-4B", "OCRia-1") else "paddle"


def roots() -> List[Path]:
    r = [Path(os.environ["MODELS_DIR"])] if os.environ.get("MODELS_DIR") else []
    return r + [HERE.parent, HERE.parent / "output"]


def _ok(d: Path, name: str) -> bool:
    return d.is_dir() and all((d / f).exists() for f in NEED[_kind(name)])


def model_dir(name: str) -> Optional[str]:
    e = ENV.get(name)
    if e and os.environ.get(e):
        return os.environ[e]                         # 使用者指定（可以是資料夾，也可以是 Hugging Face 的 repo id）
    for root in roots():
        if not root.is_dir():
            continue
        for d in sorted(root.glob(f"E*/{name}")):
            if _ok(d, name):
                return str(d)
    return None


def ascii_dir() -> Path:
    """[Phase 18] 只有 ASCII 的資料夾（%ProgramData%\\ocr-experiment；OCR_ASCII_DIR 可改）：給讀不了中文路徑的 C++ 函式庫用。"""
    return Path(os.environ.get("OCR_ASCII_DIR") or Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "ocr-experiment")


def paddle_dir(name: str) -> Optional[str]:
    """[Phase 18] 給 Paddle 用的模型資料夾。Paddle 的 C++ 在 Windows 用 ANSI API 開模型檔：路徑有中文等非 ASCII 字元就讀不到
    （json parse error：attempting to parse an empty input）→ 部署包放在這種路徑時，把模型複製一份到 ascii_dir()\\models
    （det 59 MB、rec 73 MB、RepSVTR 24 MB，只複製一次；檔案大小不同才重新複製）。"""
    d = model_dir(name)
    if d is None or os.name != "nt" or d.isascii() or not Path(d).is_dir():
        return d
    import hashlib
    import shutil
    src = Path(d)
    dst = ascii_dir() / "models" / f"{name}-{hashlib.sha1(d.encode('utf-8')).hexdigest()[:8]}"
    if not str(dst).isascii():
        return d
    try:
        same = _ok(dst, name) and all((dst / f).stat().st_size == (src / f).stat().st_size for f in NEED["paddle"])
        if not same:
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(src, tmp)
            shutil.rmtree(dst, ignore_errors=True)
            tmp.rename(dst)
        return str(dst)
    except OSError:
        return d


def onnx_path(name: str) -> Optional[str]:
    """[Phase 18] OpenVINO 加速用的 ONNX（PaddleOCR det / rec 轉換而來）：OCR_ONNX_DIR、各 root 底下的 onnx/<模型名稱>.onnx；[Phase 44] 沒有就用 Hugging Face 的 E4 模型庫附的 onnx/。"""
    cands = ([Path(os.environ["OCR_ONNX_DIR"])] if os.environ.get("OCR_ONNX_DIR") else []) + [r / d for r in roots() for d in ("onnx", "E4_constraint_solver/onnx")]
    for d in cands:
        p = d / f"{name}.onnx"
        if p.exists():
            return str(p)
    return None


def describe() -> dict:
    """給 /api/health 與 setup 驗證用：每個模型實際會從哪裡載入。"""
    return {n: (model_dir(n) or "（預設快取 / 下載）") for n in ENV}
