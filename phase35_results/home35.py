"""Phase 35 ①：首頁現在的 E4（和 start.bat -Cpu 相同的 Python 與環境變數）在使用者的樣本上跑一次 → 每份一個 JSON ＋ 每頁的影像（新系統用同一張）。
<webapp/.venv 的 python> -I home35.py <輸出夾> <i/n>        只印每份的頁數與秒數"""
import ctypes
import json
import os
import sys
import time
import unicodedata
from pathlib import Path

for k, v in {"KMP_DUPLICATE_LIB_OK": "TRUE", "FLAGS_use_mkldnn": "0", "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True", "HF_HUB_OFFLINE": "1", "OPENVINO_TELEMETRY_OPTOUT": "1",      # app.py
             "OCR_DEVICE": "auto", "PADDLE_PDX_MODEL_SOURCE": "huggingface", "CUDA_VISIBLE_DEVICES": "-1"}.items():      # server_ctl.ps1；NVIDIA 顯示卡故障中 → 不碰
    os.environ.setdefault(k, v)
sys.stdout.reconfigure(encoding="utf-8")
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)      # 低一級的優先權：使用者可能在用電腦
PROJ = Path(__file__).resolve().parent.parent
REF = PROJ / "參考資料"
SETS = {"inv": REF / "20261218" / "發票樣本", "ntnu": REF / "國立臺灣師範大學", "tw": REF / "台灣發票收據"}
nfc = lambda s: unicodedata.normalize("NFC", s)      # noqa: E731


def docs():
    """[(編號, 組, 檔名, 影像, 答案)]：有答案的才跑"""
    O = []
    for t, d in SETS.items():
        g = {nfc(f.stem): f for f in (d / "GT").glob("*.json")}
        O += [(t, nfc(f.stem), f, g[nfc(f.stem)]) for f in sorted(d.iterdir()) if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".pdf") and nfc(f.stem) in g]
    return [(f"d{k:02d}", *x) for k, x in enumerate(O)]


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve(); i, n = map(int, sys.argv[2].split("/")); (out / "old").mkdir(parents=True, exist_ok=True); (out / "img").mkdir(exist_ok=True)
    sys.path.insert(0, str(PROJ / "webapp"))
    import runner
    runner.torch_before_paddle()
    import cv2
    pipe = runner.Pipeline()
    for k, t, stem, f, _ in docs()[i::n]:
        if (out / "old" / f"{k}.json").exists():
            continue
        t0 = time.time(); P = []
        for im in runner.load_document(f):
            for sub, res, _c in pipe.process_image(im, False, lambda m: None):
                cv2.imencode(".png", sub)[1].tofile(str(out / "img" / f"{k}p{len(P)}.png")); P.append(res)
        json.dump({"set": t, "stem": stem, "sec": round(time.time() - t0, 1), "pages": P}, open(out / "old" / f"{k}.json", "w", encoding="utf-8"), ensure_ascii=False, default=str)
        print(k, len(P), "頁", round(time.time() - t0, 1), "秒", [p["summary"].get("kv_neural_error") for p in P if p["summary"].get("kv_neural_error")], flush=True)
