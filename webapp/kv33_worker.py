"""[Phase 44] 配對流程的常駐程式：kv33.py 啟動，模型只載入一次；有 NVIDIA 顯示卡時，讀字的模型也放上去。
原本每一步都開一個新程式、重新載入模型（一頁約 15 次）。這裡執行的是同樣的步驟：phase33_results 的同一支程式、同樣的參數、同樣的檔案，所以結果相同；
只替換「載入模型」的函式，讓它們回傳已經在記憶體裡的模型。這裡做不到的步驟回報失敗，由 kv33.py 照原本的方式執行。
協定：標準輸入一行一個 JSON {"script", "args", "env", "log"} → 標準輸出一行一個 JSON {"ok", "sec", "error", "ram", "share", "free", "gpu"}（ram、gpu = 這個程式用掉的 GB；share = ram 占整台電腦的 %；free = 電腦還有多少 GB 記憶體可用）。標準輸入關閉（網頁結束）→ 跟著結束。
環境變數（kv33.py 給）：KV33_READ = cuda（讀字用顯示卡）或 cpu；其他和原本的步驟相同"""
import json
import os
import runpy
import subprocess
import sys
import tempfile
import time
import traceback
from argparse import Namespace
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = HERE.parent / "phase33_results"
sys.path[:0] = [str(S), str(HERE)]
GPU = os.environ.get("KV33_READ") == "cuda"
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch                                              # noqa: E402  要比 paddle 先載入

NEED = 5.0                                                # 編碼器放上顯示卡之前，要有多少 GB 可用（同 enc39.py）
_M = {}


def once(k, f):
    if k not in _M:
        _M[k] = f()
    return _M[k]


def net(p):
    from onnx_torch import Net
    return Net(p, "cuda")


# ---------------------------------------------------------------- 讀字
def engine():
    """ocr34.py：載入一次 OCR，之後每次只執行 ocr33.py 最後的那個迴圈。→ (ocr33.py 的變數, 迴圈)"""
    import layout
    f = layout.split_documents; layout.split_documents = lambda im: [[0, 0, im.shape[1], im.shape[0]]]      # 同 ocr34.py：讀字時不再切；切開單據的 split34.py 要用原本的 → 載入之後換回來
    src = (S / "ocr33.py").read_text(encoding="utf-8"); a, b = src.split("\nk, n = (int(x)")
    try:
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "e.json").write_text("[]"); sys.argv = ["ocr33.py", "--list", f"{t}/e.json", "--out", t]; N = runpy.run_path(str(S / "ocr33.py"), run_name="ocr33")
    finally:
        layout.split_documents = f
    if GPU:
        from model_paths import onnx_path
        p = N["eng"].ocr.paddlex_pipeline; p = getattr(p, "_pipeline", p)
        for m, n in ((p.text_det_model, "PP-OCRv6_medium_det"), (p.text_rec_model, "PP-OCRv6_medium_rec")):
            m.runner = net(onnx_path(n))
    return N, compile("k, n = (int(x)" + b, str(S / "ocr33.py"), "exec")


def ocr(args):
    N, loop = once("ocr", engine); v = dict(zip(args[::2], args[1::2]))
    exec(loop, {**N, "A": Namespace(list=v["--list"], out=v["--out"], shard=v.get("--shard", "0/1"))})      # noqa: S102


def script(args):
    import script34
    sys.argv = ["script34.py", *args]; script34.S.main()


class On:
    """放在顯示卡上的 OpenOCR：輸入輸出都還是主記憶體的張量"""
    def __init__(s, m):
        s.m = m.to("cuda")

    def __getattr__(s, k):
        return getattr(s.m, k)

    def __call__(s, pixel_values):
        return s.m(pixel_values=pixel_values.to("cuda")).cpu()


def opened(args):
    import open33
    import rerec33
    if "load_rec" not in _M:
        f = _M["load_rec"] = rerec33.load_rec
        rerec33.load_rec = lambda head, rec="": once(("open", head, rec), lambda: On(f(head, rec)) if GPU else f(head, rec))
    open33._a = ["open33.py", *args]; open33.main()


def second(args):
    import second33
    if "Rec" not in _M:
        f = _M["Rec"] = second33.Rec

        def load(name, threads):
            r = f(name, threads)
            if GPU:
                r.m = net(f"{second33.ONNX}/{name}/inference.onnx")
            return r
        second33.Rec = lambda name, threads=4: once(("second", name), lambda: load(name, threads))
    second33._a = ["second33.py", *args]; second33.main()


# ---------------------------------------------------------------- 配對
class Here:
    """pair34.py 用 subprocess 開的程式（編碼器、驗證器）→ 在這裡執行"""
    @staticmethod
    def run(c, **k):
        step(Path(c[2]).name, [str(x) for x in c[3:]])


def pair(args):
    import pair34
    pair34.subprocess = Here; pair34._a = ["pair34.py", *args]; pair34.main()


def encode(args):
    """enc39.py（enc34.py ＋ 編碼器在顯示卡、頭在 CPU）：底模與微調的權重留著"""
    import kvllm33 as K
    if "enc" not in _M:
        if "cuda" in args and not torch.cuda.is_available():
            raise RuntimeError("這個 torch 不能用顯示卡")
        if "cuda" in args:
            torch.cuda.empty_cache()                      # 讀字留著備用的空間先還回去，才量得準
        if "cuda" in args and (g := free()) < NEED:
            raise RuntimeError(f"NVIDIA 顯示卡的可用記憶體不夠：{g:.1f} GB，需要 {NEED:.0f} GB")
        K.DEV = torch.device("cpu"); sys.argv = ["enc34.py"]
        import enc34
        E = enc34.E; b, w, t = E.build, E.weights, E.tokenizer; E.build = lambda cfg, dev="cpu", amp="": once(("build", cfg["model"], dev, amp), lambda: b(cfg, dev, amp)); E.weights, E.tokenizer = lru_cache(None)(w), lru_cache(None)(t)
        _M["enc"] = E, compile("if True:" + (S / "enc33.py").read_text(encoding="utf-8").split('if __name__ == "__main__":')[1], str(S / "enc33.py"), "exec")
    E, main = _M["enc"]; E.__dict__["_a"] = ["enc34.py", *args]; exec(main, E.__dict__)      # noqa: S102  同 enc34.py 的最後一段


def free():
    """顯示卡可用的 GB。要問 nvidia-smi：Windows 上 torch 看不到別的程式用掉的部分"""
    return int(subprocess.run(["nvidia-smi", "-i", os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0], "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout) / 1024


def plain(name, args):
    """其他步驟：照原樣執行那支程式。它們 import 的模組與字典會留在記憶體"""
    if "labels" not in _M:
        import pick44
        import post33
        f = _M["labels"] = lru_cache(None)(post33.labels); post33.labels = lambda: set(f()); pick44.pick = lru_cache(None)(pick44.pick)
    sys.argv = [str(S / name), *args]; runpy.run_path(sys.argv[0], run_name="__main__")


STEP = {"ocr34.py": ocr, "script34.py": script, "open33.py": opened, "second33.py": second, "pair34.py": pair, "enc39.py": encode, "enc34.py": encode}


def step(name, args):
    p, a = list(sys.path), sys.argv
    try:
        STEP[name](args) if name in STEP else plain(name, args)
    except SystemExit as x:
        if x.code:
            raise RuntimeError(f"{name} 結束：{x.code}") from None
    finally:
        sys.path[:], sys.argv = p, a


def main():
    import psutil
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1); os.dup2(2, 1); me = psutil.Process(); os.chdir(S)      # 協定用的輸出另外留一份；函式庫印的東西都進記錄檔
    for l in sys.stdin:
        q = json.loads(l); t, old, r = time.time(), dict(os.environ), {"ok": True}; os.environ.update(q["env"])
        with open(q["log"], "a", encoding="utf-8", buffering=1) as f:
            so, se, sys.stdout, sys.stderr = sys.stdout, sys.stderr, f, f
            try:
                step(q["script"], q["args"])
            except Exception as x:                        # noqa: BLE001
                traceback.print_exc(); r = {"ok": False, "error": f"{type(x).__name__}: {x}"[:400]}
            finally:
                sys.stdout, sys.stderr = so, se; os.environ.clear(); os.environ.update(old)
        out.write(json.dumps({**r, "sec": round(time.time() - t, 2), "ram": round(me.memory_info().rss / 2 ** 30, 1), "share": round(me.memory_percent()), "free": round(psutil.virtual_memory().available / 2 ** 30, 1), "gpu": round(torch.cuda.memory_reserved() / 2 ** 30, 1) if GPU else 0}) + "\n")
        if GPU:
            torch.cuda.empty_cache()                      # 備用的空間還給其他程式（字多的頁做完會留著好幾 GB）


if __name__ == "__main__":
    main()
