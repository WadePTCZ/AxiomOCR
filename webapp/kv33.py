"""[Phase 34] Phase 33 的讀字 ＋ 配對流程（phase33_results/sys34.sh ＋ pair34.py 的 Python 版，不需要 bash）。
一批影像 → 每一頁的文字行、配對（含可靠度 q）與沒選上的候選。執行時不用 VLM、不用語言模型，也不用 NVIDIA 顯示卡：
讀字用 CPU（OpenVINO），兩個編碼器用 Intel 內建顯示晶片（有 webapp/.venv_xpu 時）或 CPU。
每一步都是另一個程序（和驗收時相同的程式與參數）→ 結果相同，做完記憶體就還回去。
權重：KV33_DIR → output/E4_constraint_solver/kv_phase33（底模也下載好時）。Python：KV33_PY → 驗收時的環境 → 目前這個 → 其他有 torch 的環境。
python -I kv33.py <清單.json：[{"id", "image"}]> <工作資料夾>        單獨執行 → <工作資料夾>/pairs.json"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, S = HERE.parent, HERE.parent / "phase33_results"
READ = {"KV_NEURAL": "0", "OCR_DEVICE": "cpu", "OV_THREADS": "4", "OCR_DET_BOX_THRESH": "0.25", "OCR_DET_THRESH": "0.15", "SHRINK_T": "40", "SHRINK_H": "32"}      # 和 sys34.sh 的 DET 相同
NEED = ("nb/ver_final.pkl", "recft/final/PP-OCRv6_medium_rec.onnx", "tw/labels33.json", "tw/lang33.pkl", "models/mmBERT-base/pytorch_model.bin", "models/EuroBERT-2.1B/model.safetensors", "models/openocrv2/rec_ctc/model.safetensors")
OURS = re.compile(r"(OCR|KV|VLM|DECIDER|OV|FLAGS|PADDLE|UPSCALE|SHRINK|ITEMS|KIE|LILT|SELLER|TRANSIT|TRANSPORT|ADDR|TEMPLATE|MODELS|E\d)_(?!ASCII_DIR)|(CHECKBOX|LINE_FORM|DOC_SPLIT|KEY_FUZZY|KNOWN_PARTIES|LOW_MEM|LAZY_LOAD|UPSCALE|HEADS|WRAP|OPTS|HF_HUB_OFFLINE)$")      # 網頁自己的設定：不帶進流程，結果才會和驗收時相同
_PY, _ONE = {}, threading.Lock()


def home():
    """權重齊全的資料夾；沒有 → None"""
    for d in (os.environ.get("KV33_DIR"), ROOT / "output" / "E4_constraint_solver" / "kv_phase33"):
        if d and all((Path(d) / x).exists() for x in NEED):
            return Path(d)


def python():
    """有 torch、OpenVINO、scikit-learn 的 Python（網頁可能跑在沒有 torch 的 GPU 版 PaddleOCR 環境）"""
    if "py" not in _PY:
        c = [os.environ.get("KV33_PY"), "D:/miniconda3/envs/dev/python.exe", sys.executable, HERE / ".venv/Scripts/python.exe", ROOT / "output/runtime/py312/python.exe"]      # 驗收時的環境先（其他環境的 OpenCV 版本可能不同）
        t = "import importlib.util as u, sys; sys.exit(any(u.find_spec(m) is None for m in ('torch', 'openvino', 'paddleocr', 'sklearn', 'transformers', 'rapidfuzz', 'cv2')))"
        _PY["py"] = next((str(p) for p in c if p and Path(p).exists() and subprocess.run([str(p), "-I", "-c", t], capture_output=True).returncode == 0), None)
    return _PY["py"]


def pair_python():
    """→ (配對用的 Python, 裝置)"""
    x = HERE / ".venv_xpu/Scripts/python.exe"
    return (str(x), "xpu") if x.exists() and os.environ.get("KV33_DEV", "xpu") == "xpu" else (python(), "cpu")


def missing():
    """不能執行的原因；可以執行 → None"""
    if not (S / "pair34.py").exists():
        return "找不到 phase33_results/ 的程式（部署包沒有放）：請在完整的程式碼資料夾裡開網頁"
    if home() is None:
        return "還沒有下載 Phase 33 的模型（步驟見 README「確認配對」一節）"
    if python() is None:
        return "找不到裝了 torch、OpenVINO、scikit-learn 的 Python（環境變數 KV33_PY 可以指定）"


def on():
    """首頁要不要用新系統：KV33=0 關掉；缺程式、模型或 Python → 不用（首頁照舊用連結器 NEW）"""
    return os.environ.get("KV33", "1") != "0" and missing() is None


def pages(pngs, work, prog=print):
    """首頁切好的頁面（PNG 的內容）→ 每頁的配對。影像與中間檔放在 work，做完就刪（單據是私人的）"""
    w = Path(work); shutil.rmtree(w, ignore_errors=True); w.mkdir(parents=True)
    try:
        L = [{"id": f"p{k}", "image": (w / f"p{k}.png").as_posix(), "pdf": True} for k in range(len(pngs))]      # pdf = 不要再切
        for x, b in zip(L, pngs):
            Path(x["image"]).write_bytes(b)
        R = run(L, w / "run", prog); return [R[x["id"]]["pairs"] for x in L]
    finally:
        shutil.rmtree(w, ignore_errors=True)


def run(items, work, prog=print, n=2):
    """一次只跑一批（首頁和確認頁共用；兩批一起跑記憶體不夠）。items、回傳值見 _run"""
    if not _ONE.acquire(blocking=False):
        prog("等另一批單據配對完"); _ONE.acquire()
    try:
        return _run(items, work, prog, n)
    finally:
        _ONE.release()


def _run(items, work, prog, n):
    """items = [{"id", "image"}]；→ {頁 id: {"page": 頁面紀錄, "pairs": [...], "more": [...]}}"""
    w = Path(work).resolve(); (w / "log").mkdir(parents=True, exist_ok=True); py, (xpy, dev) = python(), pair_python(); H = home()
    env = {**{k: v for k, v in os.environ.items() if not OURS.match(k)}, "P33": H.as_posix(), "OCR_ONNX_DIR": (H / "recft/final").as_posix(), "OPENOCR_REC": "", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "ONEDNN_PRIMITIVE_CACHE_CAPACITY": "16384", "CUDA_VISIBLE_DEVICES": "-1"}
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))                       # noqa: E731

    def sh(tag, script, *a, exe=py, **e):
        with open(w / "log" / f"{tag}.log", "ab") as f:
            r = subprocess.run([exe, "-I", str(S / script), *map(str, a)], cwd=S, env={**env, **e}, stdout=f, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        if r.returncode:
            raise RuntimeError(f"{script}（{tag}）失敗：" + (w / "log" / f"{tag}.log").read_text(encoding="utf-8", errors="replace").strip()[-400:])

    def par(tag, k, *a, **e):                             # 每片最多 12 張：OpenVINO 的動態形狀快取會一直長大，做完一小批就結束程序
        m = max((k + 11) // 12, min(n, k))
        with ThreadPoolExecutor(n) as ex:
            list(ex.map(lambda i: sh(f"{tag}-{i}", *a, "--shard", f"{i}/{m}", **e), range(m)))
    L = w / "list.json"; L.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    pages = lambda x="": sh("lines", "page33.py", "lines", "--list", L, "--ocr", w / "ocr_s", "--probs", w / "ocr", "--ctc", w / "ctc", "--ds", "tw", "--out", w / "pages.jsonl", *(["--ink", x] if x else []))      # noqa: E731  ds 只是標記，不影響結果
    prog("切開多張單據"); sh("split", "split34.py", "--list", L, "--out", w / "parts"); L = w / "parts/list.json" if (w / "parts/list.json").exists() else L
    prog("讀字"); par("ocr", len(load(L)), "ocr34.py", "--list", L, "--out", w / "ocr", **READ)
    prog("轉正"); sh("turn", "turn34.py", "guess", "--list", L, "--ocr", w / "ocr", "--out", w / "turn")
    if load(w / "turn/redo.json"):
        sh("turn", "ocr34.py", "--list", w / "turn/redo.json", "--out", w / "turn/ocr", **READ)
    sh("turn", "turn34.py", "adopt", "--list", L, "--ocr", w / "ocr", "--out", w / "turn"); L = w / "turn/list.json" if (w / "turn/list.json").exists() else L
    sh("tilt", "tilt33.py", "--list", L, "--ocr", w / "ocr", "--out", w / "up")
    if r := load(w / "up/redo.json"):
        par("ocr2", len(r), "ocr34.py", "--list", w / "up/redo.json", "--out", w / "ocr", **READ)
    L = w / "up/list.json" if (w / "up/list.json").exists() else L
    prog("其他文字"); par("script", len(load(L)), "script34.py", "fix", "--list", L, "--ocr", w / "ocr", "--out", w / "ocr_s"); pages()
    prog("補找淡掉的字"); sh("ink", "ink33.py", w / "pages.jsonl", w / "ink"); par("ink", len(load(w / "ink/list.json")), "ocr34.py", "--list", w / "ink/list.json", "--out", w / "ocr_k", **READ); pages(w / "ocr_k")
    prog("第二個讀字模型"); sh("open", "open33.py", "--data", w / "pages.jsonl", "--out", w / "ctc_o", "--threads", 6)
    prog("投票與修字"); F = w / "pages_f.jsonl"; sh("fix", "page33.py", "fix", "--pages", w / "pages.jsonl", "--ctc", w / "ctc", "--others", f"K={w / 'ocr_k'},O={w / 'ctc_o'}", "--out", F)
    sh("fix", "accent34.py", "--pages", F, "--ctc", w / "ctc", "--open", w / "ctc_o", "--out", F); sh("box", "box34.py", "--pages", F, "--ctc", w / "ctc", "--out", F)
    prog("配對"); sh("pair", "pair34.py", "--work", w, "--ds", "tw", "--models", "MB,B21", "--verifier", H / "nb/ver_final.pkl", "--dev", dev, "--threads", 6, "--out", "pairs.json", "--more", "more.json", exe=xpy)
    P, M = load(w / "pairs.json"), load(w / "more.json")
    return {r["id"]: {"page": r, "pairs": P.get(r["id"], []), "more": M.get(r["id"], [])} for r in map(json.loads, open(F, encoding="utf-8"))}


def merge(old, new):
    """首頁的配對清單 → 新系統的配對 ＋ 新系統本來就不處理的兩種（單據上沒有印標籤、依內容判型的票證欄位；幾何判斷的勾選），值已經有的不重複"""
    n = lambda v: re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(v))); have = {n(p["value"]) for p in new}      # noqa: E731
    return [{"key": p["key"], "value": p["value"], "slot": "other", "how": "kv33", "score": round(p["q"], 3), "key_box": None, "value_box": None} for p in new] + \
        [p for p in old if p.get("how") in ("type", "checkbox") and p.get("value") and n(p["value"]) not in have]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if x := missing():
        sys.exit(x)
    import time
    t0 = time.time(); R = run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), sys.argv[2], lambda m: print(f"{time.time() - t0:6.0f} 秒  {m}", flush=True))
    print(f"{time.time() - t0:6.0f} 秒  完成：{len(R)} 頁、{sum(len(r['pairs']) for r in R.values())} 組")
