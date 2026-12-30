"""[Phase 34] Phase 33 的讀字 ＋ 配對流程（phase33_results/sys34.sh ＋ pair34.py 的 Python 版，不需要 bash）。
一批影像 → 每一頁的文字行、配對（含可靠度 q）與沒選上的候選。執行時不用 VLM、不用語言模型：
讀字用 NVIDIA 顯示卡（沒有 → CPU ＋ OpenVINO），兩個編碼器依序試 NVIDIA 顯示卡 → Intel 內建顯示晶片（有 webapp/.venv_xpu 時）→ CPU（見 devices）。
[Phase 44] 每一步交給常駐程式 kv33_worker.py 執行（同樣的程式與參數，模型只載入一次；有 NVIDIA 顯示卡時讀字也用它）；常駐程式不能用或那一步失敗 → 照原本的方式，開另一個程序執行那一步。
KV33_RESIDENT=0 → 全部照原本的方式；KV33_READ=cpu → 讀字不用顯示卡。
權重：KV33_DIR → output/E4_constraint_solver/kv_phase33（底模也下載好時）。Python：KV33_PY → 驗收時的環境 → 目前這個 → 其他有 torch 的環境。
python -I kv33.py <清單.json：[{"id", "image"}]> <工作資料夾>        單獨執行 → <工作資料夾>/pairs.json"""
import json
import math
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import threading
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, S = HERE.parent, HERE.parent / "phase33_results"
READ = {"KV_NEURAL": "0", "OCR_DEVICE": "cpu", "OV_THREADS": "4", "OCR_DET_BOX_THRESH": "0.25", "OCR_DET_THRESH": "0.15", "SHRINK_T": "40", "SHRINK_H": "32"}      # 和 sys34.sh 的 DET 相同
NEED = ("nb/ver_final.pkl", "recft/final/PP-OCRv6_medium_rec.onnx", "tw/labels33.json", "tw/lang33.pkl", "models/mmBERT-base/pytorch_model.bin", "models/EuroBERT-2.1B/model.safetensors", "models/EuroBERT-2.1B/config.json", "models/openocrv2/rec_ctc/model.safetensors", "models/openocrv2/rec_ctc/config.json", "models/openocrv2/modeling_openocrv2_rec_ctc.py")
LATE = ("nb/pick44.pkl", "tw/lm44.pkl", "recft/second/inference.onnx", "recft/second/inference.yml", "recft/o2/model.safetensors")      # 挑讀法的權重；沒有 → 不做這一步，其他照舊
OURS = re.compile(r"(OCR|KV|VLM|DECIDER|OV|FLAGS|PADDLE|UPSCALE|SHRINK|ITEMS|KIE|LILT|SELLER|TRANSIT|TRANSPORT|ADDR|TEMPLATE|MODELS|E\d)_(?!ASCII_DIR)|(CHECKBOX|LINE_FORM|DOC_SPLIT|KEY_FUZZY|KNOWN_PARTIES|LOW_MEM|LAZY_LOAD|UPSCALE|HEADS|WRAP|OPTS|HF_HUB_OFFLINE)$")      # 網頁自己的設定：不帶進流程，結果才會和驗收時相同
_PY, _ONE = {}, threading.Lock()
GPU = "import importlib.util as u, sys, torch; (torch.ones(2, device='cuda') * 2).sum().item(); "      # 真的算一次才算數：這個 torch 沒有編進去的顯示卡（例如 cu130 版遇到 GTX 10 系列），is_available() 也是 True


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


def devices():
    """兩個編碼器可以用的 [(Python, 裝置)]，由快到慢；前一個失敗（例如顯示記憶體被別的程式占用）就換下一個。環境變數 KV33_DEV = cuda（預設）、xpu、cpu：從哪一個開始試"""
    if "cuda" not in _PY:                                 # 只查一次：有 NVIDIA 驅動，而且 torch 能用這張顯示卡
        _PY["cuda"] = bool(shutil.which("nvidia-smi")) and subprocess.run([python(), "-I", "-c", GPU], capture_output=True).returncode == 0
    x = HERE / ".venv_xpu/Scripts/python.exe"; o = ["cuda", "xpu", "cpu"]; o = o[o.index(os.environ.get("KV33_DEV", "cuda")):]
    return [(p, d) for p, d, ok in ((python(), "cuda", _PY["cuda"]), (str(x), "xpu", x.exists()), (python(), "cpu", True)) if ok and d in o]


def missing():
    """不能執行的原因；可以執行 → None"""
    if not (S / "pair34.py").exists():
        return "找不到 phase33_results/ 的程式（部署包沒有放）：請在完整的程式碼資料夾裡開網頁"
    if home() is None:
        return "還沒有下載 Phase 33 的模型，或檔案不完整（執行 setup.bat kv33，Ubuntu 是 bash setup.sh kv33；步驟見 README「確認配對」一節）"
    if python() is None:
        return "找不到裝了 torch、OpenVINO、scikit-learn 的 Python（環境變數 KV33_PY 可以指定）"


def on():
    """首頁要不要用新系統：KV33=0 關掉；缺程式、模型或 Python → 不用（首頁照舊用連結器 NEW）"""
    return os.environ.get("KV33", "1") != "0" and missing() is None


def judge():
    """[Phase 44] E5 的配對要用的（Python, 決策模型, 微調的 LoRA ＋ 第二個驗證器的資料夾）。沒有 NVIDIA 顯示卡、檔案或套件不齊、KV33_JUDGE=0 → None（E5 的配對和 E4 相同）"""
    from model_paths import model_dir
    m = model_dir("H2O-Lightning-4B"); d = Path(m).parent / "kv_judge" if m else None
    if os.environ.get("KV33_JUDGE", "1") == "0" or not d or not all((d / x).exists() for x in ("ver_e5.pkl", "lora/adapter_model.safetensors")) or not shutil.which("nvidia-smi"):
        return None
    if "judge" not in _PY:
        from vlm_client import worker_python
        t = GPU + "sys.exit(any(u.find_spec(m) is None for m in ('transformers', 'bitsandbytes', 'peft')))"
        _PY["judge"] = next((str(p) for p in (worker_python(), ROOT / "output/runtime/py312/python.exe", python()) if p and Path(p).exists() and subprocess.run([str(p), "-I", "-c", t], capture_output=True).returncode == 0), None)
    return (_PY["judge"], m, d) if _PY["judge"] else None


class Resident:
    """常駐程式的這一端：啟動、送一個步驟過去、等結果。網頁程式結束時它的標準輸入會關閉，就跟著結束"""
    def __init__(s):
        s.p, s.q, s.lock, s.gpu, s.ready, s.last = None, None, threading.Lock(), False, False, {}      # ready = 啟動之後做完過一批（模型都載入了）

    def start(s, env):
        """沒有在執行就啟動。env = 流程的環境變數（見 _run）"""
        if s.p and s.p.poll() is None:
            return
        s.ready, s.last = False, {}; s.gpu = os.environ.get("KV33_READ", "cuda") == "cuda" and any(d == "cuda" for _, d in devices()); H = env["P33"]
        e = {**env, **READ, "OCR_REC2": "", "ONNX2": f"{H}/recft", "KV33_READ": "cuda" if s.gpu else "cpu", **({"OCR_ACCEL": "paddle", "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"} if s.gpu else {})}
        with open(HERE / "kv33_worker.log", "wb") as f:
            s.p = subprocess.Popen([python(), "-I", str(HERE / "kv33_worker.py")], cwd=S, env=e, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=f, text=True, encoding="utf-8", creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0))
        s.q = queue.Queue(); threading.Thread(target=lambda p, q: ([q.put(l) for l in p.stdout], q.put("")), args=(s.p, s.q), daemon=True).start()

    def call(s, script, a, env, log, limit=1800):
        """做完 → True；做不到（沒有在執行、正在忙、失敗、超過時間）→ False"""
        p = s.p                                           # 執行到一半可能被 stop() 關掉（例如關閉網頁）→ 當作做不到
        if not p or p.poll() is not None or not s.lock.acquire(blocking=s.gpu):      # 讀字用處理器時，兩支可以同時跑的程式不要排隊
            return False
        try:
            p.stdin.write(json.dumps({"script": script, "args": list(map(str, a)), "env": env, "log": str(log)}) + "\n"); p.stdin.flush(); s.last = json.loads(s.q.get(timeout=limit) or '{"ok": false, "error": "程式中斷"}')
            if not s.last["ok"]:
                raise RuntimeError(s.last["error"])
            return True
        except (OSError, queue.Empty, ValueError, RuntimeError) as x:      # 結束它，把記憶體全部讓出來：這一批剩下的步驟照原本的方式，下一批再重新啟動
            print(f"[kv33] 常駐程式沒有做完 {script}（{x!r}）→ 改用原本的方式", flush=True); s.stop(); _PY.pop("cuda", None); return False      # 顯示卡可能斷線了 → 重新檢查能不能用
        finally:
            s.lock.release()

    def stop(s):
        p, s.p = s.p, None
        if p:
            p.kill(); p.wait()


W = Resident()


def warm(work):
    """網頁啟動時在背景先跑一次合成範例：常駐程式把模型都載入，第一份文件就不用等。work = 暫存資料夾（做完就刪）"""
    try:
        if devices()[0][1] == "cuda":                     # 沒有 NVIDIA 顯示卡 → 不先跑：編碼器要用處理器算，要好幾分鐘、約 10 GB
            pages([(HERE / "samples" / "cell5_invoice.png").read_bytes()], work, lambda m: None)
    except Exception:                                     # noqa: BLE001  沒有成功 → 第一份文件用到時再載入
        traceback.print_exc()


def rest():
    """讓出常駐程式的記憶體（接著要用決策模型、OCRia-1）。確認頁正在配對 → 等它做完那一批"""
    with _ONE:
        W.stop()


def loaded():
    """常駐程式在執行，而且模型都載入了"""
    return W.ready and W.p is not None and W.p.poll() is None


def state():
    """給網頁的狀態列"""
    if x := missing():
        return "不能用：" + x
    if loaded():
        return f"就緒（{'NVIDIA 顯示卡' if W.gpu else '處理器'}）"
    return "載入中" if _ONE.locked() else "未載入（用到時才載入）"


def origin(r, it, size):
    """頁面紀錄 r 的座標 → 原圖的像素：倒著還原流程對這一頁做過的事（攤平 flat33 → 縮放 → 轉正 tilt33 → 轉 90 度 turn34）。size = 原圖的寬、高"""
    (w0, h0), k = size, it.get("turn", 0); w, h = (h0, w0) if k % 2 else (w0, h0); a = math.radians(it.get("tilt", 0)); c, s = math.cos(a), math.sin(a)
    W, H = (int(h * abs(s) + w * abs(c)), int(h * abs(c) + w * abs(s))) if a else (w, h); t0, t1, t2, m, H0 = r.get("flat_by") or (0, 0, 0, 0, r["H"])

    def f(x, y):
        u = x / r["W"] - 0.5; y = (y + m + r["W"] * u * (t0 + t1 * u / 2 - t2 / 2)) / (1 - r["W"] * t2 * u / H0)
        x, y = x * W / r["W"] - W / 2, y * H / H0 - H / 2; x, y = c * x - s * y + w / 2, s * x + c * y + h / 2
        return ((x, y), (w0 - y, x), (w0 - x, h0 - y), (y, h0 - x))[k]
    return f


def hull(B, f, size):
    """一組框（標籤或值可能折成好幾行）→ 原圖上包住它們的一個框 [x0, y0, x1, y1]"""
    X, Y = zip(*(f(x, y) for x0, y0, x1, y1 in B for x in (x0, x1) for y in (y0, y1))); clip = lambda v, m: round(min(max(v, 0), m))      # noqa: E731
    return [clip(min(X), size[0]), clip(min(Y), size[1]), clip(max(X), size[0]), clip(max(Y), size[1])]


def pages(pngs, work, prog=print, jd=None):
    """首頁切好的頁面（PNG 的內容）→ 每頁的 (E4 的配對, E5 的配對或 None)，配對 = [{key, value, q, key_box, value_box}]（框是原圖的像素）。jd = judge()。影像與中間檔放在 work，做完就刪（單據是私人的）"""
    w = Path(work); shutil.rmtree(w, ignore_errors=True); w.mkdir(parents=True)
    try:
        L = [{"id": f"p{k}", "image": (w / f"p{k}.png").as_posix(), "pdf": True} for k in range(len(pngs))]      # pdf = 不要再切
        for x, b in zip(L, pngs):
            Path(x["image"]).write_bytes(b)
        R = run(L, w / "run", prog, jd=jd); out = []
        for x, b in zip(L, pngs):
            q, z = R[x["id"]], struct.unpack(">II", b[16:24]); f = origin(q["page"], q["it"], z)
            out.append([P if P is None else [{"key": p["key"], "value": p["value"], "q": p["q"], "key_box": hull(p["kb"], f, z), "value_box": hull(p["vb"], f, z)} for p in P] for P in (q["pairs"], q["pairs5"])])
        return out
    finally:
        shutil.rmtree(w, ignore_errors=True)


def run(items, work, prog=print, n=2, jd=None):
    """一次只跑一批（首頁和確認頁共用；兩批一起跑記憶體不夠）。items、回傳值見 _run"""
    if not _ONE.acquire(blocking=False):
        prog("等另一批單據配對完"); _ONE.acquire()
    try:
        return _run(items, work, prog, n, jd)
    finally:
        _ONE.release()


def _run(items, work, prog, n, jd):
    """items = [{"id", "image"}]；→ {頁 id: {"page": 頁面紀錄, "it": 清單裡的那一筆（含轉了幾度）, "pairs": [...], "more": [...], "pairs5": 決策模型確認過的配對（E5），沒有用 → None}}"""
    w = Path(work).resolve(); (w / "log").mkdir(parents=True, exist_ok=True); py, H = python(), home()
    env = {**{k: v for k, v in os.environ.items() if not OURS.match(k)}, "P33": H.as_posix(), "OCR_ONNX_DIR": (H / "recft/final").as_posix(), "OPENOCR_REC": "", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "ONEDNN_PRIMITIVE_CACHE_CAPACITY": "16384", "CUDA_VISIBLE_DEVICES": "-1"}
    load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))                       # noqa: E731
    if os.environ.get("KV33_RESIDENT", "1") != "0":
        W.start(env)

    def sh(tag, script, *a, exe=py, **e):
        here = "--dev" not in a or (W.gpu and "cuda" in a)      # 編碼器不是由常駐程式用顯示卡算 → 另開程序：約 10 GB，做完要還回去
        if here and exe == py and W.call(script, a, e, w / "log" / f"{tag}.log"):
            return
        if not here and W.last.get("free", 99) < 14:            # 記憶體放不下兩邊 → 常駐程式先結束，後面的步驟照原本的方式
            W.stop()
        with open(w / "log" / f"{tag}.log", "ab") as f:
            r = subprocess.run([exe, "-I", str(S / script), *map(str, a)], cwd=S, env={**env, **e}, stdout=f, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
        if r.returncode:
            raise RuntimeError(f"{script}（{tag}）失敗：" + (w / "log" / f"{tag}.log").read_text(encoding="utf-8", errors="replace").strip()[-400:])

    def par(tag, k, *a, **e):                             # 每片最多 12 張：OpenVINO 的動態形狀快取會一直長大，做完一小批就結束程序
        m = 1 if W.p and (W.gpu or k < 3) else max((k + 11) // 12, min(n, k))      # 常駐程式一次做完；讀字用處理器而且頁數多 → 還是分給好幾個程序比較快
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
    prog("配對"); D = devices()
    for k, (exe, dev) in enumerate(D):
        try:
            sh("pair", "pair34.py", "--work", w, "--ds", "tw", "--models", "MB,B21", "--verifier", H / "nb/ver_final.pkl", "--dev", dev, "--threads", 6, "--out", "pairs.json", "--more", "more.json", *(["--judge", "judge"] if jd else []), exe=exe, KV33_GPU=os.environ.get("CUDA_VISIBLE_DEVICES", "0")); break
        except RuntimeError:
            if k == len(D) - 1:
                raise
            prog(f"{dev} 不能用，改用 {D[k + 1][1]} 配對")
    P5 = {}
    if jd:                                                # [Phase 44] E5：決策模型只回答「是／否」的機率，第二個驗證器重新決定沒把握的配對
        W.stop()                                          # 決策模型要用顯示卡的記憶體 → 常駐程式先結束
        try:
            prog("決策模型確認沒把握的配對"); sh("judge", "judge34.py", w / "judge", jd[1], jd[2] / "lora", exe=jd[0], CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"), HF_HUB_OFFLINE="1")
            sh("judge", "verify34.py", "judged", "--model", jd[2] / "ver_e5.pkl", "--work", w, "--judge", w / "judge", "--src", f"mix={w / 'raw_mix_MB_B21.pt'}", "--out", w / "pairs5.json"); P5 = load(w / "pairs5.json")
        except RuntimeError as x:
            prog(f"決策模型沒有跑成功，E5 的配對和 E4 相同（{str(x)[-200:]}）")
    if all((H / x).exists() for x in LATE):               # [Phase 44] 先配對、後換字：輸出用到的行再用另外兩個讀字模型讀一次，挑讀法覺得別的讀法比較好才換字；哪個標籤配哪個值不會變
        try:
            prog("重讀輸出的文字"); sh("late", "late34.py", "need", "--work", w); N = ("--data", w / "pages_l.jsonl", "--threads", 6, "--out")
            with ThreadPoolExecutor(2) as ex:
                list(ex.map(lambda f: f(), (lambda: sh("late-a", "second33.py", "probs", *N, w / "ctc2", "--model", "second", ONNX2=(H / "recft").as_posix()), lambda: sh("late-o", "open33.py", *N, w / "ctc2_o", OPENOCR_REC=(H / "recft/o2").as_posix()))))
            sh("late", "late34.py", "put", "--work", w); P5 = load(w / "pairs5.json") if P5 else P5
        except RuntimeError as x:
            prog(f"重讀沒有跑成功，用原本的字（{str(x)[-200:]}）")
    P, M, I = load(w / "pairs.json"), load(w / "more.json"), {x["id"]: x for x in load(L)}; W.ready = True
    if W.last.get("share", 0) > 40:                       # 讀字用處理器時，OpenVINO 的動態形狀快取會一直長大 → 用掉超過四成的記憶體就結束，下一批再重新啟動
        W.stop()
    return {r["id"]: {"page": r, "it": I[r["doc"]], "pairs": P.get(r["id"], []), "more": M.get(r["id"], []), "pairs5": P5.get(r["id"])} for r in map(json.loads, open(F, encoding="utf-8"))}


def merge(old, new, up=1.0):
    """首頁的配對清單（格式和原本的清單相同；up = 頁面的放大倍數）→ 新系統的配對 ＋ 新系統不處理的：單據上沒有印標籤、依內容判型的票證欄位與幾何判斷的勾選（值已經有的不重複）；
    規則認得、但找不到值的標籤（value = None；新系統已經用掉的不列）。slot（固定欄位名稱）照舊由規則認的標籤決定，其他是 other"""
    n = lambda v: re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(v))); have = {n(p["value"]) for p in new}; big = lambda b: [round(v * up) for v in b]      # noqa: E731
    same = lambda a, b: max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) >= 0.5 * max(1, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))      # noqa: E731
    out = [{"key": p["key"], "value": p["value"], "slot": "other", "how": "kv33", "score": round(p["q"], 3), "key_box": big(p["key_box"]), "value_box": big(p["value_box"])} for p in new]; K = [p for p in old if p.get("how") != "type" and p.get("key_box")]
    for p in out:
        p["slot"] = next((q["slot"] for q in K if q["slot"] != "other" and same(p["key_box"], q["key_box"])), "other")
    return out + [p for p in old if p.get("how") in ("type", "checkbox") and p.get("value") and n(p["value"]) not in have] + \
        [p for p in K if p.get("value") is None and not any(same(p["key_box"], q[b]) for q in out for b in ("key_box", "value_box"))]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if x := missing():
        sys.exit(x)
    import time
    t0 = time.time(); R = run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), sys.argv[2], lambda m: print(f"{time.time() - t0:6.0f} 秒  {m}", flush=True))
    print(f"{time.time() - t0:6.0f} 秒  完成：{len(R)} 頁、{sum(len(r['pairs']) for r in R.values())} 組")
