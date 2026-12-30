"""本機網頁伺服器：上傳辨識（首頁 /；舊網址 /demo 是同一頁）。[Phase 22] 實驗報告頁移除（使用者要求；報告在簡報裡）。
啟動：python app.py  → 瀏覽器開 http://127.0.0.1:8000/
[Phase 16] 裝置自動判斷（OCR_DEVICE=auto）：Paddle 看得到 GPU 就用 GPU，否則 CPU；沒有可用的 GPU 時 E6（OCRia-1）不提供。
模型優先從部署包（output/E*/）載入（model_paths.py）。HOST（預設 127.0.0.1；Docker 用 0.0.0.0）、PORT（預設 8000）。"""
import os
import sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")          # paddle 與 torch 各帶一份 OpenMP
os.environ.setdefault("FLAGS_use_mkldnn", "0")                  # Paddle 3.x 的 PIR + oneDNN 在 Windows 會報錯
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")                    # 決策模型已在 HF 快取，不連網
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")         # [Phase 18] OpenVINO 不送使用統計（部署在公司內網）
if os.environ.get("SERVER_LOG"):
    # [Phase 18] 部署包的 start.bat 用 pythonw.exe（沒有視窗）啟動：輸出自己寫到紀錄檔（pythonw 沒有 stdout / stderr）
    _log = os.environ["SERVER_LOG"]
    sys.stdout = open(_log, "a", encoding="utf-8", buffering=1)
    sys.stderr = open(os.path.splitext(_log)[0] + ".err.log", "a", encoding="utf-8", buffering=1)

import copy
import json
import queue
import shutil
import socket
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from runner import (Pipeline, load_document, torch_available, vlm_in_worker, decider_available, decider_in_worker,
                    E5_MODE, low_mem, total_ram_gb, upscale_image, _attach_schema, _kv_neural)
import kv33                                               # [Phase 35] 首頁的「文件上所有的 key → value」＝ Phase 33 的新系統
import review                                             # [Phase 34] 確認頁：有把握的先用，其餘由人確認

UPLOADS = HERE / "uploads"; UPLOADS.mkdir(exist_ok=True)
SAMPLES = HERE / "samples"
MAX_MB = 30
JOB_KEEP = int(os.environ.get("JOB_KEEP", "30"))     # [Phase 18] 區網多人使用：記憶體裡只留最近 N 份工作（圖與結果）

app = FastAPI(title="零 VLM PO 辨識展示")
app.include_router(review.router)
PIPE = Pipeline()
JOBS: dict = {}
Q: "queue.Queue[str]" = queue.Queue()
STATE = {"engine": "未載入", "decider": "未載入", "vlm": "未載入（用到時才載入）", "cuda": None, "gpu": None, "device": None}


def lan_urls(port: int) -> list:
    """[Phase 18] 這台電腦的區網 IPv4 位址（給同一個網路的其他人連）：127.x、169.254.x（沒拿到 DHCP）除外。"""
    ips, primary = set(), None
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:                                                  # 預設路由那張網卡（不會真的送出封包）→ 排第一個（WSL / VPN 的虛擬網卡排後面）
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("10.255.255.255", 1)); primary = s.getsockname()[0]; s.close()
    except OSError:
        pass
    order = ([primary] if primary else []) + sorted(ips - {primary})
    return [f"http://{ip}:{port}/" for ip in order if ip and not ip.startswith(("127.", "169.254."))]


def _gc_jobs():
    """只留最近 JOB_KEEP 份工作；完成 / 失敗的舊工作連同圖片從記憶體移除（排隊中 / 執行中的不動）。"""
    done = sorted((j for j in JOBS.values() if j["status"] in ("done", "error")), key=lambda j: j["created"])
    for j in done[:max(0, len(JOBS) - JOB_KEEP)]:
        JOBS.pop(j["id"], None)


def _cuda():
    """這個伺服器能不能用 GPU（決定 E6 / 決策模型能不能用）。torch 環境：torch.cuda；GPU 版 PaddleOCR 的環境（沒有 torch）：
    [Phase 16] 看 PaddleOCR 實際選到的裝置（OCR_DEVICE=auto 的偵測結果），引擎還沒載入前不下結論（不快取）。
    不能在引擎載入前 import paddle：PaddleX 要求在它初始化之前 paddle 沒被載入（health 可能比 PaddleOCR 先被呼叫）。"""
    if STATE["cuda"] is None:
        try:
            if torch_available():
                import torch
                STATE["cuda"] = bool(torch.cuda.is_available())
                STATE["gpu"] = torch.cuda.get_device_name(0) if STATE["cuda"] else None
            elif PIPE.engine is not None:
                STATE["cuda"] = PIPE.engine.device.startswith("gpu")
                if STATE["cuda"]:
                    try:
                        import paddle
                        STATE["gpu"] = paddle.device.cuda.get_device_name(0)
                    except Exception:                 # noqa: BLE001
                        STATE["gpu"] = "GPU"
            else:
                return False
        except Exception:
            STATE["cuda"] = False
    return STATE["cuda"]


def _vlm_state() -> str:
    v = PIPE.vlm
    if v is None:
        return "未載入（用到時才載入）"
    if hasattr(v, "health"):                          # 另一個程序（vlm_worker）
        h = v.health()
        if not h:
            return "worker 未啟動"
        return {"ready": "就緒（獨立程序，GPU）", "loading": "載入中（獨立程序）", "compiling": "編譯中（獨立程序，約 2 分鐘）",
                "idle": "未載入（用到時才載入）"}.get(h.get("state"), f"錯誤：{h.get('error')}")
    return "就緒（GPU）" if v.loaded else "未載入（用到時才載入）"


def _decider_state() -> str:
    """[Phase 17] 決策模型的狀態（worker 的狀態即時查；換成 OCRia-1 時 worker 會被關掉 → 顯示「用到時才載入」）。"""
    d = PIPE.decider
    if d is None:
        return STATE["decider"] if not decider_available() or STATE["decider"].startswith("錯誤") else "未載入（用到時才載入）"
    if hasattr(d, "health"):
        h = d.health()
        if not h:
            return "worker 未啟動（用到時才載入）"
        return {"ready": f"就緒（獨立程序，{h.get('device') or 'GPU'}）", "loading": "載入中（獨立程序，約 20–60 秒）",
                "idle": "未載入（用到時才載入）"}.get(h.get("state"), f"錯誤：{h.get('error')}")
    return f"就緒（{getattr(d, 'device_name', 'GPU')}）"


def _preload_vlm():
    """[Phase 14] 有 GPU 時在背景先啟動 OCRia-1 worker（載入 ＋ 編譯約 2–3 分鐘），第一份 E6 文件就不用等。VLM_PRELOAD=0 關閉。"""
    try:
        if PIPE.vlm is None and vlm_in_worker():
            from vlm_client import VLMClient
            PIPE.vlm = VLMClient()
        if PIPE.vlm is not None and hasattr(PIPE.vlm, "start"):
            PIPE.vlm.start()
    except Exception as e:                            # noqa: BLE001
        STATE["vlm"] = f"錯誤：{e}"


def worker():
    # 啟動時先載入 PaddleOCR（以及有 GPU 時的決策模型），第一份文件就不用等
    try:
        STATE["engine"] = "載入中"; PIPE.ensure_engine(lambda m: None)
        STATE["engine"] = f"就緒（{PIPE.engine.device}）"
        STATE["device"], STATE["accel"] = PIPE.engine.device, getattr(PIPE.engine, "accel", "paddle")
        if low_mem():                                     # [Phase 18] 記憶體小：決策模型 / OCRia-1 都等用到才載入，用完就放掉
            STATE["decider"] = ("未載入（記憶體 ≤ 20 GB：用到時才載入、用完就放掉）" if decider_available()
                                else "未啟用（找不到 torch 環境）")
        elif not torch_available():
            if not decider_available():
                STATE["decider"] = "未啟用（找不到 torch 環境；見部署說明的 setup）"
            elif _cuda() and os.environ.get("DECIDER_PRELOAD", "0") == "1":
                # [Phase 17] 先在背景載入決策模型 worker（OCRia-1 等第一份勾 E6 的文件再換上；GPU 放不下兩個）。[Phase 44] E5、E6 預設不勾 → 兩個都改成用到時才載入
                STATE["decider"] = "載入中（獨立程序）"
                try:
                    PIPE.ensure_decider(lambda m: None); STATE["decider"] = "未載入（用到時才載入）"
                except Exception as e:                   # noqa: BLE001  決策模型載入失敗不影響 PaddleOCR
                    PIPE.decider = None; STATE["decider"] = f"錯誤：{e}"
            else:
                STATE["decider"] = "未載入（用到時才載入）"
            if _cuda() and PIPE.decider is None and os.environ.get("VLM_PRELOAD", "0") == "1":
                _preload_vlm()
        elif _cuda():
            STATE["decider"] = "未載入（用到時才載入）"
            if os.environ.get("DECIDER_PRELOAD", "0") == "1":
                STATE["decider"] = "載入中"; PIPE.ensure_decider(lambda m: None); STATE["decider"] = f"就緒（{STATE['gpu']}）"
        else:
            STATE["decider"] = "未載入（沒有 GPU；勾選 E5 時才用 CPU 載入，每個選擇題約 3 分鐘）"
    except Exception as e:
        STATE["engine"] = STATE["engine"] if STATE["engine"] == "就緒" else f"錯誤：{e}"
        STATE["decider"] = f"錯誤：{e}"
    if kv33.on() and not low_mem():                       # [Phase 44] 配對的常駐程式也先載入
        threading.Thread(target=kv33.warm, args=(UPLOADS / "_kv33_warm",), daemon=True).start()
    while True:
        jid = Q.get()
        job = JOBS.get(jid)
        if job is None:
            continue
        job["status"] = "running"; job["t_start"] = time.time()
        if "E6" in job["plan"]["asked"] and not job["use_vlm"] and _cuda():   # 送出時 PaddleOCR 還沒載入完、GPU 還不確定 → 開始時再判斷
            job["use_vlm"] = True; job["plan"]["methods"].append("E6")
        try:
            imgs = job.pop("_imgs")
            lm = low_mem()
            # [Phase 18] 分階段、模型輪流：所有頁的 E1–E4（PaddleOCR）→ 所有頁的 E5（決策模型）→ 所有頁的 E6（OCRia-1）。
            # 知識層優先的 E5 只看 E4K 的結果與影像 → 結果與一頁一頁交錯執行相同；LOW_MEM 時每個階段做完就放掉那個模型
            stage5 = job["use_decider"] and E5_MODE() != "classic"
            pair = job["plan"]["kv33"] = job["plan"]["upto"] == "E4" and kv33.on()      # [Phase 35] 配對用新系統（KV33=0 或缺模型 → 原本的連結器）
            rest = ",".join(m for m, on in (("E5", stage5), ("E6", job["use_vlm"])) if on)
            pend = ",".join(x for x in ("配對" if pair else "", rest) if x)

            def snap(res, pending):                      # 先給網頁看已完成的部分（複本），後面的階段完成再換
                if not pending:
                    return res
                s = copy.deepcopy(res); s["summary"]["pending"] = pending
                return s

            def prog_for(pi):
                def prog(msg):
                    job["stage"] = f"第 {pi + 1}/{job['n_pages']} 頁｜{msg}"
                    job["log"].append([round(time.time() - job["t_start"], 1), job["stage"]])
                return prog
            if PIPE.engine is None:
                STATE["engine"] = "載入中"
            res_all, pimgs, pngs, orig_png = [], [], [], list(job["page_png"])
            for pi, img in enumerate(imgs):              # 第一階段：每頁 E1–E4 ＋ 知識層（classic E5 仍在這裡交錯執行）
                # [Phase 23] 一張影像可能有好幾份單據（doc_split）→ 每一份當一頁（自己的影像、結果、裁切）
                for sub, res, crops in PIPE.process_image(img, job["use_decider"] and not stage5, prog_for(pi),
                                                          gt=job["gt"] if pi == 0 else None, plan=job["plan"]):
                    STATE["engine"] = f"就緒（{PIPE.engine.device}）"
                    pngs.append(orig_png[pi] if sub is img else cv2.imencode(".png", sub)[1].tobytes())
                    if res.get("upscale"):               # [Phase 21 ③] 字太小時管線用放大的頁面 → E5 / E6 也用同一張（疊框用 viewBox，原圖照顯示）
                        sub = upscale_image(sub, res["upscale"])
                    pimgs.append(sub)
                    job["crops"][len(res_all)] = crops; res_all.append(res)
                    job["page_png"] = pngs + orig_png[pi + 1:]
                    job["n_pages"] = len(pngs) + len(imgs) - pi - 1
                    job["pages"].append(snap(res, pend))
            imgs = pimgs
            if pair:                                     # [Phase 35] 新系統配對：一批 8 頁一起跑（每頁約 1.5–3 分鐘），固定欄位已經先給網頁看了
                if rest or not (kv33.loaded() and kv33.W.gpu):      # [Phase 44] 只跑 E4、配對的模型已經在顯示卡上 → 記憶體夠，PaddleOCR 留著，下一份文件不用重新載入
                    PIPE.release_engine(); STATE["engine"] = "已放掉（把記憶體讓給配對；下一份文件自動載入）"
                jd = kv33.judge() if stage5 else None    # [Phase 44] 勾了 E5：決策模型確認沒把握的配對（同一張顯示卡 → 先放掉固定欄位用的模型，要用時再載入）
                if jd or not stage5:                      # [Phase 44] 上一份留下來、這一份用不到的模型 → 先讓出顯示卡，配對才放得下
                    PIPE.release_decider()
                if jd or not job["use_vlm"]:
                    PIPE.release_vlm()
                for b in range(0, len(pngs), review.BATCH):
                    e = min(b + review.BATCH, len(pngs)); t = time.time()

                    def prog(m):
                        job["stage"] = f"配對第 {b + 1}–{e} 頁（共 {len(pngs)} 頁）｜{m}"
                        job["log"].append([round(time.time() - job["t_start"], 1), job["stage"]])
                    try:
                        prs = kv33.pages(pngs[b:e], UPLOADS / "_kv33", prog, jd)
                    except Exception as x:               # noqa: BLE001  失敗 → 這一批用原本的連結器，並在網頁上講明
                        traceback.print_exc(); prs = None; why = f"{type(x).__name__}: {x}"[:300]
                    for k in range(b, e):
                        res = res_all[k]
                        if prs is None:
                            res["summary"]["kv33_error"] = why; _kv_neural(imgs[k], res)
                        else:
                            res["kv33"], res["kv33_e5"] = prs[k - b]; res["summary"]["kv33_judge"] = None if jd is None else res["kv33_e5"] is not None; res["summary"]["timing"][f"配對（新系統，{e - b} 頁一起）"] = round(time.time() - t, 1)
                        for s in list(res["schema_by"]):
                            _attach_schema(res, s)
                        job["pages"][k] = snap(res, rest)
                if stage5 or job["use_vlm"] or lm:        # [Phase 44] 接著要用決策模型、OCRia-1（或記憶體小）→ 常駐程式結束，下一份文件再啟動
                    kv33.rest()
            if stage5:                                   # 第二階段：決策模型一次載入，每頁知識層優先的 E5
                if lm:
                    PIPE.release_engine(); STATE["engine"] = "已放掉（省記憶體；下一份文件自動載入）"
                for pi, (img, res) in enumerate(zip(imgs, res_all)):
                    PIPE.decide_page(img, res, prog_for(pi), gt=job["gt"] if pi == 0 else None)
                    job["pages"][pi] = snap(res, "E6" if job["use_vlm"] else "")
                if lm and not job["use_vlm"]:
                    PIPE.release_decider()
            if job["use_vlm"]:                           # 第三階段：OCRia-1 一次載入，每頁融合（避免兩個 4B 模型輪流進出 GPU）
                if lm:
                    PIPE.release_engine(); STATE["engine"] = "已放掉（省記憶體；下一份文件自動載入）"
                for pi, (img, res) in enumerate(zip(imgs, res_all)):
                    PIPE.fuse_page(img, res, job["use_decider"], prog_for(pi))
                    job["pages"][pi] = res
                if lm:
                    PIPE.release_vlm()
            job["status"] = "done"; job["stage"] = "完成"
        except Exception as e:
            job["status"] = "error"; job["error"] = f"{type(e).__name__}: {e}"
            job["trace"] = traceback.format_exc()
            PIPE.release_engine(); STATE["engine"] = "已放掉（上一份沒有跑成功；下一份文件自動載入）"      # [Phase 44] 例如顯示卡中途斷線：重新載入時會重新判斷能不能用
        job["elapsed"] = round(time.time() - job["t_start"], 1)
        _gc_jobs()


threading.Thread(target=worker, daemon=True).start()


BASE_METHODS = ["E1", "E1b", "E2", "E3", "E4"]
MODULES = ("kb", "ring", "rec2", "kie")


def make_plan(methods, modules, use_decider, use_vlm):
    """[Phase 16] 網頁勾選的方法（E1…E6）與模組 → 實際要跑的計畫。只跑需要的部分：
    只勾 E1 → 只有整頁 OCR；最高到 E1b → 版面 ＋ 每欄讀一次；勾了 E2 / E3 / E4 / E5 / E6 → E1–E4 全部（E2–E4 的成本相同，
    差別在 4 條 TTA 軌）；E5 / E6 依賴 E4。methods 是 None（舊版網頁 / API）→ 與以前相同：E1–E4 ＋ 勾選的 E5 / E6。"""
    ms = set(methods) if methods is not None else set(BASE_METHODS) | ({"E5"} if use_decider else set()) | ({"E6"} if use_vlm else set())
    use_decider = "E5" in ms and decider_available()     # [Phase 17] GPU 版 PaddleOCR 的環境 → 決策模型在 decider_worker 程序
    use_vlm = "E6" in ms and _cuda()                     # OCRia-1 需要 GPU（約 10.5 GB）；引擎還沒載入完時 worker 開始前會再判斷
    if ms & {"E2", "E3", "E4", "E5", "E6"}:
        upto, run = "E4", list(BASE_METHODS)
    elif "E1b" in ms:
        upto, run = "E1b", ["E1", "E1b"]
    else:
        upto, run = "E1", ["E1"]
    run += (["E5"] if use_decider else []) + (["E6"] if use_vlm else [])
    mods = set(modules) if modules is not None else set(MODULES)
    return {"upto": upto, "methods": run, "asked": sorted(ms), **{m: m in mods for m in MODULES}}, use_decider, use_vlm


def _split(s):
    """表單的逗號清單 → list；沒給 → None（用預設）。「none」= 明確的空清單（FastAPI 會把空字串的表單欄位當成沒給）。"""
    if s is None:
        return None
    return [] if s.strip().lower() == "none" else [x.strip() for x in s.split(",") if x.strip()]


def _new_job(images, name, use_decider, gt=None, use_vlm=False, methods=None, modules=None):
    jid = uuid.uuid4().hex[:12]
    plan, use_decider, use_vlm = make_plan(methods, modules, use_decider, use_vlm)
    JOBS[jid] = {"id": jid, "name": name, "status": "queued", "stage": "排隊中", "log": [], "pages": [], "crops": {},
                 "page_png": [cv2.imencode(".png", im)[1].tobytes() for im in images], "_imgs": images,
                 "n_pages": len(images), "use_decider": use_decider, "use_vlm": use_vlm, "gt": gt, "created": time.time(),
                 "plan": plan}
    Q.put(jid)
    _gc_jobs()
    return jid


@app.get("/api/health")
def health():
    from model_paths import describe
    port = int(os.environ.get("PORT", "8000"))
    lan = os.environ.get("HOST", "127.0.0.1") in ("0.0.0.0", "::")
    return {"engine": STATE["engine"], "decider": _decider_state(), "vlm": _vlm_state(), "pair": kv33.state(), "cuda": _cuda(), "gpu": STATE["gpu"],
            "queue": Q.qsize(), "decider_available": decider_available(),
            # [Phase 16] 部署檢查用：PaddleOCR 實際用的裝置、每個模型從哪裡載入
            "device": PIPE.engine.device if PIPE.engine is not None else STATE["device"], "models": describe(),
            # [Phase 18] 加速後端（paddle / openvino / igpu / npu）、記憶體小時模型輪流、區網網址
            "accel": getattr(PIPE.engine, "accel", None) if PIPE.engine is not None else STATE.get("accel"),
            "low_mem": low_mem(), "ram_gb": round(total_ram_gb(), 1), "lan": lan, "lan_urls": lan_urls(port) if lan else []}


@app.post("/api/admin/shutdown")
def admin_shutdown(request: Request):
    """[Phase 18] stop.bat 用：關掉決策模型 / OCRia-1 worker 再結束伺服器。只接受本機的請求（區網的人不能關）。"""
    if (request.client.host if request.client else "") not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(403, "只能在伺服器這台電腦上關閉")

    def bye():
        for f in (PIPE.release_decider, PIPE.release_vlm, kv33.W.stop):
            try:
                f()
            except Exception:                             # noqa: BLE001
                pass
        (HERE / "server.pid").unlink(missing_ok=True)
        os._exit(0)
    threading.Timer(0.5, bye).start()
    return {"ok": True}


@app.get("/api/samples")
def samples():
    return json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))


@app.post("/api/samples/{name}")
def run_sample(name: str, use_decider: bool = Form(True), use_vlm: bool = Form(False),
               methods: Optional[str] = Form(None), modules: Optional[str] = Form(None)):
    meta = {s["name"]: s for s in samples()}
    if name not in meta:
        raise HTTPException(404, "沒有這個範例")
    img_path = SAMPLES / meta[name]["file"]
    gt_path = SAMPLES / (Path(meta[name]["file"]).stem + ".json")
    gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else None
    return {"job_id": _new_job(load_document(img_path), meta[name]["title"], use_decider, gt, use_vlm, _split(methods), _split(modules))}


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), use_decider: bool = Form(True), use_vlm: bool = Form(False),
                     methods: Optional[str] = Form(None), modules: Optional[str] = Form(None)):
    """methods：要看的方法，逗號分隔（例 E1,E4,E6）；modules：要開的模組（kb,ring,rec2,kie）。沒給 = 舊版行為（E1–E4 ＋ use_decider / use_vlm）。"""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".pdf"):
        raise HTTPException(400, "只支援 png / jpg / bmp / tif / webp / pdf")
    dst = UPLOADS / f"{uuid.uuid4().hex[:8]}{suffix}"
    with dst.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    if dst.stat().st_size > MAX_MB * 1024 * 1024:
        dst.unlink(); raise HTTPException(400, f"檔案超過 {MAX_MB} MB")
    try:
        images = load_document(dst)
    except Exception as e:
        raise HTTPException(400, f"無法讀取：{e}")
    finally:
        dst.unlink(missing_ok=True)                       # [Phase 18] 讀成影像後就刪掉上傳檔（區網多人上傳：不留在硬碟上）
    return {"job_id": _new_job(images, file.filename, use_decider, use_vlm=use_vlm, methods=_split(methods), modules=_split(modules)),
            "n_pages": len(images)}


@app.get("/api/jobs/{jid}")
def job_status(jid: str):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404, "找不到這個工作（伺服器重啟後會清空）")
    ahead = sum(1 for j in JOBS.values() if j["status"] == "queued" and j["created"] < job["created"])
    out = {k: job.get(k) for k in ("id", "name", "status", "stage", "n_pages", "use_decider", "use_vlm", "error", "elapsed", "plan")}
    out.update(log=job["log"][-12:], ahead=ahead, n_done=len(job["pages"]),
               running_for=round(time.time() - job["t_start"], 1) if job.get("t_start") else None)
    if job["pages"]:                                      # [Phase 16] 還在跑也先給已完成的頁（E6 還在跑時是零 VLM 的結果）
        out["pages"] = list(job["pages"])
        out["partial"] = job["status"] != "done"
    return JSONResponse(out)


@app.post("/api/jobs/{jid}/remember/{p}")
def remember(jid: str, p: int):
    """[Phase 15] 版型記憶：使用者確認這一頁的固定欄位無誤 → 記下版型簽名與每個欄位的位置；之後同版型的單據自動對位。"""
    job = JOBS.get(jid)
    if not job or job.get("status") != "done" or p >= len(job["pages"]):
        raise HTTPException(404, "找不到這一頁的結果")
    import template_memory as TM
    from schema import collect
    res = job["pages"][p]
    sc = res.get("schema") or {}
    cands = collect(res, sc.get("system", "E4"))
    by_src = {c["src"]: c for c in cands}
    slot_c = {sl["key"]: by_src[sl["src"]] for sl in sc.get("slots", []) if sl.get("value") is not None and sl.get("src") in by_src}
    if not slot_c:
        raise HTTPException(400, "這一頁沒有可以記住位置的欄位")
    entry = TM.learn(res, slot_c)
    seller = next((sl.get("value") for sl in sc.get("slots", []) if sl["key"] == "seller" and sl.get("value")), None)
    entry.update(name=str(seller or sc.get("doc_type") or "未命名版型"), doc_type=sc.get("doc_type"), created=time.strftime("%Y-%m-%d %H:%M"))
    stv = TM.store(); stv.add(entry)
    return {"ok": True, "slots": sorted(slot_c), "n_templates": len(stv.items), "name": entry["name"]}


@app.get("/api/jobs/{jid}/page/{p}.png")
def page_png(jid: str, p: int):
    job = JOBS.get(jid)
    if not job or p >= len(job["page_png"]):
        raise HTTPException(404)
    return Response(job["page_png"][p], media_type="image/png")


@app.get("/api/jobs/{jid}/crop/{p}/{f}/{t}.png")
def crop_png(jid: str, p: int, f: int, t: int):
    job = JOBS.get(jid)
    try:
        return Response(job["crops"][p][f][t], media_type="image/png")
    except Exception:
        raise HTTPException(404)


@app.get("/")
def index():
    """[Phase 22] 首頁 = 上傳辨識（實驗報告頁移除：它也會把簡報用的圖（含私人單據的裁切）開放給區網）。"""
    return FileResponse(HERE / "static" / "demo.html")


@app.get("/demo")
def demo():                                               # 舊網址（書籤、舊版 start.bat）→ 同一頁
    return FileResponse(HERE / "static" / "demo.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")           # [Phase 16] Docker 容器裡要 0.0.0.0；[Phase 18] 部署包預設 0.0.0.0（區網）
    (HERE / "server.pid").write_text(str(os.getpid()), encoding="ascii")    # [Phase 18] stop.bat 的備援（關閉 API 沒回應時）
    print(f"開啟瀏覽器：http://127.0.0.1:{port}/  （上傳辨識）", flush=True)
    if host in ("0.0.0.0", "::"):
        print("區網其他人：" + "、".join(lan_urls(port)), flush=True)
    uvicorn.run(app, host=host, port=port, log_level="warning")
