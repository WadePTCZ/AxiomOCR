"""[Phase 34] 確認頁（/review）：有把握的配對先用，其餘由人確認。
上傳一批單據 → 背景用 Phase 33 的流程（kv33.py）讀字、配對 → 每一組有可靠度 q：
  q ≥ AUTO（0.8）直接採用（第三輪驗收：精確 91.5%、拿得到 43.3% 的答案）；0.3 ≤ q < 0.8 待確認；沒選上的候選放在「可能漏掉的」
人做的事：確認、改字、刪掉不對的、補上漏掉的。確認完的頁 → phase33_results/confirm34.py 轉成訓練資料。
每一組的狀態 st：auto 直接採用、todo 待確認、ok 人確認過、edit 人改過、add 人補的、no 不是配對。系統原本的輸出另外留在 sys（不會被改），用來算「直接採用」實際上對不對。
資料：webapp/review_data/<頁 id>/page.jpg、review.json。只在這台電腦、不進版控、不上傳。單據是私人的 → 預設只有伺服器這台電腦能開（REVIEW_LAN=1 才開放區網）。"""
import csv
import io
import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import List
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image

import kv33

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("REVIEW_DATA", HERE / "review_data"))
AUTO, BATCH, MAX_MB, MAX_PAGES = 0.8, 8, 30, 20
USED, STATES = ("auto", "ok", "edit", "add"), ("auto", "todo", "ok", "edit", "add", "no")      # USED：可以拿去用的
SRC = {"auto": "直接採用", "todo": "待確認", "ok": "人工確認", "edit": "人工修改", "add": "人工新增", "no": "不是配對"}
JOBS, Q, LOCK, DOCS = {}, queue.Queue(), threading.RLock(), {}
_T = []


def local(request: Request):
    """只有伺服器這台電腦能用；也擋掉別的網站借瀏覽器來讀（Host 不是本機）或送資料進來（Origin 和 Host 不同）"""
    o = request.headers.get("origin"); here = ("127.0.0.1", "localhost", "::1")
    if o and urlsplit(o).netloc != request.headers.get("host"):
        raise HTTPException(403, "不接受從別的網站送來的要求")
    if os.environ.get("REVIEW_LAN") != "1" and ((request.client.host if request.client else "") not in here or request.url.hostname not in here):
        raise HTTPException(403, "確認頁只能在伺服器這台電腦上開（單據是私人的）。要開放給區網，啟動前設 REVIEW_LAN=1")


router = APIRouter(dependencies=[Depends(local)])


# ---------------- 儲存 ----------------
def save(d):
    p = DATA / d["id"]; p.mkdir(parents=True, exist_ok=True); t = p / "review.tmp"
    t.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8"); os.replace(t, p / "review.json"); DOCS[d["id"]] = d


def docs():
    with LOCK:
        if not DOCS and DATA.exists():
            for f in DATA.glob("*/review.json"):
                d = json.loads(f.read_text(encoding="utf-8")); DOCS[d["id"]] = d
        return sorted(DOCS.values(), key=lambda d: (d["created"], d["n"]))


def get(i):
    docs()
    if i not in DOCS:
        raise HTTPException(404, "找不到這一頁")
    return DOCS[i]


def page_image(r):
    """文字框座標對應的影像（和 phase33_results/rerec33.page_image 相同）"""
    im = cv2.imdecode(np.fromfile(r["image"], np.uint8), cv2.IMREAD_COLOR); h, w = im.shape[:2]; s = min(1.0, 2400 / max(h, w))
    if s < 1:
        im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    if r.get("crop"):
        x0, y0, x1, y1 = r["crop"]; im = im[y0:y1, x0:x1]
    return cv2.resize(im, (r["W"], r["H"]), interpolation=cv2.INTER_CUBIC) if im.shape[:2] != (r["H"], r["W"]) else im


def add_page(name, n, x):
    """流程的一頁輸出 → 存成一筆待確認的頁"""
    r = x["page"]; i = uuid.uuid4().hex[:12]; keep = lambda p: {k: p[k] for k in ("key", "value", "kb", "vb", "q")}      # noqa: E731
    S = [keep(p) for p in x["pairs"]]; (DATA / i).mkdir(parents=True, exist_ok=True); (DATA / i / "page.jpg").write_bytes(cv2.imencode(".jpg", page_image(r), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
    save({"id": i, "name": name, "n": n, "created": round(time.time(), 1), "W": r["W"], "H": r["H"], "lines": [{k: l[k] for k in ("text", "box", "poly") if k in l} for l in r["lines"]],
          "sys": S, "more": [keep(p) for p in x["more"]], "pairs": [{**p, "i": k, "st": "auto" if p["q"] >= AUTO else "todo"} for k, p in enumerate(S)], "done": False, "train": True, "spent": 0})


# ---------------- 背景處理 ----------------
def batch(B):
    """處理一批；→ 有沒有做完"""
    w = DATA / "_work" / B[0]["id"]

    def prog(m):
        for b in B:
            b.update(status="running", stage=m)
    try:
        prog("準備"); R = kv33.run([{"id": b["id"], "image": b["image"]} for b in B], w, prog)
        for b in B:
            P = [x for k, x in R.items() if re.split(r"[#~]", k)[0] == b["id"] and x["page"]["lines"]]
            with LOCK:
                for k, x in enumerate(P):                 # 一張圖裡有好幾張單據 → 切開，各自一頁
                    add_page(b["name"] + (f"（圖上第 {k + 1} 張）" if len(P) > 1 else ""), b["n"], x)
            b.update(status="done" if P else "error", error=None if P else "讀不到文字")
        return True
    except Exception as e:                                # noqa: BLE001
        traceback.print_exc()
        for b in B:
            b.update(status="error", error=f"{type(e).__name__}：{e}"[:600])
    finally:
        shutil.rmtree(w, ignore_errors=True)


def work():
    while True:
        B = [Q.get()]; time.sleep(0.5)
        while len(B) < BATCH and not Q.empty():
            B.append(Q.get())
        if not batch(B) and len(B) > 1:                   # 一批裡有一頁出問題 → 一頁一頁重來，其他頁才不會被拖累
            for b in B:
                b.update(status="queued", stage="排隊中（單獨重做）")
            for b in B:
                batch([b])
        for b in B:
            Path(b["image"]).unlink(missing_ok=True)


def enqueue(pages):
    """pages = [(檔名, 第幾頁, 影像的內容, 副檔名)]：全部存好再一起排隊，同一次上傳的頁才會在同一批處理"""
    if not _T:
        shutil.rmtree(DATA / "_work", ignore_errors=True)      # 上次沒做完就關掉的
    (DATA / "_work").mkdir(parents=True, exist_ok=True); J = []
    for name, n, data, suffix in pages:
        i = uuid.uuid4().hex[:10]; f = DATA / "_work" / f"{i}{suffix}"; f.write_bytes(data)
        J.append({"id": i, "name": name, "n": n, "image": f.as_posix(), "status": "queued", "stage": "排隊中", "error": None})
    for j in J:
        JOBS[j["id"]] = j; Q.put(j)
    if not _T:
        _T.append(threading.Thread(target=work, daemon=True)); _T[0].start()


# ---------------- API ----------------
@router.get("/review")
def page():
    return FileResponse(HERE / "static" / "review.html")


@router.get("/api/review")
def index():
    L = [{**{k: d[k] for k in ("id", "name", "n", "done", "train")}, **{s: sum(p["st"] == s for p in d["pairs"]) for s in STATES}} for d in docs()]
    A = [(d, k) for d in DOCS.values() if d["done"] for k, p in enumerate(d["sys"]) if p["q"] >= AUTO]; st = {d["id"]: {p.get("i"): p["st"] for p in d["pairs"]} for d in DOCS.values()}; bad = sum(st[d["id"]].get(k) not in ("auto", "ok") for d, k in A)
    J = [{k: j.get(k) for k in ("id", "name", "n", "status", "stage", "error")} for j in JOBS.values() if j["status"] != "done"]
    return {"missing": kv33.missing(), "auto": AUTO, "docs": L, "jobs": J, "checked": {"pages": sum(d["done"] for d in DOCS.values()), "auto": len(A), "bad": bad, "added": sum(p["st"] == "add" for d in DOCS.values() if d["done"] for p in d["pairs"]), "spent": round(sum(d["spent"] for d in DOCS.values() if d["done"]))}}


def images(b, s):
    """檔案內容 → 每頁一個 (影像內容, 副檔名)；頁數太多就不收，不可以默默少掉後面的頁"""
    if s == ".pdf":                                       # 和驗收時相同：150 dpi、長邊 ≤ 2400
        import pypdfium2 as pdfium
        D = pdfium.PdfDocument(b); n, at = len(D), lambda k: D[k].render(scale=min(150 / 72, 2400 / max(D[k].get_size()))).to_pil()
    elif not b or cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR) is None:
        raise ValueError("不是影像")
    elif s not in (".tif", ".tiff") or (D := Image.open(io.BytesIO(b))).n_frames == 1:
        return [(b, s)]
    else:                                                 # 多頁的 tif：OpenCV 只讀得到第一頁
        n, at = D.n_frames, lambda k: D.seek(k) or D
    if n > MAX_PAGES:
        raise ValueError(f"有 {n} 頁，一個檔案最多 {MAX_PAGES} 頁")
    R = []
    for k in range(n):
        o = io.BytesIO(); at(k).convert("RGB").save(o, "PNG"); R.append((o.getvalue(), ".png"))
    return R


@router.post("/api/review/upload")
def upload(files: List[UploadFile] = File(...)):
    if x := kv33.missing():
        raise HTTPException(503, x)
    P = []
    for f in files:
        s, b = Path(f.filename or "").suffix.lower(), f.file.read(); name = Path(f.filename or "未命名").name
        if s not in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".pdf") or len(b) > MAX_MB << 20:
            raise HTTPException(400, f"{name}：只支援 {MAX_MB} MB 以下的 png / jpg / bmp / tif / webp / pdf")
        try:
            P += [(name, k + 1, *x) for k, x in enumerate(images(b, s))]
        except Exception as e:                            # noqa: BLE001
            raise HTTPException(400, f"{name}：不能處理（{e}）")
    enqueue(P); return {"pages": len(P)}


@router.delete("/api/review/jobs")
def clear_errors():
    for k in [k for k, j in JOBS.items() if j["status"] == "error"]:
        JOBS.pop(k)
    return {"ok": True}


def cell(v):
    """單據上的字不可以被 Excel 當成公式：開頭是 = + - @ 而且不是數字 → 前面加 '"""
    v = str(v); return "'" + v if re.match(r"[=+\-@\t\r]", v) and not re.fullmatch(r"[+\-]?[\d.,\s]+%?", v) else v


@router.get("/api/review/export.{kind}")
def export(kind: str, scope: str = "used"):
    """scope = used：只有可以用的（直接採用 ＋ 人確認、改過、補上的）；all：全部，含待確認與刪掉的"""
    R = [{"檔名": d["name"], "頁": d["n"], "標籤": p["key"], "值": p["value"], "來源": SRC[p["st"]], "可靠度": p.get("q"), "這一頁確認完": "是" if d["done"] else "否"} for d in docs() for p in d["pairs"] if scope == "all" or p["st"] in USED]
    if kind == "json":
        return JSONResponse(R, headers={"Content-Disposition": "attachment; filename=review.json"})
    if kind != "csv":
        raise HTTPException(404)
    o = io.StringIO(); w = csv.writer(o); w.writerow(["檔名", "頁", "標籤", "值", "來源", "可靠度", "這一頁確認完"]); w.writerows([cell("" if v is None else v) for v in r.values()] for r in R)
    return Response(("\ufeff" + o.getvalue()).encode("utf-8"), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": "attachment; filename=review.csv"})


@router.get("/api/review/{i}")
def one(i: str):
    return get(i)


@router.get("/api/review/{i}/page.jpg")
def image(i: str):
    return FileResponse(DATA / get(i)["id"] / "page.jpg", headers={"Cache-Control": "no-store"})


@router.put("/api/review/{i}")
async def put(i: str, request: Request):
    d = get(i); P = []
    try:
        b = await request.json()
        for p in b["pairs"]:
            k = p.get("i"); q = d["sys"][k]["q"] if k is not None else None
            if p["st"] not in STATES:
                raise ValueError(p["st"])
            P.append({"key": str(p["key"]).strip(), "value": str(p["value"]).strip(), **{s: [[round(float(v), 1) for v in (x0, y0, x1, y1)] for x0, y0, x1, y1 in p[s]] for s in ("kb", "vb")}, "q": q, "i": k, "st": p["st"]})
        x = {**d, "pairs": P, "done": bool(b["done"]), "train": bool(b["train"]), "spent": float(b["spent"])}
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as e:
        raise HTTPException(400, f"格式不對，沒有存（{type(e).__name__}）")
    if x["done"] and any(p["st"] == "todo" for p in P):
        raise HTTPException(400, "還有待確認的組")
    with LOCK:
        save(x)
    return {"ok": True}


@router.delete("/api/review/{i}")
def delete(i: str):
    with LOCK:
        d = get(i); shutil.rmtree(DATA / d["id"], ignore_errors=True); DOCS.pop(i, None)
    return {"ok": True}
