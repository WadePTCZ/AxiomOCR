"""把一頁影像跑過 E1 → 版面分析 → E1b / E2 / E3 → E4 → E5 → 閘門，輸出給前端的 JSON。"""
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from ocr_core import (PaddleEngine, Decider, TRACKS, make_tracks, allowed_mask, nbest_constrained, ctc_greedy,
                      canon, vote, e3_candidates, solve_page, constraint_flags, decider_stage, display_value,
                      assign_e1, feats, cn_amount, parse_cn_amount, CN_NUM, round_half_up)
from layout import analyze, COL_LABEL, region_crop, split_documents, LABEL_VOCAB
from receipt import solve_receipt
from trad import to_trad, ProbMerger
from fusion import (clean_vlm, strip_neighbors, decide, gap_units, md_units, key_text, sellers_dist, two_reader_conf,
                    fix_text_money, page_agrees, date_plausible, DATE_PAT)
from ocr_core import fmt_ok
from knowledge import apply_knowledge, fix_street
from schema import extract_schema
from line_form import reform_lines
from doc_split import split_regions
from ring_stamp import read_rings, paddle_ocr_fn


def torch_available() -> bool:
    """這個程序能不能用 torch（決策模型 / 同程序 VLM）。GPU 版 PaddleOCR 的環境（py312gpu）沒有 torch：VLM 改由 vlm_worker 程序執行。"""
    import importlib.util
    return importlib.util.find_spec("torch") is not None


def torch_before_paddle():
    """[Phase 20] LiLT 店名（seller_rank）要用 torch：paddle 內附的舊版 libiomp5md.dll 先載入時，之後 import torch 會失敗
    （WinError 127，torch\\lib\\shm.dll）→ LiLT 退回梯度提升樹。先 import torch 再載入 PaddleOCR 就沒問題（部署包的 py312 驗證過）。
    只在會用到 LiLT（SELLER_MODEL=lilt、模型資料夾在、這個環境有 torch）時做；GPU 版 PaddleOCR 的環境沒有 torch → 梯度提升樹。
    [Phase 32] key → value 連結器 D4（kv_neural）同程序執行時也要先 import torch。"""
    if not torch_available():
        return
    try:
        import kv_neural
        if kv_neural.enabled() and not kv_neural.use_worker():
            import torch  # noqa: F401
            return
    except Exception:                                     # noqa: BLE001
        pass
    if os.environ.get("SELLER_MODEL", "lilt") != "lilt":
        return
    try:
        import seller_rank
        if (seller_rank.lilt_dir() / "model.safetensors").exists():
            import torch  # noqa: F401
    except Exception:                                     # noqa: BLE001
        pass


def vlm_in_worker() -> bool:
    m = os.environ.get("VLM_MODE", "auto")
    return m == "worker" or (m == "auto" and not torch_available())


def total_ram_gb() -> float:
    """這台電腦的實體記憶體（GB）；查不到 → 0。"""
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong), ("apf", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("aev", ctypes.c_ulonglong)]
            m = MS(); m.len = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.total / 2**30
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except Exception:                                     # noqa: BLE001
        return 0.0


def low_mem() -> bool:
    """[Phase 18] LOW_MEM=auto（預設：實體記憶體 ≤ 20 GB 時開啟）| 1 | 0。開啟時模型「輪流」放在記憶體：
    一份文件先做完所有頁的 E1–E4 → 放掉 PaddleOCR → 載入決策模型跑 E5 → 放掉 → OCRia-1 跑 E6 → 放掉；下一份文件再重新載入。"""
    m = os.environ.get("LOW_MEM", "auto").lower()
    if m in ("1", "true", "on"):
        return True
    if m in ("0", "false", "off"):
        return False
    r = total_ram_gb()
    return 0 < r <= 20


def decider_in_worker() -> bool:
    """[Phase 17] 決策模型在另一個程序（decider_worker.py）：GPU 版 PaddleOCR 的環境沒有 torch。DECIDER_MODE=worker / inproc / auto。
    [Phase 18] LOW_MEM 時也用 worker：放掉決策模型 = 結束那個程序，記憶體一定還給系統。"""
    m = os.environ.get("DECIDER_MODE", "auto")
    return m == "worker" or (m == "auto" and (not torch_available() or low_mem()))


def E5_MODE() -> str:
    """[Phase 17] kfirst（預設）：E4 → 知識層 → 決策模型只處理剩下的歧義（decider_kb.py）；classic：Phase 11 版。"""
    return os.environ.get("E5_MODE", "kfirst")


def decider_available() -> bool:
    """E5 能不能用：這個程序有 torch，或有遠端 worker，或 torch 環境（worker 用的 python）存在。"""
    if torch_available() or os.environ.get("DECIDER_URL"):
        return True
    import sys
    from vlm_client import worker_python
    p = Path(worker_python())
    return p.exists() and p.resolve() != Path(sys.executable).resolve()


class _LazyDecider:
    """[Phase 18] 第一個選擇題才載入決策模型：知識層優先時很多頁一題都不用問（po_047：0 題），
    省下載入（CPU 上 30–50 秒）與約 9 GB 記憶體。n0 = 載入當下的前向計算次數（沒有載入 → None）。"""
    def __init__(self, pipe, progress):
        self._pipe, self._progress, self.n0 = pipe, progress, None

    def __getattr__(self, name):                         # 只有代理本身沒有的屬性（choose / verify …）才會到這裡
        if self.n0 is None:
            self._pipe.ensure_decider(self._progress)
            self.n0 = self._pipe.decider.n_calls
        return getattr(self._pipe.decider, name)


HERE = Path(__file__).parent
SYSTEMS = ["E1", "E1b", "E2", "E3", "E4", "E5", "E6"]
# [Phase 16] 網頁的執行計畫：預設全部（與以前相同）；app.make_plan 依使用者勾選的方法 / 模組產生
PLAN_ALL = {"upto": "E4", "ring": True, "rec2": True, "kb": True, "kie": True}
TOTALS = ("subtotal", "tax", "total")
UNIT_SUFFIX = re.compile(r"\d\s+[A-Za-z]{2,}\.?\s*$")     # 數字 + 空白 + 單位（PCS、kg、pcs.）
MONTH_RX = re.compile(r"(?i)\b(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\b")


def strip_label(s: str, label: str, ftype: str) -> str:
    """「標籤：值」整格辨識後去掉標籤：有冒號取冒號後；限定字元集解碼會丟掉冒號 → 改去掉標籤的英數字首。"""
    import re
    if not s:
        return s
    parts = re.split(r"[:：]", s, maxsplit=1)
    if len(parts) == 2:
        s = parts[1].strip()
    else:
        lab = re.sub(r"[^A-Za-z0-9]", "", label or "").upper()
        t = s.replace(" ", "")
        if lab and t.upper().startswith(lab):
            s = t[len(lab):]
    if ftype in ("int", "money"):
        s = re.sub(r"^[^0-9$]*", "", s)                  # 「Total」的 T 會留在金額字元集裡
    elif ftype in ("date", "taxid"):
        s = re.sub(r"^\D*", "", s)
    return s


def _png(img) -> bytes:
    ok, enc = cv2.imencode(".png", img)
    return enc.tobytes()


def _virtual(key, ftype, row):
    return {"key": key, "label": key, "type": ftype, "row": row, "roi": None, "virtual": True, "tracks": [],
            "e3_cands": [], "e3_disp": {}, "pred": {}, "e1": {"text": "", "score": 0.0}}


def _work_fields(fields, n_rows):
    """求解器需要每列的 qty / price / amount 與 subtotal / tax / total 都存在 → 缺的補虛擬欄位（輸出時丟掉）。"""
    have = {f["key"] for f in fields}
    work = list(fields)
    for i in range(n_rows):
        for nm, ty in (("qty", "int"), ("price", "money"), ("amount", "money")):
            if f"r{i}.{nm}" not in have:
                work.append(_virtual(f"r{i}.{nm}", ty, i))
    for k in TOTALS:
        if k not in have:
            work.append(_virtual(k, "money", None))
    return work


def solve_auto(fields, n_rows):
    """沒有明細表（n_rows = 0）時，合計欄位改當一般格式欄位處理，避免被推成 Σ(空) = 0。"""
    if n_rows > 0:
        return solve_page(fields, n_rows)
    ren = {k: k + "@" for k in TOTALS}
    tmp = []
    for f in fields:
        if f["key"] in TOTALS and not f.get("virtual"):
            f = dict(f); f["key"] = ren[f["key"]]
        tmp.append(f)
    have = {f["key"] for f in tmp}
    tmp += [_virtual(k, "money", None) for k in TOTALS if k not in have]    # 求解器的合計層需要這三個 key
    sol = solve_page(tmp, 0)
    back = {v: k for k, v in ren.items()}
    out = {}
    for k, v in sol.items():
        if k in back:
            out[back[k]] = v
        elif k not in TOTALS:
            out[k] = v
    for k in TOTALS:
        if k not in out:
            out[k] = (None, {"fmt_ok": False, "derived": False, "row_ok": None, "doc_ok": None, "ambiguous": False})
    return out


def fix_total_words(fields, s, flag_key):
    """約束：中文大寫 = 總計（沒有總計欄 → 小計 → 明細金額合計）。大寫讀值解析後不等於目標 → 改成目標的大寫寫法，
    標「推導」（與 E4 由 Q×P 推導金額同一個原則）；evidence = 讀值裡有幾成目標大寫數字（按順序）→ 信心度用。"""
    by = {f["key"]: f for f in fields if not f.get("virtual")}
    num = lambda k: (int(by[k]["pred"][s]) if k in by and re.fullmatch(r"\d+", by[k]["pred"].get(s) or "") else None)
    tgt = num("total")
    if tgt is None and num("subtotal") is not None:
        sub = num("subtotal")
        if num("tax") is not None:
            tgt = sub + num("tax")
        else:                                         # 沒有認出總計 / 稅額欄：頁面上有 = 小計 × 1.05 的金額 → 它就是含稅總計
            inc = round_half_up(sub * 1.05)           # （n03：「營業稅」「總計」標籤沒對上，450、9450 是一般文字欄）
            vals = {int(d.replace(",", "")) for f in fields if f.get("type") == "text"
                    for d in re.findall(r"\d[\d,]*", f["pred"].get(s) or "")}
            tgt = inc if inc in vals else sub
    if tgt is None:
        amts = [f["pred"].get(s) for f in fields if re.fullmatch(r"r\d+\.amount", f["key"])]
        if amts and all(a and re.fullmatch(r"\d+", a) for a in amts):
            tgt = sum(int(a) for a in amts)
    if not tgt:
        return
    want = [c for c in cn_amount(tgt) if c in CN_NUM]
    for f in fields:
        if not f["key"].startswith("total_words") or f.get("virtual"):
            continue
        v = f["pred"].get(s)
        fl = dict(f.get(flag_key) or {})
        if parse_cn_amount(v) == tgt:
            fl.update(doc_ok=True, derived=False)
        else:
            got = [c for c in (v or "") if c in CN_NUM]
            lcs = [[0] * (len(got) + 1) for _ in range(len(want) + 1)]       # 依序出現的目標大寫數字（LCS）比例
            for i, a in enumerate(want):
                for j, b in enumerate(got):
                    lcs[i + 1][j + 1] = lcs[i][j] + 1 if a == b else max(lcs[i][j + 1], lcs[i + 1][j])
            f["words_evidence"] = lcs[-1][-1] / len(want)
            f["pred"][s] = cn_amount(tgt)
            fl.update(doc_ok=True, derived=True, fmt_ok=True)
        f[flag_key] = fl


def apply_receipt(fields, n_rows, s, flag_key):
    """沒有明細表的頁面（收銀機發票 / 收據）：用 receipt.solve_receipt 的算術約束修正一般文字欄位裡的金額。"""
    if n_rows > 0:
        return
    txt = [f for f in fields if f.get("group") == "text" and not f.get("virtual")]
    for i, r in solve_receipt(txt, lambda f: f["pred"].get(s) or "").items():
        f = txt[i]                                    # 沒改的值也標記：它們是算術一致解的一部分（E6 不讓 VLM 覆蓋）
        if r["changed"]:
            f["pred"][s] = r["value"]
        f[flag_key] = dict(f.get(flag_key) or {}, derived=r["derived"], doc_ok=True, receipt=True)


def field_conf(f, m) -> Optional[float]:
    """欄位在方法 m 的信心度（0–1，網頁顯示成百分比）。
    E1 = 整頁 OCR 該行的 rec 分數；E1b = 原圖裁切的 rec 分數；E2 = 投票比例 × 平均分數；E3 = 首選證據占比；
    E4 / E5 = 閘門的校準機率（數值欄位；在合成基準集上以 logistic 校準）；文字欄位沒有校準 → rec 分數 × E1 一致性；
             推導值：大寫金額 0.5 + 0.45 × 讀值中目標大寫數字的比例、收據算術推導 0.8；違反約束 → 最多 0.5；
    E6 = 兩個讀者的合成（fusion.two_reader_conf）；VLM 補抓 = VLM 信心 × 0.9（沒有框可交叉驗證）。"""
    if f.get("geometric"):
        return f.get("geo_conf", 0.9)
    v = f["values"].get(m)
    if v is None:
        return None
    kc = f.get("kb_conf") or {}                     # 領域知識層（knowledge.py）改過 / 推導的值：用規則的信心度
    if f.get("kb_derived"):
        return kc.get(m, kc.get((f.get("vlm") or {}).get("base", "E5" if "E5" in kc else "E4")))
    if m in ("E4", "E5") and ((f.get("flags") or {}).get(m) or {}).get("kb") and m in kc:
        return kc[m]
    t0 = f["tracks"][0]["score"] if f.get("tracks") else 0.0
    if m == "E1":
        return f.get("e1_score", 0.0)
    if m == "E1b":
        return t0
    if m == "E2":
        share, ms = (f.get("e2_feat") or [0, 0])[:2]
        return share * ms
    if m == "E3":
        ev = [e for _, e, _ in f.get("ev", [])]
        return ev[0] / max(sum(ev), 4.5) if ev else t0
    if m in ("E4", "E5"):
        g = (f.get("gate") or {}).get(m)
        fl = (f.get("flags") or {}).get(m) or {}
        if g and not g.get("uncalibrated"):
            p = g["score"]
        else:
            p = t0 * (1.0 if key_text(f.get("e1") or "") == key_text(v) else 0.85)
        if fl.get("derived"):
            p = 0.5 + 0.45 * (f.get("words_evidence") or 0.0) if f["key"].startswith("total_words") else min(p, 0.8)
        if any(fl.get(k) is False for k in ("fmt_ok", "row_ok", "doc_ok")):
            p = min(p, 0.5)
        return p
    if m == "E6":
        vl = f.get("vlm") or {}
        if vl.get("why") == "gap":
            return 0.9 * vl.get("conf", 0.0)
        return two_reader_conf(vl.get("why", "ours_only"), f.get("conf", {}).get(vl.get("base", "E4")),
                               vl.get("conf") if vl.get("text") else None)
    return None


def add_conf(res):
    for f in res["fields"]:
        conf = f.setdefault("conf", {})
        for m in SYSTEMS:
            c = field_conf(f, m)
            conf[m] = None if c is None else round(float(c), 4)


def fix_dates(fields, s, flag_key):
    """文字欄位的日期不合理（熱感紙的 0 讀成 8：「180-06-02」→ 民國 180 年）→ 改用 rec N-best 中第一個合理的候選。"""
    for f in fields:
        v = f["pred"].get(s)
        if f.get("virtual") or f["type"] != "text" or not v or date_plausible(v) or not f.get("tracks"):
            continue
        alt = next((t for t, _ in f["tracks"][0]["nbest"] if DATE_PAT.search(t or "") and date_plausible(t)), None)
        if alt:
            f["pred"][s] = alt
            f[flag_key] = dict(f.get(flag_key) or {}, date_fix=True)


def flags_auto(pred, types, n_rows):
    fl = constraint_flags(pred, types, n_rows)
    if n_rows == 0:
        for k in TOTALS:
            if k in fl:
                fl[k]["doc_ok"] = None
    return fl


class Gate:
    def __init__(self, path: Path):
        self.cfg = json.loads(path.read_text(encoding="utf-8"))

    def score(self, s, x):
        e = self.cfg["systems"][s]
        if e["kind"] == "raw":
            return float(x[0])
        z = (np.asarray(x) - np.asarray(e["mean"])) / np.asarray(e["scale"])
        return float(1 / (1 + np.exp(-(z @ np.asarray(e["coef"]) + e["intercept"]))))

    def theta(self, s, alpha="0.01"):
        return self.cfg["systems"][s]["thresholds"][alpha]["theta"]


class RecCache:
    """rec-only 結果快取（key = 裁切圖內容）：版面分析讀過的儲存格 / 文字行，TTA 的 T0 軌道直接重用，不重算。
    每張裁切圖單獨送進 rec：PaddleX 預設 batch 6，同批影像補白到最寬那張的寬度，CTC 機率會隨「和誰同批」改變
    （po_131 的 r5.qty：單獨讀 score 0.84、和寬圖同批 0.61，N-best 不同 → E4 結果翻轉）；單獨讀也比較快（168 張 72 s vs 81 s）。"""
    def __init__(self, eng: PaddleEngine, merger: "ProbMerger"):
        self.eng, self.mem, self.merge = eng, {}, merger

    def __call__(self, crops: List[np.ndarray]) -> List[Dict[str, Any]]:
        import hashlib
        keys = [hashlib.md5(c.tobytes() + bytes(str(c.shape), "ascii")).hexdigest() for c in crops]
        for k, c in zip(keys, crops):
            if k not in self.mem:
                r = self.eng.rec_only([c])[0]
                # [webapp] 簡體 → 繁體：機率併到繁體字、文字逐字轉換（trad.py）
                self.mem[k] = {"text": to_trad(r["text"]), "score": r["score"], "probs": self.merge(r["probs"])}
        return [self.mem[k] for k in keys]


class Pipeline:
    def __init__(self):
        self.engine: Optional[PaddleEngine] = None
        self.decider: Optional[Decider] = None
        self.vlm = None                                   # vlm_reader.VLMReader（E6，第一次用到才載入）
        self.gate = Gate(HERE / "data" / "gate.json")
        self.lock = threading.Lock()

    def ensure_engine(self, progress):
        if self.engine is None:
            torch_before_paddle()
            progress(f"載入 PaddleOCR（PP-OCRv6 medium det + rec，{os.environ.get('OCR_DEVICE', 'auto')}）…")
            self.engine = PaddleEngine("ch")

    def release_engine(self):
        """[Phase 18] 放掉 PaddleOCR（LOW_MEM：載入決策模型之前；下一份文件再重新載入，CPU ＋ OpenVINO 約 5–10 秒）。"""
        if self.engine is None:
            return
        gpu = str(self.engine.device).startswith("gpu")
        self.engine = None
        self._merger = None
        try:                                              # [Phase 20] LiLT 店名模型（約 1.5 GB）也一起放掉；選過的行留在快取
            import seller_rank
            seller_rank.release_lilt()
        except Exception:                                 # noqa: BLE001
            pass
        try:                                              # [Phase 32] key → value 連結器 D4（約 2.7 GB；worker 模式就關掉程序）
            import kv_neural
            kv_neural.release()
        except Exception:                                 # noqa: BLE001
            pass
        import gc
        gc.collect()
        if gpu:
            try:
                import paddle
                paddle.device.cuda.empty_cache()
            except Exception:                             # noqa: BLE001
                pass

    def ensure_decider(self, progress):
        if self.decider is None or not getattr(self.decider, "loaded", True):
            self.release_vlm()                      # 16 GB GPU 放不下兩個 4B 模型（決策 8.6 GB + OCRia-1 10.5 GB）
            if decider_in_worker():                 # [Phase 17] 另一個程序（torch 環境）：GPU 版 PaddleOCR 也能用 E5
                from decider_client import DeciderClient
                self.decider = self.decider or DeciderClient()
                self.decider.load(progress)
                return
            progress("載入決策模型 H2O-Lightning-4B（約 9 GB，第一次約 20–60 秒）…")
            from model_paths import model_dir           # [Phase 16] 部署包（output/E5_…）裡的權重優先
            self.decider = Decider(model_dir("H2O-Lightning-4B") or "h2oai/h2o-lightning-4b")

    def release_decider(self):
        if self.decider is None:
            return
        if hasattr(self.decider, "unload"):         # [Phase 17] worker：關掉程序 = 釋放 GPU 記憶體
            self.decider.unload()
            self.decider = None
        elif torch_available():
            import gc
            import torch
            self.decider = None
            gc.collect(); torch.cuda.empty_cache()

    def ensure_vlm(self, progress):
        if self.vlm is None:
            if vlm_in_worker():                        # [Phase 14] 另一個程序（torch 環境）：與 GPU 版 PaddleOCR 分開
                from vlm_client import VLMClient
                self.vlm = VLMClient()
            else:
                from vlm_reader import VLMReader
                self.vlm = VLMReader()
        if not self.vlm.loaded:
            self.release_decider()
            self.vlm.load(progress)

    def release_vlm(self):
        if getattr(self, "vlm", None) is not None:
            self.vlm.unload()

    def fuse_page(self, img: np.ndarray, res: Dict[str, Any], use_decider: bool, progress: Callable[[str], None]):
        """E6 雙讀者融合（寫回 res）：OCRia-1 逐欄位重讀 → fusion.fuse_value 與 E4 / E5 融合；
        OCRia-1 整頁轉錄 → 融合結果裡找不到的段落補成「VLM 補抓」欄位（框 = 最相似的 E1 文字行，找不到就沒有框）。"""
        self.ensure_vlm(progress)
        t = time.perf_counter()
        base = "E5" if (use_decider and res["summary"].get("use_decider")) else "E4"
        H, W = img.shape[:2]
        fields = res["fields"]
        targets = [f for f in fields if not f.get("geometric") and not f.get("kb_derived")]   # 推導欄位沒有影像可重讀

        def pad(roi):                                # 裁切多留 15% 字高：手寫常超出格線
            x0, y0, x1, y1 = roi
            p = max(4, int(0.15 * (y1 - y0)))
            return [max(0, x0 - p), max(0, y0 - p), min(W, x1 + p), min(H, y1 + p)]
        md, p_page = self.vlm.read_page(img, progress)          # 先讀整頁：當逐欄位決定時的裁判（第三個讀者）
        units = md_units(md)
        page_ref = key_text("".join(units))
        skip = [f for f in targets if page_agrees(f["values"].get(base), (f.get("conf") or {}).get(base) or 0.0, units)]
        for f in skip:                                           # 整頁轉錄已經一字不差地確認 → 不必裁切重讀（省時間）
            f["values"]["E6"], f["canon"]["E6"] = f["values"].get(base), f["canon"].get(base)
            f["vlm"] = {"text": f["values"].get(base), "raw": "", "conf": round(p_page, 4), "why": "agree_page", "base": base}
        targets = [f for f in targets if f not in skip]
        # [Phase 14] 裁切重讀的範圍（E6_CROPS）：none（預設）= 只用整頁轉錄（補抓 + 第三讀者）；weak = 只重讀沒把握的欄位；all = 舊版。
        # 師大 10 張離線模擬：加了知識層後，349 次裁切重讀對準確率沒有貢獻（98.4% → 98.4%），E6 的進步幾乎全來自整頁轉錄的補抓。
        mode = os.environ.get("E6_CROPS", "none")
        def weak(f):
            return ((f.get("conf") or {}).get(base) or 0.0) < 0.9 or not ((f.get("gate") or {}).get(base) or {}).get("accept")
        rest = targets if mode == "none" else ([f for f in targets if not weak(f)] if mode == "weak" else [])
        for f in rest:                                           # 不重讀：保留讀者 A（E4 ＋ 知識層）的值
            f["values"]["E6"], f["canon"]["E6"] = f["values"].get(base), f["canon"].get(base)
            f["vlm"] = {"text": None, "raw": "", "conf": round(p_page, 4), "why": "page_only", "base": base}
        targets = [f for f in targets if f not in rest]
        res["summary"]["e6_crops"] = mode
        crops = [region_crop(img, f["roi"] if f.get("parts") else pad(f["roi"]), f.get("parts"),
                             vertical=f.get("vertical", False)) for f in targets]
        reads = self.vlm.read_crops(crops, progress=progress) if crops else []
        res["summary"]["n_vlm_crops"], res["summary"]["n_vlm_skipped"] = len(targets), len(skip)
        others = [f["values"].get(base) for f in fields if f["values"].get(base)]
        for f, (raw, p) in zip(targets, reads):
            o = f["values"].get(base)
            c = strip_neighbors(clean_vlm(raw), o or "", [x for x in others if x != o])
            v, why = decide(f["type"], f["key"], o, c, (f.get("conf") or {}).get(base) or 0.0, p,
                            (f.get("flags") or {}).get(base) or {}, page_ref, canon, fmt_ok)
            if why.startswith("vlm") and f["type"] != "text":
                cv = canon(f["type"], v)
                v = f"{int(cv):,}" if f["type"] in ("int", "money") and cv and re.fullmatch(r"\d+", cv) else (cv or v)
            if f["type"] == "text":
                v = fix_text_money(v)
            f["values"]["E6"] = v
            f["canon"]["E6"] = canon(f["type"], v) if v is not None else None
            f["vlm"] = {"text": c, "raw": raw, "conf": round(p, 4), "why": why, "base": base}
        for f in fields:
            if f.get("geometric") or f.get("kb_derived"):
                f["values"]["E6"], f["canon"]["E6"] = f["values"].get(base), f["canon"].get(base)
        # 大寫 = 總計：融合後總計可能改了（n01 的總計 678 → 6780）→ 依 E6 的總計 / 金額重新檢查、必要時重新推導
        proxy = [{"key": f["key"], "type": f["type"], "virtual": False, "_f": f,
                  "e6_flags": dict((f.get("flags") or {}).get(base) or {}),
                  "pred": {"E6": f["values"].get("E6") if f["type"] == "text" else f["canon"].get("E6")}}
                 for f in fields if f["group"] != "vlm"]
        fix_total_words(proxy, "E6", "e6_flags")
        for p in proxy:
            f = p["_f"]
            if f["key"].startswith("total_words") and p["pred"]["E6"] != f["values"].get("E6"):
                f["values"]["E6"] = f["canon"]["E6"] = p["pred"]["E6"]
                f["flags"]["E6"] = p["e6_flags"]
                f["words_evidence"] = p.get("words_evidence", f.get("words_evidence"))
                if f.get("vlm"):
                    f["vlm"]["why"] = "ours_constraint"
        final = [f["values"].get("E6") for f in fields if f["values"].get("E6")]
        gaps = gap_units(units, final, label_vocab=LABEL_VOCAB)
        for n, u in enumerate(gaps):
            ku, best, roi = key_text(u), 0.5, None
            for ln in res["lines"]:                  # 框：最像的 E1 文字行（相似度 ≥ 0.5）
                kl = key_text(ln["text"])
                if kl:
                    sim = 1 - sellers_dist(ku, kl) / max(1, len(ku))
                    if sim >= best:
                        best, roi = sim, ln["box"]
            fields.append({"id": len(fields), "key": f"vlm_{n}", "label": "VLM 補抓", "type": "text", "group": "vlm",
                           "row": None, "roi": roi, "values": {**{s: None for s in SYSTEMS}, "E6": u},
                           "canon": {**{s: None for s in SYSTEMS}, "E6": u}, "flags": {"E4": None, "E5": None},
                           "tracks": [], "e1": "", "e1_score": 0.0, "red_ratio": 0.0, "ev": [], "decider": None, "gate": {},
                           "vlm": {"text": u, "conf": round(p_page, 4), "why": "gap", "base": base}})
        res["summary"]["timing"]["E6 OCRia-1 重讀 + 整頁"] = round(time.perf_counter() - t, 2)
        res["summary"]["use_vlm"] = True
        res["summary"]["n_vlm_gap"] = len(gaps)
        res["vlm_markdown"] = md
        add_conf(res)
        _attach_schema(res, "E6")

    def process_image(self, img: np.ndarray, use_decider: bool, progress: Callable[[str], None],
                      gt: Optional[Dict[str, Any]] = None, plan: Optional[Dict[str, Any]] = None):
        """[Phase 23] 一張影像 → 一份或好幾份單據（doc_split：4 張車票、2 張收據拍在同一張照片）→ [(影像, 結果, 裁切), …]。
        先跑 E1 ＋ 行重組；切成好幾份時，每一份的影像（放大過的頁面就從放大的頁面裁）各自跑後面的管線，
        E1 沿用整張影像的行（平移到裁切的座標）：在小圖上重新偵測，邊緣的字會不一樣（第二批 s4_055：「台灣高鐵」→「台灣高」→ 類別錯）。"""
        res, crops = self.process_page(img, use_decider, progress, gt=gt, plan=plan, split=True)
        if not res.get("split"):
            return [(img, res, crops)]
        big, regs = res["split_img"], res["split"]
        out = []
        for k, (x0, y0, x1, y1) in enumerate(regs):
            sub = big[y0:y1, x0:x1].copy()
            progress(f"一張影像裡有 {len(regs)} 份單據：第 {k + 1} 份")
            mine = [([[p[0] - x0, p[1] - y0] for p in poly], t, sc) for poly, t, sc in res["split_lines"]
                    if x0 <= sum(p[0] for p in poly) / len(poly) < x1 and y0 <= sum(p[1] for p in poly) / len(poly) < y1]
            r, c = self.process_page(sub, use_decider, progress, gt=None, plan=plan, e1_lines=mine)
            r["summary"]["doc_split"] = {"index": k + 1, "of": len(regs), "box": [x0, y0, x1, y1], "source_upscale": res.get("upscale", 1)}
            out.append((sub, r, c))
        return out

    def process_page(self, img: np.ndarray, use_decider: bool, progress: Callable[[str], None],
                     gt: Optional[Dict[str, Any]] = None, plan: Optional[Dict[str, Any]] = None, split: bool = False,
                     e1_lines: Optional[List[Any]] = None):
        """plan（[Phase 16] 網頁可以選要跑哪些方法 / 模組；None = 全部，與以前相同）：
        upto = "E1"（只有整頁 OCR，最快）| "E1b"（版面分析 ＋ 每個欄位只讀原圖一次）| "E4"（E1–E4 全部；E2–E4 的成本相同）；
        ring / rec2 / kb / kie = 環狀章展開、第二辨識模型、知識層 K1–K9、國外欄位角色排序器。"""
        plan = {**PLAN_ALL, **(plan or {})}
        timing = {}
        self.ensure_engine(progress)
        eng = self.engine
        t = time.perf_counter()
        progress(f"E1：PaddleOCR 整頁偵測 + 辨識（{eng.device}）")
        if e1_lines is not None:                         # [Phase 23] 一圖多張切開後：沿用整張影像的 E1 行（已平移、已行重組、已放大）
            lines, upk = list(e1_lines), 1
        else:
            lines = [(poly, to_trad(text), sc) for poly, text, sc in eng.page_ocr(img)]     # [webapp] 簡體 → 繁體
            upk = upscale_factor(lines, img.shape)       # [Phase 21 ③] 字太小 → 整頁放大後重跑 E1，後面全部用放大的頁面
        if upk > 1:
            img = upscale_image(img, upk)
            lines = [(poly, to_trad(text), sc) for poly, text, sc in eng.page_ocr(img)]
        timing["E1 整頁 OCR"] = time.perf_counter() - t
        lines, lf_log = reform_lines(lines)              # [Phase 23] 行重組：跨列直框拆開、字距拆開的標籤併成一行（line_form.py）
        if split:                                        # [Phase 23] 一張影像裡有好幾份同類單據 → 交給 process_image 分開跑
            regs = split_regions(lines, img.shape)
            if len(regs) > 1:
                return {"split": regs, "split_img": img, "split_lines": lines, "upscale": upk if upk > 1 else None}, None
        t = time.perf_counter()
        try:                                             # [Phase 14] 電子發票證明聯 QR Code：確定性的真值（財政部規格 1.9）
            from einvoice_qr import read_einvoice
            qr = read_einvoice(img)
        except Exception:                                # noqa: BLE001
            qr = None
        timing["電子發票 QR"] = time.perf_counter() - t
        if plan["upto"] == "E1":                         # [Phase 16] 只要整頁 OCR：每一行當一個欄位，固定欄位從 E1 的文字抽
            res = self._lines_only(img, lines, timing, qr, plan, eng)
            if upk > 1:
                res["upscale"] = upk
            if lf_log:
                res["summary"]["line_form"] = lf_log
            return res, {}
        single = plan["upto"] == "E1b"                   # E1b：每個欄位只讀原圖一次（省掉另外 3 條 TTA 軌與第二辨識模型）

        t = time.perf_counter()
        progress("版面分析：格線 → 儲存格（rec-only 讀格內文字）→ 欄位角色")
        if getattr(self, "_merger", None) is None:
            self._merger = ProbMerger(eng.chars)
        rc = RecCache(eng, self._merger)
        lay = analyze(img, lines, rc)
        fields = [f for f in lay["fields"] if f["roi"][2] - f["roi"][0] >= 6 and f["roi"][3] - f["roi"][1] >= 6]
        fixed = [f for f in fields if f.get("fixed")]                   # 幾何判斷的欄位（課稅別勾選）：不經 rec / 約束
        fields = [f for f in fields if not f.get("fixed")]
        timing["版面分析"] = time.perf_counter() - t

        if os.environ.get("OCR_RING", "1") != "0" and plan["ring"]:
            # [Phase 15] 環狀章（圓 / 橢圓章）沿弧排的店名 / 地址：橢圓偵測 → 極座標展開成直條 → 一般 OCR；地址再查 K9 街道表
            # （合成 60 個章：店名完整正確 63% → 90%、地址 0% → 78%；師大 9 張沒有環狀章的頁面誤報 0；OCR_RING=0 關閉）
            t = time.perf_counter()
            def _street(tx, cp):
                r = fix_street(tx, cp)
                return (r[0], r[4]) if r else None
            try:
                rings = read_rings(img, paddle_ocr_fn(eng, to_trad), fix_fn=_street)
            except Exception:                                # noqa: BLE001
                rings = []
            for k, r in enumerate(rings):
                for part, zh in (("top", "環狀章（上弧）"), ("bottom", "環狀章（下弧）")):
                    if r[part]:
                        fixed.append({"key": f"ring{k}_{part}", "label": zh, "type": "text", "group": "stamp", "roi": r["box"],
                                      "fixed": r[part], "geo_conf": r[part + "_score"], "ring": True,
                                      "raw": r.get(part + "_raw"), "kb_note": r.get(part + "_fix_note")})
            timing["環狀章展開"] = time.perf_counter() - t

        t = time.perf_counter()
        # 有角色的欄位跑 4 條 TTA 軌道；沒有角色的一般文字、章 / 紅字只跑原圖（沒有約束可用，多軌的好處很小，
        # 卻占大部分時間：說明文字多的頁面每頁 4–6 分鐘）
        n_roles = sum(f["group"] not in ("text", "stamp") for f in fields)
        progress(f"E1b：{len(fields)} 個欄位 × 1 條（只讀原圖）" if single else
                 f"E1b–E3：{n_roles} 個角色欄位 × 4 條 TTA 軌道 + {len(fields) - n_roles} 個一般文字 × 1 條，只跑辨識（rec-only）")
        crops, reds, track_imgs, offs = [], [], [], []
        for f in fields:
            tr, red = make_tracks(region_crop(img, f["roi"], f.get("parts"), vertical=f.get("vertical", False)))
            if f["group"] in ("text", "stamp") or single:
                tr = tr[:1]
            offs.append(len(crops)); crops += tr; reds.append(red); track_imgs.append(tr)
        recs = rc(crops) if crops else []
        timing["TTA 軌道 rec-only"] = time.perf_counter() - t

        line_score = {ln[1]: ln[2] for ln in lines}
        for i, f in enumerate(fields):
            if f["type"] == "date" and MONTH_RX.search(recs[offs[i]]["text"] or ""):
                f["type"] = "text"           # [Phase 13] 英文月份（08-Jan-1999）：限定數字字元集會把月份刪掉 → 當一般文字
            allowed = allowed_mask(f["type"], eng.chars)
            tracks = []
            for j in range(len(track_imgs[i])):
                r = recs[offs[i] + j]
                P = r["probs"]
                if f.get("label_prefix"):
                    # 「標籤：值」：在 CTC 時間軸上把冒號（含）以前的時間步設成 blank → 限定字元集解碼不會把
                    # 標籤字母硬轉成數字（Qty → 0），N-best 也只在值的部分產生
                    _, steps = ctc_greedy(P, eng.chars)
                    tc = next((t for t, ci in steps if eng.chars[ci] in ":："), None)
                    if tc is not None:
                        P = P.copy(); P[:tc + 1] = 0.0; P[:tc + 1, 0] = 1.0
                raw = r["text"]
                if f["type"] in ("int", "money"):
                    # 「1,500 PCS」：數字後面空一格的英文單位 → 單位的時間步設成 blank（否則限定字元集把 PCS 硬轉成 7 → 1,5007）
                    _, steps = ctc_greedy(P, eng.chars)
                    m = UNIT_SUFFIX.search("".join(eng.chars[ci] for _, ci in steps))
                    if m:
                        tc = steps[m.start() + 1][0]
                        P = P.copy(); P[tc:] = 0.0; P[tc:, 0] = 1.0
                    raw = UNIT_SUFFIX.sub(lambda mm_: mm_.group(0)[0], raw)
                nb, mm = nbest_constrained(P, eng.chars, allowed)
                nb = [(to_trad(t), d) for t, d in nb]          # 繁體字不在 rec 字典裡的簡體字（少數）
                if f.get("label_prefix"):
                    lp, ty = f["label_prefix"], f["type"]
                    raw = strip_label(raw, lp, ty)
                    nb = [(strip_label(t, lp, ty), d) for t, d in nb]
                tracks.append({"name": TRACKS[j], "raw": raw, "score": r["score"], "con": nb[0][0] if nb else "",
                               "nbest": nb, "min_margin": mm})
            looks_date = f["type"] == "date" or (f["type"] == "text" and "年" in (recs[offs[i]]["text"] or "") and
                                                 re.search(r"月|中華民國", recs[offs[i]]["text"] or ""))
            if eng.rec2 is not None and looks_date and plan["rec2"] and not single:   # [Phase 15] 第二辨識模型的讀值當額外候選（日期文法 K2 挑選）
                # 手寫數字常超出印好的格線 → 上下多留 20% 字高（與 E6 的裁切相同理由）
                x0, y0, x1, y1 = f["roi"]; ph = max(4, int(0.2 * (y1 - y0)))
                Hh, Ww = img.shape[:2]
                pad_roi = [max(0, x0 - ph), max(0, y0 - ph), min(Ww, x1 + ph), min(Hh, y1 + ph)]
                t2, s2 = eng.rec2_only([region_crop(img, pad_roi, None, vertical=False) if not f.get("parts") else track_imgs[i][0]])[0]
                t2 = to_trad(t2)
                tracks.append({"name": "R2", "raw": t2, "score": s2, "con": t2, "nbest": [(t2, 0.0)], "min_margin": 0.0})
            f["tracks"] = tracks; f["red_ratio"] = reds[i]
            if f.get("e1_override") is not None:
                f["e1"] = {"text": f["e1_override"], "score": 0.9}
            else:
                f["e1"] = assign_e1(lines, f["roi"])
            f["e3_cands"], f["e3_disp"] = e3_candidates(f)
            f["_imgs"] = track_imgs[i]

        # 明細列：空白列丟掉、重新編號。空白 = 三個數值格都沒有整頁 OCR 偵測到的文字，也沒有 ≥ 3 字的讀值
        # （空白列常有作廢斜線，rec-only 會讀成「1」「11」，不能當成一列明細）
        n_rows = lay["n_rows"]
        def _has_value(f):                  # 整頁 OCR 讀到合法數字（斜線讀成「/」「一」不算），或最佳讀值 ≥ 3 字
            return canon(f["type"], f["e1"]["text"]) is not None or any(len(c) >= 3 for c, _ in f["e3_cands"][:1])
        keep_rows = [r for r in range(n_rows)
                     if any(_has_value(f) for f in fields if f.get("disp_row") == r and f["key"].split(".")[-1] in ("qty", "price", "amount"))]
        remap = {old: new for new, old in enumerate(keep_rows)}
        kept = []
        for f in fields:
            dr = f.get("disp_row")
            if dr is not None:
                if dr not in remap:
                    if f["key"].endswith(".desc") and f["e1"]["text"].strip():     # 品名的第二行（規格）改當一般文字，不丟
                        f.update(key=f"text_desc{dr}", label="文字", group="text", row=None, disp_row=None)
                        kept.append(f)
                    continue
                nr = remap[dr]; part = f["key"].split(".")[-1]
                f["key"] = f"r{nr}.{part}"; f["disp_row"] = nr
                f["label"] = f"第 {nr + 1} 列 {COL_LABEL.get(part, part)}"
                if f["row"] is not None:
                    f["row"] = nr
            kept.append(f)
        fields, n_rows = kept, len(keep_rows)

        for f in fields:
            ty, tr = f["type"], f["tracks"]
            v2, share2, ms2 = vote([(canon(ty, x["raw"]), x["score"]) for x in tr] + [(canon(ty, f["e1"]["text"]), f["e1"]["score"])])
            f["pred"] = {"E1": canon(ty, f["e1"]["text"]), "E1b": canon(ty, tr[0]["raw"]), "E2": v2,
                         "E3": f["e3_cands"][0][0] if f["e3_cands"] else None}
            f["e2_feat"] = [share2, ms2]

        t = time.perf_counter()
        progress("E4：領域約束求解（Q×P = A、Σ、稅 5%、總計、統編、日期）")
        work = _work_fields(fields, n_rows)
        sol = solve_auto(work, n_rows)
        for f in work:
            f["pred"]["E4"], f["e4_flags"] = sol[f["key"]]
        fix_total_words(work, "E4", "e4_flags")
        apply_receipt(work, n_rows, "E4", "e4_flags")
        for f in work:                                  # 文字欄位裡的「$8.000」→「$8,000」（新台幣沒有 3 位小數）
            if f["type"] == "text" and f["pred"].get("E4"):
                f["pred"]["E4"] = fix_text_money(f["pred"]["E4"])
        fix_dates(work, "E4", "e4_flags")
        timing["E4 求解"] = time.perf_counter() - t

        if use_decider and not decider_available():
            # [Phase 17] GPU 版 PaddleOCR 的環境沒有 torch → 決策模型改在 decider_worker 程序；連 torch 環境都沒有才關閉
            progress("E5 決策模型未啟用（找不到 torch 環境）")
            use_decider = False
        # [Phase 17] E5_MODE：kfirst（預設）= 知識層之後才問決策模型、有獨立證據的值不動（decider_kb.py，在 _assemble 裡做）；
        # classic = Phase 11 版（E4 → 決策模型 → 知識層）
        classic = use_decider and E5_MODE() == "classic"
        if use_decider and not classic:
            self.ensure_decider(progress)
        if classic:
            self.ensure_decider(progress)
            t = time.perf_counter(); n0 = self.decider.n_calls
            types = {f["key"]: f["type"] for f in work}
            decider_stage(work, n_rows, img, self.decider, lambda fl: solve_auto(fl, n_rows),
                          lambda pred: flags_auto(pred, types, n_rows), progress)
            timing["E5 決策模型"] = time.perf_counter() - t
            timing["E5 前向傳播次數"] = self.decider.n_calls - n0
            fix_total_words(work, "E5", "e5_flags")
            apply_receipt(work, n_rows, "E5", "e5_flags")
            for f in work:
                if f["type"] == "text" and f["pred"].get("E5"):
                    f["pred"]["E5"] = fix_text_money(f["pred"]["E5"])
            fix_dates(work, "E5", "e5_flags")
        else:
            for f in work:
                f["pred"]["E5"] = None; f["e5_flags"] = None; f["decider"] = None

        # 閘門（α = 1%）：分數 ≥ θ → 自動接受；否則建議人工確認
        # 基準集只有數字 / 金額 / 日期 / 統編 / 代碼欄位 → 文字欄位不在閘門的校準範圍：有角色的（買方、品名…）
        # 一律建議人工確認（例：手寫買受人讀錯卻被判自動接受）；一般文字（標題、註記）不判定
        for f in fields:
            g = {}
            if not (f["type"] == "text" and f["group"] in ("text", "stamp")):
                for s in ("E1b", "E4") + (("E5",) if classic else ()):      # kfirst 的 E5 閘門在 _assemble 決策之後才定
                    sc = self.gate.score(s, feats(f, s))
                    th = self.gate.theta(s)
                    g[s] = {"score": sc, "theta": th, "accept": th is not None and sc >= th}
                    if f["type"] == "text":
                        g[s].update(accept=False, uncalibrated=True)
                    # 硬規則：違反格式、列算術或合計檢查的值不自動接受（核銷範例 PDF：E5 把金額改成 61780、
                    # 整列不平衡，閘門分數仍高於 θ；收銀機發票的「日期」抓到 03735202、格式不符也被接受）
                    fl = f.get("e4_flags") if s == "E4" else (f.get("e5_flags") if s == "E5" else None)
                    if fl and any(fl.get(k) is False for k in ("fmt_ok", "row_ok", "doc_ok")):
                        g[s].update(accept=False, violation=True)
            f["gate"] = g

        result = self._assemble(img, lines, lay, fields, n_rows, use_decider, timing, gt, fixed, qr, plan, progress)
        if lf_log:
            result["summary"]["line_form"] = lf_log
        if upk > 1:
            result["upscale"] = upk                      # 呼叫端（網頁的 E5 / E6）要用 upscale_image(原圖, upk) 這張圖
        crops_png = {fi: [_png(im) for im in f["_imgs"]] for fi, f in enumerate(fields)}
        return result, crops_png

    @staticmethod
    def _lines_only(img, lines, timing, qr, plan, eng=None):
        """[Phase 16] 只跑 E1：整頁 OCR 的每一行當一個「文字行」欄位（只有 E1 的值），固定欄位從這些文字抽（schema 的系統 = E1）。"""
        H, W = img.shape[:2]
        fields, out_lines = [], []
        for i, (poly, text, sc) in enumerate(lines):
            box = [int(min(p[0] for p in poly)), int(min(p[1] for p in poly)), int(max(p[0] for p in poly)), int(max(p[1] for p in poly))]
            out_lines.append({"box": box, "text": text, "score": round(sc, 4)})
            v = {s: (text if s == "E1" else None) for s in SYSTEMS}
            fields.append({"id": i, "key": f"line_{i}", "label": "文字行（E1）", "type": "text", "group": "text", "row": None,
                           "roi": box, "values": v, "canon": dict(v), "flags": {"E4": None, "E5": None}, "tracks": [], "e1": text,
                           "e1_score": round(sc, 4), "red_ratio": 0.0, "ev": [], "e2_feat": [0, 0], "decider": None, "gate": {}})
        summary = {"n_fields": len(fields), "n_rows": 0, "layout_mode": "lines", "n_cells": 0, "header_found": False,
                   "use_decider": False, "doc_ok_E4": None, "timing": {k: round(v, 2) for k, v in timing.items()}, "plan": plan}
        res = {"width": W, "height": H, "fields": fields, "summary": summary, "lines": out_lines, "cells": []}
        if qr:
            res["einvoice_qr"] = qr
        if eng is not None:
            _key_alts(eng, img, res)
        _checkboxes(img, res)
        _kv_neural(img, res)                                 # [Phase 32] rules+NEW
        add_conf(res)
        _attach_schema(res, "E1")
        return res

    def _assemble(self, img, lines, lay, fields, n_rows, use_decider, timing, gt, fixed=(), qr=None, plan=None, progress=None):
        plan = {**PLAN_ALL, **(plan or {})}
        classic = use_decider and E5_MODE() == "classic"
        H, W = img.shape[:2]
        out_fields = []
        for i, f in enumerate(fields):
            vals = {s: display_value(f, f["pred"].get(s)) for s in SYSTEMS}
            fl4 = f["e4_flags"]; fl5 = f.get("e5_flags")
            out_fields.append({
                "id": i, "key": f["key"], "label": f["label"], "type": f["type"], "group": f["group"],
                "row": f.get("disp_row"), "roi": f["roi"], "values": vals, "canon": {s: f["pred"].get(s) for s in SYSTEMS},
                "flags": {"E4": {k: fl4.get(k) for k in ("fmt_ok", "row_ok", "doc_ok", "derived", "ambiguous", "receipt", "date_fix")},
                          "E5": ({k: fl5.get(k) for k in ("fmt_ok", "row_ok", "doc_ok", "derived", "receipt", "date_fix")}
                                 if fl5 else None)},
                "tracks": [{"name": t["name"], "raw": t["raw"], "con": t["con"], "score": round(t["score"], 4),
                            "min_margin": round(t["min_margin"], 4), "nbest": [[a, round(b, 3)] for a, b in t["nbest"]]}
                           for t in f["tracks"]],
                "e1": f["e1"]["text"], "e1_score": round(float(f["e1"]["score"]), 4), "red_ratio": round(f["red_ratio"], 4),
                "ev": [[c, round(e, 3), f["e3_disp"].get(c, c)] for c, e in f["e3_cands"][:6]],
                "e2_feat": [round(float(x), 4) for x in f.get("e2_feat", [0, 0])], "words_evidence": f.get("words_evidence"),
                "decider": f.get("decider"), "gate": f["gate"], "vertical": bool(f.get("vertical")), "parts": f.get("parts"),
            })
        for f in fixed:
            v = f["fixed"]
            o = {
                "id": len(out_fields), "key": f["key"], "label": f["label"], "type": f["type"], "group": f["group"],
                "row": None, "roi": f["roi"], "values": {s: v for s in SYSTEMS}, "canon": {s: v for s in SYSTEMS},
                "flags": {"E4": {"fmt_ok": True, "row_ok": None, "doc_ok": None, "derived": False, "ambiguous": False},
                          "E5": None},
                "tracks": [], "e1": f.get("raw") or v, "e1_score": f.get("geo_conf", 0.9), "red_ratio": 0.0, "ev": [],
                "decider": None, "gate": {}, "geometric": True, "geo_conf": f.get("geo_conf", 0.9),
            }
            if f.get("ring"):                            # [Phase 15] 環狀章展開的讀值（不是勾選的幾何判斷）
                o["ring"] = True
            if f.get("raw"):                             # 讀值經 K9 街道表更正：原讀值與理由照其他知識層規則的格式記下
                o["flags"]["E4"]["kb"] = "street"
                o["kb_info"] = {"E4": {"rule": "street", "from": f["raw"], "note": f.get("kb_note") or ""}}
                o["kb_conf"] = {"E4": 0.8}
            out_fields.append(o)
        summary = {"n_fields": len(out_fields), "n_rows": n_rows, "layout_mode": lay["mode"],
                   "n_cells": len(lay["cells"]), "header_found": lay["header_found"], "use_decider": use_decider,
                   "doc_ok_E4": next((f["e4_flags"]["doc_ok"] for f in fields if f["key"] == "total"), None),
                   "timing": {k: round(v, 2) for k, v in timing.items()}}
        res = {"width": W, "height": H, "fields": out_fields, "summary": summary,
               "lines": [{"box": [int(min(p[0] for p in poly)), int(min(p[1] for p in poly)),
                                  int(max(p[0] for p in poly)), int(max(p[1] for p in poly))],
                          "text": text, "score": round(score, 4)} for poly, text, score in lines],
               "cells": lay["cells"]}
        if qr:
            res["einvoice_qr"] = qr
        _key_alts(self.engine, img, res)
        _checkboxes(img, res)
        if not plan.get("kv33"):                             # [Phase 35] 新系統（kv33.py）等所有頁都跑完再一起配對（app.worker）→ 這裡不跑舊的連結器
            _kv_neural(img, res)                             # [Phase 32] rules+NEW（每頁算一次；之後 E5 / E6 重算 schema 時沿用）
        summary["plan"] = plan                               # [Phase 16] 這份文件實際跑了哪些方法 / 模組（網頁依此顯示分頁）
        # 領域知識層（Phase 12，零 VLM / 零 LLM）：固定字詞、日期文法、標籤無關的算術、統編查財政部營業登記、已知買受人
        if plan["kb"] and plan["upto"] == "E4":               # 知識層是 E4 的一部分（E4K）；只跑到 E1b 或網頁關掉時不套用
            t = time.perf_counter()
            apply_knowledge(res, ["E4"] + (["E5"] if classic else []), SYSTEMS)
            summary["timing"]["E4 領域知識"] = round(time.perf_counter() - t, 3)
        if plan["kb"] and plan["upto"] == "E4" and os.environ.get("OCR_DATE_FIX", "1") != "0":
            # [Phase 17] 手寫日期偵測補框（date_complete.py）：E4K 沒有完整的年月日日期、頁面上有中文日期印刷字時才做
            from date_complete import needed, complete_date
            if needed(res):
                t = time.perf_counter()
                try:
                    r = complete_date(img, res, self.engine)
                except Exception:                             # noqa: BLE001  補框失敗不影響其他結果
                    r = None
                summary["timing"]["手寫日期補框"] = round(time.perf_counter() - t, 2)
                if r:
                    from knowledge import new_field
                    for s in ["E4"] + (["E5"] if classic else []):
                        new_field(res, "date_hw", "日期（低門檻偵測補框）", r["date"], r["box"], s, "date_box", 0.7,
                                  f"預設偵測漏掉手寫日期；只補新框（低門檻）後讀到 {r['date']}（票數 {r['votes']}；期別 {r['period']}）", SYSTEMS)
        summary["e5_mode"] = (E5_MODE() if use_decider else None)
        if use_decider and not classic:                       # [Phase 17] 知識層之後才問決策模型（decider_kb.py）
            self._apply_e5_kfirst(res, img, progress)
        if gt:
            summary["gt"] = self._score_against_gt(res["fields"], gt)
        add_conf(res)
        _attach_schema(res, "E5" if use_decider else ("E4" if plan["upto"] == "E4" else "E1b"))
        return res

    def _apply_e5_kfirst(self, res, img, progress=None):
        """知識層優先的 E5（decider_kb.py）＋ E5 閘門：沒改的沿用 E4；決策模型改的值 → 建議人工確認。"""
        from decider_kb import decide_after_kb
        summary = res["summary"]
        dec = _LazyDecider(self, progress or (lambda m: None))
        t = time.perf_counter()
        log = decide_after_kb(res, img, dec, base="E4", out="E5", progress=progress)
        summary["timing"]["E5 決策模型"] = round(time.perf_counter() - t, 2)
        summary["timing"]["E5 前向傳播次數"] = 0 if dec.n0 is None else self.decider.n_calls - dec.n0
        summary["e5_changed"] = sum(x["accepted"] for x in log)
        for f in res["fields"]:
            g4 = (f.get("gate") or {}).get("E4")
            if g4 is None:
                continue
            d = f.get("decider") or {}
            if d.get("accepted"):
                p = max(d["probs"])
                f["gate"]["E5"] = {"score": p, "theta": g4.get("theta"), "accept": False, "decider": True,
                                   **({"uncalibrated": True} if g4.get("uncalibrated") else {})}
            else:
                f["gate"]["E5"] = dict(g4)

    def decide_page(self, img, res, progress: Callable[[str], None] = lambda m: None, gt=None):
        """[Phase 18] 分階段執行的 E5：所有頁的 E1–E4（＋知識層）先做完、PaddleOCR 可以放掉，再對每一頁跑知識層優先的決策模型。
        結果與一頁一頁交錯執行相同（決策只看 E4K 的結果與影像）。決策模型等第一個選擇題才載入（_LazyDecider）。"""
        summary = res["summary"]
        summary["use_decider"], summary["e5_mode"] = True, E5_MODE()
        self._apply_e5_kfirst(res, img, progress)
        if gt:
            summary["gt"] = self._score_against_gt(res["fields"], gt)
        add_conf(res)
        _attach_schema(res, "E5")
        return res

    @staticmethod
    def _score_against_gt(out_fields, gt):
        """範例頁（基準集）有 GT：用 ROI 的 IoU ≥ 0.5 把自動找到的欄位對到 GT 欄位，逐方法比對。"""
        def iou(a, b):
            ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = ix * iy
            return inter / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
        matched = 0
        acc = {s: 0 for s in SYSTEMS}
        for f in out_fields:
            if f.get("group") in ("vlm", "kb") or not f.get("roi"):   # VLM 補抓 / 知識推導是補充內容，不參與 ROI 對應
                continue
            best = max(gt["fields"], key=lambda g: iou(f["roi"], g["roi"]), default=None)
            if best is not None and iou(f["roi"], best["roi"]) >= 0.5:
                matched += 1
                f["gt"] = {"key": best["key"], "value": best["gt"], "stamped": best["stamped"], "handwritten": best["handwritten"]}
                f["correct"] = {s: (canon(best["type"], f["canon"].get(s)) == best["gt"]) if f["canon"].get(s) is not None
                                else False for s in SYSTEMS}
                for s in SYSTEMS:
                    acc[s] += int(f["correct"][s])
        return {"n_gt": len(gt["fields"]), "n_matched": matched,
                "accuracy": {s: (acc[s] / matched if matched else None) for s in SYSTEMS}}


def _attach_schema(res, s):
    """[Phase 14] 核銷固定欄位（schema.py）：失敗不影響辨識結果，只記錄錯誤。"""
    t = time.perf_counter()
    try:
        sc = extract_schema(res, s)
    except Exception as e:                                # noqa: BLE001
        import traceback
        sc = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1200:], "system": s}
    res.setdefault("schema_by", {})[s] = sc
    res["schema"] = sc
    res["summary"]["timing"][f"固定欄位（{s}）"] = round(time.perf_counter() - t, 3)


def _key_alts(eng, img, res) -> None:
    """[Phase 21] key 讀錯的容錯：詞庫不認得的短中文行重新辨識，存每個字的候選（key_fuzzy.annotate → line["alts"]）；
    kv_link 用這些 CTC 機率驗證「是不是詞庫裡的 key 讀錯了」。KEY_FUZZY=0 關閉。"""
    t = time.perf_counter()
    try:
        from key_fuzzy import annotate
        n = annotate(eng, img, res["lines"])
    except Exception:                                    # noqa: BLE001  候選失敗不影響其他結果
        n = 0
    if n:
        res["summary"]["timing"]["key 候選字"] = round(time.perf_counter() - t, 3)


def _checkboxes(img, res) -> None:
    """[Phase 21] 勾選框（checkbox.detect，純幾何）→ res["checkboxes"]；schema.kv_pairs 把有勾的選項接到群組標籤的 key。CHECKBOX=0 關閉。"""
    from checkbox import detect, enabled
    if not enabled():
        return
    t = time.perf_counter()
    try:
        cbs = detect(img, res["lines"])
    except Exception:                                    # noqa: BLE001  偵測失敗不影響其他結果
        cbs = []
    if cbs:
        res["checkboxes"] = cbs
    res["summary"]["timing"]["勾選框"] = round(time.perf_counter() - t, 3)


def _kv_neural(img, res) -> None:
    """[Phase 32] 學習的 key → value 連結器（kv_neural.py；預設 NEW = ENS(M1+M2)+ser，KV_NEURAL_MODEL=D4 可切回 Phase 30R 的 D4）→ res["kv_neural"]；
    schema 用它取代梯度提升樹連結器（規則的配對先放、模型只補規則沒用到的 key / 值）。KV_NEURAL=0 關閉；失敗不影響其他結果。"""
    t = time.perf_counter()
    try:
        import kv_neural
        out = kv_neural.page_pairs(res["lines"], res["width"], res["height"], img)
    except Exception as e:                               # noqa: BLE001
        res["summary"]["kv_neural_error"] = f"{type(e).__name__}: {e}"[:300]
        return
    if out is not None:
        res["kv_neural"] = out
        res["summary"]["timing"][f"key → value 連結器（{out.get('model', '')}）"] = round(time.perf_counter() - t, 3)


def upscale_factor(lines, shape) -> float:
    """[Phase 21 ③] 低解析度：E1 橫向行（寬 ≥ 高）的行高中位數 h < UPSCALE_T（14）px → 整頁放大 k = min(UPSCALE_K（2）, 3200 / 長邊) 倍；
    k < 1.25 或行數 < 3 → 1（不放大）。偵測模型不會自己放大小圖（limit_type = min）。
    依據（開發集降解析度實驗 phase21_results/lowres_exp.py，依放大前的字高分組，2 倍的 GT 文字召回）：h < 10 +10.2、10–12 +3.1、
    12–14 +4.1 個百分點；14–16 +0.7、≥ 16 在 ±0.8 內（不放大）；3 倍不比 2 倍好、時間約 2 倍。UPSCALE=0 關閉。"""
    if os.environ.get("UPSCALE", "1") == "0":
        return 1.0
    hs = []
    for poly, _, _ in lines:
        w = max(p[0] for p in poly) - min(p[0] for p in poly)
        h = max(p[1] for p in poly) - min(p[1] for p in poly)
        if w >= h > 0:
            hs.append(h)
    if len(hs) < 3:
        return 1.0
    h = sorted(hs)[len(hs) // 2]
    if h >= float(os.environ.get("UPSCALE_T", "14")):
        return 1.0
    k = min(float(os.environ.get("UPSCALE_K", "2")), 3200 / max(shape[:2]))
    return round(k, 3) if k >= 1.25 else 1.0


def upscale_image(img: np.ndarray, k: float) -> np.ndarray:
    """[Phase 21 ③] 放大 k 倍（雙三次；process_page 與網頁的 E5 / E6 用同一個函式 → 同一張圖）。"""
    return cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_CUBIC)


def load_document(path: Path, max_pages: int = 20) -> List[np.ndarray]:
    """jpg / png / pdf → BGR 影像清單。PDF 以 150 dpi 渲染（與基準集的 A4 1240×1754 相同尺度）；長邊上限 2400 px。"""
    path, pages = Path(path), []
    if path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(path))
        for i in range(min(len(pdf), max_pages)):
            pil = pdf[i].render(scale=150 / 72).to_pil().convert("RGB")
            pages.append(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR))
    else:
        data = np.frombuffer(path.read_bytes(), np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("無法讀取影像（支援 jpg / png / bmp / tif / pdf）")
        pages.append(img)
    out = []
    for img in pages:
        h, w = img.shape[:2]
        s = min(1.0, 2400 / max(h, w))
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        # 一頁裡有好幾張單據（發票第二聯 / 第三聯、兩張收據）→ 切成各自的「頁」，約束分開檢查
        out += [img[y0:y1, x0:x1].copy() for x0, y0, x1, y1 in split_documents(img)]
    return out
