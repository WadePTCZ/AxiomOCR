"""Phase 5 的方法本體（E1–E5 與閘門特徵），照抄自 scratchpad/phase5/cell_02–07。
只有以下改動（為了處理「沒有模板、沒有 ERP 主檔」的任意上傳文件），每處都標了 [webapp]：
  1. 新增欄位型別 "text"（一般文字欄位）：canon、限定字元集、格式檢查都放寬。
  2. fmt_ok：沒有 ERP 料號主檔、單號格式不固定 → 料號 / 單號只要求非空。
  3. solve_page：主檔為空時不做「最近料號」推導。
  4. field_label：未知欄位用 "text field"。
"""
import math
import re
import time
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

D = Decimal

# ============================================================ cell_02：領域規則
def round_half_up(x) -> int:
    return int(Decimal(str(x)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


TAXID_W = [1, 2, 1, 2, 1, 2, 4, 1]


def taxid_valid(s: str, modulus: int = 5) -> bool:
    """統一編號檢查碼。2023 年起新制：加權和可被 5 整除；舊制（既有統編、舊單據）：可被 10 整除（modulus=10）。"""
    if not re.fullmatch(r"\d{8}", s or ""):
        return False
    total = sum(sum(divmod(int(c) * w, 10)) for c, w in zip(s, TAXID_W))
    return total % modulus == 0 or (s[6] == "7" and (total + 1) % modulus == 0)


def canon(ftype: str, s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    if ftype == "text":                                  # [webapp] 一般文字：只去頭尾空白、合併空白
        s = re.sub(r"\s+", " ", s).strip(" ：:")
        return s or None
    s = s.strip().upper().replace(" ", "").replace("，", ",")
    if ftype in ("int", "money"):
        s = s.replace("NT$", "").replace("NT", "").replace("$", "").replace("€", "")
        if re.fullmatch(r"\d{1,3}(\.\d{3})*,\d{2}", s):    # [Phase 13] 歐洲格式「12,00」「1.234,56」：逗號是小數點
            s = s.replace(".", "").replace(",", ".")        # （台灣金額的逗號後一定是 3 位，不會是 2 位）
        s = s.replace(",", "")
        if re.fullmatch(r"[1-9]\d{0,2}(\.\d{3})+", s):      # 「8.000」：逗號被讀成點（新台幣金額不會有 3 位小數）→ 千分位
            s = s.replace(".", "")
        if not re.fullmatch(r"\d+(\.\d+)?", s):
            return None
        v = Decimal(s)
        return str(int(v)) if v == v.to_integral_value() else format(v.normalize(), "f")
    if ftype in ("date", "taxid"):
        d = re.sub(r"\D", "", s)
        return d or None
    return re.sub(r"[^A-Z0-9\-]", "", s) or None  # code


CN_NUM = "零壹貳參肆伍陸柒捌玖"
_CN_DIG = {**{c: i for i, c in enumerate(CN_NUM)}, **{c: i for i, c in enumerate("〇一二三四五六七八九")},
           "叁": 3, "貮": 2, "兩": 2, **{str(i): i for i in range(10)}}
_CN_UNIT = {"拾": 10, "十": 10, "佰": 100, "百": 100, "仟": 1000, "千": 1000}
_CN_SEC = {"萬": 10 ** 4, "万": 10 ** 4, "億": 10 ** 8}


def cn_amount(n: int) -> Optional[str]:
    """整數金額 → 中文大寫（6780 → 陸仟柒佰捌拾元整；3025 → 參仟零貳拾伍元整）。"""
    if n is None or n <= 0:
        return None
    def four(x):
        s, pend = "", False
        for i, ch in enumerate(f"{x:04d}"):
            if ch == "0":
                pend = pend or bool(s)
            else:
                s += ("零" if pend else "") + CN_NUM[int(ch)] + ("仟", "佰", "拾", "")[i]
                pend = False
        return s
    yi, r = divmod(n, 10 ** 8)
    wan, ge = divmod(r, 10 ** 4)
    out, gap = "", False
    for v, u in ((yi, "億"), (wan, "萬"), (ge, "")):
        if v == 0:
            gap = gap or bool(out)
            continue
        out += ("零" if out and (gap or v < 1000) else "") + four(v) + u
        gap = False
    return out + "元整"


def parse_cn_amount(text: Optional[str]) -> Optional[int]:
    """中文大寫（可混阿拉伯數字，例如格子裡寫 0、8）→ 整數；制式欄位印好的「億 千 百 拾 萬」沒填數字的當 0。
    讀不到任何數字 → None。"""
    t = re.sub(r"\s", "", text or "")
    t = t.split("元")[0] if "元" in t else t
    total, sec, dig, seen = 0, 0, None, False
    for ch in t:
        if ch in _CN_DIG:
            if dig is not None:
                sec += dig
            dig, seen = _CN_DIG[ch], True
        elif ch in _CN_UNIT:
            if dig is not None:
                sec += dig * _CN_UNIT[ch]
            dig = None
        elif ch in _CN_SEC:
            total += (sec + (dig or 0)) * _CN_SEC[ch]
            sec, dig = 0, None
    if not seen:
        return None
    return total + sec + (dig or 0)


def date_valid(c: Optional[str]) -> bool:
    import datetime
    if not c or len(c) != 8:
        return False
    try:
        datetime.date(int(c[:4]), int(c[4:6]), int(c[6:])); return 2000 <= int(c[:4]) <= 2040
    except ValueError:
        return False


# ============================================================ cell_03：PaddleOCR 引擎、hook、TTA 軌道、N-best
def _softmax_if_needed(P: np.ndarray) -> np.ndarray:
    s = P.sum(-1)
    if np.allclose(s, 1.0, atol=1e-2):
        return P
    e = np.exp(P - P.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def ctc_greedy(P: np.ndarray, chars: List[str], allowed: Optional[np.ndarray] = None):
    Q = P if allowed is None else np.where(allowed[None, :], P, -1.0)
    idx = Q.argmax(-1)
    out, steps, prev = [], [], -1
    for t, i in enumerate(idx):
        i = int(i)
        if i != prev and i != 0:
            out.append(chars[i]); steps.append((t, i))
        prev = i
    return "".join(out), steps


def detect_paddle_device() -> str:
    """[Phase 16] OCR_DEVICE=auto：Paddle 是 CUDA 版、而且真的看得到 GPU → gpu:0，否則 cpu。
    不能只看 nvidia-smi：有驅動但沒有權限 / 遠端桌面 / GPU 被別的程式占用時，nvidia-smi 與 CUDA 的結果可能不一致。
    要在 import paddleocr 之後呼叫（PaddleX 會檢查 paddle 是否先被載入）。"""
    try:
        import paddle
        if paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
            a, b = paddle.device.cuda.get_device_capability()          # [Phase 44] 太舊的顯示卡（GTX 10 系列 = 6.1）：這個版本沒有它的核心（最低 7.5）→ CPU
            return "gpu:0" if a * 10 + b >= min(paddle.version.cuda_archs() or [0]) else "cpu"
    except Exception:                                    # noqa: BLE001
        pass
    return "cpu"


def ov_cache_dir() -> Path:
    import os
    base = Path(os.environ["OCR_ENV_DIR"]) if os.environ.get("OCR_ENV_DIR") else Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ocr-experiment"
    d = base / "ov_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


class OVRunner:
    """[Phase 18] PaddleX 預測器的 runner 換成 OpenVINO（介面相同：runner(x=[N×C×H×W]) → [輸出陣列]），前處理 / 後處理仍是 PaddleX 的。
    CPU / Intel 內顯（GPU，強制 FP32）：動態尺寸、編譯一次；師大 n06 上與 Paddle 的輸出誤差 det 7e-4、rec 3e-5，CPU 快約 10 倍
    （Paddle CPU 關閉了 oneDNN）。NPU 只能編譯固定尺寸、而且只支援 FP16：det 在任何試過的尺寸都編譯失敗 → 一律用 CPU；
    rec 只有 batch 1 時送 NPU：寬度分桶（右邊補 0），輸出裁回原寬度的時間步 T = (W + 3) // 8；每個桶第一次編譯約 6 秒（存在 CACHE_DIR）。"""
    BUCKETS = (320, 480, 640, 800, 960, 1280, 1600, 1920, 2560)

    def __init__(self, onnx_path: str, device: str, kind: str):
        import openvino as ov
        self.ov, self.path, self.device, self.kind = ov, str(onnx_path), device, kind
        self.core = ov.Core()
        self.core.set_property({"CACHE_DIR": str(ov_cache_dir())})
        self.core.get_property(device, "FULL_DEVICE_NAME")   # 裝置不存在（沒有 NPU / 驅動）→ 這裡就報錯，由 _setup_accel 改用 CPU
        self.cfg = {"INFERENCE_PRECISION_HINT": "f32"} if device != "NPU" else {}      # [Phase 44] CPU 也要指定：支援 bf16 的處理器（新的 Xeon、EPYC）預設用半精度，會少讀數字
        self.static = device == "NPU"
        self.compiled: Dict[Any, Any] = {}
        self._cpu_runner = None
        if not self.static:
            self.compiled["dyn"] = self.core.compile_model(self.core.read_model(self.path), device, self.cfg)

    def _static(self, shape):
        if shape not in self.compiled:
            try:
                m = self.core.read_model(self.path)
                m.reshape({m.inputs[0].get_any_name(): self.ov.PartialShape(list(shape))})
                self.compiled[shape] = self.core.compile_model(m, self.device, self.cfg)
            except Exception as e:                        # noqa: BLE001  這個尺寸編譯失敗 → 之後同尺寸都交給 CPU
                import logging
                logging.getLogger(__name__).warning("OpenVINO %s 編譯 %s 失敗，改用 CPU：%s", self.device, shape, e)
                self.compiled[shape] = None
        return self.compiled[shape]

    def _cpu(self):
        if self._cpu_runner is None:
            self._cpu_runner = OVRunner(self.path, "CPU", self.kind)
        return self._cpu_runner

    def __call__(self, x=None, **kw):
        x = x if x is not None else kw.get("x")
        a = np.ascontiguousarray(x[0] if isinstance(x, (list, tuple)) else x, dtype=np.float32)
        if not self.static:
            c = self.compiled["dyn"]
            r = c(a)
            return [r[o] for o in c.outputs]
        n, ch, h, w = a.shape
        if self.kind != "rec" or n != 1 or w > self.BUCKETS[-1]:
            return self._cpu()(x=a)                       # NPU 跑不了 det；批次 / 太寬的 rec 交給 CPU
        wb = next(b for b in self.BUCKETS if b >= w)
        pad = np.zeros((n, ch, h, wb), np.float32)
        pad[..., :w] = a
        c = self._static((n, ch, h, wb))
        if c is None:
            return self._cpu()(x=a)
        r = c(pad)
        return [r[o][:, :(w + 3) // 8] for o in c.outputs]


def resolve_accel(device: str) -> str:
    """[Phase 18] OCR_ACCEL：auto（預設：有 NVIDIA GPU → paddle；否則 openvino）| paddle | openvino（CPU）| igpu（Intel 內顯）| npu。
    OpenVINO 沒裝或 ONNX 檔不在 → paddle。"""
    import os
    from model_paths import onnx_path
    a = os.environ.get("OCR_ACCEL", "auto").lower()
    if a == "auto":
        a = "paddle" if str(device).startswith("gpu") else "openvino"
    if a == "paddle":
        return a
    try:
        import openvino  # noqa: F401
    except Exception:                                     # noqa: BLE001
        return "paddle"
    if not (onnx_path("PP-OCRv6_medium_det") and onnx_path("PP-OCRv6_medium_rec")):
        return "paddle"
    return a


class PaddleEngine:
    def __init__(self, lang="ch", enable_mkldnn=None, device=None):
        # [Phase 14] 裝置 / oneDNN 可用環境變數切換；[Phase 16] 預設 auto（有可用的 GPU 才用 GPU）
        import os
        from paddleocr import PaddleOCR
        from model_paths import paddle_dir                  # [Phase 18] 路徑有中文時改用 ASCII 位置的複本（Paddle 讀不了）
        self.device = device or os.environ.get("OCR_DEVICE", "auto")
        if self.device == "auto":
            self.device = detect_paddle_device()
        if enable_mkldnn is None:
            enable_mkldnn = os.environ.get("OCR_MKLDNN", "0") == "1"
        # [Phase 14] 偵測參數實驗用（預設不設定 = PaddleOCR 的預設值）：OCR_DET_THRESH / OCR_DET_BOX_THRESH / OCR_DET_UNCLIP / OCR_DET_SIDE
        det_kw = {k: float(os.environ[e]) for k, e in (("text_det_thresh", "OCR_DET_THRESH"), ("text_det_box_thresh", "OCR_DET_BOX_THRESH"),
                                                       ("text_det_unclip_ratio", "OCR_DET_UNCLIP")) if os.environ.get(e)}
        if os.environ.get("OCR_DET_SIDE"):
            det_kw.update(text_det_limit_side_len=int(os.environ["OCR_DET_SIDE"]), text_det_limit_type="max")
        # [Phase 16] 部署包（output/）裡有 det / rec → 直接從那裡載入（不需要這台電腦的 PaddleX 快取、不連網）
        det_dir, rec_dir = paddle_dir("PP-OCRv6_medium_det"), paddle_dir("PP-OCRv6_medium_rec")
        if det_dir and rec_dir:
            det_kw.update(text_detection_model_name="PP-OCRv6_medium_det", text_detection_model_dir=det_dir,
                          text_recognition_model_name="PP-OCRv6_medium_rec", text_recognition_model_dir=rec_dir)
        self.model_dirs = {"det": det_dir, "rec": rec_dir}
        self.ocr = PaddleOCR(lang=lang, device=self.device, enable_mkldnn=enable_mkldnn, **det_kw,
                             use_doc_orientation_classify=False, use_doc_unwarping=False,
                             use_textline_orientation=False)
        sm = os.environ.get("OCR_DET_SCORE_MODE")          # [Phase 23] 實驗用：偵測框分數 fast（預設，外接矩形內平均）/ slow（多邊形內平均）
        if sm:
            p = getattr(self.ocr, "paddlex_pipeline", None)
            getattr(p, "_pipeline", p).text_det_model.post_op.score_mode = sm
        self.rec = self._find_rec_model()
        self.post_op = self.rec.post_op
        self.chars = list(self.post_op.character)
        self._install_class_level_hook()
        # [Phase 15] 第二個辨識模型（不同架構，例如 ch_RepSVTR_rec）：只當額外的候選來源（日期等格式欄位），由知識層的文法挑選
        # 師大 10 張：日期欄位上下多留 20% 讓 RepSVTR 讀，n01 手寫日期救回（182 欄 95.6% → 96.2%，退步 0）；OCR_REC2="" 關閉
        self.rec2 = None
        name = os.environ.get("OCR_REC2", "ch_RepSVTR_rec")
        if name:
            try:
                from paddleocr import TextRecognition
                d2 = paddle_dir(name)
                kw = {"model_dir": d2} if d2 else {}                                # [Phase 16] 部署包裡的模型優先
                self.rec2 = TextRecognition(model_name=name, device=self.device, enable_mkldnn=False, **kw)
                self.model_dirs["rec2"] = kw.get("model_dir")
            except Exception:                                   # noqa: BLE001  模型沒下載 / 離線 → 不用第二辨識模型
                self.rec2 = None
        self._setup_accel()

    def _setup_accel(self):
        """[Phase 18] 沒有 NVIDIA GPU 時，det / rec 的推論換成 OpenVINO（CPU / Intel 內顯 / NPU）；PaddleOCR 的前後處理不變。"""
        self.accel = resolve_accel(self.device)
        if self.accel == "paddle":
            return
        import logging
        pipe = getattr(self.ocr, "paddlex_pipeline", None)
        pipe = getattr(pipe, "_pipeline", pipe)
        try:
            preds = [(pipe.text_det_model, "PP-OCRv6_medium_det", "det"), (pipe.text_rec_model, "PP-OCRv6_medium_rec", "rec")]
            if self.rec2 is not None:
                preds.append((self.rec2.paddlex_predictor, "ch_RepSVTR_rec", "rec"))
            orig = [(p, p.runner) for p, _, _ in preds]
        except Exception as e:                                  # noqa: BLE001  PaddleX 結構不同 → 不加速
            logging.getLogger(__name__).warning("OpenVINO 加速失敗（找不到預測器）：%s", e)
            self.accel = "paddle"
            return
        # 指定的 NPU / 內顯不能用（沒有裝置或驅動）→ 改用 OpenVINO CPU；OpenVINO 都失敗 → 退回 Paddle（結果相同，比較慢）
        for acc in ([self.accel, "openvino"] if self.accel in ("npu", "igpu") else [self.accel]):
            self.accel = acc
            try:
                for p, name, kind in preds:
                    self.ov_patch(p, name, kind)
                return
            except Exception as e:                              # noqa: BLE001
                logging.getLogger(__name__).warning("OpenVINO 加速（%s）失敗：%s", acc, e)
        for p, r in orig:
            p.runner = r
        self.accel = "paddle"

    def ov_patch(self, predictor, name: str, kind: str) -> bool:
        """把一個 PaddleX 預測器的推論換成 OpenVINO（accel = paddle 或找不到 ONNX 時不換）。"""
        if getattr(self, "accel", "paddle") == "paddle" or predictor is None:
            return False
        from model_paths import onnx_path
        p = onnx_path(name)
        if not p:
            return False
        dev = {"igpu": "GPU.0", "npu": "NPU" if kind == "rec" else "CPU"}.get(self.accel, "CPU")
        predictor.runner = OVRunner(p, dev, kind)
        return True

    def rec2_only(self, crops_bgr: List[np.ndarray]) -> List[Tuple[str, float]]:
        if self.rec2 is None or not crops_bgr:
            return []
        self.post_op._p5_buffer = None
        return [(str(r["rec_text"]), float(r["rec_score"])) for r in self.rec2.predict(crops_bgr)]

    def _find_rec_model(self):
        pipe = getattr(self.ocr, "paddlex_pipeline", None)
        for obj in (pipe, getattr(pipe, "_pipeline", None), getattr(pipe, "pipeline", None)):
            rec = getattr(obj, "text_rec_model", None) if obj is not None else None
            if rec is not None and hasattr(rec, "post_op"):
                return rec
        raise RuntimeError("找不到 text_rec_model（paddleocr 版本介面不同）")

    def _install_class_level_hook(self):
        cls = type(self.post_op)
        if not hasattr(cls, "_p5_orig_call"):
            cls._p5_orig_call = cls.__call__
            def hooked(op_self, pred, *a, **k):
                mg = getattr(op_self, "_p23_merge", None)
                if mg is not None:                      # [Phase 23] E1_MERGE=1：整頁 OCR 解碼前也把簡體字的機率併到繁體字（與 E2–E4 的 ProbMerger 相同）
                    P = np.asarray(pred[0], dtype=np.float32)
                    Q = mg(P.reshape(-1, P.shape[-1])).reshape(P.shape)
                    pred = type(pred)([Q, *pred[1:]]) if isinstance(pred, (list, tuple)) else Q
                buf = getattr(op_self, "_p5_buffer", None)
                if buf is not None:
                    buf.append(np.array(pred[0], dtype=np.float32))
                return cls._p5_orig_call(op_self, pred, *a, **k)
            cls.__call__ = hooked
        self.post_op._p5_buffer = None

    def page_ocr(self, img_bgr: np.ndarray):
        import os
        mg = None
        if os.environ.get("E1_MERGE") == "1":
            from trad import ProbMerger
            mg = self.__dict__.get("_e1_merger") or ProbMerger(self.chars)
            self._e1_merger = mg
        self.post_op._p23_merge = mg
        try:
            return self._page_ocr(img_bgr)
        finally:
            self.post_op._p23_merge = None

    def _page_ocr(self, img_bgr: np.ndarray):
        lines = []
        for page in self.ocr.predict(img_bgr):
            polys, texts, scores = page.get("rec_polys"), page.get("rec_texts"), page.get("rec_scores")
            if polys is None:
                continue
            for poly, t, s in zip(polys, texts, scores):
                lines.append((np.asarray(poly).tolist(), str(t), float(s)))
        return lines

    def rec_only(self, crops_bgr: List[np.ndarray]) -> List[Dict[str, Any]]:
        if not crops_bgr:
            return []
        self.post_op._p5_buffer = []
        try:
            res = list(self.rec(crops_bgr))
        finally:
            buf, self.post_op._p5_buffer = self.post_op._p5_buffer, None
        probs = [p for b in buf for p in (b if b.ndim == 3 else b[None])]
        if len(probs) != len(res):
            raise RuntimeError(f"CTC hook 擷取數 {len(probs)} != 辨識結果數 {len(res)}")
        return [{"text": str(r["rec_text"]), "score": float(r["rec_score"]), "probs": _softmax_if_needed(P)}
                for r, P in zip(res, probs)]

    def rec_only_dedup(self, crops_bgr: List[np.ndarray]) -> List[Dict[str, Any]]:
        import hashlib
        keys = [hashlib.md5(c.tobytes() + bytes(str(c.shape), "ascii")).hexdigest() for c in crops_bgr]
        uniq = list(dict.fromkeys(keys))
        first = {k: keys.index(k) for k in uniq}
        outs = dict(zip(uniq, self.rec_only([crops_bgr[first[k]] for k in uniq])))
        return [outs[k] for k in keys]


PAPER = (247, 250, 250)


def crop_roi(img_bgr, roi, pad=0):
    x0, y0, x1, y1 = roi
    H, W = img_bgr.shape[:2]
    return img_bgr[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)].copy()


def destamp(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 45, 40), (12, 255, 255)) | cv2.inRange(hsv, (165, 45, 40), (180, 255, 255))
    dark_ink = np.maximum(bgr[..., 1], bgr[..., 0]) < 75
    mask = (red > 0) & ~dark_ink
    ratio = float(mask.mean())
    if ratio < 0.002:
        return bgr, ratio
    mask = (cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~dark_ink
    out = bgr.copy(); out[mask] = PAPER
    return out, ratio


def deline(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blk = max(3, (min(gray.shape) // 3) | 1)
    inv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blk, 10)
    h, w = inv.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(w * 0.5)), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, int(h * 0.9))))
    lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk) | cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk)
    if not lines.any():
        return bgr
    lines = cv2.dilate(lines, np.ones((3, 3), np.uint8))
    out = bgr.copy(); out[lines > 0] = PAPER
    return out


def binarize(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)


TRACKS = ["T0_raw", "T1_destamp", "T2_destamp_deline", "T3_binary"]


def make_tracks(crop_bgr):
    t1, red_ratio = destamp(crop_bgr)
    t2 = deline(t1)
    return [crop_bgr, t1, t2, binarize(t2)], red_ratio


CHARSETS = {"int": "0123456789,", "money": "0123456789,.$NT", "date": "0123456789/-.年月日至到~～",   # [Phase 22] 期間的「至 / 到 / ~」不刪   # [Phase 13] 年月日：顯示保留原格式（比對仍只用數字）
            "taxid": "0123456789", "code": "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"}
_ALLOWED_CACHE: Dict[str, np.ndarray] = {}


def allowed_mask(ftype: str, chars: List[str]) -> np.ndarray:
    if ftype not in _ALLOWED_CACHE:
        if ftype == "text":                                   # [webapp] 一般文字：不限定字元集
            m = np.ones(len(chars), bool)
        else:
            m = np.array([c in CHARSETS[ftype] for c in chars]); m[0] = True
        _ALLOWED_CACHE[ftype] = m
    return _ALLOWED_CACHE[ftype]


def nbest_constrained(P: np.ndarray, chars: List[str], allowed: np.ndarray, k: int = 4, max_edits: int = 4):
    Q = np.where(allowed[None, :], P, 0.0)
    Q = Q / np.clip(Q.sum(-1, keepdims=True), 1e-9, None)
    base, steps = ctc_greedy(Q, chars)
    base_chars = [chars[i] for _, i in steps]
    edits = []
    for j, (t, i) in enumerate(steps):
        row = Q[t].copy(); p1 = row[i]; row[i] = 0.0
        i2 = int(row.argmax()); p2 = row[i2]
        edits.append((p1 - p2, ("sub", j, "" if i2 == 0 else chars[i2]), math.log(max(p2, 1e-9)) - math.log(max(p1, 1e-9))))
    for t in range(Q.shape[0]):
        if int(Q[t].argmax()) != 0:
            continue
        row = Q[t].copy(); pb = row[0]; row[0] = 0.0
        i2 = int(row.argmax())
        if row[i2] > 0.15:
            pos = sum(1 for tt, _ in steps if tt < t)
            edits.append((pb - row[i2], ("ins", pos, chars[i2]), math.log(max(row[i2], 1e-9)) - math.log(max(pb, 1e-9))))
    edits.sort(key=lambda e: e[0])
    cands = {base: 0.0}
    for _, (op, j, c), dlp in edits[:max_edits]:
        new = base_chars.copy()
        if op == "sub":
            new[j] = c
        else:
            new.insert(j, c)
        cands.setdefault("".join(new), dlp)
    min_margin = min((e[0] for e in edits if e[1][0] == "sub"), default=1.0)
    return sorted(cands.items(), key=lambda kv: -kv[1])[:k], float(min_margin)


# ============================================================ cell_04：候選彙整與約束求解器
PART_CATALOG: List[str] = []          # [webapp] 任意上傳文件沒有 ERP 料號主檔
EPS_MIN, EPS_MAX = 0.002, 0.2
LAMBDA_VIOL = 6.0
EV_FULL = 4.5


def fmt_ok(key: str, ftype: str, v: Optional[str]) -> bool:
    if v is None:
        return False
    if ftype == "text":                                       # [webapp]
        return True
    if ftype == "taxid":
        return taxid_valid(v)
    if ftype == "date":
        return date_valid(v)
    if key.startswith("invoice_no"):                          # [webapp] 統一發票字軌：2 個英文字母 + 8 位數字
        return re.fullmatch(r"[A-Z]{2}-?\d{8}", v) is not None
    if key.startswith(("po_no", "part_no")) or key.endswith(".part"):   # [webapp] 單號格式不固定、沒有主檔 → 只要求非空
        return (v in PART_CATALOG) if (PART_CATALOG and key.endswith(".part")) else bool(v)
    if ftype == "int":
        return re.fullmatch(r"\d+", v) is not None
    return re.fullmatch(r"\d+(\.\d{1,2})?", v) is not None


def vote(values_scores):
    agg: Dict[str, List[float]] = {}
    for v, s in values_scores:
        if v is not None:
            agg.setdefault(v, []).append(s)
    if not agg:
        return None, 0.0, 0.0
    v = max(agg, key=lambda k: (len(agg[k]), np.mean(agg[k])))
    return v, len(agg[v]) / len(values_scores), float(np.mean(agg[v]))


def e3_candidates(f):
    ev: Dict[str, float] = {}; disp: Dict[str, str] = {}
    def _add(txt, w):
        c = canon(f["type"], txt)
        if c is not None:
            ev[c] = ev.get(c, 0.0) + w; disp.setdefault(c, txt)
    for tr in f["tracks"]:
        _add(tr["con"], 1.0)
        for txt, dlp in tr["nbest"][1:]:
            _add(txt, 0.5 * math.exp(dlp))
    _add(f["e1"]["text"], 0.5)
    return sorted(ev.items(), key=lambda kv: -kv[1]), disp


def _cost_table(cands, k=4):
    tot = sum(e for _, e in cands) or 1.0
    share = cands[0][1] / max(tot, EV_FULL) if cands else 0.0
    eps = EPS_MIN + EPS_MAX * (1 - share)
    return [(v, -math.log((1 - eps) * e / tot)) for v, e in cands[:k]], -math.log(eps)


def _canon_money(x: Decimal) -> str:
    return canon("money", str(x))


def _row_hyps(Q, P, A, cdq, cdp, cda):
    hyps = []
    Q = [(q, c) for q, c in Q if re.fullmatch(r"\d+", q)]
    seenQ, seenP, seenA = {q for q, _ in Q}, {p for p, _ in P}, {a for a, _ in A}
    for q, cq in Q:
        for p, cp in P:
            qp = D(q) * D(p)
            for a, ca in A:
                if abs(qp - D(a)) <= D("0.5"):
                    hyps.append((cq + cp + ca, {"qty": q, "price": p, "amount": a}, set(), True))
            a_der = str(round_half_up(qp))
            if a_der not in seenA:
                hyps.append((cq + cp + cda, {"qty": q, "price": p, "amount": a_der}, {"amount"}, True))
    for a, ca in A:
        for p, cp in P:
            if D(p) > 0 and D(a) / D(p) == (D(a) / D(p)).to_integral_value() and D(a) / D(p) > 0:
                q_der = str(int(D(a) / D(p)))
                if q_der not in seenQ:
                    hyps.append((cp + ca + cdq, {"qty": q_der, "price": p, "amount": a}, {"qty"}, True))
        for q, cq in Q:
            if int(q) > 0:
                p_der = (D(a) / D(q)).quantize(D("0.01"), rounding=ROUND_HALF_UP)
                if p_der > 0 and abs(D(q) * p_der - D(a)) <= D("0.5") and _canon_money(p_der) not in seenP:
                    hyps.append((cq + ca + cdp, {"qty": q, "price": _canon_money(p_der), "amount": a}, {"price"}, True))
    top = {"qty": Q[0][0] if Q else None, "price": P[0][0] if P else None, "amount": A[0][0] if A else None}
    fallback = ((Q[0][1] if Q else cdq) + (P[0][1] if P else cdp) + (A[0][1] if A else cda) + LAMBDA_VIOL,
                top, set(), False)
    hyps.sort(key=lambda h: h[0])
    seen, out = set(), []
    for h in hyps:
        key = tuple(sorted(h[1].items()))
        if key not in seen:
            seen.add(key); out.append(h)
    out = out[:5]
    if tuple(sorted(top.items())) not in {tuple(sorted(h[1].items())) for h in out}:
        out.append(fallback)
    return out


def solve_page(fields: List[Dict[str, Any]], n_rows: int):
    by = {f["key"]: f for f in fields}
    tables = {k: _cost_table(f["e3_cands"]) for k, f in by.items()}
    costs = {k: t[0] for k, t in tables.items()}
    cds = {k: t[1] for k, t in tables.items()}
    result: Dict[str, Tuple[Optional[str], Dict[str, Any]]] = {}
    for k, f in by.items():
        if f["row"] is not None and not k.endswith(".part") or k in ("subtotal", "tax", "total"):
            continue
        ok_list = [v for v, _ in costs[k] if fmt_ok(k, f["type"], v)]
        if f["type"] == "taxid":        # 同時有過舊制（mod 10）與只過新制（mod 5）的候選 → 舊制優先（既有統編都過 mod 10；
            ok_list.sort(key=lambda v: not taxid_valid(v, 10))          # n03 手寫 03735202 讀成 03735207 只過 mod 5）
        derived = False
        if ok_list:
            v = ok_list[0]
        elif k.endswith(".part") and costs[k] and PART_CATALOG:          # [webapp] 沒有主檔時不推導
            near = min(PART_CATALOG, key=lambda p: Levenshtein.distance(p, costs[k][0][0]))
            v, derived = (near, True) if Levenshtein.distance(near, costs[k][0][0]) <= 2 else (costs[k][0][0], False)
        else:
            v = costs[k][0][0] if costs[k] else None
        result[k] = (v, {"fmt_ok": fmt_ok(k, f["type"], v), "derived": derived,
                         "ambiguous": len(ok_list) > 1, "row_ok": None, "doc_ok": None})
    row_h = [_row_hyps(costs.get(f"r{i}.qty", []), costs.get(f"r{i}.price", []), costs.get(f"r{i}.amount", []),
                       cds[f"r{i}.qty"], cds[f"r{i}.price"], cds[f"r{i}.amount"]) for i in range(n_rows)]
    beam = [(0.0, [])]
    for hyps in row_h:
        beam = sorted(((c + h[0], hs + [h]) for c, hs in beam for h in hyps), key=lambda x: x[0])[:32]
    obs = {k: {v for v, _ in costs[k]} for k in ("subtotal", "tax", "total")}
    best = None
    for c_rows, hs in beam:
        amts = [h[1]["amount"] for h in hs]
        ssum = sum(D(a) for a in amts) if all(a is not None for a in amts) else None
        S = costs["subtotal"] + ([(str(ssum), cds["subtotal"])] if ssum is not None and str(ssum) not in obs["subtotal"] else [])
        for s, cs in S or [(None, cds["subtotal"])]:
            t_tgt = str(round_half_up(D(s) * D("0.05"))) if s else None
            T = costs["tax"] + ([(t_tgt, cds["tax"])] if t_tgt and t_tgt not in obs["tax"] else [])
            if by["tax"].get("virtual") and s:          # 單據上沒有稅額欄（二聯式發票、收據）：金額已含稅 → 稅 = 0 的假設
                T.append(("0", cds["tax"]))
            for t, ct in T or [(None, cds["tax"])]:
                g_tgt = str(D(s) + D(t)) if s and t else None
                G = costs["total"] + ([(g_tgt, cds["total"])] if g_tgt and g_tgt not in obs["total"] else [])
                for g, cg in G or [(None, cds["total"])]:
                    ok = {"sum": s is not None and ssum is not None and D(s) == ssum,
                          "tax": t is not None and t == t_tgt,
                          "total": g is not None and g == g_tgt}
                    c = c_rows + cs + ct + cg + LAMBDA_VIOL * sum(not x for x in ok.values())
                    if best is None or c < best[0]:
                        best = (c, hs, (s, t, g), ok)
    _, hs, (s, t, g), ok = best
    doc_ok = all(ok.values())
    for i, h in enumerate(hs):
        for name in ("qty", "price", "amount"):
            result[f"r{i}.{name}"] = (h[1][name], {"fmt_ok": fmt_ok(f"r{i}.{name}", by[f"r{i}.{name}"]["type"], h[1][name]),
                                                   "derived": name in h[2], "row_ok": h[3],
                                                   "doc_ok": doc_ok if name == "amount" else None, "ambiguous": False})
    for k, v in zip(("subtotal", "tax", "total"), (s, t, g)):
        result[k] = (v, {"fmt_ok": fmt_ok(k, "money", v), "derived": v is not None and v not in obs[k],
                         "row_ok": None, "doc_ok": doc_ok, "ambiguous": False})
    return result


def constraint_flags(pred: Dict[str, Optional[str]], types: Dict[str, str], n_rows: int):
    def num(k):
        v = pred.get(k)
        return D(v) if v is not None and re.fullmatch(r"\d+(\.\d+)?", v) else None
    flags = {k: {"fmt_ok": fmt_ok(k, types[k], v), "row_ok": None, "doc_ok": None} for k, v in pred.items()}
    amts = []
    for i in range(n_rows):
        q, p, a = num(f"r{i}.qty"), num(f"r{i}.price"), num(f"r{i}.amount")
        ok = None not in (q, p, a) and abs(q * p - a) <= D("0.5")
        for n in ("qty", "price", "amount"):
            flags[f"r{i}.{n}"]["row_ok"] = ok
        amts.append(a)
    s, t, g = num("subtotal"), num("tax"), num("total")
    doc_ok = (None not in amts and s is not None and t is not None and g is not None
              and sum(amts) == s and t == round_half_up(s * D("0.05")) and g == s + t)
    for k in ["subtotal", "tax", "total"] + [f"r{i}.amount" for i in range(n_rows)]:
        flags[k]["doc_ok"] = doc_ok
    return flags


# ============================================================ cell_05：決策模型（原生 one-way 讀法）
FIELD_LABEL = {"po_no": "PO number 採購單號", "date": "date 日期", "tax_id": "vendor tax ID 統一編號",
               "part": "part number 料號", "qty": "quantity 數量", "price": "unit price 單價",
               "amount": "line amount 金額", "subtotal": "subtotal 小計", "tax": "sales tax 營業稅",
               "total": "grand total 總計"}


def field_label(key: str) -> str:
    return FIELD_LABEL.get(key.split(".")[-1], "text field 文字欄位")     # [webapp] 未知欄位


def decider_crop(img_bgr, roi):
    c = crop_roi(img_bgr, roi, pad=6)
    if c.shape[0] < 64:
        s = 64 / c.shape[0]
        c = cv2.resize(c, (int(c.shape[1] * s), 64), interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))


class Decider:
    SYSTEM = ("You are a decision engine. You read a record and answer one question about it by choosing exactly "
              "one option. Reply with a single letter.")
    PREFILL, T_IMAGE = "Answer:", 1.0

    def __init__(self, model_id: str = "h2oai/h2o-lightning-4b"):
        import importlib.util
        import sys
        import torch
        if (not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 7) and "fla" not in sys.modules:
            # [Phase 18] 沒有 CUDA（[Phase 44] 或 GTX 10 系列：Triton 要 7.0 以上）：flash-linear-attention 的 Triton kernel 只能在 GPU 上跑（CPU 上第一次推論就報
            # 「0 active drivers」）→ 讓 import fla 失敗，transformers 自動改用 torch 的實作（部署包的 runtime 有裝 FLA）
            sys.modules["fla"] = None
        if not torch.cuda.is_available():
            # [Phase 18] import paddle 會把 OMP_NUM_THREADS 設成 1（paddle/base/__init__.py）：同一程序、或由它啟動的
            # 決策模型 worker（繼承環境變數）裡 torch 只用 1 個核心，CPU 上一題 > 7 分鐘 → 改回實體核心數（torch 的預設）
            import os
            try:
                import psutil
                n = psutil.cpu_count(logical=False)
            except Exception:                             # noqa: BLE001
                n = None
            torch.set_num_threads(n or os.cpu_count() or 1)
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, AutoTokenizer, AutoModelForImageTextToText
        self.torch = torch
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
        else:
            dtype = torch.bfloat16
        self.device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        local = Path(model_id) if Path(model_id).is_dir() else \
            Path(snapshot_download(model_id, ignore_patterns=["assets/*", "*.mp4"]))
        tok = AutoTokenizer.from_pretrained(local / "tokenizer")
        self.processor = AutoProcessor.from_pretrained(local, tokenizer=tok)
        kw = {"device_map": "auto"}
        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 10e9 and importlib.util.find_spec("bitsandbytes"):
            # [Phase 44] 8 GB 的顯示卡放不下半精度的權重（約 9 GB）→ 4 位元；影像編碼器與輸出層不壓縮
            from transformers import BitsAndBytesConfig
            kw = {"device_map": {"": 0}, "quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                                                    bnb_4bit_compute_dtype=dtype, llm_int8_skip_modules=["visual", "lm_head"])}
        self.model = AutoModelForImageTextToText.from_pretrained(local, dtype=dtype, **kw).eval()
        head = self.model.get_output_embeddings()
        self._W, self._h = head.weight, {}
        head.register_forward_hook(lambda m, i, o: self._h.__setitem__("x", i[0][0, -1].float()))
        tok = self.processor.tokenizer
        def ids(w):
            e = tok.encode(w, add_special_tokens=False)
            if len(e) != 1:
                raise RuntimeError(f"標籤 {w!r} 不是單一 token：{e}")
            return e
        self.letter_ids = {L: ids(" " + L) for L in "ABCD"}
        self.yes_ids, self.no_ids = self.letter_ids["A"], self.letter_ids["B"]
        self.n_calls, self.t_total = 0, 0.0

    def _record(self, key, ftype):
        note = "The image is a crop of this one field. Red stamps and table lines are not part of the value."
        if ftype in ("int", "money"):
            note += " Thousands separators and currency symbols do not matter."
        rec = {"image": "[image 1]", "document": "purchase order", "field": field_label(key), "note": note}
        return json.dumps(rec, ensure_ascii=False, separators=(",", ":"))

    def _native(self, record, question, names, descs, labels):
        opts = "\n".join(f"{l}) {n}: {d}" for l, n, d in zip(labels, names, descs))
        user = f"record: {record}\nquestion: {question}\noptions:\n{opts}"
        msgs = [{"role": "system", "content": self.SYSTEM},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user}]},
                {"role": "assistant", "content": self.PREFILL}]
        return self.processor.apply_chat_template(msgs, tokenize=False, continue_final_message=True)

    def _read(self, image, text, groups, T=1.0):
        torch = self.torch
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(**inputs, logits_to_keep=1).logits[0, -1].float()
            x = self._h["x"]
            flat = sorted({i for g in groups for i in g})
            lab = dict(zip(flat, (self._W[flat].float() @ x).tolist()))
        self.t_total += time.perf_counter() - t0; self.n_calls += 1
        mass = float(torch.softmax(logits, -1)[flat].sum())
        s = torch.tensor([float(torch.logsumexp(torch.tensor([lab[i] for i in g]), 0)) for g in groups])
        return torch.softmax(s / T, 0).numpy(), mass

    def choose(self, image, key, ftype, options):
        n = len(options)
        perms = [list(range(n))[s:] + list(range(n))[:s] for s in range(n)]
        acc = np.zeros(n); first = None; ms = []
        for perm in perms:
            letters = "ABCD"[:n]
            shown = [options[perm[j]] for j in range(n)]
            text = self._native(self._record(key, ftype), "Which option is exactly the value written in [image 1]?",
                                shown, shown, letters)
            p, m = self._read(image, text, [self.letter_ids[L] for L in letters], self.T_IMAGE)
            ms.append(m)
            back = np.zeros(n)
            for j in range(n):
                back[perm[j]] = p[j]
            acc += back
            if first is None:
                first = back
        return acc / len(perms), first, float(np.mean(ms))

    def verify(self, image, key, ftype, value):
        text = self._native(self._record(key, ftype), f'[image 1] shows exactly "{value}".',
                            ["true", "false"], ["the statement holds", "it does not"], "AB")
        p, m = self._read(image, text, [self.yes_ids, self.no_ids], self.T_IMAGE)
        return float(p[0]), m


# ============================================================ cell_06：E1 指派、E5 決策模型階段
def assign_e1(lines, roi, margin=3):
    x0, y0, x1, y1 = roi
    hits = []
    for poly, text, score in lines:
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        if x0 - margin <= cx <= x1 + margin and y0 - margin <= cy <= y1 + margin:
            hits.append((min(xs), text, score))
    hits.sort()
    return {"text": " ".join(h[1] for h in hits), "score": min((h[2] for h in hits), default=0.0)}


def display_value(rec, v):
    if v is None:
        return None
    if v in rec["e3_disp"] and not (rec["type"] in ("int", "money") and "." in rec["e3_disp"][v] and "." not in v):
        return rec["e3_disp"][v]                    # 「8.000」→ canon 8000：不顯示原字串（看起來像 8 元），改成 8,000
    if rec["type"] in ("int", "money") and re.fullmatch(r"\d+", v or ""):
        return f"{int(v):,}"
    return v


def _pinned(fields, pins):
    out = []
    for rec in fields:
        if rec["key"] in pins:
            rec = dict(rec); rec["e3_cands"] = [[pins[rec["key"]], EV_FULL]]
        out.append(rec)
    return out


def _close_runner_up(rec) -> bool:
    ok = [e for c, e in rec["e3_cands"] if fmt_ok(rec["key"], rec["type"], c)]
    return len(ok) >= 2 and ok[1] >= 0.5 * ok[0]


def decider_stage(fields, n_rows, img, decider, solve_fn, flags_fn, progress=None):
    """與 cell_06 的 decider_stage 相同的呼叫政策；solve_fn / flags_fn 是包過的求解器（處理缺欄位）。"""
    rows_with_derived = {r["row"] for r in fields if r["row"] is not None and r["e4_flags"]["derived"]}
    pins = {}
    todo = []
    for rec in fields:
        rec["decider"] = None
        v, flags = rec["pred"]["E4"], rec["e4_flags"]
        uncertain = ((rec["row"] in rows_with_derived and not rec["key"].endswith(".part"))
                     or (flags.get("ambiguous") and _close_runner_up(rec)))
        if not flags["derived"] and uncertain and len(rec["e3_cands"]) >= 2 and not rec.get("virtual"):
            todo.append(rec)
    for n, rec in enumerate(todo):
        if progress:
            progress(f"E5 決策模型：選擇題 {n + 1}/{len(todo)}")
        v = rec["pred"]["E4"]
        opts = [c for c, _ in rec["e3_cands"][:3]]
        if v is not None:
            opts = [v] + [o for o in opts if o != v][:2]
        probs, first, m = decider.choose(decider_crop(img, rec["roi"]), rec["key"], rec["type"],
                                         [display_value(rec, o) for o in opts])
        pins[rec["key"]] = opts[int(np.argmax(probs))]
        rec["decider"] = {"kind": "choice", "options": [display_value(rec, o) for o in opts], "values": opts,
                          "probs": np.asarray(probs).tolist(), "first": np.asarray(first).tolist(), "mass": m}
    sol = solve_fn(_pinned(fields, pins))
    for rec in fields:
        v, fl = sol[rec["key"]]
        final, derived = v, bool(fl["derived"])
        if derived and v is not None and rec["decider"] is None and not rec.get("virtual"):
            if progress:
                progress(f"E5 決策模型：驗證推導值 {rec['label']}")
            p_yes, m = decider.verify(decider_crop(img, rec["roi"]), rec["key"], rec["type"], display_value(rec, v))
            rec["decider"] = {"kind": "verify", "value": display_value(rec, v), "p_yes": p_yes, "mass": m}
            if p_yes < 0.5:
                alt = next((c for c, _ in rec["e3_cands"] if c != v), None)
                final, derived = (alt, False) if alt is not None else (v, True)
        rec["pred"]["E5"] = final
        rec["e5_derived"] = derived
    fl5 = flags_fn({r["key"]: r["pred"]["E5"] for r in fields})
    for rec in fields:
        rec["e5_flags"] = {**fl5[rec["key"]], "derived": rec.pop("e5_derived")}


# ============================================================ cell_07：閘門特徵
TYPES1H = ["int", "money", "code", "date", "taxid"]


def _b(x):
    return 1.0 if x else 0.0


def feats(f, s):
    tr = f["tracks"]
    if s == "E1b":
        return [tr[0]["score"]]
    oh = [_b(f["type"] == t) for t in TYPES1H]
    cands = f["e3_cands"]; tot = sum(e for _, e in cands) or 1.0
    ev = {c: e / tot for c, e in cands}
    base = f["e2_feat"] + [len(cands), min(t["min_margin"] for t in tr), float(np.mean([t["score"] for t in tr]))] + oh
    fl = f["e4_flags"]
    if s == "E4":
        return base + [ev.get(f["pred"]["E4"], 0.0), _b(fl["fmt_ok"]), _b(fl["row_ok"]), _b(fl["doc_ok"]), _b(fl["derived"])]
    fl5, dec = f["e5_flags"], f.get("decider")
    dconf = (max(dec["probs"]) if dec["kind"] == "choice" else dec["p_yes"]) if dec else 0.0
    return base + [ev.get(f["pred"]["E5"], 0.0), _b(fl5["fmt_ok"]), _b(fl5["row_ok"]), _b(fl5["doc_ok"]),
                   _b(fl5.get("derived")), _b(dec), dconf]


def cp_upper(e, n, delta):
    from scipy.stats import beta as _beta
    if n == 0 or e >= n:
        return 1.0
    return float(_beta.ppf(1 - delta, e + 1, n - e))


def sgr_threshold(scores, ok, alpha, delta):
    order = np.argsort(-scores); s_sorted = scores[order]; err = 1 - ok[order]
    m = len(scores); k = max(1, int(np.ceil(np.log2(m))))
    lo, hi, best = 0, m, 0
    for _ in range(k + 1):
        if lo > hi:
            break
        mid = (lo + hi + 1) // 2
        if mid > 0 and cp_upper(int(err[:mid].sum()), mid, delta / k) <= alpha:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    return (s_sorted[best - 1] if best > 0 else np.inf), best / m
