"""第二讀者：OCRia-1（llamaindex/OCRia-1，Qwen3.5-4B 微調的文件轉錄 VLM，bf16 約 10.5 GB VRAM）。
用法依模型卡：prompt.txt 當 system、沒有 user 文字、enable_thinking=False、greedy。
- read_crops：逐欄位裁切重讀（批次 4；批次太大會超過 16 GB，Windows 會溢出到共享記憶體而變很慢）
- read_page：整頁轉錄（補漏用）
每個讀值附信心度 = 生成的「內容 token」（含中英數字的 token；不含 ```markdown 圍欄與 HTML 標籤）機率的幾何平均。"""
import math
import os
import re
import sys
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

CONTENT = re.compile(r"[0-9A-Za-z㐀-鿿]")
SKIP = re.compile(r"^(```|markdown|\s*<\/?[a-z_]+>?\s*|\*\*)$")
# [Phase 22 下一步 #7] 整頁轉錄的退化重複（greedy 解碼：同一行 / 同一組行一直重複到長度上限；高鐵證明同一行 350 次）：
# 生成中尾端同一組（1–3 行）連續重複 ≥ 8 次就停；生成完連續重複 ≥ VLM_REPEAT_MIN（預設 4）次的只留一組。VLM_REPEAT_MIN=0 關閉。
REPEAT_MIN = int(os.environ.get("VLM_REPEAT_MIN", "4"))
REPEAT_STOP = 8


def _runs(lines: List[str], i: int) -> Tuple[int, int]:
    """lines[i:] 開頭的最長重複：回傳（次數 n, 一組的行數 k），k ∈ {1, 2, 3}；空白行組成的不算。"""
    best = (1, 1)
    for k in (1, 2, 3):
        blk = lines[i:i + k]
        if len(blk) < k or not any(x.strip() for x in blk):
            continue
        n = 1
        while lines[i + n * k:i + (n + 1) * k] == blk:
            n += 1
        if n * k > best[0] * best[1] and n > 1:
            best = (n, k)
    return best


def collapse_repeats(text: str, min_rep: int = REPEAT_MIN) -> Tuple[str, int]:
    """連續重複 ≥ min_rep 次的一組行只留第一組。回傳（文字, 刪掉的行數）。"""
    if min_rep <= 0 or not text:
        return text, 0
    lines, out, i, removed = text.split("\n"), [], 0, 0
    while i < len(lines):
        n, k = _runs(lines, i)
        if n >= min_rep:
            out += lines[i:i + k]
            removed += (n - 1) * k
            i += n * k
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out), removed


def tail_repeats(text: str) -> int:
    """尾端最長的連續重複次數（1–3 行一組；最後一行可能還沒寫完 → 不算）。"""
    lines = text.split("\n")[:-1]
    best = 1
    for k in (1, 2, 3):
        if len(lines) < 2 * k:
            continue
        blk = lines[-k:]
        if not any(x.strip() for x in blk):
            continue
        n, j = 1, len(lines) - k
        while j - k >= 0 and lines[j - k:j] == blk:
            n, j = n + 1, j - k
        best = max(best, n)
    return best


class VLMReader:
    # [Phase 14] 整頁轉錄用靜態 KV cache ＋ 編譯（CUDA graphs）：Windows 上解碼受 kernel 啟動開銷限制（約 10–14 token/s），
    # 編譯後約 25 token/s。cache 長度固定（影像約 4,200 token ＋ 最多 4,096 個輸出）→ 每個程序只編譯一次（warmup）。
    MAX_CACHE = 8448

    def __init__(self, path: Optional[str] = None):
        from model_paths import model_dir               # [Phase 16] 部署包（output/E6_…）裡的權重優先；VLM_PATH 仍可覆寫
        self.path = path or model_dir("OCRia-1") or "llamaindex/OCRia-1"
        self.model = self.processor = self.prompt = None
        self.compile_page = os.environ.get("VLM_COMPILE", "1") == "1"

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self, progress: Callable[[str], None] = lambda m: None):
        if self.model is not None:
            return
        import torch
        from huggingface_hub import try_to_load_from_cache
        from transformers import AutoModelForImageTextToText, AutoProcessor
        progress("載入第二讀者 OCRia-1（約 10 GB，第一次約 20–60 秒）…")
        if os.path.isdir(self.path):
            snap = self.path
        else:                                     # 只下載了推論需要的檔案 → 不用 snapshot_download（會判定快取不完整）
            cfg = try_to_load_from_cache(self.path, "config.json")
            if not isinstance(cfg, str):
                raise RuntimeError(f"HF 快取裡找不到 {self.path}：請先下載（模型卡的 transformers 用法需要的檔案）")
            snap = os.path.dirname(cfg)
        self.prompt = open(os.path.join(snap, "prompt.txt"), encoding="utf-8").read()
        self.model = AutoModelForImageTextToText.from_pretrained(snap, dtype=torch.bfloat16,
                                                                 local_files_only=True).to("cuda").eval()
        self.processor = AutoProcessor.from_pretrained(snap, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"

    def unload(self):
        if self.model is None:
            return
        import gc
        import torch
        self.model = self.processor = None
        gc.collect(); torch.cuda.empty_cache()

    @staticmethod
    def _pil(bgr):
        from PIL import Image
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def _generate(self, images, max_new_tokens, static: bool = False) -> List[Tuple[str, float]]:
        import torch
        msgs = [[{"role": "system", "content": [{"type": "text", "text": self.prompt}]},
                 {"role": "user", "content": [{"type": "image"}]}] for _ in images]
        texts = [self.processor.apply_chat_template(m, add_generation_prompt=True, tokenize=False, enable_thinking=False)
                 for m in msgs]
        from transformers import LogitsProcessorList
        inputs = self.processor(text=texts, images=images, padding=True, return_tensors="pt").to(self.model.device)
        steps = []

        def record(input_ids, scores):                 # greedy：選到的 token = argmax → 只記它的 log 機率，不存整個詞表
            steps.append(torch.log_softmax(scores.float(), -1).max(-1).values)    # 留在 GPU：不在每一步同步
            return scores
        kw = {}
        if static and len(images) == 1:
            n_in = int(inputs["input_ids"].shape[1])
            max_new_tokens = max(16, min(max_new_tokens, self.MAX_CACHE - n_in - 8))
            kw = {"cache_implementation": "static", "max_cache_len": self.MAX_CACHE}
        if len(images) == 1 and max_new_tokens > 256 and REPEAT_MIN > 0:   # 整頁轉錄：尾端退化重複就停（每 48 個 token 檢查一次）
            from transformers import StoppingCriteria, StoppingCriteriaList
            tok, n0 = self.processor.tokenizer, int(inputs["input_ids"].shape[1])

            class _RepeatStop(StoppingCriteria):
                t = 0

                def __call__(self, input_ids, scores, **kwargs):
                    self.t += 1
                    stop = self.t % 48 == 0 and tail_repeats(tok.decode(input_ids[0, n0:][-1200:], skip_special_tokens=True)) >= REPEAT_STOP
                    return torch.full((input_ids.shape[0],), bool(stop), dtype=torch.bool, device=input_ids.device)
            kw["stopping_criteria"] = StoppingCriteriaList([_RepeatStop()])
        with torch.inference_mode():
            seq = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      logits_processor=LogitsProcessorList([record]), **kw)
        seq = seq[:, inputs["input_ids"].shape[1]:]
        tok_lp = torch.stack(steps, 1).cpu().numpy() if steps else np.zeros((seq.shape[0], 0))
        res = []
        eos = set(self.processor.tokenizer.all_special_ids)
        for b in range(seq.shape[0]):
            ids = seq[b].tolist()
            lps = []
            for t, tid in enumerate(ids[:tok_lp.shape[1]]):
                if tid in eos:
                    break
                piece = self.processor.tokenizer.decode([tid])
                if CONTENT.search(piece) and not SKIP.match(piece.strip()):
                    lps.append(float(tok_lp[b, t]))
            text = self.processor.decode(seq[b], skip_special_tokens=True)
            res.append((text, math.exp(sum(lps) / len(lps)) if lps else 0.0))
        return res

    def read_crops(self, crops: List[np.ndarray], batch: int = 4, progress: Callable[[str], None] = lambda m: None,
                   min_h: int = 96) -> List[Tuple[str, float]]:
        out = []
        for i in range(0, len(crops), batch):
            progress(f"E6：OCRia-1 重讀欄位 {i + 1}–{min(i + batch, len(crops))}/{len(crops)}")
            imgs = []
            for c in crops[i:i + batch]:
                s = max(1.0, min_h / max(1, c.shape[0]))
                if c.shape[1] * s > 1600:
                    s = max(1.0, 1600 / c.shape[1])
                imgs.append(self._pil(cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s > 1 else c))
            out += self._generate(imgs, 96)
        return out

    def read_page(self, bgr: np.ndarray, progress: Callable[[str], None] = lambda m: None) -> Tuple[str, float]:
        md, p = self._read_page(bgr, progress)
        md, self.last_repeat_removed = collapse_repeats(md)          # [Phase 22 #7] 退化重複只留一組
        return md, p

    def _read_page(self, bgr: np.ndarray, progress: Callable[[str], None] = lambda m: None) -> Tuple[str, float]:
        progress("E6：OCRia-1 整頁轉錄（補漏）")
        h, w = bgr.shape[:2]
        s = min(1.0, (4_100_000 / (w * h)) ** 0.5)                       # 模型卡：影像預算約 4.1 MP
        img = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr
        if self.compile_page:
            try:
                return self._generate([self._pil(img)], 4096, static=True)[0]
            except Exception as e:                         # noqa: BLE001
                # [Phase 21b] 編譯失敗（例如 Windows 沒有 Triton：TritonMissing）→ 改用不編譯的解碼（結果相同、慢約一倍），留下紀錄
                if "triton" not in f"{type(e).__name__} {e}".lower() and "dynamo" not in f"{type(e).__module__} {e}".lower():
                    raise
                self.compile_page = False
                msg = f"E6：無法編譯解碼（{type(e).__name__}）→ 改用不編譯（較慢）；要加速請安裝與 torch 相容的 triton（Windows：triton-windows）"
                print(msg, file=sys.stderr, flush=True)
                progress(msg)
        return self._generate([self._pil(img)], 4096)[0]

    def warmup(self, progress: Callable[[str], None] = lambda m: None):
        """第一次靜態 cache 生成會編譯（約 2 分鐘）→ 啟動時先用一張合成頁面跑一次，之後每頁直接用編譯好的圖。"""
        if not self.compile_page:
            return
        progress("E6：編譯 OCRia-1 解碼（第一次約 2 分鐘）…")
        img = np.full((1754, 1240, 3), 255, np.uint8)
        for i, t in enumerate(["INVOICE 2026-11-28", "TOTAL 1,234", "NO. AB12345678"]):
            cv2.putText(img, t, (120, 200 + 120 * i), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4)
        self.read_page(img)
        if not self.compile_page:                          # [Phase 21b] 編譯失敗、已改用不編譯 → 不用再暖機
            return
        self.read_crops([img[150:230, 100:900]])
