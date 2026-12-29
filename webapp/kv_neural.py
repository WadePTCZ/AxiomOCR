"""[Phase 32] 學習的 key → value 連結器（rules+X = 規則的配對先放，X 只補規則沒用到的 key / 值）。兩組模型，資料夾的 manifest.json 寫明權重檔：
NEW = ENS(M1+M2)+ser@0.5（預設；E4_constraint_solver/kv_neural_NEW/）：Phase 32 用 13 個資料集的 OCR 段落訓練（PROTOCOL7）——
  M1 = LiLT ＋ 角色頭 ＋ 欄位頭（部署沒用到）＋ GeoLayoutLM 關係頭、M2 = GeoLayoutLM-large；test 的連結平均 +3.5 [+2.7, +4.4]（vs D4）。
D4 = ENS(C4+B2)+ser@0.5（KV_NEURAL_MODEL=D4；權重 2026-12-27 已刪除，E4_constraint_solver/kv_neural_D4/ 有檔案時才能用）：
  C4 = LiLT（lilt-infoxlm-base，MIT）＋ GeoLayoutLM 的關係頭（CRP ＋ RFE）＋ 段落類型；XFUND 7 語 train 的標註實體訓練（phase30r_results/re30r.py）
  B2 = GeoLayoutLM-large（Apache-2.0，原始碼放在 third_party/geolayoutlm，未修改）全模型微調；XFUND-zh train（phase30r_results/geo30r.py）
流程（與 Phase 30R 的 e2e30r.py ＋ score30r.py 逐步相同）：
  OCR 文字行 → kv_learned.segments（「X：Y」切成 key 段 ＋ 值段）→ 閱讀順序 → 兩個模型各算 P[key, value]（對角線 0，只留 p ≥ 0.1）
  → 平均（另一個模型沒列的當 0.05）→ 只留 C4 判成 question → answer 的配對 → 每個 value 取機率最大的 key，≥ 0.5 才輸出
  → fill()：規則（schema 的配對，how ≠ learned、有值）用過的 key / 值（框重疊 ≥ 0.5）不再用；補的配對 how = "neural"、slot = "other"（不改固定欄位）。
成績（Phase 30R）：使用者的 19 份發票 E4full KV 29.0% → 41.3%；XFUND-zh val 端到端嚴格 F1 54.6。XFUND（CC BY-NC-SA 4.0）微調 → 非商業用途。
執行：這個程序有 torch → 同程序；沒有（GPU 版 PaddleOCR 的環境 py312gpu）→ kv_neural_worker.py（torch 環境，與 decider_worker 同一個模式）。
環境變數：KV_NEURAL=0 關閉（退回 Phase 22 的梯度提升樹，只在「其他」類別）；KV_NEURAL_MODEL=NEW（預設，固定）| D4 | auto（NEW，沒有就 D4）；KV_NEURAL_DIR = 模型資料夾；
  KV_NEURAL_DEVICE=auto（有 GPU 且空的記憶體 ≥ 3.5 GB → cuda，否則 cpu）| cpu | cuda；KV_NEURAL_MODE=auto | inproc | worker；KV_NEURAL_PORT（8003）。
GPU：bf16 autocast（與評估相同；開發環境 torch 2.15：30R 的 19 份發票 628 / 628 個配對完全相同；部署包 worker 的 torch 2.14：617 / 628）。
CPU：fp32（593 / 628 相同：RFE 只精修第一階段 ≥ 0.5 的配對，數值上的小差會跨過門檻）。"""
import base64
import copy
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import types
import urllib.request
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).parent
GEO_SRC = HERE / "third_party" / "geolayoutlm"
TAU, PMIN, MISSING = 0.5, 0.1, 0.05
MAX_SEG_TOK, WIN = 96, 512                                # LiLT：每段最多 96 token、視窗 512
GEO_MAX_LEN, GEO_MAX_BLK, IMG = 512, 150, 768             # GeoLayoutLM：finetune_funsd.yaml 的 max_seq_length / max_block_num / 影像
BIO = ["O", "B-HEADER", "I-HEADER", "B-QUESTION", "I-QUESTION", "B-ANSWER", "I-ANSWER"]
BIO2SER = [0, 1, 1, 2, 2, 3, 3]                           # → other / header / question / answer
_V4_CFG = dict(is_decoder=False, add_cross_attention=False, chunk_size_feed_forward=0, output_attentions=False,
               output_hidden_states=False, return_dict=True, pruned_heads={}, torchscript=False, use_cache=True,
               gradient_checkpointing=False, is_encoder_decoder=False)
_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {"pred": None, "err": None, "client": None}
log = logging.getLogger(__name__)


# ------------------------------------------------------------------ 設定
def _manifest(d: Path) -> Dict[str, Any]:
    return json.loads((d / "manifest.json").read_text(encoding="utf-8"))


def _complete(d: Path) -> bool:
    """manifest ＋ 它寫的兩個權重檔都在（舊的 D4 manifest 沒寫 → C4 / B2）。"""
    if not (d / "manifest.json").exists():
        return False
    m = _manifest(d)
    return (d / m.get("c_model", "C4.safetensors")).exists() and (d / m.get("b_model", "B2.safetensors")).exists()


def model_dir() -> Optional[Path]:
    if os.environ.get("KV_NEURAL_DIR"):
        p = Path(os.environ["KV_NEURAL_DIR"])
        return p if _complete(p) else None
    want = os.environ.get("KV_NEURAL_MODEL", "NEW")          # [Phase 32b] 固定用 NEW（沒有 NEW 就不開連結器，不再自動退回 D4）
    names = ("kv_neural_NEW", "kv_neural_D4") if want == "auto" else (f"kv_neural_{want}",)
    from model_paths import roots
    for name in names:
        for root in roots():
            if root.is_dir():
                for d in sorted(root.glob(f"E*/{name}")):
                    if _complete(d):
                        return d
    return None


def enabled() -> bool:
    return os.environ.get("KV_NEURAL", "1") == "1" and model_dir() is not None


def _torch_ok() -> bool:
    return importlib.util.find_spec("torch") is not None


def use_worker() -> bool:
    m = os.environ.get("KV_NEURAL_MODE", "auto")
    return m == "worker" or (m == "auto" and not _torch_ok())


# ------------------------------------------------------------------ 段落與閱讀順序（同 Phase 30R）
def reading_order(segs: List[Dict[str, Any]]) -> List[int]:
    """y 中心相差半個行高以內算同一行，行內依 x 排（p30r_lilt.reading_order）。"""
    if not segs:
        return []
    h = median([max(1.0, s["box"][3] - s["box"][1]) for s in segs])
    idx = sorted(range(len(segs)), key=lambda i: (segs[i]["box"][1] + segs[i]["box"][3]) / 2)
    lines, cur, cy = [], [], None
    for i in idx:
        yc = (segs[i]["box"][1] + segs[i]["box"][3]) / 2
        if cur and abs(yc - cy) > 0.5 * h:
            lines.append(cur)
            cur = []
        if not cur:
            cy = yc
        cur.append(i)
    if cur:
        lines.append(cur)
    return [i for ln in lines for i in sorted(ln, key=lambda j: segs[j]["box"][0])]


def page_segments(lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """OCR 行 → 片段（kv_learned.segments，與 Phase 30R 用的凍結 P22 版逐字相同）→ 閱讀順序。"""
    from kv_learned import segments
    segs = segments([{"box": ln["box"], "text": ln["text"]} for ln in lines if ln.get("box") and ln.get("text")])
    return [segs[i] for i in reading_order(segs)]


def norm_box(b, W, H):
    f = lambda v, s: int(max(0, min(1000, round(1000 * v / max(1, s)))))   # noqa: E731
    x0, y0, x1, y1 = b
    return [f(x0, W), f(y0, H), f(x1, W), f(y1, H)]


# ------------------------------------------------------------------ C4：LiLT ＋ GeoLayoutLM 關係頭（p30r_lilt.py 的推論部分，原樣）
def _bros_path():
    p = str(GEO_SRC / "bros")
    if p not in sys.path:
        sys.path.insert(0, p)


def _lilt_classes():
    import torch
    import torch.nn as nn

    class MyBilinear(nn.Module):
        def __init__(self, in1, in2, out, bias=True):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(out, in1, in2))
            self.bias = nn.Parameter(torch.zeros(out)) if bias else None

        def forward(self, x1, x2):
            y = torch.einsum("bim,omn->bino", x1, self.weight)
            y = torch.einsum("bino,bjn->bijo", y, x2)
            if self.bias is not None:
                y = y + self.bias.contiguous().view(1, 1, 1, -1)
            return y

    _bros_path()
    import transformer_local as tl                        # GeoLayoutLM 原始碼（純 torch）

    class MultiPairsGeometricHead(nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.rel_layer = nn.Linear(hidden * 2, hidden)
            self.trenc = nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden, 2, hidden), 1)
            self.trdec = tl.TransformerDecoder(tl.TransformerDecoderLayer(hidden, 2, hidden, self_attn=False), 1)
            self.fc = nn.Linear(hidden, 1)
            self.max_rel_enc = 96

        def forward(self, hidden_states, logits_prev, block_mask):
            batch_size, block_num, hidden_size = hidden_states.size()
            feat_pair = self.rel_layer(torch.cat([
                hidden_states.unsqueeze(2).expand(batch_size, block_num, block_num, hidden_size),
                hidden_states.unsqueeze(1).expand(batch_size, block_num, block_num, hidden_size)], dim=3)
            ).contiguous().view(batch_size, block_num * block_num, -1)
            block_pair_mask = block_mask.unsqueeze(2).expand(batch_size, block_num, block_num) * \
                block_mask.unsqueeze(1).expand(batch_size, block_num, block_num)
            block_pair_mask = block_pair_mask.contiguous().view(batch_size, block_num * block_num)
            score_prev = torch.sigmoid(logits_prev).detach()
            negative_idx_pred = (score_prev < 0.5).float().view(batch_size, -1)
            negative_idx_pred = 1 - (1 - negative_idx_pred) * block_pair_mask
            max_valid = min((1 - negative_idx_pred).sum(1).max().long().item(), self.max_rel_enc)
            max_valid = max(max_valid, 1)
            feat_pair_now = feat_pair * (1 - negative_idx_pred.unsqueeze(-1))
            idx_tmp = negative_idx_pred.argsort(1)[:, :max_valid]
            enc_padding_mask = negative_idx_pred.gather(1, idx_tmp).bool()
            enc_padding_mask[:, 0] = False
            idx_tmp = idx_tmp.unsqueeze(-1).expand(batch_size, max_valid, feat_pair.size(2))
            positive_pairs = feat_pair_now.gather(1, idx_tmp)
            patterns = self.trenc(positive_pairs.transpose(0, 1), src_key_padding_mask=enc_padding_mask)
            refined_pair = self.trdec(feat_pair.transpose(0, 1), patterns, memory_key_padding_mask=enc_padding_mask)
            refined_pair = refined_pair.transpose(0, 1).contiguous().view(batch_size, block_num, block_num, -1)
            return self.fc(refined_pair).squeeze(-1)

    class GeoHead(nn.Module):
        def __init__(self, d=768):
            super().__init__()
            self.crp = MyBilinear(d, d, 1)
            self.rfe = MultiPairsGeometricHead(d)

        def forward(self, h):
            s0 = self.crp(h[None], h[None]).squeeze(-1)
            s1 = self.rfe(h[None], s0, torch.ones(1, h.size(0), device=h.device))
            return [s0[0], s1[0]]

    class REModel(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            from transformers import LiltModel
            self.lilt = LiltModel(cfg, add_pooling_layer=False)
            d = cfg.hidden_size
            self.ser = nn.Linear(d, 4)
            self.head_kind = "geo"
            self.head = GeoHead(d)

        def seg_reps(self, ids, box, att, own, n_seg):
            H = self.lilt(input_ids=ids, bbox=box, attention_mask=att).last_hidden_state
            d = H.size(-1)
            flat_h = H.reshape(-1, d)
            flat_o = own.reshape(-1)
            win = torch.arange(own.size(0), device=own.device).unsqueeze(1).expand_as(own).reshape(-1)
            keep = flat_o >= 0
            key = win[keep] * n_seg + flat_o[keep]
            sums = torch.zeros(own.size(0) * n_seg, d, device=H.device, dtype=H.dtype).index_add_(0, key, flat_h[keep])
            cnt = torch.zeros(own.size(0) * n_seg, device=H.device, dtype=H.dtype).index_add_(0, key, torch.ones_like(key, dtype=H.dtype))
            per_win = sums / cnt.clamp(min=1).unsqueeze(1)
            present = (cnt > 0).view(own.size(0), n_seg).to(H.dtype)
            per_win = per_win.view(own.size(0), n_seg, d)
            return (per_win * present.unsqueeze(-1)).sum(0) / present.sum(0).clamp(min=1).unsqueeze(-1)

        def forward(self, ids, box, att, own, n_seg):
            h = self.seg_reps(ids, box, att, own, n_seg).float()
            return self.ser(h), self.head(h)

    return REModel


def _windows(lens: List[int], budget: int, max_blk: Optional[int] = None) -> List[Tuple[int, int]]:
    """≤ budget token（GeoLayoutLM 另外 ≤ max_blk 段）的視窗，切點在段落邊界，相鄰視窗約重疊一半（p30r_lilt.windows / p30r_geo.windows_geo）。"""
    n = len(lens)
    out, start = [], 0
    while start < n:
        tot, end = 0, start
        while end < n and tot + lens[end] <= budget and (max_blk is None or end - start < max_blk):
            tot += lens[end]
            end += 1
        end = max(end, start + 1)
        out.append((start, end))
        if end >= n:
            break
        half, acc, nxt = tot / 2, 0, start
        while nxt < end - 1 and acc + lens[nxt] <= half:
            acc += lens[nxt]
            nxt += 1
        start = max(nxt, start + 1)
    return out


def _amp(T, dev):
    """GPU：bf16 autocast（與 Phase 30R 的評估相同）；CPU：fp32（CPU 上的 bf16 在這台電腦慢到不能用，Phase 32 試過）。"""
    dt = T.bfloat16 if T.cuda.is_bf16_supported(including_emulation=False) else T.float16      # [Phase 44] GTX 10 系列沒有 bf16
    return T.autocast("cuda", dtype=dt, enabled=dev.type == "cuda")


class _C4:
    def __init__(self, d: Path, dev):
        import torch
        from safetensors.torch import load_file
        from transformers import LiltConfig, PreTrainedTokenizerFast
        self.T, self.dev = torch, dev
        self.tok = PreTrainedTokenizerFast(tokenizer_file=str(d / "lilt-infoxlm-base" / "tokenizer.json"), bos_token="<s>", eos_token="</s>",
                                           sep_token="</s>", cls_token="<s>", pad_token="<pad>", unk_token="<unk>", mask_token="<mask>")
        m = _lilt_classes()(LiltConfig.from_pretrained(str(d / "lilt-infoxlm-base")))
        sd = load_file(str(d / _manifest(d).get("c_model", "C4.safetensors")))
        if "field.weight" in sd:                            # M1 多一個欄位頭（部署沒用到，載入只為了逐位元相同）
            import torch.nn as nn
            m.field = nn.Linear(sd["field.weight"].shape[1], sd["field.weight"].shape[0])
        m.load_state_dict(sd, strict=True)
        self.m = m.to(dev).eval()

    def probs(self, segs, W, H):
        T, tok = self.T, self.tok
        boxes = [norm_box(s["box"], W, H) for s in segs]
        st = []
        for s in segs:
            ids = tok(s["text"], add_special_tokens=False)["input_ids"][:MAX_SEG_TOK]
            st.append(ids if ids else [tok.unk_token_id])
        ids_l, box_l, own_l = [], [], []
        for a, b in _windows([len(t) for t in st], WIN - 2):
            ids, box, own = [tok.cls_token_id], [[0, 0, 0, 0]], [-1]
            for k in range(a, b):
                ids += st[k]
                box += [boxes[k]] * len(st[k])
                own += [k] * len(st[k])
            ids.append(tok.sep_token_id); box.append([1000, 1000, 1000, 1000]); own.append(-1)
            ids_l.append(ids); box_l.append(box); own_l.append(own)
        L, pad = max(len(x) for x in ids_l), tok.pad_token_id
        ids = T.tensor([x + [pad] * (L - len(x)) for x in ids_l], device=self.dev)
        box = T.tensor([x + [[0, 0, 0, 0]] * (L - len(x)) for x in box_l], device=self.dev)
        att = T.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids_l], device=self.dev)
        own = T.tensor([x + [-1] * (L - len(x)) for x in own_l], device=self.dev)
        with T.no_grad(), _amp(T, self.dev):
            ser, S = self.m(ids, box, att, own, len(segs))
        return T.sigmoid(S[-1].float()).cpu(), T.softmax(ser.float(), -1).cpu()


# ------------------------------------------------------------------ B2：GeoLayoutLM-large（p30r_geo.py 的相容層與推論，原樣）
def _find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
    import torch
    mask = torch.ones(n_heads, head_size)
    heads = set(heads) - already_pruned_heads
    for head in heads:
        head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
        mask[head] = 0
    mask = mask.view(-1).contiguous().eq(1)
    return heads, torch.arange(len(mask))[mask].long()


def _get_extended_attention_mask(self, attention_mask, input_shape, device=None):
    if attention_mask.dim() == 3:
        ext = attention_mask[:, None, :, :]
    elif attention_mask.dim() == 2:
        if self.config.is_decoder:
            raise NotImplementedError("decoder 模式用不到")
        ext = attention_mask[:, None, None, :]
    else:
        raise ValueError(f"Wrong shape for input_ids (shape {input_shape}) or attention_mask (shape {attention_mask.shape})")
    ext = ext.to(dtype=self.dtype)
    return (1.0 - ext) * -10000.0


def _invert_attention_mask(self, encoder_attention_mask):
    ext = encoder_attention_mask[:, None, :, :] if encoder_attention_mask.dim() == 3 else encoder_attention_mask[:, None, None, :]
    ext = ext.to(dtype=self.dtype)
    return (1.0 - ext) * -10000.0


def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
    if head_mask is None:
        return [None] * num_hidden_layers
    if head_mask.dim() == 1:
        head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1).expand(num_hidden_layers, -1, -1, -1, -1)
    elif head_mask.dim() == 2:
        head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
    head_mask = head_mask.to(dtype=self.dtype)
    if is_attention_chunked:
        head_mask = head_mask.unsqueeze(-1)
    return head_mask


def _install_shims(bert_dir: Path):
    """transformers 5 拿掉的 v4 函式補回去，再自己組一個 bros 模組（GeoLayoutLM 的原始碼一行都不改）。"""
    if getattr(sys.modules.get("bros"), "_kv_neural", False):
        return sys.modules["bros"]
    import transformers.modeling_utils as mu
    import transformers.pytorch_utils as pu
    for name in ("apply_chunking_to_forward", "prune_linear_layer"):
        if not hasattr(mu, name):
            setattr(mu, name, getattr(pu, name))
    if not hasattr(mu, "find_pruneable_heads_and_indices"):
        mu.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices
    _bros_path()
    import configuration_bros as cb
    import modeling_bros as mb
    orig_init = cb.BrosConfig.__init__

    def cfg_init(self, *a, **k):
        orig_init(self, *a, **k)
        for kk, vv in _V4_CFG.items():
            if not hasattr(self, kk) or getattr(self, kk) is None:
                setattr(self, kk, copy.deepcopy(vv))
    cb.BrosConfig.__init__ = cfg_init
    P = mb.BrosPreTrainedModel
    P.init_weights = lambda self: self.apply(self._init_weights)
    P.get_extended_attention_mask = _get_extended_attention_mask
    P.invert_attention_mask = _invert_attention_mask
    P.get_head_mask = _get_head_mask
    import modeling_bros_convnext as mbc
    import tokenization_bros as tb

    class BrosTokenizerLocal(tb.BrosTokenizer):
        @classmethod
        def from_pretrained(cls, name, *a, **k):          # geolayoutlm_vie.py 寫死 "bert-base-uncased" → 模型資料夾裡的詞表
            return super().from_pretrained(str(bert_dir) if name == "bert-base-uncased" else name, *a, **k)

    bros = types.ModuleType("bros")
    bros.BrosConfig, bros.BrosTokenizer = cb.BrosConfig, BrosTokenizerLocal
    bros.GeoLayoutLMModel, bros.PairGeometricHead, bros.MultiPairsGeometricHead = \
        mbc.GeoLayoutLMModel, mbc.PairGeometricHead, mbc.MultiPairsGeometricHead
    bros._kv_neural = True
    sys.modules["bros"] = bros
    return bros


def _vie_class(bert_dir: Path):
    _install_shims(bert_dir)
    spec = importlib.util.spec_from_file_location("kv_neural_geolayoutlm_vie", GEO_SRC / "model" / "geolayoutlm_vie.py")
    m = importlib.util.module_from_spec(spec)
    bc = logging.basicConfig                              # 原始碼在 import 時呼叫 logging.basicConfig(INFO) → 不讓它改到整個網頁程序的 logging
    logging.basicConfig = lambda *a, **k: None
    try:
        spec.loader.exec_module(m)
    finally:
        logging.basicConfig = bc
    return m.GeoLayoutLMVIEModel


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")


def seg_words(text, box):
    """OCR 段落 → word：依空白切（Phase 30R 用固定權重的 B0 校準的切法，e2e30r --words space）；框依字元位置比例。"""
    x0, y0, x1, y1 = box
    L = max(1, len(text))
    out, i = [], 0
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        j = i + 1
        while j < len(text) and not text[j].isspace():
            j += 1
        out.append((text[i:j], [x0 + (x1 - x0) * i / L, y0, x0 + (x1 - x0) * j / L, y1]))
        i = j
    return out or [(text, list(box))]


def box8(b, W, H) -> List[float]:
    x0, y0, x1, y1 = [float(v) for v in b]
    cx = lambda v: max(0.0, min(v, W)) / W                 # noqa: E731
    cy = lambda v: max(0.0, min(v, H)) / H                 # noqa: E731
    return [cx(x0), cy(y0), cx(x1), cy(y0), cx(x1), cy(y1), cx(x0), cy(y1)]


def blk_box(b, W, H) -> List[int]:
    x0, y0, x1, y1 = [float(v) for v in b]
    return [int(max(0, min(x0, W)) / W * 1000), int(max(0, min(y0, H)) / H * 1000),
            int(max(0, min(x1, W)) / W * 1000), int(max(0, min(y1, H)) / H * 1000)]


class _B2:
    def __init__(self, d: Path, dev):
        import torch
        from safetensors.torch import load_file
        from transformers import BertTokenizerFast
        self.T, self.dev = torch, dev
        Vie = _vie_class(d / "bert-base-uncased")
        cfg = SimpleNamespace(
            model=SimpleNamespace(backbone="alibaba-damo/geolayoutlm-large-uncased",
                                  config_json=str(GEO_SRC / "configs" / "GeoLayoutLM_large_model_config.json"), model_ckpt=None,
                                  head="vie", use_inner_id=True, max_prob_as_father=True, max_prob_as_father_upperbound=False,
                                  n_classes=len(BIO)),
            pretrained_model_file="external")              # 不從預訓練檔初始化（權重由 B2.safetensors 載入）
        net = Vie(cfg)
        net.load_state_dict(load_file(str(d / _manifest(d).get("b_model", "B2.safetensors"))), strict=True)
        self.net = net.to(dev).eval()
        self.tok = BertTokenizerFast.from_pretrained(str(d / "bert-base-uncased"), do_lower_case=True)
        assert len(self.tok) == 30522 and self.tok.unk_token_id == 100, "bert-base-uncased 詞表不對"

    def _wt(self, text):
        ids = self.tok.convert_tokens_to_ids(self.tok.tokenize(text))
        return ids if ids else [self.tok.unk_token_id]

    def probs(self, segs, W, H, img768):
        T, tok, dev = self.T, self.tok, self.dev
        blocks = [{"gbox": blk_box(s["box"], W, H), "words": [(self._wt(t), box8(b, W, H)) for t, b in seg_words(s["text"], s["box"])]}
                  for s in segs]
        image = T.from_numpy(img768.astype("float32").transpose(2, 0, 1).copy())
        n = len(segs)
        P, ser, cnt = T.zeros(n, n), T.zeros(n, 4), T.zeros(n)
        m = T.tensor(BIO2SER)
        for a, b in _windows([sum(len(t) for t, _ in s["words"]) for s in blocks], GEO_MAX_LEN - 2, GEO_MAX_BLK):
            toks, bb4, bblk, rank, inner, first = [], [], [], [], [], []
            for li, k in enumerate(range(a, b), start=1):
                s = blocks[k]
                first.append(len(toks) + 1)
                n0 = len(toks)
                for t, b8 in s["words"]:
                    t = t[: GEO_MAX_LEN - 2]
                    toks += t
                    bb4 += [b8] * len(t)
                span = len(toks) - n0
                bblk += [s["gbox"]] * span
                rank += [li] * span
                inner += ([1] + [2] * (span - 2) + [3]) if span > 1 else [1]
            if len(toks) > GEO_MAX_LEN - 2:
                raise ValueError(f"window too long: {len(toks)}")
            nb = b - a
            tt = lambda x, dt: T.tensor(x, dtype=dt, device=dev).unsqueeze(0)   # noqa: E731
            batch = {
                "image": image.to(dev).unsqueeze(0),
                "input_ids": tt([tok.cls_token_id] + toks + [tok.sep_token_id], T.long),
                "bbox_4p_normalized": tt([[0.0] * 8] + bb4 + [[1.0] * 8], T.float32),
                "attention_mask": tt([1] * (len(toks) + 2), T.long),
                "first_token_idxes": tt(first, T.long),
                "block_mask": tt([1] * nb, T.long),
                "bbox": tt([[0, 0, 0, 0]] + bblk + [[1000, 1000, 1000, 1000]], T.long),
                "line_rank_id": tt([0] + rank + [0], T.long),
                "line_rank_inner_id": tt([1] + inner + [1], T.long),
                "bio_labels": tt([-100] + [0] * len(toks) + [0], T.long),
                "el_labels_blk": T.zeros(1, nb, nb, device=dev),
                "el_label_blk_mask": T.ones(1, nb, nb, device=dev),
            }
            with T.no_grad(), _amp(T, dev):
                out, _ = self.net(batch)
            lk = T.sigmoid(out["logits4linking_list"][-1][0].float()).T.cpu()       # [to, from] → [key, value]
            P[a:b, a:b] = T.maximum(P[a:b, a:b], lk)
            pb = T.softmax(out["logits4labeling"][0].float(), -1).cpu()[batch["first_token_idxes"][0].cpu()]
            ser[a:b] += T.zeros(b - a, 4).index_add_(1, m, pb)
            cnt[a:b] += 1
        return P, ser / cnt.clamp(min=1).unsqueeze(1)


# ------------------------------------------------------------------ 集成與解碼（score30r.decode_page，原樣）
def _cands(P) -> Dict[Tuple[int, int], float]:
    import torch
    P = P.clone()
    P.fill_diagonal_(0)
    ii, jj = torch.nonzero(P >= PMIN, as_tuple=True)
    return {(int(i), int(j)): float(P[i, j]) for i, j in zip(ii.tolist(), jj.tolist())}


def decode(cand_a, cand_b, ser_a) -> List[Tuple[int, int, float]]:
    """ENS(A+B)+ser@τ：p = (p_A + p_B) / 2（沒列出的當 0.05）；段落類型用 A 的（機率取到小數 4 位，同 30R 存檔）；
    只留 question → answer；每個 value 取 p 最大的 key（同分取較小的 key 索引），p ≥ τ 才輸出。"""
    P = {k: (cand_a.get(k, MISSING) + cand_b.get(k, MISSING)) / 2 for k in set(cand_a) | set(cand_b)}
    lab = [max(range(4), key=lambda c: row[c]) for row in [[round(float(x), 4) for x in r] for r in ser_a]]
    P = {(i, j): p for (i, j), p in P.items() if lab[i] == 2 and lab[j] == 3}
    best: Dict[int, Tuple[float, int]] = {}
    for (i, j), p in sorted(P.items()):
        if i != j and p > best.get(j, (-1.0, -1))[0]:
            best[j] = (p, i)
    return [(i, j, p) for j, (p, i) in sorted(best.items()) if p >= TAU]


# ------------------------------------------------------------------ 同程序的推論
class Predictor:
    def __init__(self, d: Path):
        import torch
        want = os.environ.get("KV_NEURAL_DEVICE", "auto")
        dev = "cpu"
        if want != "cpu" and torch.cuda.is_available():
            free = torch.cuda.mem_get_info()[0] / 2**30
            dev = "cuda" if (want == "cuda" or free >= 3.5) else "cpu"
        self.dev = torch.device(dev)
        t = time.perf_counter()
        self.c4 = _C4(d, self.dev)
        self.b2 = _B2(d, self.dev)
        self.load_s = round(time.perf_counter() - t, 1)
        self.manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))

    def page(self, lines, W, H, img) -> Dict[str, Any]:
        import cv2
        segs = page_segments(lines)
        out = {"model": self.manifest.get("name", "D4"), "device": str(self.dev), "n_segs": len(segs), "pairs": []}
        if len(segs) < 2:
            return out
        img768 = cv2.resize(img, (IMG, IMG))              # 同 e2e30r.load_png（cv2 預設內插）
        Pc, ser_c = self.c4.probs(segs, W, H)
        Pb, _ = self.b2.probs(segs, W, H, img768)
        r1 = lambda b: [round(v, 1) for v in b]           # noqa: E731（30R 存檔的框：小數 1 位；重疊判斷用它）
        for i, j, p in decode(_cands(Pc), _cands(Pb), ser_c.tolist()):
            out["pairs"].append({"i": i, "j": j, "p": round(float(p), 6), "key": re.sub(r"[\s:：]+$", "", segs[i]["text"]).strip(),
                                 "value": segs[j]["text"].strip(), "key_box": r1(segs[i]["box"]), "value_box": r1(segs[j]["box"])})
        return out


def _predictor() -> Optional[Predictor]:
    with _LOCK:
        if _STATE["pred"] is None and _STATE["err"] is None:
            d = model_dir()
            try:
                _STATE["pred"] = Predictor(d)
            except Exception as e:                        # noqa: BLE001  載入失敗 → 這個程序不再試（退回梯度提升樹）
                _STATE["err"] = f"{type(e).__name__}: {e}"
                log.warning("kv_neural 載入失敗：%s", _STATE["err"])
        return _STATE["pred"]


# ------------------------------------------------------------------ worker（沒有 torch 的程序）
class Client:
    """kv_neural_worker.py 的用戶端（同 decider_client 的模式：第一次用到才啟動，背景、不開視窗）。"""
    def __init__(self):
        self.port = int(os.environ.get("KV_NEURAL_PORT", "8003"))
        self.url = os.environ.get("KV_NEURAL_URL", "").rstrip("/") or f"http://127.0.0.1:{self.port}"
        self.proc: Optional[subprocess.Popen] = None

    def _get(self, path, timeout=5):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def _post(self, path, body, timeout=600):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def ensure(self, wait_s=300):
        try:
            if self._get("/health").get("state") == "ready":
                return
        except Exception:                                 # noqa: BLE001
            if self.proc is None and not os.environ.get("KV_NEURAL_URL"):
                from vlm_client import worker_python
                flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                self.proc = subprocess.Popen([worker_python(), str(HERE / "kv_neural_worker.py"), str(self.port)], cwd=str(HERE),
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
        t0 = time.time()
        while time.time() - t0 < wait_s:
            try:
                h = self._get("/health")
                if h.get("state") == "ready":
                    return
                if h.get("state") == "error":
                    raise RuntimeError(h.get("error"))
            except (OSError, ValueError):
                pass
            time.sleep(1.0)
        raise TimeoutError("kv_neural_worker 沒有在時限內就緒")

    def page(self, lines, W, H, img) -> Dict[str, Any]:
        import cv2
        self.ensure()
        img768 = np.ascontiguousarray(cv2.resize(img, (IMG, IMG)), dtype=np.uint8)
        body = {"lines": [{"box": ln["box"], "text": ln["text"]} for ln in lines if ln.get("box") and ln.get("text")],
                "width": W, "height": H, "image768": base64.b64encode(img768.tobytes()).decode("ascii")}
        return self._post("/predict", body)

    def unload(self):
        try:
            self._post("/shutdown", {}, timeout=5)
        except Exception:                                 # noqa: BLE001
            pass
        if self.proc is not None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
            else:
                self.proc.kill()
            self.proc = None


# ------------------------------------------------------------------ 對外的介面
def page_pairs(lines, W, H, img) -> Optional[Dict[str, Any]]:
    """一頁的 D4 配對（還沒和規則合併）。不能用（關閉、沒有模型、載入失敗）→ None（schema 就沿用梯度提升樹）。"""
    if not enabled():
        return None
    if use_worker():
        with _LOCK:
            _STATE["client"] = _STATE["client"] or Client()
        return _STATE["client"].page(lines, W, H, img)
    p = _predictor()
    return p.page(lines, W, H, img) if p is not None else None


def _ov(a, b) -> float:
    """交集 / 較小的面積（kv_learned._ov）。"""
    if not a or not b:
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1.0, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


def fill(kv_out: List[Dict[str, Any]], kn: Dict[str, Any]) -> List[Dict[str, Any]]:
    """rules+D4：規則的配對（how ≠ learned）全部保留；梯度提升樹的配對拿掉；D4 的配對只在 key 段不和規則（有值）的 key 重疊、
    值段不和規則的 key / 值重疊（≥ 0.5）時才補（score30r.model_pairs）。規則「有 key、沒有值」的那一筆被 D4 補到值 → 拿掉空的那筆（不重複列）。"""
    rules = [p for p in kv_out if p.get("how") != "learned"]
    have = [p for p in rules if p.get("value") not in (None, "")]
    used_k = [p["key_box"] for p in have if p.get("key_box")]
    used_v = [p["value_box"] for p in have if p.get("value_box")]
    taken = lambda b, used: any(_ov(b, x) >= 0.5 for x in used)   # noqa: E731
    add = []
    for d in kn.get("pairs") or []:
        if taken(d["key_box"], used_k) or taken(d["value_box"], used_v) or taken(d["value_box"], used_k):
            continue
        add.append({"key": d["key"], "value": d["value"], "slot": "other", "how": "neural", "score": round(float(d["p"]), 3),
                    "key_box": [int(v) for v in d["key_box"]], "value_box": [int(v) for v in d["value_box"]]})
    if add:
        kb = [p["key_box"] for p in add]
        rules = [p for p in rules if p.get("value") not in (None, "") or not p.get("key_box") or not any(_ov(p["key_box"], b) >= 0.5 for b in kb)]
    return rules + add


def release():
    """放掉模型（runner.release_engine：載入決策模型 / OCRia-1 之前）。"""
    with _LOCK:
        if _STATE["client"] is not None:
            _STATE["client"].unload()
            _STATE["client"] = None
        if _STATE["pred"] is not None:
            _STATE["pred"] = None
            try:
                import gc
                import torch
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:                             # noqa: BLE001
                pass
