"""Phase 30R 方法 B：GeoLayoutLM 原版的相容層、載入與資料轉換（依 Phase 30 指南 §6.6 重寫；GeoLayoutLM 原始碼一行都不改）。
原始碼：AlibabaResearch/AdvancedLiterateMachinery 的 DocumentUnderstanding/GeoLayoutLM，commit fb6187eb（Apache-2.0），放在 D:/p30r/src/GeoLayoutLM。
段落與 A / C 相同（p30r_lilt.load_xfund：同一個閱讀順序、同一組段落索引），集成 D 才能逐對平均機率。"""
import copy
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from p30r_lilt import R, GEO_SRC, LAB, load_xfund

BERT = R / "models" / "bert-base-uncased"
GEO_W = R / "models" / "geolayoutlm"
CFG_JSON = GEO_SRC / "configs" / "GeoLayoutLM" / "GeoLayoutLM_large_model_config.json"
CLASSES = ["O", "HEADER", "QUESTION", "ANSWER"]          # preprocess/funsd_el/preprocess.py 寫進 class_names.txt 的順序
BIO = ["O"] + [f"{p}-{c}" for c in CLASSES[1:] for p in ("B", "I")]
XF2CLS = {"other": "O", "header": "HEADER", "question": "QUESTION", "answer": "ANSWER"}
BIO2SER = [LAB["other"], LAB["header"], LAB["header"], LAB["question"], LAB["question"], LAB["answer"], LAB["answer"]]
MAX_LEN = 512                                             # finetune_funsd.yaml 的 max_seq_length
MAX_BLK = 150                                             # finetune_funsd.yaml 的 max_block_num
IMG = 768                                                 # img_h / img_w

# transformers 5 從 PretrainedConfig 拿掉、BROS 程式還在讀的 v4 預設屬性（指南 §6.6 第 4 點）
_V4_CFG = dict(is_decoder=False, add_cross_attention=False, chunk_size_feed_forward=0, output_attentions=False,
               output_hidden_states=False, return_dict=True, pruned_heads={}, torchscript=False, use_cache=True,
               gradient_checkpointing=False, is_encoder_decoder=False)


# ------------------------------------------------------------------ transformers 5 相容層（§6.6 的 1–7 點）
def _find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
    """transformers v4 的原版（v5 已移除）。"""
    mask = torch.ones(n_heads, head_size)
    heads = set(heads) - already_pruned_heads
    for head in heads:
        head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
        mask[head] = 0
    mask = mask.view(-1).contiguous().eq(1)
    index = torch.arange(len(mask))[mask].long()
    return heads, index


def _get_extended_attention_mask(self, attention_mask, input_shape, device=None):
    """transformers 4.10（GeoLayoutLM 開發時的版本）的編碼器版本：[b, L] → [b, 1, 1, L]，遮掉的位置 −10000。"""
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
    if encoder_attention_mask.dim() == 3:
        ext = encoder_attention_mask[:, None, :, :]
    else:
        ext = encoder_attention_mask[:, None, None, :]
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


def install_shims():
    """補 transformers 5 的不相容，然後自己組一個 bros 模組（不走 bros/__init__.py 的 _LazyModule）。回傳該模組。"""
    if getattr(sys.modules.get("bros"), "_p30r", False):
        return sys.modules["bros"]
    import transformers.modeling_utils as mu
    import transformers.pytorch_utils as pu
    for name in ("apply_chunking_to_forward", "prune_linear_layer"):
        if not hasattr(mu, name):
            setattr(mu, name, getattr(pu, name))
    if not hasattr(mu, "find_pruneable_heads_and_indices"):
        mu.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices
    src = str(GEO_SRC / "bros")
    if src not in sys.path:
        sys.path.insert(0, src)
    import configuration_bros as cb                     # noqa: E402（GeoLayoutLM 原始碼）
    import modeling_bros as mb
    orig_init = cb.BrosConfig.__init__

    def cfg_init(self, *a, **k):
        orig_init(self, *a, **k)
        for kk, vv in _V4_CFG.items():
            if not hasattr(self, kk) or getattr(self, kk) is None:
                setattr(self, kk, copy.deepcopy(vv))
    cb.BrosConfig.__init__ = cfg_init
    P = mb.BrosPreTrainedModel
    P.init_weights = lambda self: self.apply(self._init_weights)   # v5 的 init_weights 要先 post_init（§6.6 第 5 點）
    P.get_extended_attention_mask = _get_extended_attention_mask
    P.invert_attention_mask = _invert_attention_mask
    P.get_head_mask = _get_head_mask
    import modeling_bros_convnext as mbc
    import tokenization_bros as tb

    class BrosTokenizerLocal(tb.BrosTokenizer):
        """geolayoutlm_vie.py 寫死 from_pretrained("bert-base-uncased") → 改讀本機資料夾。"""
        @classmethod
        def from_pretrained(cls, name, *a, **k):
            return super().from_pretrained(str(BERT) if name == "bert-base-uncased" else name, *a, **k)

    bros = types.ModuleType("bros")
    bros.BrosConfig = cb.BrosConfig
    bros.BrosTokenizer = BrosTokenizerLocal
    bros.GeoLayoutLMModel = mbc.GeoLayoutLMModel
    bros.PairGeometricHead = mbc.PairGeometricHead
    bros.MultiPairsGeometricHead = mbc.MultiPairsGeometricHead
    bros._p30r = True
    sys.modules["bros"] = bros
    return bros


def _vie_class():
    bros = install_shims()
    spec = importlib.util.spec_from_file_location("p30r_geolayoutlm_vie", GEO_SRC / "model" / "geolayoutlm_vie.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.GeoLayoutLMVIEModel, bros


def safe_load(path):
    """先用 weights_only=True（下載來的檔案，不執行任意 pickle）。"""
    return torch.load(path, map_location="cpu", weights_only=True)


def build(init: str):
    """init = "pretrain"：B1 的起點（原版 _init_weight 從 large 預訓練載入骨幹與兩個幾何關係頭，略過 pair_direct_cls）；
    "funsd"：B0，官方 FUNSD RE 權重（照 evaluate.py 的 load_model_weight：去掉 "net."、只留模型有的 key、strict 載入）；
    "none"：不載入（之後自己 load_state_dict）。回傳 (net, info)。"""
    Vie, _ = _vie_class()
    cfg = SimpleNamespace(
        model=SimpleNamespace(backbone="alibaba-damo/geolayoutlm-large-uncased", config_json=str(CFG_JSON),
                              model_ckpt=str(GEO_W / "geolayoutlm_large_pretrain.pt"), head="vie", use_inner_id=True,
                              max_prob_as_father=True, max_prob_as_father_upperbound=False, n_classes=len(BIO)),
        pretrained_model_file=None if init == "pretrain" else "external")
    if init == "pretrain":
        # 原版 _init_weight 用 torch.load(model_path)（torch 2.6+ 預設 weights_only=True）
        pass
    net = Vie(cfg)
    info = {"init": init}
    if init == "funsd":
        sd = safe_load(GEO_W / "epoch.182-f1_linking.0.8923.pt")
        if "state_dict" in sd:
            sd = sd["state_dict"]
        valid = set(net.state_dict().keys())
        new, invalid = {}, []
        for k, v in sd.items():
            nk = k[len("net."):] if k.startswith("net.") else k
            (new.__setitem__(nk, v) if nk in valid else invalid.append(nk))
        res = net.load_state_dict(new, strict=True)
        info.update(missing=len(res.missing_keys), unexpected=len(res.unexpected_keys), invalid=invalid)
    return net, info


def freeze_b1(net, train_layers: int = 6, freeze_visual: bool = True):
    """B1：凍結影像模組、文字 embedding 與底下 24 − train_layers 層（指南 §6.6）。回傳 (可訓練, 全部) 參數數。"""
    g = net.geolayoutlm_model
    n_layers = len(g.text_encoder.encoder.layer)
    frozen = [g.text_encoder.embeddings] + list(g.text_encoder.encoder.layer[: n_layers - train_layers])
    if freeze_visual:
        frozen.append(g.visual_encoder)
    for m in frozen:
        for p in m.parameters():
            p.requires_grad_(False)
    tr = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return tr, sum(p.numel() for p in net.parameters())


# ------------------------------------------------------------------ 資料轉換（§6.6：XFUND 的實體當 block，實體裡的 words 當 word）
def load_tok():
    """bert-base-uncased（do_lower_case）。注意：transformers 5 的 BertTokenizerFast(vocab_file=...) 會忽略詞表（只剩 5 個 token、全部變 [UNK]），
    一定要用 from_pretrained(資料夾)。"""
    from transformers import BertTokenizerFast
    tok = BertTokenizerFast.from_pretrained(str(BERT), do_lower_case=True)
    assert len(tok) == 30522 and tok.unk_token_id == 100, (len(tok), tok.unk_token_id)
    return tok


def word_tokens(tok, text: str) -> List[int]:
    ids = tok.convert_tokens_to_ids(tok.tokenize(text))
    return ids if ids else [tok.unk_token_id]            # 原版：沒有 token 的 word 補 [UNK]


def load_geo_docs(path: Path, to_trad, tok) -> List[Dict[str, Any]]:
    """load_xfund 的段落（同閱讀順序、同索引）＋ 每段的 words（token, 4 點框 / W,H）與 block 框（0–1000，原版是無條件捨去）。"""
    docs = load_xfund(path, to_trad)
    raw = {d["id"]: d for d in json.loads(Path(path).read_text(encoding="utf-8"))["documents"]}
    for d in docs:
        W, H = d["W"], d["H"]
        ents = {e["id"]: e for e in raw[d["id"]]["document"]}
        for s in d["segs"]:
            e = ents[s["eid"]]
            ws = e.get("words") or [{"text": e["text"], "box": e["box"]}]
            s["words"] = [(word_tokens(tok, to_trad(w["text"]) if to_trad else w["text"]), box8(w["box"], W, H)) for w in ws]
            s["gbox"] = blk_box(e["box"], W, H)
        d["img_path"] = str(R / "data" / "XFUND" / "zh_img" / d["img"])
    return docs


def box8(b, W, H) -> List[float]:
    x0, y0, x1, y1 = [float(v) for v in b]
    cx = lambda v: max(0.0, min(v, W)) / W                # noqa: E731（原版：先夾到影像範圍，再除以寬 / 高）
    cy = lambda v: max(0.0, min(v, H)) / H                # noqa: E731
    return [cx(x0), cy(y0), cx(x1), cy(y0), cx(x1), cy(y1), cx(x0), cy(y1)]


def blk_box(b, W, H) -> List[int]:
    x0, y0, x1, y1 = [float(v) for v in b]
    return [int(max(0, min(x0, W)) / W * 1000), int(max(0, min(y0, H)) / H * 1000),
            int(max(0, min(x1, W)) / W * 1000), int(max(0, min(y1, H)) / H * 1000)]


def seg_len(s) -> int:
    return sum(len(t) for t, _ in s["words"])


def windows_geo(lens: List[int], budget: int = MAX_LEN - 2, max_blk: int = MAX_BLK) -> List[Tuple[int, int]]:
    """≤ 510 token、≤ 150 block 的視窗，切點在 block 邊界，相鄰視窗約重疊一半（同 p30r_lilt.windows，多一個 block 上限）。"""
    n = len(lens)
    out, start = [], 0
    while start < n:
        tot, end = 0, start
        while end < n and tot + lens[end] <= budget and end - start < max_blk:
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


def load_image(path: str):
    import cv2
    im = cv2.imread(path, 1)                              # 原版：cv2 BGR，resize 768 × 768，float32 CHW（模型內部再 /255 與 ImageNet 正規化）
    if im is None:
        raise FileNotFoundError(path)
    return torch.from_numpy(cv2.resize(im, (IMG, IMG)).astype("float32").transpose(2, 0, 1).copy())


def make_batch(doc, a: int, b: int, image, tok, device, links=None):
    """block a..b-1 的一個視窗 → 原版 _getitem_geo 的批次欄位（batch = 1，不補 pad）。
    links: [(key_pos, value_pos)]（文件層級索引）→ el_labels_blk[to=value][from=key] = 1。"""
    segs = doc["segs"]
    toks, bb4, bblk, rank, inner, bio, first = [], [], [], [], [], [], []
    for li, k in enumerate(range(a, b), start=1):
        s = segs[k]
        first.append(len(toks) + 1)                       # 1 起算（0 是 [CLS]）
        n0 = len(toks)
        for t, b8 in s["words"]:
            t = t[: MAX_LEN - 2]
            toks += t
            bb4 += [b8] * len(t)
        span = len(toks) - n0
        bblk += [s["gbox"]] * span
        rank += [li] * span
        inner += ([1] + [2] * (span - 2) + [3]) if span > 1 else [1]
        c = XF2CLS.get(s.get("label", "other"), "O")
        bio += [0] * span if c == "O" else [BIO.index("B-" + c)] + [BIO.index("I-" + c)] * (span - 1)
    if len(toks) > MAX_LEN - 2:
        raise ValueError(f"window too long: {len(toks)}")
    nb = b - a
    T = lambda x, dt: torch.tensor(x, dtype=dt, device=device).unsqueeze(0)   # noqa: E731
    batch = {
        "image": image.to(device).unsqueeze(0),
        "input_ids": T([tok.cls_token_id] + toks + [tok.sep_token_id], torch.long),
        "bbox_4p_normalized": T([[0.0] * 8] + bb4 + [[1.0] * 8], torch.float32),
        "attention_mask": T([1] * (len(toks) + 2), torch.long),
        "first_token_idxes": T(first, torch.long),
        "block_mask": T([1] * nb, torch.long),
        "bbox": T([[0, 0, 0, 0]] + bblk + [[1000, 1000, 1000, 1000]], torch.long),
        "line_rank_id": T([0] + rank + [0], torch.long),
        "line_rank_inner_id": T([1] + inner + [1], torch.long),
        "bio_labels": T([-100] + bio + [0], torch.long),  # 原版：[CLS] 與 pad 是 −100，[SEP] 留 0（O）
    }
    el = torch.zeros(nb, nb)
    for i, j in links or []:
        if a <= i < b and a <= j < b:
            el[j - a, i - a] = 1.0
    batch["el_labels_blk"] = el.to(device).unsqueeze(0)
    batch["el_label_blk_mask"] = torch.ones(1, nb, nb, device=device)   # 原版：所有 block 配對（含 i = j）
    return batch


@torch.no_grad()
def doc_probs(net, doc, tok, device, image=None, bf16=False):
    """一份文件 → (P[key, value]：各視窗取最大值；沒有同時出現在任何視窗的配對 = 0, SER 4 類機率：block 第一個 token 的 BIO 機率合併、各視窗平均)。"""
    n = len(doc["segs"])
    image = load_image(doc["img_path"]) if image is None else image
    P = torch.zeros(n, n)
    ser = torch.zeros(n, 4)
    cnt = torch.zeros(n)
    m = torch.tensor(BIO2SER)
    for a, b in windows_geo([seg_len(s) for s in doc["segs"]]):
        batch = make_batch(doc, a, b, image, tok, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
            out, _ = net(batch)
        lk = torch.sigmoid(out["logits4linking_list"][-1][0].float()).T.cpu()       # [to, from] → [key, value]
        P[a:b, a:b] = torch.maximum(P[a:b, a:b], lk)
        pb = torch.softmax(out["logits4labeling"][0].float(), -1).cpu()[batch["first_token_idxes"][0].cpu()]   # [nb, 7]
        p4 = torch.zeros(b - a, 4).index_add_(1, m, pb)
        ser[a:b] += p4
        cnt[a:b] += 1
    return P, ser / cnt.clamp(min=1).unsqueeze(1)
