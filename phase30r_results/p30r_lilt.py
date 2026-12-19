"""Phase 30R：依 Phase 30 指南 §6.1–6.5 重寫的 LiLT ＋ 關係頭（方法 A：雙仿射；方法 C：GeoLayoutLM 的 CRP ＋ RFE）——共用的資料、模型、損失、解碼。
原本的 re30.py 不在本機；這裡的每一個設定都照指南的文字（段落表示、視窗、損失、解碼、超參數），GeoLayoutLM 的關係頭照它的原始碼
（AlibabaResearch/AdvancedLiterateMachinery，commit fb6187eb，Apache-2.0：bros/modeling_bros_convnext.py 的 MyBilinear、MultiPairsGeometricHead；
bros/transformer_local.py 直接 import）。"""
import json
import math
import os
import random
import sys
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

R = Path(os.environ.get("P30R_ROOT", "D:/p30r"))
GEO_SRC = R / "src" / "GeoLayoutLM"
SER_LABELS = ["other", "header", "question", "answer"]
LAB = {k: i for i, k in enumerate(SER_LABELS)}
MAX_SEG_TOK = 96
WIN = 512


# ------------------------------------------------------------------------- 資料
def reading_order(segs: List[Dict[str, Any]]) -> List[int]:
    """y 中心相差半個行高以內算同一行，行內依 x 排（指南 §6.1）。回傳排序後的索引。"""
    if not segs:
        return []
    hs = [max(1.0, s["box"][3] - s["box"][1]) for s in segs]
    h = median(hs)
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


def norm_box(b, W, H):
    x0, y0, x1, y1 = b
    f = lambda v, s: int(max(0, min(1000, round(1000 * v / max(1, s)))))   # noqa: E731
    return [f(x0, W), f(y0, H), f(x1, W), f(y1, H)]


def load_xfund(path: Path, to_trad=None) -> List[Dict[str, Any]]:
    """XFUND json → [{"id", "segs": [{"text", "box"(0–1000), "label"}] 依閱讀順序, "links": [(q, a)]（question → answer）, "W", "H"}]。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    docs = []
    for d in data["documents"]:
        W, H = d["img"]["width"], d["img"]["height"]
        ents = [e for e in d["document"] if (e.get("text") or "").strip()]
        raw = [{"text": to_trad(e["text"]) if to_trad else e["text"], "box": norm_box(e["box"], W, H), "label": e.get("label", "other"),
                "eid": e["id"]} for e in ents]
        order = reading_order(raw)
        segs = [raw[i] for i in order]
        pos = {s["eid"]: k for k, s in enumerate(segs)}
        lab = {s["eid"]: s["label"] for s in segs}
        links = set()
        for e in ents:
            for a, b in e.get("linking") or []:
                if a in pos and b in pos and lab[a] == "question" and lab[b] == "answer":
                    links.add((pos[a], pos[b]))
        docs.append({"id": d["id"], "segs": segs, "links": sorted(links), "W": W, "H": H, "img": d["img"]["fname"]})
    return docs


def dev_split(n: int = 149, k: int = 20, seed: int = 20261218):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return idx[k:], idx[:k]          # train, dev


# ------------------------------------------------------------------------- 編碼
def tokenize_doc(tok, doc) -> List[List[int]]:
    """每段的 token id（不含特殊 token，最多 96 個）。"""
    out = []
    for s in doc["segs"]:
        ids = tok(s["text"], add_special_tokens=False)["input_ids"][:MAX_SEG_TOK]
        out.append(ids if ids else [tok.unk_token_id])
    return out


def windows(seg_tok: List[List[int]], budget: int = WIN - 2) -> List[Tuple[int, int]]:
    """切成 ≤ 512 token 的視窗（切點在段落邊界），相鄰視窗約重疊一半。回傳 [(起, 迄)) 段落範圍。"""
    n = len(seg_tok)
    lens = [len(t) for t in seg_tok]
    out, start = [], 0
    while start < n:
        tot, end = 0, start
        while end < n and tot + lens[end] <= budget:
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


def build_inputs(tok, doc, seg_tok, segs_idx: List[int], device):
    """一份文件（或其中的一組段落）→ 視窗批次：input_ids、bbox、attention_mask、每個 token 屬於哪一段（−1 = 特殊 / pad）。"""
    sub = [seg_tok[i] for i in segs_idx]
    wins = windows(sub)
    ids_l, box_l, owner_l = [], [], []
    for a, b in wins:
        ids, box, own = [tok.cls_token_id], [[0, 0, 0, 0]], [-1]
        for k in range(a, b):
            t = sub[k]
            ids += t
            box += [doc["segs"][segs_idx[k]]["box"]] * len(t)
            own += [k] * len(t)
        ids.append(tok.sep_token_id); box.append([1000, 1000, 1000, 1000]); own.append(-1)
        ids_l.append(ids); box_l.append(box); owner_l.append(own)
    L = max(len(x) for x in ids_l)
    pad = tok.pad_token_id
    ids = torch.tensor([x + [pad] * (L - len(x)) for x in ids_l], device=device)
    box = torch.tensor([x + [[0, 0, 0, 0]] * (L - len(x)) for x in box_l], device=device)
    att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids_l], device=device)
    own = torch.tensor([x + [-1] * (L - len(x)) for x in owner_l], device=device)
    return ids, box, att, own


def crop(doc, seg_tok, nmax: int, tok_budget: int, rng: random.Random) -> List[int]:
    """訓練用的隨機裁切（指南 §3.3 的妥協）：≤ nmax 段、≤ tok_budget token 的連續段落；整份放得下就整份。"""
    n = len(doc["segs"])
    lens = [len(t) for t in seg_tok]
    if n <= nmax and sum(lens) <= tok_budget:
        return list(range(n))
    start = rng.randrange(n)
    out, tot = [], 0
    k = start
    while k < n and len(out) < nmax and tot + lens[k] <= tok_budget:
        out.append(k); tot += lens[k]; k += 1
    k = start - 1
    while k >= 0 and len(out) < nmax and tot + lens[k] <= tok_budget:
        out.insert(0, k); tot += lens[k]; k -= 1
    return out or [start]


# ------------------------------------------------------------------------- 模型
class MyBilinear(nn.Module):
    """GeoLayoutLM bros/modeling_bros_convnext.py 的 MyBilinear（原樣）。"""
    def __init__(self, in1, in2, out, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out, in1, in2))
        self.bias = nn.Parameter(torch.zeros(out)) if bias else None
        torch.nn.init.xavier_normal_(self.weight, 0.1)

    def forward(self, x1, x2):
        y = torch.einsum("bim,omn->bino", x1, self.weight)
        y = torch.einsum("bino,bjn->bijo", y, x2)
        if self.bias is not None:
            y = y + self.bias.contiguous().view(1, 1, 1, -1)
        return y


def _geo_decoder():
    if str(GEO_SRC / "bros") not in sys.path:
        sys.path.insert(0, str(GEO_SRC / "bros"))
    import transformer_local as tl                         # GeoLayoutLM 原始碼（純 torch）
    return tl.TransformerDecoderLayer, tl.TransformerDecoder


class MultiPairsGeometricHead(nn.Module):
    """GeoLayoutLM 的 RFE（原樣；hidden_size 改 768）。"""
    def __init__(self, hidden):
        super().__init__()
        DecLayer, Dec = _geo_decoder()
        self.rel_layer = nn.Linear(hidden * 2, hidden)
        self.trenc = nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden, 2, hidden), 1)
        self.trdec = Dec(DecLayer(hidden, 2, hidden, self_attn=False), 1)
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
    """方法 C：CRP（雙線性）＋ RFE；回傳兩個 logit 矩陣（指南 §6.3）。"""
    def __init__(self, d=768):
        super().__init__()
        self.crp = MyBilinear(d, d, 1)
        self.rfe = MultiPairsGeometricHead(d)

    def forward(self, h):                                # h: [N, d]
        s0 = self.crp(h[None], h[None]).squeeze(-1)      # [1, N, N]
        s1 = self.rfe(h[None], s0, torch.ones(1, h.size(0), device=h.device))
        return [s0[0], s1[0]]


class BiaffineHead(nn.Module):
    """方法 A：LayoutXLM 式雙仿射（指南 §6.2；r = 384）。"""
    def __init__(self, d=768, r=384, p=0.1):
        super().__init__()
        ffn = lambda: nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(p), nn.Linear(d, r), nn.ReLU(), nn.Dropout(p))   # noqa: E731
        self.ffn_head, self.ffn_tail = ffn(), ffn()
        self.U = nn.Parameter(torch.empty(r, r))
        nn.init.xavier_normal_(self.U)
        self.w_h = nn.Linear(r, 1, bias=False)
        self.w_t = nn.Linear(r, 1, bias=True)

    def forward(self, h):
        u, v = self.ffn_head(h), self.ffn_tail(h)
        s = u @ self.U @ v.T + self.w_h(u) + self.w_t(v).T
        return [s]


class REModel(nn.Module):
    def __init__(self, lilt_dir, head="geo"):
        super().__init__()
        from transformers import LiltModel
        self.lilt = LiltModel.from_pretrained(str(lilt_dir), add_pooling_layer=False)
        self.lilt.embeddings.word_embeddings.weight.requires_grad = False       # 192 M 參數凍結（指南 §6.1）
        d = self.lilt.config.hidden_size
        self.ser = nn.Linear(d, len(SER_LABELS))
        self.head_kind = head
        self.head = GeoHead(d) if head == "geo" else BiaffineHead(d)

    def seg_reps(self, ids, box, att, own, n_seg):
        """各視窗的 token → 段落平均；同一段在多個視窗時再取平均（指南 §6.1）。"""
        H = self.lilt(input_ids=ids, bbox=box, attention_mask=att).last_hidden_state       # [W, L, d]
        d = H.size(-1)
        flat_h = H.reshape(-1, d)
        flat_o = own.reshape(-1)
        win = torch.arange(own.size(0), device=own.device).unsqueeze(1).expand_as(own).reshape(-1)
        keep = flat_o >= 0
        # 先在每個視窗內平均，再跨視窗平均
        key = win[keep] * n_seg + flat_o[keep]
        sums = torch.zeros(own.size(0) * n_seg, d, device=H.device, dtype=H.dtype).index_add_(0, key, flat_h[keep])
        cnt = torch.zeros(own.size(0) * n_seg, device=H.device, dtype=H.dtype).index_add_(0, key, torch.ones_like(key, dtype=H.dtype))
        per_win = sums / cnt.clamp(min=1).unsqueeze(1)
        present = (cnt > 0).view(own.size(0), n_seg).to(H.dtype)                  # [W, N]
        per_win = per_win.view(own.size(0), n_seg, d)
        h = (per_win * present.unsqueeze(-1)).sum(0) / present.sum(0).clamp(min=1).unsqueeze(-1)
        return h                                                                   # [N, d]

    def forward(self, ids, box, att, own, n_seg):
        h = self.seg_reps(ids, box, att, own, n_seg).float()
        return self.ser(h), self.head(h)


# ------------------------------------------------------------------------- 損失與解碼
def link_loss(S, Y):
    """GeoLayoutLM 的連結損失（指南 §6.4）：全部配對的 BCE ＋ 正例的 BCE ＋ 同一個 key 的多個 value 機率一致（變異數）。遮罩 = 所有 i ≠ j。"""
    n = S.size(0)
    M = 1 - torch.eye(n, device=S.device)
    bce = F.binary_cross_entropy_with_logits(S, Y, reduction="none")
    l_all = (bce * M).sum() / (M.sum() + 1e-7)
    P = Y * M
    l_pos = (bce * P).sum() / (P.sum() + 1e-7)
    p = torch.sigmoid(S)
    mu = (p * P).sum(1, keepdim=True) / (P.sum(1, keepdim=True) + 1e-7)
    var = (((p - mu) * P) ** 2).sum(1) / (P.sum(1) + 1e-7)
    vm = (P.sum(1) > 1).float()
    l_var = (var * vm).sum() / (vm.sum() + 1e-7)
    return l_all + l_pos + l_var


def decode(prob, tau=0.5, allow=None):
    """每個 value j 取 i* = argmax_{i≠j} p_ij（allow 遮罩之後），p ≥ τ 才輸出。回傳 [(i, j, p)]。"""
    P = prob.clone()
    P.fill_diagonal_(0)
    if allow is not None:
        P = P * allow
    best_p, best_i = P.max(0)                                                    # 每一欄（value）的最佳 key
    return [(int(i), int(j), float(pv)) for j, (i, pv) in enumerate(zip(best_i.tolist(), best_p.tolist())) if pv >= tau]


def prf(pred, gold):
    tp = len(set(pred) & set(gold))
    p = tp / max(1, len(pred))
    r = tp / max(1, len(gold))
    return tp, len(pred), len(gold), p, r, (2 * p * r / (p + r) if p + r else 0.0)


def load_tok(lilt_dir):
    """LiLT（infoxlm）的 tokenizer：tokenizer_config 指向 LayoutXLMTokenizer（要給字串清單）→ 直接用 tokenizer.json（XLM-R 的 sentencepiece）。"""
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast(tokenizer_file=str(Path(lilt_dir) / "tokenizer.json"), bos_token="<s>", eos_token="</s>", sep_token="</s>",
                                   cls_token="<s>", pad_token="<pad>", unk_token="<unk>", mask_token="<mask>")
