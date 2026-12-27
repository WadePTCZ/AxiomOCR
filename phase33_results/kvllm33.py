"""Phase 33（193）：語言模型當「編碼器」的 key → value 配對模型（不生成文字：輸出一定是 OCR 行裡的字元區間）。
輸入：一頁的 OCR 文字行（閱讀順序）→ token；每一行前面加一個分隔 token（換一列 = 換行、同一列的下一段 = tab），帶著這一行的版面嵌入。
版面嵌入 = 框座標的傅立葉特徵 → MLP → 單位向量 × 文字嵌入的長度 × 有上限的係數。
  （第一版 A1 沒有正規化：一輪後版面向量的長度 12.7、文字嵌入只有 1.08，文字內容被蓋掉，角色學不起來。）
骨幹：Qwen3-VL 的文字模型，自注意力拿掉因果遮罩（每個 token 看得到整頁）＋ LoRA；骨幹權重凍結。
影像（可選，視覺塔凍結）：--vis roi = 在每個 token 自己的位置取樣視覺特徵、加到文字嵌入（序列不變長）；--vis tok = 把影像 token 接在前面。
四個頭（聯合訓練，作法參考 PEneo：行內切分 ＋ 多行合併 ＋ 連結一起學）：
  切分 cut    ：行裡的每個 token 是不是新的一段的開頭（同一行有 key ＋ 值、好幾個欄位時切開）
  角色 role   ：other / header / key / value；欄位 field：gt32.FIELDS（多工，只有有標的資料集）
  合併 prev   ：每一段的「同一個實體的前一段」是哪一段，或沒有（多行的 key / 值）
  連結 link   ：每一個值段的 key 是哪一段，或沒有（softmax：一個值只有一個 key；XFUND 100%、FUNSD 88.5% 如此）
損失 = cut（BCE）＋ role（CE）＋ 0.3 · field（CE）＋ prev（CE）＋ link（−log Σ_{i ∈ 正確 key 的各段} p(i | j)）；沒有標的監督遮掉。
解碼：cut → 段；role 取段內平均；prev 串成實體（同角色）；連結分數 = p_key(i 組) · p_value(j 組) · 平均_j Σ_i p(i | j)；每個值組取最大的 key 組，≥ 門檻才輸出。
python -I kvllm33.py train --model D:/p33/models/Qwen3-VL-4B-Instruct --out D:/p33/runs/L1 [--epochs 5] …
python -I kvllm33.py predict --ckpt D:/p33/runs/L1 --split val --pred D:/p33/pred/L1_val.json"""
import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
for p in (PROJ / "phase32_results", PROJ / "webapp", HERE):
    sys.path.insert(0, str(p))
sys.stdout.reconfigure(encoding="utf-8")
DEV = torch.device("cuda" if torch.cuda.is_available() else "xpu" if os.environ.get("KV_XPU") and torch.xpu.is_available() else "cpu")      # KV_XPU=1：Intel 內建顯示晶片（另外的環境 D:/p33/venv_xpu）
DT = torch.bfloat16 if DEV.type != "cpu" else torch.float32          # CPU 對 bf16 只有模擬，很慢（只有測試會在 CPU 上訓練）
KEY, VAL = 2, 3
NF = 29
NO_GROUP = ("wildreceipt", "sroie", "fatura", "cord")      # 這些資料集一行 = 一個實體，沒有標「多行是同一個」→ 不算合併的損失


# ------------------------------------------------------------------ 文字 → token（切點對齊）
_CJK = r"\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af"
_BR = r"()（）\[\]［］【】「」『』"
_CH = re.compile(rf"\s*(?:[:：]+|[{_BR}]|[._·…‥\-—–_]{{2,}}|[{_CJK}]+|[^\s:：{_CJK}{_BR}]+)")


def chunks(t):
    """行文字 → [(起, 迄)]：在冒號、括號、連續的點 / 底線、中日韓 ↔ 其他文字的交界切開（切點才會落在 token 邊界）；前導空白歸後面那塊。"""
    out = []
    for m in _CH.finditer(t):
        a, b = m.span()
        s = t[a:b]
        k = re.search(r"[._·…‥\-—–_]{2,}", s)
        if k and k.start() > 0 and s.strip():              # 「Name....John」
            q = a
            for z in re.finditer(r"[._·…‥\-—–_]{2,}", s):
                if a + z.start() > q:
                    out.append((q, a + z.start()))
                out.append((a + z.start(), a + z.end())); q = a + z.end()
            if q < b:
                out.append((q, b))
        else:
            out.append((a, b))
    return out


def cw(c):
    return 2.0 if unicodedata.east_asian_width(c) in "WF" else 1.0


def xs_of(text, box):
    """每個字元邊界的 x 座標（全形 2、半形 1 的寬度比例）。"""
    w = [cw(c) for c in text]
    tot = sum(w) or 1.0
    x0, x1 = box[0], box[2]
    out, a = [x0], 0.0
    for v in w:
        a += v
        out.append(x0 + (x1 - x0) * a / tot)
    return out


AUX = ("kvp10k", "synth_tw", "pool")                       # 外加的訓練資料：開頭一定有來源標記
PUB = ("form", "sibr", "cord", "vat", "wildreceipt", "sroie", "fatura")    # style = 1：公開資料集也加（各有各的標註習慣）；沒有標記 = 我們自己的標註規則（驗收、部署用）
SPECIAL = (("object_ref_start", "object_ref_end", "box_start", "box_end", "quad_start", "quad_end", "vision_start", "vision_end", "fim_prefix", "fim_middle"),
           tuple(f"reserved_special_token_{k}" for k in range(2, 12)))      # Qwen3 / EuroBERT 詞表裡現成的特殊 token


def style_id(tok, ds, style=0):
    ds = "form" if ds.startswith(("xfund", "funsd")) else ds
    if not (ds in AUX or style and ds in PUB):
        return []
    k = (AUX + PUB).index(ds)
    if getattr(tok, "styles", None):                       # LiLT 的詞表沒有現成的特殊 token
        return [tok.styles[k]]
    for names in SPECIAL:
        i = tok.convert_tokens_to_ids(f"<|{names[k]}|>")
        if i is not None and i != tok.unk_token_id:
            return [i]
    raise ValueError("沒有可用的特殊 token")


def encode_page(tok, r, max_tok=3000, max_line_tok=160, style=0):
    """→ {"ids", "tl"（token 屬於哪一行）, "ta","tb"（行內字元起迄）, "box"（正規化 0–1）, "first"（行首）,
         "fids","fbox","sep"（給骨幹的完整序列：開頭 ＋ 每行前面的分隔 token ＋ 文字）, "keep"（文字 token 在完整序列的位置）}"""
    ids, tl, ta, tb, box, first = [], [], [], [], [], []
    W, H = max(1, r["W"]), max(1, r["H"])
    nl, tab = getattr(tok, "seps", None) or (tok.convert_tokens_to_ids(t) for t in ("\u010a", "\u0109"))
    skip = getattr(tok, "skip", None)                      # LiLT（SentencePiece）：中文前面單獨的「▁」不要
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("<|im_start|>")
    fids = [bos] + style_id(tok, r["ds"], style)
    fbox, sep, keep, last = [[0.0, 0.0, 0.0, 0.0]] * len(fids), [True] * len(fids), [], None
    for li, l in enumerate(r["lines"]):
        t = l["text"]
        cs = chunks(t)
        if not cs:
            continue
        enc = tok([t[a:b] for a, b in cs], add_special_tokens=False, return_offsets_mapping=True)
        xs = xs_of(t, l["box"])
        n0 = len(ids)
        b = l["box"]
        same = last is not None and min(last[3], b[3]) - max(last[1], b[1]) > 0.5 * min(last[3] - last[1], b[3] - b[1]) and b[0] > last[0]
        fids.append(tab if same else nl); fbox.append([b[0] / W, b[1] / H, b[2] / W, b[3] / H]); sep.append(True); last = b
        for (a, b), ii, off in zip(cs, enc["input_ids"], enc["offset_mapping"]):
            for q, (u, v) in zip(ii, off):
                if q == skip and len(ii) > 1:
                    continue
                u, v = a + u, a + v
                while u < v - 1 and t[u].isspace():
                    u += 1
                if len(ids) - n0 >= max_line_tok:
                    break
                ids.append(q); tl.append(li); ta.append(u); tb.append(v); first.append(len(ids) - 1 == n0)
                box.append([xs[u] / W, l["box"][1] / H, xs[v] / W, l["box"][3] / H])
                keep.append(len(fids)); fids.append(q); fbox.append(box[-1]); sep.append(False)
        if len(ids) >= max_tok:
            break
    return {"ids": ids, "tl": tl, "ta": ta, "tb": tb, "box": box, "first": first, "fids": fids, "fbox": fbox, "sep": sep, "keep": keep}


def label_page(r, e, rng=None, psplit=0.0):
    """字元區間的標籤 → token / 段的標籤。psplit：訓練時隨機把實體多切一刀的機率（每個 token）→ 教 prev 把切太碎的段接回來。"""
    n = len(e["ids"])
    by = defaultdict(list)
    for si, s in enumerate(r["spans"]):
        by[s[0]].append((s[1], s[2], si))
    own = [-1] * n
    for t in range(n):
        best, bo = -1, 0
        for a, b, si in by.get(e["tl"][t], ()):
            o = min(b, e["tb"][t]) - max(a, e["ta"][t])
            if o > bo:
                best, bo = si, o
        own[t] = best
    # 標籤與值中間的冒號、空白不在任何一段裡（我們自己的標註方式）→ 算前一段的，在行首的算後一段；不補的話「標籤：值」這個切點完全沒有監督
    gap = [own[t] < 0 and not r["lines"][e["tl"][t]]["text"][e["ta"][t]:e["tb"][t]].strip(" \t\u3000:：") for t in range(n)]
    for t in range(1, n):
        if gap[t] and not e["first"][t]:
            own[t] = own[t - 1]
    for t in range(n - 2, -1, -1):
        if gap[t] and own[t] < 0 and not e["first"][t + 1]:
            own[t] = own[t + 1]
    cut = [-100] * n
    for t in range(1, n):
        if e["first"][t] or own[t] < 0 or own[t - 1] < 0 or own[t] == own[t - 1] and r["spans"][own[t]][3] == -100:      # 不監督的文字裡面，也不說「這裡不切」
            continue
        cut[t] = int(own[t] != own[t - 1])
    # 段 = 同一個 span 的連續 token（照順序重新編號）
    segs, seg_of, last = [], [-1] * n, None
    for t in range(n):
        if own[t] < 0:
            last = None
            continue
        if last is None or own[t] != own[t - 1] or e["first"][t] or (psplit and rng.random() < psplit):
            segs.append(own[t]); last = own[t]
        seg_of[t] = len(segs) - 1
    ent = [r["spans"][s][5] for s in segs]
    role = [r["spans"][s][3] for s in segs]
    fld = [r["spans"][s][4] for s in segs]
    N = len(segs)
    prev = [-100] * N
    if not r["ds"].startswith(NO_GROUP):
        lastof = {}
        for j in range(N):
            if role[j] >= 0 and ent[j] >= 0:               # 編號 < 0 = 沒有標註的文字（KVP10k 的 other）：不知道怎麼分組
                prev[j] = lastof.get(ent[j], N)            # N = 沒有（第一段）
            lastof[ent[j]] = j
    keys = defaultdict(set)
    for k, v in r["links"]:
        keys[v].add(k)
    pos = defaultdict(list)
    for j in range(N):
        pos[ent[j]].append(j)
    nolink = set(r.get("nolink", ()))
    link = [None] * N                                      # None = 不算損失；[] = 沒有 key；[i…] = 正確 key 的各段
    if r["has"]["link"]:
        for j in range(N):
            if role[j] == VAL and ent[j] not in nolink:
                link[j] = sorted(i for k in keys.get(ent[j], ()) for i in pos.get(k, ()))
    has_role = r["has"]["role"] or r["ds"] == "wildreceipt"
    return {"seg_of": seg_of, "cut": cut, "role": role if has_role else [-100] * N,
            "field": fld, "prev": prev, "link": link, "N": N}


# ------------------------------------------------------------------ 模型
class LoRA(nn.Module):
    def __init__(self, base, r, alpha, drop):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.s, self.drop = alpha / r, nn.Dropout(drop)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.drop(x), self.A), self.B) * self.s


def fourier(x, k=8):
    f = (2.0 ** torch.arange(k, device=x.device, dtype=torch.float32)) * math.pi
    y = x.float().unsqueeze(-1) * f
    return torch.cat([x.float().unsqueeze(-1), y.sin(), y.cos()], -1).flatten(-2)


def box_feats(b):
    x0, y0, x1, y1 = b.unbind(-1)
    return torch.stack([x0, y0, x1, y1, (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 4, (y1 - y0) * 16], -1)


class SpanLayer(nn.Module):
    """段落之間的自注意力（帶幾何偏置）。"""

    def __init__(self, d, nh=8, ng=12):
        super().__init__()
        self.nh = nh
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.bias = nn.Sequential(nn.Linear(ng, 64), nn.GELU(), nn.Linear(64, nh))
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(0.1)

    def forward(self, x, g):
        n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, 3, self.nh, d // self.nh).permute(1, 2, 0, 3)
        a = F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=self.bias(g).permute(2, 0, 1)[None])[0]
        x = x + self.drop(self.o(a.transpose(0, 1).reshape(n, d)))
        return x + self.drop(self.ff(self.n2(x)))


def pair_geo(b, asp, ranks=False):
    """段落兩兩的幾何特徵 [N, N, 12]（i → j）；b = 0–1 座標，asp = 頁高 / 頁寬。單位：頁寬與中位數字高。
    ranks：再加 4 個 —— i 是 j 的第幾近的左鄰 / 右鄰（同一列）、上鄰 / 下鄰（同一欄）→ 1 / (1 + 名次)，不是鄰居 = 0。"""
    x0, y0, x1, y1 = [t.float() for t in b.unbind(-1)]
    y0, y1 = y0 * asp, y1 * asp
    h = (y1 - y0).clamp(min=1e-4)
    u = h.median().clamp(min=1e-3)
    yc, xc = (y0 + y1) / 2, (x0 + x1) / 2
    n = b.size(0)
    d = lambda a, c: (c[None, :] - a[:, None]) / u         # noqa: E731（j − i）
    sq = lambda t: torch.sign(t) * torch.log1p(t.abs())    # noqa: E731
    yov = (torch.minimum(y1[:, None], y1[None]) - torch.maximum(y0[:, None], y0[None])) / torch.minimum(h[:, None], h[None])
    w = (x1 - x0).clamp(min=1e-4)
    xov = (torch.minimum(x1[:, None], x1[None]) - torch.maximum(x0[:, None], x0[None])) / torch.minimum(w[:, None], w[None])
    o = torch.arange(n, device=b.device, dtype=torch.float32)
    od = o[None] - o[:, None]
    f = [sq(d(x1, x0)), sq(d(x0, x0)), sq(d(xc, xc)), sq(d(x1, x1)), sq(d(yc, yc)), sq(d(y1, y0)),
         yov.clamp(-2, 1), xov.clamp(-2, 1), sq(od), (od > 0).float(), (od == 1).float(),
         torch.log(h[None] / h[:, None]).clamp(-2, 2)]
    if ranks:
        eye = torch.eye(n, dtype=torch.bool, device=b.device)
        row, col = (yov > 0.4) & ~eye, (xov > 0.1) & (yov < 0.4) & ~eye
        dx, dy = xc[None] - xc[:, None], yc[None] - yc[:, None]
        for ok, dist in ((row & (dx > 0), dx), (row & (dx <= 0), -dx), (col & (dy > 0), dy), (col & (dy <= 0), -dy)):
            rk = torch.where(ok, dist, torch.full_like(dist, 1e9)).argsort(0).argsort(0).float()
            f.append(ok.float() / (1 + rk))
    return torch.stack(f, -1)


class Pointer(nn.Module):
    """每個 j 選一個 i（或「沒有」）：雙仿射 ＋ 幾何 MLP。"""

    def __init__(self, d, k=384, ng=12):
        super().__init__()
        self.dep = nn.Sequential(nn.Linear(d, k), nn.GELU(), nn.Dropout(0.1))
        self.head = nn.Sequential(nn.Linear(d, k), nn.GELU(), nn.Dropout(0.1))
        self.U = nn.Parameter(torch.randn(k, k) * 0.02 / math.sqrt(k))
        self.hb = nn.Linear(k, 1)
        self.geo = nn.Sequential(nn.Linear(ng, 96), nn.GELU(), nn.Linear(96, 48))
        self.gd = nn.Linear(k, 48)                         # 幾何的重要性依 j 的內容而定（例：電話號碼多半在右邊、表格的格子在下面）
        self.g1 = nn.Linear(48, 1)
        self.null = nn.Linear(k, 1)

    def forward(self, x, g):
        dj, hi = self.dep(x), self.head(x)
        s = dj @ self.U @ hi.T + self.hb(hi).T              # [j, i]
        e = self.geo(g).transpose(0, 1)                     # [j, i, 48]
        s = s + self.g1(e).squeeze(-1) + torch.einsum("jik,jk->ji", e, self.gd(dj)) / math.sqrt(48)
        s = s.masked_fill(torch.eye(x.size(0), dtype=torch.bool, device=x.device), -1e4)
        return torch.cat([s, self.null(dj)], 1)            # 最後一欄 = 沒有


QWEN = "D:/p33/models/Qwen3-VL-4B-Instruct"


def is_enc(path):
    return "bert" in Path(path).name.lower()


class Rope3(nn.Module):
    """EuroBERT 的旋轉位置：三個軸（順序、高、寬）交錯分到各個頻率（與 Qwen3-VL 相同的排法）；三個軸相同時 = 原本的一維位置。"""

    def __init__(self, inv):
        super().__init__()
        self.register_buffer("inv", inv.clone(), persistent=False)

    def forward(self, x, pos):
        f = pos[..., None].float() * self.inv.to(x.device).float()                               # [3, B, L, F]
        o = f[0].clone()
        n = self.inv.numel() // 16 * 5                                                              # Qwen3-VL：64 個頻率裡高、寬各 20 個
        o[..., 1:3 * n:3], o[..., 2:3 * n:3] = f[1][..., 1:3 * n:3], f[2][..., 2:3 * n:3]
        e = torch.cat([o, o], -1)
        return e.cos().to(x.dtype), e.sin().to(x.dtype)


class KVLLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        from transformers import AutoConfig, Qwen3VLModel
        self.cfg = cfg
        d = cfg["d"]
        if cfg.get("heads_only"):                          # 集成的第二步：只要段落層級的頭（骨幹的 token 特徵已經算好存著）
            self._heads(d)
            return
        base = Qwen3VLModel.from_pretrained(QWEN if is_enc(cfg["model"]) else cfg["model"], dtype=DT, attn_implementation="sdpa") if not is_enc(cfg["model"]) or cfg["img"] else None
        self.visual = base.visual.requires_grad_(False) if cfg["img"] else None
        if is_enc(cfg["model"]):                           # 本來就雙向的多語編碼器（EuroBERT）；影像仍用 Qwen3-VL 的視覺塔
            from transformers import AutoModel
            lm = AutoModel.from_pretrained(cfg["model"], dtype=DT, attn_implementation="sdpa")
            lm.rotary_emb = Rope3(lm.rotary_emb.inv_freq)
        else:
            lm = base.language_model
        del base
        self.lm = lm
        n_keep = cfg["layers"] or len(lm.layers)
        lm.layers = lm.layers[:n_keep]
        for p in lm.parameters():
            p.requires_grad_(False)
        for l in lm.layers:
            l.self_attn.is_causal = False                  # 雙向：每個 token 看得到整頁
            for m, names in ((l.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")), (l.mlp, ("gate_proj", "up_proj", "down_proj"))):
                for nm in names:
                    setattr(m, nm, LoRA(getattr(m, nm), cfg["r"], cfg["alpha"], cfg["drop"]))
        D = lm.config.hidden_size
        self.lay = nn.Sequential(nn.Linear(8 * 17, 512), nn.GELU(), nn.Linear(512, D))
        self.en = float(lm.embed_tokens.weight[1000:20000].float().norm(dim=1).median())      # 文字嵌入的長度
        self.gate = nn.Parameter(torch.tensor([0.4, 1.0, 0.4]))                                # 版面（文字 token）、版面（分隔 token）、影像
        if cfg["img"] and cfg.get("vis") == "roi":
            vc = self.visual.config
            dims = [vc.out_hidden_size] * (1 + len(vc.deepstack_visual_indexes)) + [vc.hidden_size]
            self.vn = nn.ModuleList([nn.LayerNorm(k) for k in dims])
            self.vl = nn.ModuleList([nn.Linear(k, 512) for k in dims])
            self.vo, self.vz = nn.Linear(512, D), nn.Linear(512, d)
            nn.init.zeros_(self.vz.weight); nn.init.zeros_(self.vz.bias)
        self.taps = sorted({n_keep, max(1, round(n_keep * 0.85)), max(1, round(n_keep * 0.7)), max(1, round(n_keep * 0.5))})
        self.mix = nn.Parameter(torch.zeros(len(self.taps)))
        self.tn = nn.ModuleList([nn.LayerNorm(D) for _ in self.taps])
        self.proj = nn.Sequential(nn.Linear(D, d), nn.GELU(), nn.Dropout(0.1))
        self._heads(d)
        self.ck = False
        self.extra = (cfg["img"] // 32) ** 2 * 3 // 4 if cfg["img"] and cfg.get("vis") == "tok" else 0      # 一頁大約多幾個影像 token（分批用）

    def _heads(self, d):
        cfg = self.cfg
        self.cut = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, 1))
        self.role, self.field = nn.Linear(d, 4), nn.Linear(d, NF)
        self.sgeo = nn.Sequential(nn.Linear(8 * 17, 256), nn.GELU(), nn.Linear(256, d))
        ng = 12 + 4 * bool(cfg.get("ranks")) + 4 * bool(cfg.get("rules"))
        if cfg.get("rules"):                               # 影像裡的格線（rules33）：每一段離最近的線多近；兩段之間隔幾條線放在 g
            self.sru = nn.Linear(5, d)
            nn.init.zeros_(self.sru.weight); nn.init.zeros_(self.sru.bias)
        self.sl = nn.ModuleList([SpanLayer(d, ng=ng) for _ in range(cfg["span_layers"])])
        self.sn = nn.LayerNorm(d)
        self.prev, self.link = Pointer(d, ng=ng), Pointer(d, ng=ng)
        self.role2 = nn.Linear(d, 4)

    def head_params(self):
        return [p for n, p in self.named_parameters() if p.requires_grad and ".A" not in n and ".B" not in n]

    def lora_params(self):
        return [p for n, p in self.named_parameters() if p.requires_grad and (n.endswith(".A") or n.endswith(".B"))]

    def roi(self, vis, box):
        """每個 token 的視覺特徵：在它的框裡（中線上 3 個點）對每一層的特徵圖取樣 → [T, 512]"""
        x0, y0, x1, y1 = box.unbind(-1)
        px = torch.stack([x0 + (x1 - x0) * k for k in (1 / 6, 0.5, 5 / 6)], -1)
        g = torch.stack([px, ((y0 + y1) / 2)[:, None].expand_as(px)], -1) * 2 - 1
        out = 0
        for m, n, l in zip(vis["maps"], self.vn, self.vl):
            f = F.grid_sample(m[None].float(), g[None], mode="bilinear", padding_mode="border", align_corners=False)[0]      # [C, T, 3]
            out = out + l(n(f.mean(-1).T))
        return F.gelu(out)

    def tokens(self, items):
        """items = [{"ids","box","sep","keep","asp","vis"}…] → 每份文件的文字 token 特徵 [T, d]。
        一次打包好幾份（補齊到最長）：每份文件只有幾百個 token，一份一份跑的話時間都花在 Python 上。"""
        lm, cfg = self.lm, self.cfg
        unit = lambda v: v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)      # noqa: E731
        g = self.gate.clamp(-1.0, 1.0)
        xs, ps, nvs, dss, late = [], [], [], [], []
        for it in items:
            ids, box, vis = it["ids"], it["box"], it["vis"]
            T, dev = ids.numel(), ids.device
            x = lm.embed_tokens(ids).float()
            w = torch.where(it["sep"], g[1], 0.5 * g[0])[:, None]
            x = x + w * self.en * unit(self.lay(fourier(box_feats(box))))
            lt = None
            if vis is not None and cfg["vis"] == "roi":
                vf = self.roi(vis, box)
                x = x + 0.5 * g[2] * self.en * unit(self.vo(vf))
                lt = self.vz(vf)
            late.append(lt)
            q = torch.arange(T, device=dev).float()
            pt = q.expand(3, -1)                           # 一維：三個軸都是閱讀順序（原本的文字位置）
            u = (cfg["img"] or 1280) / 32                  # 二維：時間軸 = 閱讀順序、高 / 寬軸 = 紙面位置（長邊 = 影像的格數）
            if cfg["pos2d"]:
                sw, sh = (u, u * it["asp"]) if it["asp"] < 1 else (u / it["asp"], u)
                pt = torch.stack([q, (box[:, 1] + box[:, 3]) / 2 * sh, torch.where(it["sep"], box[:, 0], (box[:, 0] + box[:, 2]) / 2) * sw])
            nv, ds = 0, None
            if vis is not None and cfg["vis"] == "tok":
                ve, ds, (gh, gw) = vis["ve"], vis["ds"], vis["grid"]
                hh = torch.arange(gh, device=dev).view(-1, 1).expand(gh, gw).reshape(-1)
                ww = torch.arange(gw, device=dev).view(1, -1).expand(gh, gw).reshape(-1)
                pt = pt + (torch.tensor([[1.0], [0.0], [0.0]], device=dev) if cfg["pos2d"] else max(gh, gw))
                pt = torch.cat([torch.stack([torch.zeros_like(hh), hh, ww]).float(), pt], 1)
                x = torch.cat([ve.float(), x], 0)
                nv = ve.size(0)
            ps.append(pt); nvs.append(nv); dss.append(ds); xs.append(x)
        dt = next(lm.layers[0].self_attn.q_proj.base.parameters()).dtype
        L = max(x.size(0) for x in xs)
        B, dev = len(xs), xs[0].device
        h = torch.stack([F.pad(x, (0, 0, 0, L - x.size(0))) for x in xs]).to(dt)
        pos = torch.stack([F.pad(p, (0, L - p.size(1))) for p in ps], 1)
        mask = None
        if any(x.size(0) != L for x in xs):
            mask = (torch.arange(L, device=dev)[None] < torch.tensor([x.size(0) for x in xs], device=dev)[:, None])[:, None, None, :]
        nc = cfg.get("causal", 0)                          # 前幾層保留因果遮罩（只看前文），後面的層才看整頁
        if nc:
            tri = torch.ones(L, L, dtype=torch.bool, device=dev).tril()[None, None]
            cmask = tri if mask is None else tri & mask | torch.eye(L, dtype=torch.bool, device=dev)[None, None]
        deep = None
        if any(d is not None for d in dss):
            nd = max(len(d) for d in dss if d is not None)  # 沒有影像的文件（合成資料）→ 補 0
            deep = [torch.stack([F.pad(d[k].to(h.dtype), (0, 0, 0, L - n)) if d is not None else h.new_zeros(L, h.size(2)) for d, n in zip(dss, nvs)]) for k in range(nd)]
        pe = lm.rotary_emb(h, pos)
        outs = []
        for k, layer in enumerate(lm.layers):
            mk = cmask if k < nc else mask
            if self.ck and self.training:
                h = torch.utils.checkpoint.checkpoint(layer, h, attention_mask=mk, position_embeddings=pe, use_reentrant=False)
            else:
                h = layer(h, attention_mask=mk, position_embeddings=pe)
            if deep is not None and k < len(deep):
                h = h + deep[k]
            if k + 1 in self.taps:
                outs.append(h)
        w = torch.softmax(self.mix.float(), 0)
        z = self.proj(sum(w[i] * self.tn[i](o.float()) for i, o in enumerate(outs)))
        out = []
        for i, it in enumerate(items):
            y = z[i, nvs[i]:xs[i].size(0)].float()
            if late[i] is not None:
                y = y + late[i].float()
            out.append(y[it["keep"]])
        return out

    def cut_logits(self, z):
        p = torch.cat([z[:1], z[:-1]], 0)
        return self.cut(torch.cat([z, p], -1)).squeeze(-1)

    def spans(self, z, seg_of, box, N, asp, r=None):
        """token → 段：平均池化 ＋ 幾何 → 段間注意力。回傳段特徵、段框、兩兩幾何。"""
        k = seg_of >= 0
        i = seg_of[k]
        cnt = torch.zeros(N, device=z.device).index_add_(0, i, torch.ones_like(i, dtype=torch.float32)).clamp(min=1)
        s = torch.zeros(N, z.size(1), device=z.device).index_add_(0, i, z[k].float()) / cnt[:, None]
        b = box[k].float()
        lo = torch.full((N, 2), 1e9, device=z.device).index_reduce_(0, i, b[:, :2], "amin")
        hi = torch.full((N, 2), -1e9, device=z.device).index_reduce_(0, i, b[:, 2:], "amax")
        sb = torch.cat([lo, hi], 1)
        g = pair_geo(sb, asp, self.cfg.get("ranks"))
        s = s + self.sgeo(fourier(box_feats(sb)))
        if self.cfg.get("rules"):
            import rules33
            sx, sy, tx, ty = r.get("aff", (1.0, 1.0, 0.0, 0.0))
            rp, rs = rules33.feats(rules33.load(r, z.device), sb, (r["W"], r["H"], r.get("H0", r["H"]), sx, sy, tx, ty, r.get("top", 0.0)))
            g, s = torch.cat([g, rp], -1), s + self.sru(rs)
        for l in self.sl:
            s = l(s, g)
        return self.sn(s), sb, g


# ------------------------------------------------------------------ 資料
def load(split, data, only=None):
    out = []
    for line in open(Path(data) / f"{split}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if only and r["ds"] not in only:
            continue
        if r["lines"]:
            out.append(r)
    return out


_TS = None
AUG2 = False
INL = 0.0                                                 # augment：這個比例的頁面先做 inline（cachetrain33 --inline）


def to_trad_doc(r):
    global _TS
    if _TS is None:
        from trad import to_trad
        _TS = to_trad
    return dict(r, lines=[dict(l, text=_TS(l["text"])) for l in r["lines"]])


def window(r, rng):
    """只留頁面的一段（40–90% 的高度）：框平移到新的頁面；key 被切掉的值 → 不監督連結（nolink）。"""
    ys = sorted((l["box"][1] + l["box"][3]) / 2 for l in r["lines"])
    lo, hi = ys[0], ys[-1]
    h = (hi - lo) * rng.uniform(0.4, 0.9)
    y0 = rng.uniform(lo, hi - h)
    mp = {}
    for i, l in enumerate(r["lines"]):
        if y0 <= (l["box"][1] + l["box"][3]) / 2 <= y0 + h:
            mp[i] = len(mp)
    if len(mp) < 6:
        return r
    top = max(0.0, y0 - rng.uniform(0.01, 0.1) * r["H"])
    H = min(r["H"] - top, h + (y0 - top) + rng.uniform(0.02, 0.1) * r["H"])
    sp = [[mp[s[0]]] + s[1:] for s in r["spans"] if s[0] in mp]
    on = {s[5] for s in sp}
    return dict(r, H=H, H0=r.get("H0", r["H"]), top=r.get("top", 0.0) + top, lines=[dict(l, box=[l["box"][0], max(0.0, l["box"][1] - top), l["box"][2], min(H, l["box"][3] - top)]) for i, l in enumerate(r["lines"]) if i in mp],
                spans=sp, links=[l for l in r["links"] if l[0] in on and l[1] in on], nolink=[l[1] for l in r["links"] if l[1] in on and l[0] not in on])


def reline(r, rng):
    """模擬 OCR 切行的變化：同一列相鄰的兩行黏成一行；有空白的行切成兩行（中間的實體變成兩段）。"""
    L, sp, out, osp, skip = r["lines"], defaultdict(list), [], [], set()
    for s in r["spans"]:
        sp[s[0]].append(s)
    pm, pc = rng.choice([0.0, 0.1, 0.3]), rng.choice([0.0, 0.05, 0.15])
    group = not r["ds"].startswith(NO_GROUP)
    for i, l in enumerate(L):
        if i in skip:
            continue
        t, b, ss = l["text"], l["box"], [list(s) for s in sp[i]]
        h = max(1.0, b[3] - b[1])
        j = i + 1
        if j < len(L) and rng.random() < pm:
            c = L[j]["box"]
            if min(b[3], c[3]) - max(b[1], c[1]) > 0.6 * min(h, c[3] - c[1]) and -0.3 * h < c[0] - b[2] < 2.5 * h:
                g = rng.choice(["", " ", " "])
                o = len(t) + len(g)
                ss += [[i, s[1] + o, s[2] + o] + s[3:] for s in sp[j]]
                t = t + g + L[j]["text"]; b = [min(b[0], c[0]), min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3])]
                skip.add(j)
        ks = [k for k in range(1, len(t) - 1) if t[k] == " "] if group and rng.random() < pc else []
        if ks:
            k = rng.choice(ks)
            xs = xs_of(t, b)
            for a, z, bx in ((0, k, [b[0], b[1], xs[k], b[3]]), (k + 1, len(t), [xs[k + 1], b[1], b[2], b[3]])):
                n = len(out)
                out.append({"text": t[a:z], "box": bx})
                for s in ss:
                    u, v = max(s[1], a), min(s[2], z)
                    while v > u and t[v - 1] == " ":
                        v -= 1
                    if v > u:
                        osp.append([n, u - a, v - a] + s[3:])
        else:
            n = len(out)
            out.append({"text": t, "box": b})
            osp += [[n] + s[1:] for s in ss]
    return dict(r, lines=out, spans=osp)


def inline(r, rng):
    """標籤與值之間沒有冒號、黏成一行（BONNR. 76808、NIP nnn-nn-nn-nnn）：國外單據最常漏的一種（V1）→ 把冒號拿掉；同一列分開的兩塊併成一行。
    只動「一段標籤 ＋ 一段值」的配對；每一頁隨機動 30 / 60 / 100%。"""
    L, sp, ent, p = [dict(l) for l in r["lines"]], defaultdict(list), defaultdict(list), rng.choice([0.3, 0.6, 1.0])
    for s in r["spans"]:
        s = list(s); sp[s[0]].append(s); ent[s[5]].append(s)
    drop = set()

    def put(i, a, b, g):                                   # 第 i 行 text[a:b] → g，後面的 span 跟著移
        d = len(g) - (b - a); L[i]["text"] = L[i]["text"][:a] + g + L[i]["text"][b:]
        for s in sp[i]:
            s[1], s[2] = (x if x <= a else x + d if x >= b else a for x in s[1:3])
    for k, v in r["links"]:
        if len(ent[k]) != 1 or len(ent[v]) != 1 or rng.random() > p:
            continue
        K, V = ent[k][0], ent[v][0]
        if K[0] in drop or V[0] in drop:
            continue
        if V[0] == K[0] + 1:
            a, b = L[K[0]]["box"], L[V[0]]["box"]; h = max(1.0, a[3] - a[1])
            if K[2] < len(L[K[0]]["text"].rstrip()) or V[1] > 0 or min(a[3], b[3]) - max(a[1], b[1]) < 0.6 * min(h, b[3] - b[1]) or not -0.3 * h < b[0] - a[2] < 6 * h or rng.random() < 0.4:
                continue
            i, j, o = K[0], V[0], len(L[K[0]]["text"]) + 1
            L[i] = {"text": L[i]["text"] + " " + L[j]["text"], "box": [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]}
            for s in sp[j]:
                s[0], s[1], s[2] = i, s[1] + o, s[2] + o
            sp[i] += sp.pop(j); drop.add(j)
        if K[0] == V[0] and K[2] <= V[1]:
            t = L[K[0]]["text"]; a = len(t[:K[2]].rstrip(" :：")); b = V[1]
            if a > K[1] and re.fullmatch(r"[\s:：]*", t[a:b]):
                put(K[0], a, b, "" if ord(t[a - 1]) > 0x2E80 and rng.random() < 0.6 else " ")
                K[2] = min(K[2], a); V[1] = max(V[1], a + (L[K[0]]["text"][a:a + 1] == " "))
    mp = {i: n for n, i in enumerate(i for i in range(len(L)) if i not in drop)}
    return dict(r, lines=[l for i, l in enumerate(L) if i not in drop], spans=sorted([mp[i], *s[1:]] for i, q in sp.items() for s in q if s[2] > s[1]))


def augment(r, rng):
    """訓練時的擾動：整頁平移 / 縮放、每個框抖動、少量丟行（只丟沒有配對的行）、中文 50% 轉繁體；AUG2：只留頁面的一段、模擬 OCR 切行的變化。"""
    if r["ds"] in ("xfund_zh", "vat", "wildreceipt") and rng.random() < 0.5:
        r = to_trad_doc(r)                                 # 一對一換字 → 字元位置不變
    if INL and r["ds"] in ("tw", "intl", "swap", "pl", "plr") and rng.random() < INL:
        r = inline(r, rng)
    if AUG2:
        if len(r["lines"]) >= 20 and rng.random() < 0.25:
            r = window(r, rng)
        if rng.random() < 0.4:
            r = reline(r, rng)
    W, H = r["W"], r["H"]
    sx, sy = rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15)
    tx, ty = rng.uniform(-0.05, 0.05) * W, rng.uniform(-0.05, 0.05) * H
    k = 0.0                                                # 微歪（flat33 攤平後殘留的誤差）：左右兩端的高度差 ~ N(0, 0.4 列)，30% 的頁面
    if AUG2 and r["lines"] and rng.random() < 0.3:
        hs, xs = sorted(l["box"][3] - l["box"][1] for l in r["lines"]), [x for l in r["lines"] for x in l["box"][::2]]
        k = max(-1.0, min(1.0, rng.gauss(0, 0.4))) * hs[len(hs) // 2] / max(1.0, max(xs) - min(xs))
    ls = []
    for l in r["lines"]:
        x0, y0, x1, y1 = l["box"]
        if k:
            d, w = k * ((x0 + x1) / 2 - W / 2), abs(k) * (x1 - x0) / 2; y0, y1 = y0 + d - w, y1 + d + w
        h = y1 - y0
        j = [rng.gauss(0, 0.06) * h for _ in range(4)]
        b = [x0 * sx + tx + j[0], y0 * sy + ty + j[1], x1 * sx + tx + j[2], y1 * sy + ty + j[3]]
        b = [min(max(b[0], 0), W), min(max(b[1], 0), H), min(max(b[2], 0), W), min(max(b[3], 0), H)]
        if b[2] - b[0] < 1 or b[3] - b[1] < 1:
            b = l["box"]
        ls.append(dict(l, box=b))
    r = dict(r, lines=ls, aff=(sx, sy, tx, ty))
    if rng.random() < 0.3:                                 # 丟掉幾行沒有連結的行（OCR 漏讀）
        linked = {x for l in r["links"] for x in l}
        busy = {s[0] for s in r["spans"] if s[5] in linked}
        drop = {i for i in range(len(ls)) if i not in busy and rng.random() < 0.1}
        if drop and len(drop) < len(ls):
            mp = {}
            for i in range(len(ls)):
                if i not in drop:
                    mp[i] = len(mp)
            r = dict(r, lines=[l for i, l in enumerate(ls) if i not in drop],
                     spans=[[mp[s[0]]] + s[1:] for s in r["spans"] if s[0] in mp])
    return r


# ------------------------------------------------------------------ 影像（可選）
class Vision:
    """頁面影像 → 凍結的視覺塔的特徵。影像跟著 augment 做同樣的平移 / 縮放 / 只留一段，框才對得上。"""

    def __init__(self, visual, long_side, mode):
        self.v, self.L, self.mode = visual, long_side, mode

    def page(self, r):
        import cv2
        import numpy as np
        from imgcache33 import make, name
        f = name(r)
        if not f.exists():
            x = make(r)
            assert f.exists(), x
        im = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        W, H, H0 = r["W"], r["H"], r.get("H0", r["H"])
        s = self.L / max(W, H)
        gw, gh = max(2, round(W * s / 32)), max(2, round(H * s / 32))
        ow, oh = gw * 32, gh * 32
        fh = max(1, round(oh * H0 / H))                    # 整頁在輸出尺度下的高
        im = cv2.resize(im, (ow, fh), interpolation=cv2.INTER_AREA if ow < im.shape[1] else cv2.INTER_CUBIC)
        if "aff" in r or r.get("top"):
            sx, sy, tx, ty = r.get("aff", (1.0, 1.0, 0.0, 0.0))
            ux, uy = ow / W, oh / H
            M = np.float32([[sx, 0, tx * ux], [0, sy, (ty - r.get("top", 0.0) * sy) * uy]])
            im = cv2.warpAffine(im, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB), gh, gw

    @torch.no_grad()
    def __call__(self, r):
        im, gh, gw = self.page(r)
        x = torch.from_numpy(im).to(DEV).permute(2, 0, 1).float() / 127.5 - 1.0                      # = 官方影像處理器的正規化（平均 0.5、標準差 0.5）
        p = x.view(3, gh, 2, 16, gw, 2, 16).permute(1, 4, 2, 5, 0, 3, 6)                              # [gh, gw, 2, 2, C, 16, 16]
        p = p.unsqueeze(5).expand(-1, -1, -1, -1, -1, 2, -1, -1).reshape(gh * gw * 4, -1)             # 時間軸複製 2 份
        with torch.autocast(DEV.type, dtype=DT, enabled=DEV.type != "cpu"):
            o = self.v(p.to(DT), grid_thw=torch.tensor([[1, 2 * gh, 2 * gw]], device=DEV))
        if self.mode == "tok":
            return {"ve": o.pooler_output, "ds": o.deepstack_features, "grid": (gh, gw)}
        maps = [t.view(gh, gw, -1).permute(2, 0, 1) for t in (o.pooler_output, *o.deepstack_features)]
        maps.append(o.last_hidden_state.view(gh, gw, 2, 2, -1).permute(4, 0, 2, 1, 3).reshape(-1, 2 * gh, 2 * gw))
        return {"maps": maps}


# ------------------------------------------------------------------ 損失
def item(m, vision, r, e, drop=False):
    """一頁 → 骨幹的輸入；drop = 這次不給影像（訓練時的 modality dropout）"""
    t = lambda k, dt: torch.tensor(e[k], device=DEV, dtype=dt)     # noqa: E731
    return {"ids": t("fids", torch.long), "box": t("fbox", torch.float32), "sep": t("sep", torch.bool), "keep": t("keep", torch.long),
            "asp": float(r["H"]) / max(1.0, float(r["W"])), "vis": vision(r) if vision is not None and r.get("image") and not drop else None}


def losses(m, r, e, lab, z, acc=None):
    """acc：給一個 dict → 順便記每個頭的（答對, 總數），畫訓練曲線用；cut 幾乎都是 0 → 記（2TP, 2TP＋FP＋FN），相除 = F1"""
    def hit(n, ok):
        if acc is not None:
            acc[n] = (int(ok.sum()), int(ok.numel()))
    box = torch.tensor(e["box"], device=DEV, dtype=torch.float32)
    out = {}
    cut = torch.tensor(lab["cut"], device=DEV)
    k = cut >= 0
    if k.any():
        cl = m.cut_logits(z)[k]
        y = cut[k].float()
        out["cut"] = F.binary_cross_entropy_with_logits(cl, y, pos_weight=torch.tensor(3.0, device=DEV))
        if acc is not None:
            p, t = cl > 0, y > 0; acc["cut"] = (2 * int((p & t).sum()), int(p.sum()) + int(t.sum()))
    N = lab["N"]
    if N < 1:
        return out
    seg = torch.tensor(lab["seg_of"], device=DEV)
    s, sb, g = m.spans(z, seg, box, N, r["H"] / max(1, r["W"]), r)
    role = torch.tensor(lab["role"], device=DEV)
    if (role >= 0).any():
        # 角色：token 層級（段內平均前）與段層級各一份
        tr = torch.where(seg >= 0, role[seg.clamp(min=0)], torch.full_like(seg, -100))
        r2 = m.role2(s); out["role"] = F.cross_entropy(r2, role, ignore_index=-100) + 0.5 * F.cross_entropy(m.role(z), tr, ignore_index=-100)
        hit("role", (r2.argmax(-1) == role)[role >= 0])
    fld = torch.tensor(lab["field"], device=DEV)
    if (fld >= 0).any():
        f_ = m.field(s); out["field"] = 0.3 * F.cross_entropy(f_, fld, ignore_index=-100); hit("field", (f_.argmax(-1) == fld)[fld >= 0])
    prev = torch.tensor(lab["prev"], device=DEV)
    if (prev >= 0).any():
        p_ = m.prev(s, g); out["prev"] = F.cross_entropy(p_, prev, ignore_index=-100); hit("prev", (p_.argmax(-1) == prev)[prev >= 0])
    js = [j for j in range(N) if lab["link"][j] is not None]
    if js:
        lp = torch.log_softmax(m.link(s, g)[js], 1)
        M = torch.zeros(len(js), N + 1, device=DEV)
        for q, j in enumerate(js):
            if lab["link"][j]:
                M[q, lab["link"][j]] = 1.0
            else:
                M[q, N] = 1.0
        out["link"] = -(torch.logsumexp(lp.masked_fill(M == 0, -1e9), 1)).mean(); hit("link", M.gather(1, lp.argmax(1, keepdim=True)) > 0)
    return out


# ------------------------------------------------------------------ 推論
@torch.no_grad()
def infer(m, r, e, z, cut_thr=0.5, pc=None):
    """→ {"segs": [(行, 起, 迄)], "role": [N, 4], "field": [N, 29], "prev": [N, N + 1], "link": [N, N + 1]}（機率，CPU）；pc = 外面給的切分機率（集成）"""
    box = torch.tensor(e["box"], device=DEV, dtype=torch.float32)
    pc = torch.sigmoid(m.cut_logits(z)).tolist() if pc is None else pc
    seg, segs = [], []
    for t in range(len(e["ids"])):
        if e["first"][t] or pc[t] >= cut_thr:
            segs.append([e["tl"][t], e["ta"][t], e["tb"][t]])
        else:
            segs[-1][2] = e["tb"][t]
        seg.append(len(segs) - 1)
    N = len(segs)
    s, sb, g = m.spans(z, torch.tensor(seg, device=DEV), box, N, r["H"] / max(1, r["W"]), r)
    ro = torch.softmax(m.role2(s), -1)
    return {"segs": segs, "role": ro.cpu(), "field": torch.softmax(m.field(s), -1).cpu(),
            "prev": torch.softmax(m.prev(s, g), 1).cpu(), "link": torch.softmax(m.link(s, g), 1).cpu()}


def decode(r, o, tau=0.5):
    """機率 → 配對清單（metric33 的格式）。"""
    segs, N = o["segs"], len(o["segs"])
    ro = o["role"]
    lab = ro.argmax(1).tolist()
    # 多行合併：同角色、prev 的最大值不是「沒有」
    par = list(range(N))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    pv = o["prev"].argmax(1).tolist()
    taken = set()
    for j in sorted(range(N), key=lambda j: -float(o["prev"][j].max())):
        i = pv[j]
        if i < N and i != j and lab[i] == lab[j] and lab[j] in (KEY, VAL) and i not in taken:
            a, b = find(i), find(j)
            if a != b:
                par[b] = a; taken.add(i)
    grp = defaultdict(list)
    for j in range(N):
        if lab[j] in (KEY, VAL):
            grp[find(j)].append(j)
    keys = {g: v for g, v in grp.items() if lab[v[0]] == KEY}
    vals = {g: v for g, v in grp.items() if lab[v[0]] == VAL}
    out = []
    L = o["link"]

    def ent(v):
        v = sorted(v)
        tx, bx = [], []
        for i in v:
            li, a, b = segs[i]
            ln = r["lines"][li]
            tx.append(ln["text"][a:b].strip())
            xs = xs_of(ln["text"], ln["box"])
            bx.append([xs[a], ln["box"][1], xs[b], ln["box"][3]])
        cjk = sum(1 for c in "".join(tx) if unicodedata.east_asian_width(c) in "WF") > 0.3 * len("".join(tx))
        return ("" if cjk else " ").join(tx), bx
    for v in vals.values():
        best, bs = None, -1.0
        pv_ = float(ro[v, VAL].mean())
        for kg, k in keys.items():
            s = float(L[v][:, k].sum(1).mean())
            if s > bs:
                best, bs = kg, s
        if best is None:
            continue
        p = bs
        if p >= tau:
            k = keys[best]
            kt, kb = ent(k)
            vt, vb = ent(v)
            if r["ds"] in ("tw", "intl"):                  # 我們的規則：值不含前面的冒號（「： 98」自成一行時）
                vt = re.sub(r"^[\s:：]+", "", vt)
            out.append({"key": re.sub(r"[\s:：]+$", "", kt).strip(), "value": vt, "kb": kb, "vb": vb, "page": r["page"],
                        "p": round(p, 4), "pr": round(pv_ * float(ro[k, KEY].mean()), 4)})
    return out


def batches(encs, budget, bmax):
    """依長度分桶：每批 ≤ bmax 份、補齊後 ≤ budget 個 token。encs = [(長度, 索引)]。"""
    out, cur = [], []
    for n, i in sorted(encs):
        if cur and (len(cur) >= bmax or (len(cur) + 1) * n > budget):
            out.append(cur); cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


@torch.no_grad()
def predict(m, tok, recs, vision=None, tau=0.5, keep=None):
    m.eval()
    encs = [encode_page(tok, r, style=m.cfg.get("style", 0)) for r in recs]
    res = {}
    ex = m.extra
    for bt in batches([(len(e["fids"]) + ex, i) for i, e in enumerate(encs) if e["ids"]], 12000, 16):
        with torch.autocast(DEV.type, dtype=DT, enabled=DEV.type != "cpu"):
            zs = m.tokens([item(m, vision, recs[i], encs[i]) for i in bt])
        for i, z in zip(bt, zs):
            res[i] = infer(m, recs[i], encs[i], z)
    out, raw = defaultdict(list), {}
    for i, r in enumerate(recs):
        if i not in res:
            continue
        if keep is not None:
            raw[f"{r['ds']}|{r['id']}"] = {k: (v.half() if torch.is_tensor(v) else v) for k, v in res[i].items()}
        out[f"{r['ds']}|{r['doc']}"] += decode(r, res[i], tau)
    if keep is not None:
        torch.save(raw, keep)
    m.train()
    return dict(out)


def evaluate(m, tok, recs, vision, tag, split="val", data="D:/p33/aligned"):
    f = Path("D:/p33/pred") / f"{tag}_{split}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    pr = predict(m, tok, [r for r in recs if r["ds"] not in ("sroie", "fatura")], vision, keep=f.with_suffix(".raw.pt"))
    f.write_text(json.dumps(pr, ensure_ascii=False), encoding="utf-8")
    us = ours(pr, recs) if split == "val" else {}
    if all(r["ds"] in ("tw", "intl") for r in recs):       # 微調時只驗證我們自己的集合
        return {}, us
    o = Path("D:/p33/pred") / f"{tag}_{split}.score.json"
    subprocess.run([sys.executable, "-I", str(HERE / "eval33.py"), "--split", split, "--data", data, "--pred", f"{tag}={f}", "--out", str(o)],
                   check=True, stdout=subprocess.DEVNULL)
    s = json.loads(o.read_text(encoding="utf-8"))["summary"][tag]
    return {d: {k: v[2] for k, v in x.items()} for d, x in s.items()}, us


def ours(pr, recs):
    """照我們自己規則標註的驗證集（國內第三批、國外）：端到端嚴格 召回 / 精確 / F1、讀得到時的配對正確率（accept33，與驗收同一套算法）。"""
    from accept33 import doc, score
    G = {"tw": ("b3_", HERE.parent / "phase23_results/unseen/commons3/gt.json"), "intl": ("", Path("D:/p33/tw/intl_val.gt.json"))}
    out = {}
    for ds, (pre, f) in G.items():
        L = defaultdict(list)
        for r in recs:
            if r["ds"] == ds:
                L[r["doc"]] += r["lines"]
        if not L:
            continue
        t = [0] * 5
        for did, x in json.loads(f.read_text(encoding="utf-8"))["docs"].items():
            if pre + did in L:
                t = [u + v for u, v in zip(t, score(doc(x["pairs"], L[pre + did]), pr.get(f"{ds}|{pre}{did}", []))[:5])]
        R, P = t[0] / max(1, t[2]), t[0] / max(1, t[1])
        out[ds] = {"R": round(100 * R, 1), "P": round(100 * P, 1), "F1": round(200 * R * P / max(1e-9, R + P), 1), "pair": round(100 * t[4] / max(1, t[3]), 1), "n": t[2]}
    return out


FULL = ("xfund_zh", "xfund_ja", "xfund_es", "xfund_fr", "xfund_it", "xfund_de", "xfund_pt", "funsd", "cord", "sibr", "tw")   # 選模型：完整標註的 11 組，內容 F1 的平均


# ------------------------------------------------------------------ 訓練
def sample_epoch(tr, rng, a):
    by, caps = defaultdict(list), {k: int(v) for k, v in (x.split("=") for x in a.caps.split(",") if x)}
    for r in tr:
        by[r["ds"]].append(r)
    ep = []
    for ds, rs in by.items():
        if ds in caps or ds.startswith(("xfund", "funsd")) and "form" in caps:      # --caps 指定的（form = 8 個表單資料集各自的上限）優先
            ep += rng.sample(rs, min(caps[ds] if ds in caps else caps["form"], len(rs)))
            continue
        cap = {"fatura": a.fatura, "cord": a.cord, "wildreceipt": a.wild, "sroie": a.sroie}.get(ds)
        if cap is not None:
            ep += rng.sample(rs, min(cap, len(rs)))
        elif ds == "vat":
            ep += rs * 3
        elif ds in ("tw", "intl"):                         # 照我們自己的規則標註的
            ep += rs * a.tw_rep
        elif ds.startswith(("xfund", "funsd", "sibr")):
            ep += rs * a.form_rep
        else:                                              # 外加的資料（合成、其他公開資料集）
            ep += rng.sample(rs, min(caps.get(ds, a.extra), len(rs)))
    rng.shuffle(ep)
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict"])
    ap.add_argument("--model", default="D:/p33/models/Qwen3-VL-4B-Instruct")
    ap.add_argument("--out", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--data", default="D:/p33/aligned")
    ap.add_argument("--extra_data", default="", help="外加的訓練檔（jsonl，逗號分開）")
    ap.add_argument("--val_extra", default="D:/p33/extra/sibr/aligned/val.jsonl,D:/p33/tw/b3.jsonl", help="外加的驗證檔")
    ap.add_argument("--split", default="val")
    ap.add_argument("--pred", default="")
    ap.add_argument("--raw", default="", help="存機率（集成用）")
    ap.add_argument("--epochs", type=float, default=5)
    ap.add_argument("--bs", type=int, default=4, help="每步幾份文件")
    ap.add_argument("--budget", type=int, default=6000, help="一批補齊後最多幾個 token")
    ap.add_argument("--nock", type=int, default=0, help="一批的 token ≤ 這個數字時不用 gradient checkpointing（較快、較吃記憶體）")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_head", type=float, default=5e-4)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--span_layers", type=int, default=2)
    ap.add_argument("--layers", type=int, default=0, help="只用骨幹的前幾層（0 = 全部）")
    ap.add_argument("--img", type=int, default=0, help="影像長邊像素（0 = 不用影像）")
    ap.add_argument("--vis", default="roi", choices=["roi", "tok"], help="影像怎麼給：roi = 每個 token 取樣自己位置的視覺特徵；tok = 影像 token 接在前面")
    ap.add_argument("--vdrop", type=float, default=0.15, help="訓練時不給影像的比例")
    ap.add_argument("--pos2d", type=int, default=1, help="1 = 旋轉位置的高 / 寬軸用紙面位置；0 = 三個軸都用閱讀順序")
    ap.add_argument("--causal", type=int, default=0, help="前幾層保留因果遮罩")
    ap.add_argument("--ranks", type=int, default=0, help="1 = 幾何特徵加「第幾近的左 / 右 / 上 / 下鄰」")
    ap.add_argument("--rules", type=int, default=0, help="1 = 影像裡的格線特徵（rules33）")
    ap.add_argument("--style", type=int, default=0, help="1 = 公開資料集開頭加來源標記（沒有標記 = 我們的標註規則）")
    ap.add_argument("--only", default="", help="只用這些資料集訓練（逗號分開；小規模對照用）")
    ap.add_argument("--docs", type=int, default=0, help="總共看幾份就停（0 = epochs 決定）")
    ap.add_argument("--fatura", type=int, default=150)
    ap.add_argument("--cord", type=int, default=400)
    ap.add_argument("--wild", type=int, default=400)
    ap.add_argument("--sroie", type=int, default=100)
    ap.add_argument("--extra", type=int, default=1000)
    ap.add_argument("--caps", default="", help="外加資料集各自一輪最多幾份，例：kvp10k=700,synth_tw=500")
    ap.add_argument("--init", default="", help="從這個資料夾的 best.pt 開始（同一種設定）")
    ap.add_argument("--freeze", type=int, default=0, help="前幾層的 LoRA 與版面嵌入不訓練（接著微調用；沒有顯卡時省一半以上時間）")
    ap.add_argument("--form_rep", type=int, default=1)
    ap.add_argument("--tw_rep", type=int, default=3)
    ap.add_argument("--aug2", type=int, default=0, help="1 = 加「只留一段」與「切行變化」的擾動")
    ap.add_argument("--psplit", type=float, default=0.0, help="一半的文件：每個 token 前隨機多切一刀的機率")
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--eval_every", type=float, default=1.0)
    ap.add_argument("--sel", default="pub", choices=["pub", "ours"], help="選模型：pub = 11 組公開驗證集的內容 F1；ours = 我們自己規則的驗證集（端到端嚴格 F1 的平均）")
    ap.add_argument("--val_only", default="", help="只驗證這些資料集（逗號分開）")
    ap.add_argument("--save_every", type=int, default=2000, help="每幾份存一次可以接續的狀態")
    ap.add_argument("--last", type=int, default=0, help="1 = 不挑，存最後一個（步數事先定好）")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    if a.cmd == "predict":
        cfg = json.loads((Path(a.ckpt) / "cfg.json").read_text(encoding="utf-8"))
        tok = AutoTokenizer.from_pretrained(cfg["model"])
        m = KVLLM(cfg).to(DEV)
        miss = m.load_state_dict(torch.load(Path(a.ckpt) / "best.pt", map_location=DEV, weights_only=True), strict=False)
        assert not miss.unexpected_keys
        vision = Vision(m.visual, cfg["img"], cfg["vis"]) if cfg["img"] else None
        recs = load(a.split, a.data)
        t0 = time.time()
        pr = predict(m, tok, recs, vision, a.tau, keep=a.raw or None)
        Path(a.pred).write_text(json.dumps(pr, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"pages": len(recs), "sec": round(time.time() - t0, 1)}))
        return
    random.seed(a.seed); torch.manual_seed(a.seed)
    global AUG2
    AUG2 = bool(a.aug2)
    cfg = {k: getattr(a, k) for k in ("model", "r", "alpha", "drop", "d", "span_layers", "layers", "img", "vis", "pos2d", "causal", "ranks", "rules", "style")}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "cfg.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    (out / "args.json").write_text(json.dumps(vars(a), indent=1), encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(a.model)
    tr, va = load("train", a.data), load("val", a.data)
    for f in [x for x in a.extra_data.split(",") if x]:
        tr += [json.loads(l) for l in open(f, encoding="utf-8")]
    for f in [x for x in a.val_extra.split(",") if x]:
        va += [json.loads(l) for l in open(f, encoding="utf-8")]
    if a.val_only:
        va = [r for r in va if r["ds"] in a.val_only.split(",")]
    if a.only:
        tr = [r for r in tr if r["ds"].startswith(tuple(a.only.split(",")))]
    if a.limit:
        random.Random(0).shuffle(tr); tr = tr[:a.limit]
    m = KVLLM(cfg).to(DEV)
    if a.init:
        x = m.load_state_dict(torch.load(Path(a.init) / "best.pt", map_location=DEV, weights_only=True), strict=False)
        assert not x.unexpected_keys, x.unexpected_keys[:3]
    m.ck = True
    names = {n for n, p in m.named_parameters() if p.requires_grad}                               # 存檔用：凍結的也要存
    for n, p in m.named_parameters():
        if a.freeze and (n.startswith("lay.") or n == "gate" or n.startswith("lm.layers.") and int(n.split(".")[2]) < a.freeze):
            p.requires_grad_(False)
    vision = Vision(m.visual, a.img, a.vis) if a.img else None
    hp, lp = m.head_params(), m.lora_params()
    slow = {id(p) for n, p in m.named_parameters() if n.split(".")[0] in ("lay", "vn", "vl", "vo")}    # 加到嵌入的部分：學習率與 LoRA 相同
    lp, hp = lp + [p for p in hp if id(p) in slow], [p for p in hp if id(p) not in slow]
    print(json.dumps({"train": len(tr), "val": len(va), "lora_M": round(sum(p.numel() for p in lp) / 1e6, 1),
                      "head_M": round(sum(p.numel() for p in hp) / 1e6, 1), "mem_gb": round(torch.cuda.memory_allocated() / 2 ** 30, 2)}), flush=True)
    opt = torch.optim.AdamW([{"params": lp, "lr": a.lr, "weight_decay": 0.0}, {"params": hp, "lr": a.lr_head, "weight_decay": 0.01}], fused=True)
    rng = random.Random(a.seed)
    per = len(sample_epoch(tr, random.Random(1), a))
    stop = a.docs or int(per * a.epochs)
    total = int(math.ceil(stop / a.bs))
    warm = max(20, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.02, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))))
    best, step, seen, t0, log = -1.0, 0, 0, time.time(), []
    acc = defaultdict(lambda: [0.0, 0])
    m.train()
    next_eval = int(per * a.eval_every)
    halt, state = out / "STOP", out / "state.pt"           # 溫和停止：建立 <out>/STOP → 做完這一步就存檔結束；同一個指令再跑一次 = 從 state.pt 接著訓練

    def save_state():
        torch.save({"m": {k: v for k, v in m.state_dict().items() if k in names}, "opt": opt.state_dict(), "sched": sched.state_dict(), "seen": seen, "step": step, "best": best,
                    "next": next_eval, "log": log, "rng": rng.getstate(), "torch": torch.get_rng_state(), "sec": time.time() - t0}, str(state) + ".tmp")
        Path(str(state) + ".tmp").replace(state)
    if state.exists():
        x = torch.load(state, map_location="cpu", weights_only=False)
        m.load_state_dict(x["m"], strict=False); opt.load_state_dict(x["opt"]); sched.load_state_dict(x["sched"]); rng.setstate(x["rng"]); torch.set_rng_state(x["torch"])
        seen, step, best, next_eval, log, t0 = x["seen"], x["step"], x["best"], x["next"], x["log"], time.time() - x["sec"]
        print(json.dumps({"resume": seen, "step": step}), flush=True)
    def stream():
        """每輪重新抽樣 ＋ 擾動；每 bs × 16 份依長度分桶組批（批的順序再打亂）。"""
        while True:
            ep = sample_epoch(tr, rng, a)
            for q in range(0, len(ep), a.bs * 16):
                grp = []
                for r in ep[q:q + a.bs * 16]:
                    r = augment(r, rng)
                    e = encode_page(tok, r, style=a.style)
                    if e["ids"]:
                        grp.append((r, e, label_page(r, e, rng, 0.0 if r["ds"].startswith(NO_GROUP) or rng.random() < 0.5 else a.psplit)))
                bt = batches([(len(g[1]["fids"]) + m.extra, i) for i, g in enumerate(grp)], a.budget, a.bs)
                rng.shuffle(bt)
                for x in bt:
                    yield [grp[i] for i in x]
    n_acc, due = 0, False
    for bt in stream():
        m.ck = len(bt) * max(len(e["fids"]) + m.extra for _, e, _ in bt) > a.nock                  # 小批不用重算（快 25–30%），大批才用
        with torch.autocast(DEV.type, dtype=DT, enabled=DEV.type != "cpu"):
            zs = m.tokens([item(m, vision, r, e, rng.random() < a.vdrop) for r, e, _ in bt])
        loss = 0.0
        for (r, e, lab), z in zip(bt, zs):
            for k, v in losses(m, r, e, lab, z).items():
                loss = loss + v
                acc[k][0] += float(v.detach()); acc[k][1] += 1
        if torch.is_tensor(loss):
            (loss / a.bs).backward()
        p0, seen, n_acc = seen, seen + len(bt), n_acc + len(bt)
        if n_acc >= a.bs:                                  # 累積到 ≥ bs 份才更新（長文件會自己一批）
            torch.nn.utils.clip_grad_norm_(lp + hp, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1; n_acc = 0
            if halt.exists():
                save_state(); halt.unlink(); print(json.dumps({"stopped": seen, "step": step}), flush=True)
                return
        if seen // 200 > p0 // 200:
            print(json.dumps({"seen": seen, "of": stop, "step": step, "sec": round(time.time() - t0), "mem": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1),
                              **{k: round(v[0] / max(1, v[1]), 4) for k, v in acc.items()}}), flush=True)
            acc.clear()
        due = due or seen // a.save_every > p0 // a.save_every
        if due and n_acc == 0:
            save_state(); due = False                      # 當機 / 驅動程式重設時最多損失 save_every 份
        if seen >= next_eval or seen >= stop:
            next_eval += int(per * a.eval_every)
            ev, us = evaluate(m, tok, va, vision, out.name, data=a.data)
            sel = sum(ev[d]["content"] for d in FULL if d in ev) / max(1, len([d for d in FULL if d in ev]))
            if a.sel == "ours":
                sel = sum(x["F1"] for x in us.values()) / max(1, len(us))
            forms = [v for d, v in ev.items() if d.startswith(("xfund", "funsd"))]
            rec = {"seen": seen, "sec": round(time.time() - t0), "select": round(sel, 2), "ours": us,
                   "form": {k: round(sum(v[k] for v in forms) / max(1, len(forms)), 1) for k in ("strict", "content", "pairing")}, "val": ev}
            if sel > best or a.last:
                best = sel
                torch.save({k: v for k, v in m.state_dict().items() if k in names}, out / "best.pt")
                rec["saved"] = True
            log.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            (out / "log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
        if seen >= stop:
            break
    state.unlink(missing_ok=True)
    print(json.dumps({"done": True, "best": best, "sec": round(time.time() - t0), "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)


if __name__ == "__main__":
    main()
