"""Phase 33 下一輪（task_plan 288–289）：① 大一號的純編碼器（EuroBERT-2.1B，Apache-2.0；一樣是遮字訓練的雙向編碼器，不看影像、不生成文字）只訓練 LoRA 與頭
② 另一個來源的小型純編碼器 mmBERT-base（MIT），和 EuroBERT 平均用
③ 老師的軟標籤：老師沒把握的段落不再整段丟掉，改用老師的機率當目標（蒸餾）。
不改凍結的 enc33.py、kvllm33.py：這裡只換掉「建立模型」「詞表」「標籤」「損失」四個函式，訓練、推論、合併都用 enc33 原本的程式。
train / predict：參數和 enc33.py 相同（python -I enc34.py train --model D:/p33/models/EuroBERT-2.1B --amp float16 …）
soft  ：python -I enc34.py soft --strong strong.jsonl --filtered strong_f.jsonl --raw raw_S2.pt --out soft.jsonl
軟標籤的損失（段 j、老師的角色機率 q_j[c]、學生的 p_j[c]）：L_role = −Σ_c q_j[c]·log p_j[c]；
連結（老師說 j 是值的機率 w_j、連到標籤實體 e 的機率 q_j[e]、沒有標籤 q_j[∅]）：L_link = −w_j·( Σ_e q_j[e]·log Σ_{i∈e} p_j[i] ＋ q_j[∅]·log p_j[∅] )；
合併（老師說 j 接在哪一段後面的機率 q_j[i]、不接 q_j[∅]；標籤或值跨兩行時要靠它接起來）：L_prev = −Σ_i q_j[i]·log p_j[i]。
④ wrap：把一行的標籤或值折成兩行（環境變數 WRAP = 多少比例的頁面，預設 0 = 不做）
⑤ rows：明細表拉長（環境變數 ROWS）；⑥ numfmt：1,234.56 換成別國的寫法 1 234,56／1.234,56（環境變數 NUMF）。兩個都是看開發用的 A4 掃描件找到的缺口
⑦ opts：勾選題「☑男 □女」（環境變數 OPTS），值只有有勾的選項、不含符號；影像上的方塊由 box34.py 補回文字
硬標籤的段和原本相同（等於 q 是 one-hot、w = 1）；兩種放在一起取加權平均。"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "webapp")]
_av = sys.argv[1:]
import torch                                              # noqa: E402
import torch.nn as nn                                     # noqa: E402
import torch.nn.functional as F                           # noqa: E402
import enc33 as E                                         # noqa: E402  （import 時會清掉 sys.argv）
import kvllm33 as K                                       # noqa: E402

BIG, R, ALPHA = 1500, 32, 32                              # hidden_size 超過 BIG → 只練 LoRA（秩 R）


class EncBig(E.Enc):
    """和 E.Enc 相同，但編碼器各層凍結、半精度，只有 LoRA 與頭要訓練（2.1B 整個練要 14 GB 以上的最佳化器記憶體）"""

    def __init__(s, cfg, dev="cpu", amp=""):
        nn.Module.__init__(s)
        from safetensors import safe_open
        from transformers import AutoConfig
        from transformers.models.eurobert.modeling_eurobert import EuroBertDecoderLayer, EuroBertRotaryEmbedding
        s.cfg, s.dev, s.amp = cfg, dev, amp or "float16"
        c = AutoConfig.from_pretrained(cfg["model"]); c._attn_implementation = "sdpa"
        D, d, n = c.hidden_size, cfg["d"], c.num_hidden_layers; s.layers = nn.ModuleList()
        with safe_open(str(Path(cfg["model"]) / "model.safetensors"), "pt") as f:
            pre = "model." if "model.embed_tokens.weight" in f.keys() else ""
            s.emb = f.get_tensor(pre + "embed_tokens.weight").to(torch.bfloat16)
            for k in range(n):
                with torch.device("meta"):
                    l = EuroBertDecoderLayer(c, k)
                l.load_state_dict({q: f.get_tensor(f"{pre}layers.{k}.{q}").to(torch.float16) for q in l.state_dict()}, assign=True); l.requires_grad_(False)
                for m, ns in ((l.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")), (l.mlp, ("gate_proj", "up_proj", "down_proj"))):
                    for x in ns:
                        setattr(m, x, K.LoRA(getattr(m, x), R, ALPHA, 0.0))
                s.layers.append(l.to(dev))
        s.rot = EuroBertRotaryEmbedding(c); s.en = float(s.emb[1000:20000].float().norm(dim=1).median())
        s.lay = nn.Sequential(nn.Linear(8 * 17, 512), nn.GELU(), nn.Linear(512, D)); s.gate = nn.Parameter(torch.tensor([0.4, 1.0]))
        s.taps = sorted({n, max(1, round(n * 0.85)), max(1, round(n * 0.7)), max(1, round(n * 0.5))})
        s.mix, s.tn = nn.Parameter(torch.zeros(len(s.taps))), nn.ModuleList([nn.LayerNorm(D) for _ in s.taps])
        s.proj, s.dp = nn.Linear(D, d), nn.Dropout(0.1); s.H = K.KVLLM({**cfg, "heads_only": True})
        if os.environ.get("HEADS"):                        # 五個頭從練好的小模型開始（位置特徵的部分和骨幹無關）；骨幹到頭的投影重新學
            s.H.load_state_dict({k[2:]: v.float() for k, v in torch.load(f"D:/p33/runs/{os.environ['HEADS']}/best.pt", map_location="cpu", weights_only=True).items() if k.startswith("H.")})

    @staticmethod
    def _frozen(q):
        return q.startswith("layers.") and q.rsplit(".", 1)[-1] not in ("A", "B")

    def state_dict(s, *a, **k):                            # 凍結的權重不存（3.6 GB）
        return {q: v for q, v in super().state_dict(*a, **k).items() if not s._frozen(q)}

    def load_state_dict(s, sd, *a, **k):
        x = super().load_state_dict(sd, strict=False); bad = [q for q in x.missing_keys if not s._frozen(q)] + list(x.unexpected_keys); assert not bad, bad[:5]
        return x


class EncM(E.Enc):
    """骨幹 = mmBERT-base（MIT；ModernBERT 架構、遮字訓練的多語雙向編碼器，不看影像、不生成文字）：22 層、768 維；每三層有一層看整頁，其他層只看前後 64 個 token。整個編碼器一起訓練，詞嵌入凍結。"""

    def __init__(s, cfg, dev="cpu", amp=""):
        nn.Module.__init__(s)
        from transformers import AutoConfig
        from transformers.models.modernbert.modeling_modernbert import ModernBertEncoderLayer, ModernBertRotaryEmbedding
        s.cfg, s.dev, s.amp = cfg, dev, amp; c = s.c = AutoConfig.from_pretrained(cfg["model"]); c._attn_implementation = "sdpa"; D, d, n = c.hidden_size, cfg["d"], c.num_hidden_layers
        W = torch.load(Path(cfg["model"]) / "pytorch_model.bin", map_location="cpu", weights_only=True); pre = next(k for k in W if k.endswith("embeddings.tok_embeddings.weight"))[:-len("embeddings.tok_embeddings.weight")]
        s.emb = W[pre + "embeddings.tok_embeddings.weight"].to(torch.bfloat16); s.layers = nn.ModuleList()
        for k in range(n):
            l = ModernBertEncoderLayer(c, k); l.load_state_dict({q: W[f"{pre}layers.{k}.{q}"].float() for q in l.state_dict()}); s.layers.append(l.to(dev))
        ln = nn.LayerNorm(D, eps=c.norm_eps, bias=c.norm_bias); ln.load_state_dict({q: W[f"{pre}embeddings.norm.{q}"].float() for q in ln.state_dict()}); s.pre = nn.ModuleDict({"norm": ln})
        s.rot = ModernBertRotaryEmbedding(c); s.en = float(s.emb[1000:20000].float().norm(dim=1).median())
        s.lay = nn.Sequential(nn.Linear(8 * 17, 512), nn.GELU(), nn.Linear(512, D)); s.gate = nn.Parameter(torch.tensor([0.4, 1.0]))
        s.taps = sorted({n, max(1, round(n * 0.85)), max(1, round(n * 0.7)), max(1, round(n * 0.5))})
        s.mix, s.tn = nn.Parameter(torch.zeros(len(s.taps))), nn.ModuleList([nn.LayerNorm(D) for _ in s.taps])
        for x in s.tn:                                     # 有幾個維度的數值特別大 → 用它自己訓練好的最後一層標準化當起點
            x.weight.data.copy_(W[f"{pre}final_norm.weight"].float())
        s.proj, s.dp = nn.Linear(D, d), nn.Dropout(0.1); s.H = K.KVLLM({**cfg, "heads_only": True})

    def forward(s, T, i, keep=None, x=None, c=None):
        r, e = T[i][:2]; it = K.item(s.H, None, r, e); g = s.gate.clamp(-1, 1); u = s.lay(K.fourier(K.box_feats(it["box"])))
        h = s.pre["norm"](s.emb[it["ids"]].float() + torch.where(it["sep"], g[1], 0.5 * g[0])[:, None] * s.en * u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6))[None]
        t = h.size(1); q = torch.arange(t); pe = {k: tuple(y.to(s.dev) for y in s.rot(h, q[None], k)) for k in set(s.c.layer_types)}
        far = torch.zeros(t, t).masked_fill((q[:, None] - q[None]).abs() > s.c.sliding_window, float("-inf"))[None, None].to(s.dev) if t > s.c.sliding_window + 1 else None      # 只看附近的層：太遠的位置加 −∞
        h = h.to(s.dev); w, o = torch.softmax(s.mix, 0), 0
        for k, l in enumerate(s.layers, 1):
            kw = {"attention_mask": far if l.attention_type == "sliding_attention" else None, "position_embeddings": pe[l.attention_type]}
            with torch.autocast(s.dev, getattr(torch, s.amp or "bfloat16"), enabled=bool(s.amp)):
                h = torch.utils.checkpoint.checkpoint(l, h, use_reentrant=False, **kw) if s.training and t > E.CK else l(h, **kw)
            if k in s.taps:
                j = s.taps.index(k); o = o + w[j] * s.tn[j](h[0].cpu().float())
        return s.dp(F.gelu(s.proj(o)))[it["keep"]]


def tokenizer(path):
    """mmBERT（Gemma 的詞表）：指定換行 / 同一列的分隔 token、來源標記（<unused…>）、中文前面單獨的「▁」不要；其他模型照原本的"""
    if "mmbert" not in Path(path).name.lower():
        return _tok(path)
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(path); i = t.convert_tokens_to_ids; t.seps, t.skip, t.styles = (i("\n"), i("\t")), i("\u2581"), [i(f"<unused{k}>") for k in range(12)]; assert t.unk_token_id not in (*t.seps, t.skip, *t.styles), (t.seps, t.skip, t.styles)
    return t


_build, _label, _tok = E.build, K.label_page, E.tokenizer


def build(cfg, dev="cpu", amp=""):
    if "mmbert" in Path(cfg["model"]).name.lower():
        return EncM(cfg, dev, amp)
    f = Path(cfg["model"]) / "config.json"
    return (EncBig(cfg, dev, amp) if "lilt" not in Path(cfg["model"]).name.lower() and json.loads(f.read_text(encoding="utf-8")).get("hidden_size", 0) > BIG else _build(cfg, dev, amp))


def label_page(r, e, rng=None, psplit=0.0):
    """原本的標籤 ＋ 每一段屬於哪個實體（有軟標籤的頁才需要）"""
    lab = _label(r, e, rng, psplit)
    if r.get("soft"):
        by = defaultdict(list)
        for s in r["spans"]:
            by[s[0]].append(s)
        ent = [None] * lab["N"]
        for t, j in enumerate(lab["seg_of"]):
            if j >= 0 and ent[j] is None:
                o = [(min(s[2], e["tb"][t]) - max(s[1], e["ta"][t]), s[5]) for s in by[e["tl"][t]]]; ent[j] = max(o)[1] if o and max(o)[0] > 0 else None
        lab["ent"], lab["soft"] = ent, r["soft"]
    return lab


def losses(m, r, e, lab, z, acc=None):
    """K.losses ＋ 軟標籤；沒有軟標籤的頁結果完全相同"""
    if not lab.get("soft") or lab["N"] < 1:
        return _losses(m, r, e, lab, z, acc)
    S, ent, N, box = lab["soft"], lab["ent"], lab["N"], torch.tensor(e["box"], dtype=torch.float32); out = _losses(m, r, e, dict(lab, N=0), z, acc)      # 切分照原本的（N = 0 → 只算切分）
    seg = torch.tensor(lab["seg_of"]); s, _, g = m.spans(z, seg, box, N, r["H"] / max(1, r["W"]), r); Q, pos = torch.zeros(N, 4), defaultdict(list); has = torch.zeros(N, dtype=torch.bool); hard = torch.tensor(lab["role"]) >= 0
    for j in range(N):
        pos[ent[j]].append(j); q = S.get(str(ent[j]))
        if hard[j]:
            Q[j, lab["role"][j]] = 1.0; has[j] = True
        elif q:
            Q[j] = torch.tensor(q["r"]) / max(1e-6, sum(q["r"])); has[j] = True
    if has.any():
        lr = torch.log_softmax(m.role2(s), 1); lt = torch.log_softmax(m.role(z), 1); k = (seg >= 0) & has[seg.clamp(min=0)]
        out["role"] = -(Q * lr).sum(1)[has].mean() + 0.5 * -(Q[seg.clamp(min=0)] * lt).sum(1)[k].mean()
        if acc is not None and hard.any():
            acc["role"] = (int((lr.argmax(1) == Q.argmax(1))[hard].sum()), int(hard.sum()))
    prev = torch.tensor(lab["prev"]); p = m.prev(s, g); pp, B = torch.log_softmax(p, 1), []
    for j in range(N):
        a = pos[ent[j]]; q = S.get(str(ent[j]))
        if prev[j] >= 0:
            B.append(-pp[j, prev[j]])
        elif q and q.get("p"):
            if a[0] != j:                                  # 訓練時隨機多切一刀的同一段 → 接在前一塊後面
                B.append(-pp[j, a[a.index(j) - 1]]); continue
            x = [(w, max(i for i in pos[b] if i < j)) for b, w in q["p"] if b >= 0 and any(i < j for i in pos.get(b, ()))] + [(w, N) for b, w in q["p"] if b < 0]; w = sum(v for v, _ in x)
            if w > 0.5:
                B.append(-sum(v * pp[j, i] for v, i in x) / w)
    if B:
        out["prev"] = sum(B) / len(B)
        if acc is not None and (prev >= 0).any():
            acc["prev"] = (int((p.argmax(1) == prev)[prev >= 0].sum()), int((prev >= 0).sum()))
    lp, L, W, hit = torch.log_softmax(m.link(s, g), 1), [], [], []
    for j in range(N):
        t, q = lab["link"][j], S.get(str(ent[j]))
        if t is not None:
            o = lp[j, t] if t else lp[j, N:]; L.append(-torch.logsumexp(o, 0)); W.append(1.0); hit.append(int(lp[j].argmax()) in (t or [N]))
        elif q and not hard[j] and q.get("l"):
            x = [(p, pos[a]) for a, p in q["l"] if a >= 0 and a != ent[j] and pos.get(a)] + [(p, [N]) for a, p in q["l"] if a < 0]; w = sum(p for p, _ in x)
            if w > 0.5:                                    # 標籤被裁掉的頁：剩下的機率太少 → 不算
                L.append(-sum(p * torch.logsumexp(lp[j, i], 0) for p, i in x) / w); W.append(q["r"][K.VAL])
    if L:
        out["link"] = sum(w * l for w, l in zip(W, L)) / sum(W)
        if acc is not None and hit:
            acc["link"] = (sum(hit), len(hit))
    return out


CJK, NUMB = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]"), re.compile(r"[\d\s.,:：/\-+()$€£¥%#*]+")
WRAP = float(os.environ.get("WRAP", "0"))                 # 訓練時多少比例的頁面做 wrap


def _cut(t, role, rng):
    """文字 t 折行的位置（None = 不折）：標籤至少兩個字詞或 4 個中日韓字；值要夠長、不是純數字"""
    n = len(CJK.findall(t)); sp = [i for i in range(1, len(t) - 1) if t[i] == " "]
    if NUMB.fullmatch(t) or (role == K.VAL and len(t) + n < 12):
        return None
    c = [i for i in sp if len(t[:i].strip()) > 1 and len(t[i:].strip()) > 1]
    mix = [i for i in range(2, len(t) - 1) if t[i] in "(（" or CJK.match(t[i - 1]) and t[i].isascii() and t[i].isalpha()]      # 中英對照、括號：從那裡折
    if mix and rng.random() < 0.8:
        return mix[0]
    if n >= 4 and n > 0.6 * len(t):
        c += [i for i in range(2, len(t) - 1) if CJK.match(t[i - 1]) and CJK.match(t[i])]
    return rng.choice(c) if c else None


def wrap(r, rng):
    """表格欄名疊成兩行、中英對照標籤上下放、長的值換到下一行、「廠　牌」拆成分開的字：真實單據常見，訓練資料裡只占 2–5%。
    挑幾列，把裡面的標籤或值折成兩行（同一個實體 → 教「合併」），下面的行往下移一列；文字、實體、連結都不變。"""
    from kv_neural import reading_order
    L, at, keep = [dict(l) for l in r["lines"]], defaultdict(list), []; H, rate = r["H"], rng.choice([0.1, 0.25, 0.5])      # at：哪一行（用 id）有哪些 span；keep：留著參照，id 才不會重複
    n = Counter(s[5] for s in r["spans"])                  # 只折原本完整的一段（已經分成幾塊的再折，順序會亂）
    for s in r["spans"]:
        at[id(L[s[0]])].append(list(s[1:]))
    for l in [l for l in L if any(s[2] in (K.KEY, K.VAL) for s in at[id(l)])]:
        if rng.random() > rate or not any(x is l for x in L):
            continue
        x0, y0, x1, y1 = l["box"]; h = y1 - y0; row = [i for i, x in enumerate(L) if min(x["box"][3], y1) - max(x["box"][1], y0) > 0.5 * min(h, x["box"][3] - x["box"][1])]
        if h < 1 or row != list(range(row[0], row[-1] + 1)):
            continue
        d, down, head = rng.uniform(1.0, 1.35) * h, [], sum(any(s[2] == K.KEY for s in at[id(L[i])]) and len(at[id(L[i])]) == 1 for i in row) > 1; block, wide = [], rng.random() < 0.4
        for x in (L[i] for i in row):
            S = sorted(at[id(x)]); t, b = x["text"], x["box"]; xs = K.xs_of(t, b); one = len(S) == 1 and not t[:S[0][0]].strip() and not t[S[0][1]:].strip(" :：")
            pair = len(S) == 2 and S[0][2] == K.KEY and S[1][2] == K.VAL and not t[:S[0][0]].strip() and not t[S[1][1]:].strip(); do = x is l or head and one and S[0][2] == K.KEY and rng.random() < 0.6

            def piece(a, z, dx=0.0, dy=0.0):                 # t[a:z] 變成自己的一行
                while a < z and t[a].isspace(): a += 1
                while z > a and t[z - 1].isspace(): z -= 1
                q = {"text": t[a:z], "box": [xs[a] + dx, b[1] + dy, xs[z] + dx, b[3] + dy]}
                at[id(q)] = [[max(s[0], a) - a, min(s[1], z) - a, *s[2:]] for s in S if min(s[1], z) > max(s[0], a)]; keep.append(q); return q
            if not do or not (one or pair):
                block.append(x); continue
            w = S[0] if one else S[1] if rng.random() < 0.6 else S[0]; T = t[w[0]:w[1]]; c = _cut(T, w[2], rng) if n[w[4]] == 1 else None
            if one and w[2] == K.KEY and n[w[4]] == 1 and wide and 2 <= len(T) <= 3 and all(map(CJK.match, T)):      # 拉開印的標籤 → 一個字一行
                R = min([L[i]["box"][0] for i in row if L[i]["box"][0] > b[0] + 1] + [r["W"]]) - 0.5 * h; g = min(rng.uniform(1.2, 3) * h, (R - b[0] - len(T) * h) / (len(T) - 1))
                if g > h:
                    for k in range(len(T)):
                        z = w[0] + k; q = piece(z, z + 1 if k < len(T) - 1 else len(t)); q["box"][0] = b[0] + k * (h + g); q["box"][2] = q["box"][0] + h * (1 if k < len(T) - 1 else len(t.rstrip()) - z); block.append(q)
                    n[w[4]] += 1; continue
            if c is None:
                block.append(x); continue
            c += w[0]; e = len(t) if one or w is S[1] else S[1][0]; n[w[4]] += 1; a = 0 if one or w is S[1] else S[0][0]; w1, w2 = xs[c] - xs[w[0]], xs[e] - xs[c]; left = xs[a] if not one and w is S[1] and rng.random() < 0.4 else xs[w[0]]
            block.append(piece(a, c)); block.append(piece(c, e, left + (rng.choice([0, 0, 0, 0.5]) * (w1 - w2) if left == xs[w[0]] else 0) - xs[c], d)); down.append(1)
            if pair and w is S[0]:
                block.append(piece(S[1][0], len(t), 0, rng.choice([0, 0.5, 1]) * d))     # 標籤折行、值留在右邊（第一列、中間、第二列）
        if down:
            B = max(L[i]["box"][3] for i in row); u = rng.choice([0, 0, 0.5, 1]) * d
            for x in L[:row[0]] + L[row[-1] + 1:]:
                if (x["box"][1] + x["box"][3]) / 2 > B - 0.2 * h: x["box"] = [x["box"][0], x["box"][1] + d, x["box"][2], x["box"][3] + d]
            for i in row:
                if any(q is L[i] for q in block): L[i]["box"] = [L[i]["box"][0], L[i]["box"][1] + u, L[i]["box"][2], L[i]["box"][3] + u]
            H += d
        L[row[0]:row[-1] + 1] = [block[i] for i in reading_order(block)]
    return dict(r, lines=L, H=H, spans=[[i, *s] for i, l in enumerate(L) for s in sorted(at[id(l)])])


ROWS, NUMF = (float(os.environ.get(x, "0")) for x in ("ROWS", "NUMF"))
DATE = re.compile(r"\d{1,4}\s*[./\-年]\s*\d{1,2}\s*[./\-月]\s*\d{1,4}")


def rows(r, rng):
    """長明細表：訓練資料裡 90% 的值離欄名不到 15–20 個字高，A4 明細表到 30 個以上，後面幾列的連結會斷。
    找出欄名在上、值在下的表格（≥ 2 欄、≥ 2 列）→ 隨機挑一列（或相鄰兩列）整塊複製、接在最後一列下面，直到最遠的值離欄名 12–45 個字高；數字隨機換掉。
    複製的實體是新的編號，連結跟著複製（連到同一個欄名）；表格下面的行往下移。"""
    from kv_neural import reading_order
    L, E = r["lines"], defaultdict(list)
    for s in r["spans"]:
        E[s[5]].append(s)

    def hull(e):
        B = [(x[s[1]], b[1], x[min(s[2], len(x) - 1)], b[3]) for s in E[e] for b in [L[s[0]]["box"]] for x in [K.xs_of(L[s[0]]["text"], b)]]; return [min(b[0] for b in B), min(b[1] for b in B), max(b[2] for b in B), max(b[3] for b in B)]
    B = {e: hull(e) for l in r["links"] for e in l if e in E}; col = defaultdict(list)
    for k, v in r["links"]:
        if k in B and v in B and B[v][1] > B[k][3] - 0.3 * (B[k][3] - B[k][1]) and min(B[k][2], B[v][2]) > max(B[k][0], B[v][0]): col[k].append(v)
    col = {k: v for k, v in col.items() if len(v) >= 2}
    if len(col) < 2 or len(L) > 220:
        return r
    k0 = max(col, key=lambda k: len(col[k])); h = max(1.0, B[k0][3] - B[k0][1]); cy = lambda b: (b[1] + b[3]) / 2                                             # noqa: E731
    head = [k for k in col if abs(cy(B[k]) - cy(B[k0])) < 1.5 * h]; V = sorted({v for k in head for v in col[k]}, key=lambda v: cy(B[v])); R = []
    if len(head) < 2:
        return r
    for v in V:                                            # 值依高度分成一列一列：[上緣, 下緣]
        if R and cy(B[v]) < R[-1][1]: R[-1] = [min(R[-1][0], B[v][1]), max(R[-1][1], B[v][3])]
        else: R.append([B[v][1], B[v][3]])
    end = R[-1][1]; pitch = sorted(b[0] - a[0] for a, b in zip(R, R[1:])); far = (end - B[k0][3]) / h; goal = rng.uniform(12, 45)
    if len(R) < 2 or far >= goal or far > 40 or pitch[0] < 0.7 * h:
        return r
    top = [(R[i - 1][1] + R[i][0]) / 2 if i else R[0][0] - 0.2 * h for i in range(len(R))] + [end + 0.3 * h]; links, blocks = defaultdict(list), []
    for a, b in r["links"]:
        links[b].append(a)
    for i in range(len(R)):
        for j in (i, i + 1):
            if j < len(R):
                I = [n for n, l in enumerate(L) if top[i] <= cy(l["box"]) < top[j + 1]]; e = {s[5] for s in r["spans"] if s[0] in set(I)}
                if I and all(L[n]["box"][1] > top[i] - 0.5 * h and L[n]["box"][3] < top[j + 1] + 0.5 * h for n in I) and all(s[0] in I for x in e if x != -1 for s in E[x]) and not any(a in e and b not in e for a, b in r["links"]):
                    blocks.append((I, e, top[i], top[j + 1]))      # 整塊要完整：沒有跨出去的實體、沒有連到塊外的標籤
    if not blocks:
        return r
    new, spans, ln, soft, nx, y, same = [], [], [list(x) for x in r["links"]], dict(r.get("soft") or {}), max(E) + 1000, end + (pitch[len(pitch) // 2] - (R[-1][1] - R[-1][0])) / 2, {k for k in head if rng.random() < 0.3}
    y0 = y; keep = {v for k in same for v in col[k]}       # 有些欄每一列都一樣（稅率、單位）→ 不換數字
    while (y - B[k0][3]) / h < goal and len(new) < 160:
        I, e, a, b = rng.choice(blocks); mp = {}
        for x in e:
            mp[x] = nx if x >= 0 else -1 if x == -1 else -nx - 1000; nx += 1      # −1 = 沒有監督連結的段共用的編號
        for n in I:
            fix = DATE.search(L[n]["text"]) or any(s[5] in keep for s in r["spans"] if s[0] == n) or rng.random() < 0.15; q = L[n]["box"]
            tx = L[n]["text"] if fix else re.sub(r"\d", lambda m: rng.choice("123456789" if m[0] != "0" else "0000123456789"), L[n]["text"])
            spans += [[len(L) + len(new), *s[1:5], mp[s[5]]] for s in r["spans"] if s[0] == n]; new.append(dict(L[n], text=tx, box=[q[0], q[1] - a + y, q[2], q[3] - a + y]))
        ln += [[mp.get(u, u), mp[v]] for v in e for u in links[v]]
        for x in e:
            if str(x) in soft:
                q = dict(soft[str(x)]); soft[str(mp[x])] = {**q, **{z: [[mp.get(u, u), w] for u, w in q[z]] for z in ("p", "l") if z in q}}
        y += b - a
    d = y - y0; A = [dict(l, box=[l["box"][0], l["box"][1] + d, l["box"][2], l["box"][3] + d]) if cy(l["box"]) > end else l for l in L] + new; H, W, dx = r["H"] + d, r["W"], 0.0
    if H > 1.5 * W and r["H"] <= 1.5 * W and rng.random() < 0.6:      # A4 的長表格是字比較小，不是紙比較長 → 左右補白，維持頁面比例
        W = H / rng.uniform(1.35, 1.5); dx = (W - r["W"]) / 2; A = [dict(l, box=[l["box"][0] + dx, l["box"][1], l["box"][2] + dx, l["box"][3]]) for l in A]
    o = reading_order(A); at = {n: i for i, n in enumerate(o)}
    return dict(r, lines=[A[n] for n in o], W=W, H=H, spans=sorted([at[s[0]], *s[1:]] for s in [*r["spans"], *spans]), links=ln, **({"soft": soft} if r.get("soft") else {}))


TH = re.compile(r"(?<![\d.,])(\d{1,3})(?:((?:,\d{3})+)(\.\d{1,2})?|((?:\.\d{3})+)(,\d{1,2})?)(?![\d]|[.,]\d)"); DEC = re.compile(r"(?<![\d.,/\-])(\d+)[.,](\d{2})(?![\d.,/\-])")


def numfmt(r, rng):
    """數字換成別國的寫法：1 234,56（捷、法、波…）、1 234.56、1.234,56（德、義、西、葡）、1'234.56（瑞士）；字數不變 → 位置、實體、連結都不變。千分位的空格以前幾乎沒看過 → 會被切成兩個值"""
    if sum(len(CJK.findall(l["text"])) for l in r["lines"]) > 20 or sum(len(TH.findall(l["text"])) for l in r["lines"]) < 1:
        return r
    a, b = rng.choice([(" ", ",")] * 4 + [(" ", ".")] * 3 + [(".", ",")] * 2 + [("'", ".")])

    def f(m):
        g, d = m[2] or m[4], m[3] or m[5]; return m[1] + g.replace(g[0], a) + (b + d[1:] if d else "")
    return dict(r, lines=[dict(l, text=TH.sub(f, DEC.sub(rf"\g<1>{b}\2", l["text"]) if not TH.search(l["text"]) else l["text"])) for l in r["lines"]])


OPTS = float(os.environ.get("OPTS", "0"))
OPT_C = [x.split() for x in ("男 女", "是 否", "有 無", "本國 外國", "已婚 未婚", "本人 配偶 子女 父母 其他", "現金 匯款 支票 信用卡", "新申請 變更 補發", "自取 宅配 郵寄", "個人 公司", "正本 影本", "同意 不同意", "普通 急件", "二聯式 三聯式", "應稅 零稅率 免稅", "上午 下午", "月繳 季繳 半年繳 年繳", "委託 終止", "國內 國外", "單程 來回")]
OPT_L = [x.split("|") for x in ("Yes|No", "Male|Female", "M|F", "Cash|Card|Cheque|Transfer", "Single|Married|Other", "New|Renewal|Change", "Ja|Nein", "Oui|Non", "Sí|No", "Sim|Não", "Ano|Ne", "Tak|Nie", "Sì|No", "Original|Copy", "Prepaid|Collect", "Air|Sea|Road", "Herr|Frau", "Bar|Überweisung", "Contado|Crédito", "Daily|Weekly|Monthly")]
GLYPH = [("☑", "□")] * 8 + [("■", "□")] * 2 + [("☒", "☐"), ("✓", "□"), ("√", "□"), ("V", "□"), ("[X]", "[ ]"), ("(X)", "( )"), ("●", "○"), ("☑", "口")]      # 有勾、沒勾；box34 補回來的就是第一種


def opts(r, rng):
    """勾選題：把一般的「標籤 → 值」改寫成「☑男 □女」。值 = 有勾的選項（不含符號），沒勾的是一般文字；有時一個都沒勾 → 標籤沒有值。
    排法：同一行接著寫、每個選項自己一行往右排、上下疊（自己一行，或疊在一起被讀成一行「☑男 □女」）。只用右邊的空位，放不下就不改"""
    from kv_neural import reading_order
    L, S = [dict(l) for l in r["lines"]], [list(s) for s in r["spans"]]; n, by = Counter(s[5] for s in S), defaultdict(list)
    for i, s in enumerate(S): by[s[0]].append(i)
    links = [list(x) for x in r["links"]]; key = {v: k for k, v in links}; nv = Counter(k for k, _ in links); done, nx = 0, max([s[5] for s in S] + [0]) + 5000
    C = [i for i, s in enumerate(S) if s[3] == K.VAL and n[s[5]] == 1 and s[5] in key and nv[key[s[5]]] == 1 and str(s[5]) not in (r.get("soft") or {}) and s[2] - s[1] <= 24 and not L[s[0]]["text"][s[2]:].strip() and sum(c.isdigit() for c in L[s[0]]["text"][s[1]:s[2]]) <= 2 and any(c.isalpha() for c in L[s[0]]["text"][s[1]:s[2]])]; rng.shuffle(C); drop = set()
    for i in C:
        li, a, b = S[i][:3]; l = L[li]; t, (x0, y0, x1, y1) = l["text"], l["box"]; h = y1 - y0; T = t[a:b]; cjk = bool(CJK.search(t)); xs = K.xs_of(t, l["box"]); u = (x1 - x0) / max(1.0, sum(map(K.cw, t)))      # u：半形一個字的寬度
        if done >= 3 or h < 1 or rng.random() > 0.5 or any(q[1] > a for j in by[li] if j != i for q in [S[j]]): continue
        R = min([q["box"][0] for j, q in enumerate(L) if j != li and q["box"][0] > x0 and min(q["box"][3], y1) - max(q["box"][1], y0) > 0.3 * h] + [0.97 * r["W"]]) - 0.6 * h; O = list(rng.choice(OPT_C if cjk else OPT_L)); w = rng.randrange(len(O))
        if rng.random() < 0.35 and len(T) <= 12: O[w] = T   # 有時保留原本的值當有勾的那一個
        on, off = rng.choice(GLYPH); sp = rng.choice(["", "", " "]); none = rng.random() < 0.15; G = [(on if k == w and not none else off) + sp for k in range(len(O))]; W = [sum(map(K.cw, g + o)) * u for g, o in zip(G, O)]; m = rng.choice(["行", "行", "行", "右", "右", "疊", "疊", "疊行"]); head = t[:a].rstrip() if m != "行" else t[:a]; X0 = xs[a] if m != "行" or a else x0; gap = rng.uniform(0.6, 4) * h if m == "右" else 0.0
        if m[0] == "疊" and len(O) > 3: O, G, W = O[:3], G[:3], W[:3]
        if w >= len(O) or X0 + (max(W) if m[0] == "疊" else sum(W) + gap * (len(O) - 1) + u * len(O)) > R: continue
        val, y = S[i], 0.0; spans = lambda q, o, g, k: [[q, o, o + len(g.rstrip()), 0, -100, nx + 2 * k], [q, o + len(g), o + len(g) + len(O[k]), *([K.VAL, val[4], val[5]] if k == w and not none else [0, -100, nx + 2 * k + 1])]]                                        # noqa: E731
        new = []                                           # [(文字, 框, [span…])]；span 的行號最後再填
        if m in ("行", "疊行"):
            tx, sep, Z = "" if m == "疊行" else t[:a], rng.choice(["", " ", " ", "  "]) if m == "行" else " ", []
            for k in range(len(O)): Z += spans(-1, len(tx), G[k], k); tx += G[k] + O[k] + (sep if k < len(O) - 1 else "")
            e = 0.45 * h if m == "疊行" else 0.0; new.append((tx, [X0, y0 - e, X0 + max(W), y1 + e] if m == "疊行" else [x0, y0, x0 + sum(map(K.cw, tx)) * u, y1], Z))
        else:
            for k in range(len(O)):
                p = X0 + (sum(W[:k]) + gap * k if m == "右" else 0); d = (k - (len(O) - 1) / 2) * 1.05 * h if m == "疊" else 0.0; new.append((G[k] + O[k], [p, y0 + d, p + W[k], y1 + d], spans(-1, 0, G[k], k)))
        if m == "行": S[i] = None; l.update(text=new[0][0], box=new[0][1]); S += [[li, *s[1:]] for s in new[0][2]]
        else:
            S[i] = None
            if head: l.update(text=head, box=[x0, y0, xs[len(head)], y1])
            else: drop.add(li)
            for tx, q, Z in new: S += [[len(L), *s[1:]] for s in Z]; L.append({"text": tx, "box": q})
        if none: links = [x for x in links if x[1] != val[5]]
        nx += 2 * len(O) + 2; done += 1
    if not done: return r
    o = [j for j in reading_order(L) if j not in drop]; at = {j: k for k, j in enumerate(o)}
    return dict(r, lines=[L[j] for j in o], links=links, spans=sorted([at[s[0]], *s[1:]] for s in S if s and s[0] in at))


def augment(r, rng):
    if ROWS and rng.random() < ROWS: r = rows(r, rng)
    if NUMF and rng.random() < NUMF: r = numfmt(r, rng)
    if OPTS and r["has"]["link"] and not r["ds"].startswith(K.NO_GROUP) and rng.random() < OPTS: r = opts(r, rng)
    return _aug(wrap(r, rng) if WRAP and not r["ds"].startswith(K.NO_GROUP) and rng.random() < WRAP else r, rng)


_losses, _aug = K.losses, K.augment
E.build, E.tokenizer, K.label_page, K.losses, K.augment = build, tokenizer, label_page, losses, augment


def soft(a):
    """弱標籤裡「不監督」的段 → 補上老師的機率。和公開答案矛盾而拿掉的（strong 有、filtered 沒有）維持不監督"""
    A = {r["id"]: r for r in map(json.loads, open(a.strong, encoding="utf-8"))}; T = torch.load(a.raw, weights_only=False); n = c = v = 0
    with open(a.out, "w", encoding="utf-8") as fo:
        for l in open(a.filtered, encoding="utf-8"):
            r = json.loads(l); o = T[f"{r['ds']}|{r['id']}"]; q0 = A[r["id"]]["spans"]; assert len(q0) == len(r["spans"]), r["id"]
            rp, lk, pv = o["role"].float(), o["link"].float(), o["prev"].float(); M = len(o["segs"]); new = max([s[5] for s in r["spans"]] + [0]) + 1; S = {}; on = defaultdict(list)
            for s, b in zip(r["spans"], q0):
                if s[3] == -100:
                    s[5] = new; new += 1                   # 每一段自己的編號（這些段沒有監督 prev、也不在 links 裡）
                    if b[3] != -100: s[5] = -s[5] - 1000   # 和公開答案矛盾 → 沒有軟標籤
            for i, (li, x, y) in enumerate(o["segs"]):
                for s in r["spans"]:
                    m = min(y, s[2]) - max(x, s[1])
                    if s[0] == li and m > 0: on[i].append((m, s[5]))
            top = {i: max(q)[1] for i, q in on.items()}
            for s in r["spans"]:
                if s[3] != -100 or s[5] < 0: continue
                w = [(m, i) for i, q in on.items() for m, e in q if e == s[5]]; t = sum(m for m, _ in w)
                if not t: continue
                p = sum(m * rp[i] for m, i in w) / t; d = {"r": [round(float(x), 3) for x in p]}; c += 1
                z = max(m for m, _ in w); i0 = min(i for m, i in w if m >= 0.3 * z); h = defaultdict(float); h[-1] = float(pv[i0][M])      # 接在誰後面：看這一段的第一塊
                for i in range(M):
                    if float(pv[i0][i]) >= 0.01 and i in top and top[i] >= 0 and top[i] != s[5]: h[top[i]] += float(pv[i0][i])
                d["p"] = [[k, round(x, 3)] for k, x in h.items() if x >= 0.02]
                if d["r"][K.VAL] >= 0.2:
                    u, h = sum(m * lk[i] for m, i in w) / t, defaultdict(float); h[-1] = float(u[M])
                    for i in range(M):
                        if float(u[i]) >= 0.01 and i in top and top[i] >= 0: h[top[i]] += float(u[i])
                    d["l"] = [[k, round(x, 3)] for k, x in h.items() if x >= 0.02]; v += 1
                S[str(s[5])] = d
            r["soft"] = S; fo.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    print(f"{a.out} {n} 份；軟標籤 {c} 段（其中 {v} 段有連結）")


if __name__ == "__main__":
    if _av[:1] == ["soft"]:
        ap = argparse.ArgumentParser(); ap.add_argument("cmd")
        for x in ("--strong", "--filtered", "--raw", "--out"):
            ap.add_argument(x, required=True)
        soft(ap.parse_args(_av))
    else:
        # 參數解析沿用 enc33 的 __main__：用同一個（已經換好函式的）模組執行
        src = (HERE / "enc33.py").read_text(encoding="utf-8").split('if __name__ == "__main__":')[1]
        E.__dict__["_a"] = ["enc34.py", *_av]; exec(compile("if True:" + src, str(HERE / "enc33.py"), "exec"), E.__dict__)
