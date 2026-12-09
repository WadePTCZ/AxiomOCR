"""Phase 20 / 118: LiLT + XLM-RoBERTa-base (MIT; nielsr/lilt-xlm-roberta-base) seller-line classifier
vs the HistGradientBoosting seller-line ranker (webapp/seller_rank.py, v1 = webapp/data/seller_ranker.pkl).
Same candidate lines (seller_rank.candidates), same labels (train_lines.seller_label), same training docs (train_lines.py)
and same eval docs / scoring (Phase 17 caches, eval_foreign.match = key_text exact match), paired per document.
Token classification: class 1 = every token of the labelled seller line (+ of the next line when the best label match was
"line + next line"); line score = mean class-1 probability of the line's tokens; pick = argmax line, returned as a single
line exactly like SellerRanker.pick, so the string comparison is like-for-like.
  python -I lilt_seller.py gbdt   -> data stats + GBDT v1 per-doc eval only (cached in gbdt_v1_eval.json)
  python -I lilt_seller.py        -> + LiLT fine-tune (GPU), eval, McNemar, GPU latency
                                     -> lilt_seller.json, lilt_seller_docs.json, finetuned/
The downloaded checkpoint in models/ is treated as data: safetensors only, trust_remote_code=False, offline."""
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.setdefault("KV_MODE", "conf")            # as in train_lines.py's eval (affects extract_schema only)

import numpy as np                                    # noqa: E402
from rapidfuzz import fuzz                            # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent.parent
sys.path.insert(0, str(PROJ / "webapp")); sys.path.insert(0, str(PROJ / "phase14_results"))
import kv_link                                        # noqa: E402
import seller_rank as SR                              # noqa: E402
from schema import clean_text                         # noqa: E402

# eval_foreign.match, obtained exactly as train_lines.py does
src = (PROJ / "phase14_results" / "eval_foreign.py").read_text(encoding="utf-8")
head = src.split("report = {}")[0].replace("W = Path(sys.argv[1]); sys.path.insert(0, str(W))", "")
head = head.replace("root = Path(sys.argv[2]); S = sys.argv[3] if len(sys.argv) > 3 else \"E4\"", "")
head = head.replace("out_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None", "")
ns = {}
exec(compile(head, "eval_foreign_head", "exec"), ns)
match = ns["match"]

FATURA_TEST = {50, 7, 32, 39, 2, 12, 4, 49, 10, 25}
RUNS = PROJ / "phase17_results" / "runs"
DSETS = ("SROIE", "WildReceipt", "FATURA")
BASE = HERE / "models"                                # downloaded nielsr/lilt-xlm-roberta-base (pinned revision below)
REVISION = "39325597c4aa6698a50323f444013287bae52e67"
CKPT = HERE / "finetuned"
V1_PKL = PROJ / "webapp" / "data" / "seller_ranker.pkl"
GBDT_CACHE = HERE / "gbdt_v1_eval.json"
# hyper-parameters fixed before the first run; the last epoch is the reported model (per-epoch eval = diagnostics only)
SEED, EPOCHS, LR, BS, MAX_LEN, WARMUP, WD, EVAL_BS = 42, 5, 5e-5, 8, 512, 0.1, 0.01, 32
nz = lambda t: re.sub(r"[^0-9a-z一-鿿]", "", (t or "").lower())
lines_of = lambda page: [{"box": l["box"], "text": l["text"]} for l in page.get("lines") or [] if l.get("box") and l.get("text")]
slim = lambda page: {"width": page.get("width"), "height": page.get("height"), "lines": page.get("lines") or []}


def seller_label(cands, gt):                          # verbatim from train_lines.py
    best = (0, -1)
    for i, l in enumerate(cands):
        best = max(best, (fuzz.ratio(nz(gt), nz(l["text"])), i))
        if i + 1 < len(cands):
            best = max(best, (fuzz.ratio(nz(gt), nz(l["text"] + cands[i + 1]["text"])), i))
    return best[1] if best[0] >= 80 else -1


def uses_next(cands, gt, k):
    """The best (ratio, index) tuple for index k came from 'line k + line k+1' (strictly better than line k alone)."""
    return 0 <= k < len(cands) - 1 and \
        fuzz.ratio(nz(gt), nz(cands[k]["text"] + cands[k + 1]["text"])) > fuzz.ratio(nz(gt), nz(cands[k]["text"]))


def train_docs():
    """train_lines.py's training docs (de-duplicated; eval docs and the 10 FATURA test templates excluded) with a seller label."""
    eval_sroie = {p.stem for p in (RUNS / "SROIE").glob("*.json") if not p.name.endswith(".e5p.json")}
    eval_wr = {p.stem.split("_", 1)[1] for p in (RUNS / "WildReceipt").glob("*.json") if not p.name.endswith(".e5p.json")}
    docs = {}
    for ds in DSETS:
        for g in sorted((PROJ / "phase15_results" / "foreign_train" / ds).glob("*.gt.json")):
            did = g.name[:-len(".gt.json")]
            pf = g.with_name(did + ".json")
            if "(" in did or not pf.exists():
                continue
            docs[(ds, did)] = (json.loads(pf.read_text(encoding="utf-8"))[0], json.loads(g.read_text(encoding="utf-8"))["gt"])
        for f in sorted((PROJ / "phase20_results" / "train_ocr" / ds).glob("*.json")) if (PROJ / "phase20_results" / "train_ocr" / ds).exists() else []:
            d = json.loads(f.read_text(encoding="utf-8"))
            did = f.stem.split("_", 1)[1] if ds == "WildReceipt" else f.stem
            docs.setdefault((ds, did), ({"width": d["width"], "height": d["height"], "lines": d["lines"]}, d["gt"]))
    docs = {k: v for k, v in docs.items() if not (k[0] == "SROIE" and k[1] in eval_sroie or k[0] == "WildReceipt" and k[1] in eval_wr or
                                                 k[0] == "FATURA" and int(re.match(r"T(\d+)_", k[1]).group(1)) in FATURA_TEST)}
    out = []
    for (ds, did), (page, gt) in docs.items():
        g = (gt.get("seller") or [None])[0]
        cands = SR.candidates(page)
        k = seller_label(cands, g) if g else -1
        if k < 0:
            continue
        out.append({"ds": ds, "doc": did, "page": slim(page), "cands": cands, "k": k,
                    "pos": {k, k + 1} if uses_next(cands, g, k) else {k}})
    return out


def eval_docs():
    """Phase 17 eval caches, same filtering as train_lines.py (first page; docs with a GT seller)."""
    out = []
    for ds in DSETS:
        for p in sorted((RUNS / ds).glob("*.json")):
            if p.name.endswith(".e5p.json"):
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            if not d["pages"]:
                continue
            gs = [v for v in d["slots"].get("seller") or [] if v]
            if gs:
                page = slim(d["pages"][0])
                out.append({"ds": ds, "doc": p.stem, "page": page, "gt": gs, "cands": SR.candidates(page)})
    return out


def is_ok(text, gts):
    return text is not None and any(match("seller", clean_text(text), g)[0] for g in gts)


def eval_gbdt_v1(evals):
    v1 = SR.SellerRanker(V1_PKL)
    rows, t_pairs, t_pick = [], 0.0, 0.0
    for e in evals:
        t0 = time.perf_counter()
        kvp = kv_link.pairs(lines_of(e["page"]))
        t1 = time.perf_counter()
        r = v1.pick(e["page"], kvp)
        t2 = time.perf_counter()
        t_pairs += t1 - t0; t_pick += t2 - t1
        txt = r[0]["text"] if r else None
        rows.append({"ds": e["ds"], "doc": e["doc"], "v1": txt, "v1_ok": bool(is_ok(txt, e["gt"]))})
    return {"thr": v1.thr, "rows": rows, "sec_kv_pairs_total": round(t_pairs, 2), "sec_features_predict_total": round(t_pick, 2)}


# ---------------------------------------------------------------- LiLT encoding / scoring
def norm_box(b, W, H):
    x0, y0, x1, y1 = (min(1000, max(0, int(round(v)))) for v in (b[0] * 1000 / W, b[1] * 1000 / H, b[2] * 1000 / W, b[3] * 1000 / H))
    return [x0, y0, max(x0, x1), max(y0, y1)]


def encode(tok, page, cands, pos=None):
    """Candidate lines in reading order -> words (whitespace split) with the line box (0-1000) -> tokens (truncated to MAX_LEN)."""
    W, H = max(1, page.get("width") or 1), max(1, page.get("height") or 1)
    words, wline, wbox = [], [], []
    for li, l in enumerate(cands):
        b = norm_box(l["box"], W, H)
        for w in l["text"].split():
            words.append(w); wline.append(li); wbox.append(b)
    enc = tok(words, is_split_into_words=True, truncation=True, max_length=MAX_LEN)
    ids, wid = enc["input_ids"], enc.word_ids()
    line = [wline[w] if w is not None else -1 for w in wid]
    bbox = [wbox[w] if w is not None else ([1000] * 4 if t == tok.sep_token_id else [0] * 4) for t, w in zip(ids, wid)]
    last = max((w for w in wid if w is not None), default=-1)
    ex = {"ids": ids, "bbox": bbox, "line": line, "n_lines": len(cands), "truncated": last < len(words) - 1}
    if pos is not None:
        ex["labels"] = [-100 if li < 0 else int(li in pos) for li in line]
    return ex


def collate(exs, dev, pad_id, with_labels=False):
    import torch
    L = max(len(e["ids"]) for e in exs)
    ids = torch.full((len(exs), L), pad_id, dtype=torch.long)
    bbox = torch.zeros((len(exs), L, 4), dtype=torch.long)
    am = torch.zeros((len(exs), L), dtype=torch.long)
    lab = torch.full((len(exs), L), -100, dtype=torch.long)
    for i, e in enumerate(exs):
        n = len(e["ids"])
        ids[i, :n] = torch.tensor(e["ids"]); bbox[i, :n] = torch.tensor(e["bbox"]); am[i, :n] = 1
        if with_labels:
            lab[i, :n] = torch.tensor(e["labels"])
    return ids.to(dev), bbox.to(dev), am.to(dev), lab.to(dev)


def line_scores(p1, line, n_lines, how="mean"):
    """Per candidate line: mean (or max) class-1 probability over its tokens; -inf for lines cut off by truncation."""
    line = np.asarray(line); m = line >= 0
    s = np.full(n_lines, -np.inf)
    if how == "mean":
        cnt = np.bincount(line[m], minlength=n_lines)
        tot = np.bincount(line[m], weights=p1[m], minlength=n_lines)
        s[cnt > 0] = tot[cnt > 0] / cnt[cnt > 0]
    else:
        for li, p in zip(line[m], p1[m]):
            s[li] = max(s[li], p)
    return s


def predict(model, exs, dev, pad_id, bs=EVAL_BS, amp=False):
    """-> per example: class-1 probability of each token (numpy)."""
    import torch
    order = sorted(range(len(exs)), key=lambda i: len(exs[i]["ids"]))
    out = [None] * len(exs)
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            ids, bbox, am, _ = collate([exs[j] for j in idx], dev, pad_id)
            with torch.autocast(dev.type, dtype=torch.bfloat16) if amp else nullcontext():
                logits = model(input_ids=ids, bbox=bbox, attention_mask=am).logits
            p1 = torch.softmax(logits.float(), -1)[..., 1].cpu().numpy()
            for r, j in enumerate(idx):
                out[j] = p1[r, :len(exs[j]["ids"])]
    return out


def mcnemar(a_ok, b_ok):
    """Exact McNemar: b = a right & b wrong, c = a wrong & b right; two-sided p = min(1, 2 P(Bin(b+c, 0.5) <= min(b, c)))."""
    from scipy.stats import binom
    b = sum(1 for x, y in zip(a_ok, b_ok) if x and not y)
    c = sum(1 for x, y in zip(a_ok, b_ok) if y and not x)
    p = 1.0 if b + c == 0 else min(1.0, 2 * float(binom.cdf(min(b, c), b + c, 0.5)))
    return {"b_lilt_right_v1_wrong": b, "c_lilt_wrong_v1_right": c, "p_exact": p}


def bench_sample(evals, k=50):
    return [evals[i] for i in random.Random(0).sample(range(len(evals)), k)]


def bench_latency(model, tok, pages, dev, amp=False, warm=5):
    """Batch 1, per page: candidates + tokenisation + forward + line scores + argmax (model already loaded)."""
    import torch
    model.eval()
    tot, fwd, ntok = [], [], []
    with torch.inference_mode():
        for it, e in enumerate(pages[:warm] + pages):
            t0 = time.perf_counter()
            cands = SR.candidates(e["page"])
            ex = encode(tok, e["page"], cands)
            ids, bbox, am, _ = collate([ex], dev, tok.pad_token_id)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            with torch.autocast(dev.type, dtype=torch.bfloat16) if amp else nullcontext():
                logits = model(input_ids=ids, bbox=bbox, attention_mask=am).logits
            p1 = torch.softmax(logits.float(), -1)[0, :, 1].cpu().numpy()
            t2 = time.perf_counter()
            int(np.argmax(line_scores(p1, ex["line"], ex["n_lines"])))
            t3 = time.perf_counter()
            if it >= warm:
                tot.append((t3 - t0) * 1000); fwd.append((t2 - t1) * 1000); ntok.append(len(ex["ids"]))
    return {"pages": len(tot), "ms_per_page_mean": round(float(np.mean(tot)), 1), "ms_per_page_median": round(float(np.median(tot)), 1),
            "ms_forward_mean": round(float(np.mean(fwd)), 1), "tokens_mean": round(float(np.mean(ntok)), 1)}


def peak_wset_gb():
    import psutil
    mi = psutil.Process().memory_info()
    return round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2)


# ---------------------------------------------------------------- main
def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    t_start = time.time()
    tr = train_docs()
    n_train = defaultdict(int); n_next = defaultdict(int)
    for x in tr:
        n_train[x["ds"]] += 1; n_next[x["ds"]] += len(x["pos"]) > 1
    print("train docs (seller label):", dict(n_train), "| label = line + next line:", dict(n_next))
    ref = json.loads((PROJ / "phase20_results" / "train_lines.json").read_text(encoding="utf-8"))
    print("train_lines.json train.seller:", ref["train"]["seller"])
    ev = eval_docs()
    n_eval = defaultdict(int)
    for e in ev:
        n_eval[e["ds"]] += 1
    print("eval docs:", dict(n_eval), f"({time.time() - t_start:.0f}s)")

    if GBDT_CACHE.exists():
        g1 = json.loads(GBDT_CACHE.read_text(encoding="utf-8"))
    else:
        t0 = time.time()
        g1 = eval_gbdt_v1(ev)
        g1["sec_total"] = round(time.time() - t0, 1)
        GBDT_CACHE.write_text(json.dumps(g1, ensure_ascii=False), encoding="utf-8")
    assert [(r["ds"], r["doc"]) for r in g1["rows"]] == [(e["ds"], e["doc"]) for e in ev]
    for ds in DSETS:
        oks = [r["v1_ok"] for r in g1["rows"] if r["ds"] == ds]
        print(f"GBDT v1 {ds}: {np.mean(oks):.4f} (n={len(oks)}; train_lines.json {ref['eval'][ds]['seller_old']})")
    print(f"GBDT v1 eval: kv_link.pairs {g1['sec_kv_pairs_total']}s, features+predict {g1['sec_features_predict_total']}s")
    if mode == "gbdt":
        return

    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoTokenizer, LiltForTokenClassification
    assert torch.cuda.is_available(), "no CUDA device (RTX 5060 Ti absent?)"
    dev = torch.device("cuda")
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True, trust_remote_code=False)
    assert len(tok) == 250002
    t0 = time.time()
    tr_ex = [encode(tok, x["page"], x["cands"], x["pos"]) for x in tr]
    ev_ex = [encode(tok, e["page"], e["cands"]) if e["cands"] else None for e in ev]
    t_enc = time.time() - t0
    keep = [i for i, ex in enumerate(tr_ex) if any(l == 1 for l in ex["labels"])]
    dropped = defaultdict(int)
    for i in set(range(len(tr))) - set(keep):
        dropped[tr[i]["ds"]] += 1
    print(f"encoded in {t_enc:.1f}s; train docs dropped (seller line cut by {MAX_LEN}-token truncation): {dict(dropped)}")
    tr_k = [tr_ex[i] for i in keep]
    w_ds = {ds: len(tr_k) / (len(n_train) * sum(1 for i in keep if tr[i]["ds"] == ds)) for ds in n_train}
    w_k = [w_ds[tr[i]["ds"]] for i in keep]
    print("per-doc loss weight (equal total weight per dataset):", {k: round(v, 3) for k, v in w_ds.items()})

    def tok_stats(exs):
        ls = [len(x["ids"]) for x in exs if x is not None]
        return {"mean": round(float(np.mean(ls)), 1), "median": int(np.median(ls)), "max": int(max(ls)),
                "truncated_pages": int(sum(x["truncated"] for x in exs if x is not None))}

    model = LiltForTokenClassification.from_pretrained(BASE, num_labels=2, local_files_only=True, trust_remote_code=False,
                                                       use_safetensors=True).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    decay = [p for n, p in model.named_parameters() if not any(k in n for k in ("bias", "LayerNorm"))]
    no_decay = [p for n, p in model.named_parameters() if any(k in n for k in ("bias", "LayerNorm"))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WD}, {"params": no_decay, "weight_decay": 0.0}], lr=LR)
    spe = math.ceil(len(tr_k) / BS); total = EPOCHS * spe; warm = max(1, int(WARMUP * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    rng = np.random.default_rng(SEED)
    valid_ev = [i for i, x in enumerate(ev_ex) if x is not None]

    def evaluate(how="mean"):
        probs = predict(model, [ev_ex[i] for i in valid_ev], dev, tok.pad_token_id)
        picks = [None] * len(ev)
        for i, p1 in zip(valid_ev, probs):
            s = line_scores(p1, ev_ex[i]["line"], ev_ex[i]["n_lines"], how)
            j = int(np.argmax(s))
            picks[i] = (j, float(s[j]))
        return picks

    def acc_of(picks):
        oks = [is_ok(ev[i]["cands"][p[0]]["text"] if p else None, ev[i]["gt"]) for i, p in enumerate(picks)]
        return oks, {ds: round(float(np.mean([o for o, e in zip(oks, ev) if e["ds"] == ds])), 4) for ds in DSETS}

    torch.cuda.reset_peak_memory_stats()
    t_train, ep_log = 0.0, []
    step = 0
    for ep in range(EPOCHS):
        model.train()
        t_ep = time.time(); losses = []
        order = rng.permutation(len(tr_k))
        for i in range(0, len(order), BS):
            idx = order[i:i + BS]
            ids, bbox, am, lab = collate([tr_k[j] for j in idx], dev, tok.pad_token_id, with_labels=True)
            w = torch.tensor([w_k[j] for j in idx], device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=ids, bbox=bbox, attention_mask=am).logits
            ce = F.cross_entropy(logits.float().transpose(1, 2), lab, reduction="none", ignore_index=-100)
            valid = (lab != -100).float()
            loss = ((ce * valid).sum(1) / valid.sum(1).clamp(min=1) * w).sum() / len(idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            losses.append(loss.item()); step += 1
            if step % 50 == 0:
                print(f"  ep {ep + 1} step {step}/{total} loss {np.mean(losses[-50:]):.4f} lr {sched.get_last_lr()[0]:.2e}")
        torch.cuda.synchronize()
        dt = time.time() - t_ep; t_train += dt
        _, acc = acc_of(evaluate())
        ep_log.append({"epoch": ep + 1, "train_loss": round(float(np.mean(losses)), 4), "sec": round(dt, 1), "eval_acc_diag": acc})
        print(f"epoch {ep + 1}: loss {np.mean(losses):.4f} ({dt:.0f}s) | eval (diagnostic) {acc}")
    peak_vram_train = torch.cuda.max_memory_allocated() / 2**30

    # ---- final eval (fp32) and paired comparison with GBDT v1
    picks = evaluate("mean")
    oks, acc = acc_of(picks)
    _, acc_max = acc_of(evaluate("max"))
    v1_ok = [r["v1_ok"] for r in g1["rows"]]
    report, docs_out = {}, []
    for i, e in enumerate(ev):
        p = picks[i]
        txt = e["cands"][p[0]]["text"] if p else None
        oracle = any(is_ok(c["text"], e["gt"]) for c in e["cands"])
        ex = ev_ex[i]
        has_tok = set(ex["line"]) if ex else set()
        oracle_cut = oracle and not any(is_ok(c["text"], e["gt"]) for li, c in enumerate(e["cands"]) if li in has_tok)
        docs_out.append({"ds": e["ds"], "doc": e["doc"], "gt": e["gt"][0], "v1": g1["rows"][i]["v1"], "v1_ok": v1_ok[i],
                         "lilt": txt, "lilt_ok": bool(oks[i]), "lilt_score": round(p[1], 4) if p else None,
                         "oracle_single_line": oracle, "oracle_line_truncated": oracle_cut})
    for ds in DSETS + ("ALL",):
        sel = [d for d in docs_out if ds == "ALL" or d["ds"] == ds]
        tl = ref["eval"].get(ds, {})
        report[ds] = {"n": len(sel),
                      "gbdt_v1": round(float(np.mean([d["v1_ok"] for d in sel])), 4),
                      "gbdt_v1_train_lines_json": tl.get("seller_old"), "gbdt_v2_train_lines_json": tl.get("seller_new"),
                      "lilt": round(float(np.mean([d["lilt_ok"] for d in sel])), 4),
                      "lilt_maxpool_diag": acc_max.get(ds),
                      "oracle_single_line": round(float(np.mean([d["oracle_single_line"] for d in sel])), 4),
                      "oracle_line_truncated": int(sum(d["oracle_line_truncated"] for d in sel)),
                      "mcnemar_lilt_vs_v1": mcnemar([d["lilt_ok"] for d in sel], [d["v1_ok"] for d in sel]),
                      "tokens": tok_stats([ev_ex[i] for i, e in enumerate(ev) if ds == "ALL" or e["ds"] == ds])}
        r = report[ds]
        print(f"{ds:<12} n={r['n']:<5} GBDT v1 {r['gbdt_v1']:.4f} | v2 (json) {r['gbdt_v2_train_lines_json']} | LiLT {r['lilt']:.4f} "
              f"(max-pool {r['lilt_maxpool_diag']}) | oracle {r['oracle_single_line']:.4f} | McNemar {r['mcnemar_lilt_vs_v1']}")

    # ---- save checkpoint + GPU latency (batch 1)
    CKPT.mkdir(exist_ok=True)
    model.save_pretrained(CKPT)
    tok.save_pretrained(CKPT)
    sz = {f.name: f.stat().st_size for f in CKPT.iterdir() if f.is_file()}
    pages = bench_sample([e for e in ev if e["cands"]])
    torch.cuda.reset_peak_memory_stats()
    gpu_fp32 = bench_latency(model, tok, pages, dev, amp=False)
    peak_vram_inf = torch.cuda.max_memory_allocated() / 2**30
    gpu_bf16 = bench_latency(model, tok, pages, dev, amp=True)
    print("GPU latency fp32:", gpu_fp32, "| bf16:", gpu_bf16)

    out = {
        "task": "Seller (store-name) line: LiLT+XLM-R token classifier vs HistGradientBoosting ranker; same candidates / labels / splits",
        "checkpoint": {"repo": "nielsr/lilt-xlm-roberta-base", "revision": REVISION, "license": "MIT (model card); XLM-R base is MIT",
                       "weights": "model.safetensors (pytorch_model.bin not downloaded)", "params": n_params,
                       "not_used": "LayoutXLM (CC BY-NC-SA 4.0, non-commercial)"},
        "config": {"epochs": EPOCHS, "lr": LR, "batch": BS, "max_len": MAX_LEN, "warmup_frac": WARMUP, "weight_decay": WD, "seed": SEED,
                   "optimizer": "AdamW, linear warmup/decay, grad clip 1.0", "train_precision": "bf16 autocast",
                   "eval_precision": "fp32", "loss": "token CE, mean per doc, doc weight = N / (3 * N_dataset)",
                   "labels": "class 1 = all tokens of seller_label line k (+ line k+1 when 'line + next' matched better)",
                   "boxes": "line box per token, normalised 0-1000 per page; CLS/PAD [0,0,0,0], SEP [1000]*4",
                   "line_score": "mean class-1 token probability (max = diagnostic)", "pick": "argmax single line (as SellerRanker.pick)",
                   "model_selection": "none: last epoch reported; per-epoch eval accuracies are diagnostics only"},
        "train": {"docs": dict(n_train), "docs_label_line_plus_next": dict(n_next), "docs_dropped_truncation": dict(dropped),
                  "train_lines_json_docs": ref["train"]["seller"], "steps": total, "time_sec": round(t_train, 1),
                  "encode_sec": round(t_enc, 1), "peak_vram_gb": round(peak_vram_train, 2), "tokens": tok_stats(tr_ex),
                  "epochs": ep_log},
        "eval": report,
        "speed": {"gpu": {"device": torch.cuda.get_device_name(0), "fp32": gpu_fp32, "bf16_autocast": gpu_bf16,
                          "peak_vram_inference_fp32_gb": round(peak_vram_inf, 2)},
                  "gbdt_v1_cpu_eval_pass": {"pages": len(ev), "ms_per_page_kv_link_pairs": round(1000 * g1["sec_kv_pairs_total"] / len(ev), 2),
                                            "ms_per_page_features_predict": round(1000 * g1["sec_features_predict_total"] / len(ev), 2)}},
        "size": {"finetuned_files_bytes": sz, "finetuned_total_bytes": sum(sz.values()),
                 "fp16_weights_estimate_bytes": 2 * n_params, "gbdt_v1_pkl_bytes": V1_PKL.stat().st_size},
        "process_peak_working_set_gb": peak_wset_gb(),
        "env": {"torch": torch.__version__, "transformers": transformers.__version__, "python": sys.version.split()[0]},
        "wall_sec": round(time.time() - t_start, 1),
    }
    (HERE / "lilt_seller.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    (HERE / "lilt_seller_docs.json").write_text(json.dumps(docs_out, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"saved lilt_seller.json ({time.time() - t_start:.0f}s wall)")


if __name__ == "__main__":
    main()
