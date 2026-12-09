"""版型記憶實驗（P13：Unsupervised Document and Template Clustering）：FATURA 策略二的 10 個未見版型 × 每版型 5 張（Phase 14 的評測資料）。
python exp_template.py <webapp_dir> <FATURA 結果資料夾（T{k}_I{i}.json ＋ .gt.json）>
1. 無監督分群：版型簽名 → 階層式分群（k = 10）→ ARI（與真實版型比）；最近鄰：每版型 Instance0 當記憶，其餘 → 最像的記憶 → 版型對不對
2. 欄位轉移：記憶 = 每版型 Instance0（用標註找出各欄位所在的候選）；測試 = Instance1–4（40 張）
   比較：規則（KIE_MODE=rules）、規則 ＋ 排序器（hybrid）、版型記憶（轉移；轉不到的欄位用 hybrid 補）"""
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
W = Path(sys.argv[1]); sys.path.insert(0, str(W))
import schema as S                                  # noqa: E402
import kie_ranker as K                              # noqa: E402
import template_memory as T                         # noqa: E402
from fusion import key_text, sellers_dist           # noqa: E402
from sklearn.cluster import AgglomerativeClustering            # noqa: E402
from sklearn.metrics import adjusted_rand_score                # noqa: E402

root = Path(sys.argv[2])
docs = {}
for gp in sorted(root.glob("*.gt.json")):
    did = gp.name[:-8]
    m = re.match(r"T(\d+)_I(\d+)", did)
    docs[did] = {"t": int(m.group(1)), "i": int(m.group(2)), "res": json.loads(gp.with_name(did + ".json").read_text(encoding="utf-8"))[0],
                 "gt": json.loads(gp.read_text(encoding="utf-8"))["gt"]}
ids = sorted(docs)

# ---------------- 1 分群
sigs = np.stack([T.signature(docs[d]["res"]) for d in ids])
lab = AgglomerativeClustering(n_clusters=len({docs[d]["t"] for d in ids}), metric="cosine", linkage="average").fit_predict(sigs)
ari = adjusted_rand_score([docs[d]["t"] for d in ids], lab)
mem_ids = [d for d in ids if docs[d]["i"] == 0]
test_ids = [d for d in ids if docs[d]["i"] != 0]
nn_ok, sims_same, sims_diff = 0, [], []
for d in test_ids:
    s = [(T.cosine(T.signature(docs[d]["res"]), T.signature(docs[m]["res"])), m) for m in mem_ids]
    best = max(s)
    nn_ok += int(docs[best[1]]["t"] == docs[d]["t"])
    for v, m in s:
        (sims_same if docs[m]["t"] == docs[d]["t"] else sims_diff).append(v)
print(f"分群（{len(ids)} 張、{len(mem_ids)} 個版型）：ARI {ari:.3f}；最近鄰版型正確 {nn_ok}/{len(test_ids)}；"
      f"相似度 同版型 {np.mean(sims_same):.3f}（最小 {np.min(sims_same):.3f}）/ 不同版型 {np.mean(sims_diff):.3f}（最大 {np.max(sims_diff):.3f}）")


# ---------------- 2 欄位轉移
def sim(a, b):
    a, b = key_text(a or ""), key_text(b or "")
    if not a or not b:
        return 0.0
    return max(0.0, 1 - (sellers_dist(b, a) if len(a) >= len(b) else sellers_dist(a, b)) / max(len(a), len(b)))


KIND = {"total": "amount", "subtotal": "amount", "tax": "amount", "date": "date", "due_date": "date", "seller": "text",
        "buyer": "text", "doc_no": "code", "seller_tax_id": "code"}


def items_of(res, cands, kind):
    if kind in ("amount", "date"):
        return K.candidates(res, cands, kind, S.numbers, S.parse_date)
    return [(c["text"], c) for c in cands if c["box"] and not c["kb_derived"] and len(c["n"]) <= 80]


def val_ok(slot, v, gts):
    for g in gts:
        if slot in ("total", "subtotal", "tax"):
            if S.amount_of(g) is not None and S.amount_of(str(v)) == S.amount_of(g):
                return True
        elif slot in ("date", "due_date"):
            if v in {p[0] for p in (S.parse_date(g, "DMY"), S.parse_date(g, "MDY")) if p}:
                return True
        elif slot in ("seller", "buyer"):
            if sim(str(v), g) >= 0.8:
                return True
        else:
            if len(key_text(g)) >= 4 and key_text(g) in key_text(str(v)):
                return True
    return False


def value_of(slot, v, c):
    if KIND[slot] in ("amount", "date"):
        return v
    if slot in ("doc_no", "seller_tax_id"):
        m = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/]*\d{3,}[A-Za-z0-9\-/]*", c["n"])
        return max(m, key=len) if m else c["n"]
    return S.clean_text(re.sub(r"^\s*(bill\s*to|buyer|sold\s*to)\s*:?\s*", "", c["text"], flags=re.I))


memory = []
for m in mem_ids:
    res, gt = docs[m]["res"], docs[m]["gt"]
    cands = S.collect(res, "E4")
    slot_c = {}
    for slot, gts in gt.items():
        if slot not in KIND:
            continue
        hit = next((c for v, c in items_of(res, cands, KIND[slot]) if val_ok(slot, value_of(slot, v, c), gts)), None)
        if hit:
            slot_c[slot] = hit
    e = T.learn(res, slot_c); e["t"] = docs[m]["t"]
    memory.append(e)

score = {k: defaultdict(lambda: [0, 0]) for k in ("rules", "hybrid", "memory")}
for d in test_ids:
    res, gt = docs[d]["res"], docs[d]["gt"]
    cands = S.collect(res, "E4")
    outs = {}
    for mode in ("rules", "hybrid"):
        os.environ["KIE_MODE"] = mode
        outs[mode] = {s["key"]: s.get("value") for s in S.extract_schema(res, "E4")["slots"]}
    entry, simv = T.match(res, memory)
    mem_vals = dict(outs["hybrid"])
    if entry:
        tr = T.transfer(res, entry, {s: items_of(res, cands, KIND[s]) for s in entry["slots"]})
        for slot, (v, c, dist) in tr.items():
            mem_vals[slot] = value_of(slot, v, c)
    outs["memory"] = mem_vals
    for slot, gts in gt.items():
        if slot not in KIND or not [g for g in gts if g]:
            continue
        for mode in score:
            v = outs[mode].get(slot)
            score[mode][slot][1] += 1
            score[mode][slot][0] += int(v is not None and val_ok(slot, v, [g for g in gts if g]))
os.environ["KIE_MODE"] = "hybrid"
print(f"欄位轉移（測試 {len(test_ids)} 張）：")
for mode, sc in score.items():
    ok = sum(a for a, b in sc.values()); n = sum(b for a, b in sc.values())
    print(f"  {mode:<7} {ok}/{n} = {ok / max(1, n):.1%}   " + "  ".join(f"{s} {a}/{b}" for s, (a, b) in sorted(sc.items())))
out = {"ari": ari, "nn_ok": nn_ok, "n_test": len(test_ids), "sim_same_mean": float(np.mean(sims_same)), "sim_diff_mean": float(np.mean(sims_diff)),
       "sim_same_min": float(np.min(sims_same)), "sim_diff_max": float(np.max(sims_diff)),
       "transfer": {m: {s: v for s, v in sc.items()} for m, sc in score.items()}}
(Path(__file__).parent / "template_fatura.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
