"""p.174 #4 版型記憶在真實單據上驗證：SROIE 同一家店的多張收據（真實掃描，品項數不同 → 位置會變）。
python exp_template_sroie.py <runs/SROIE>
  記憶 = 每家店（GT 公司名稱相同）第一張（用 GT 找出各欄位所在的候選 = 使用者在網頁按「記住此版型」）；測試 = 同一家店的其他張。
  另外量：只有一張的店（記憶裡沒有它的版型）會不會被誤認成別家的版型（門檻 0.70，Phase 15 在 FATURA 上定的）。
  比較：E4（規則 ＋ 排序器，現行）vs 版型記憶（配對成功的欄位用轉移的值，其他沿用 E4）；比對法與 eval_all 相同（eval_foreign.match）。"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "webapp"))
import schema as S                                    # noqa: E402
import template_memory as T                           # noqa: E402
from fusion import key_text                           # noqa: E402

src = (PROJ / "phase14_results" / "eval_foreign.py").read_text(encoding="utf-8").split("report = {}")[0]
for a in ("W = Path(sys.argv[1]); sys.path.insert(0, str(W))", 'root = Path(sys.argv[2]); S = sys.argv[3] if len(sys.argv) > 3 else "E4"',
          "out_path = Path(sys.argv[4]) if len(sys.argv) > 4 else None"):
    src = src.replace(a, "")
ns = {}
exec(compile(src, "eval_foreign_head", "exec"), ns)
match = ns["match"]

root = Path(sys.argv[1])
docs = {}
for p in sorted(root.glob("*.json")):
    if p.name.endswith(".e5p.json"):
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    if not d["pages"]:
        continue
    # 同一個「版型」：SROIE = 同一家店（GT 公司名稱）；FATURA = 同一個版型編號
    grp = d["cluster"] if root.name == "FATURA" else key_text((d["slots"].get("seller") or [""])[0])
    docs[p.stem] = {"res": d["pages"][0], "gt": {k: [v for v in vs if v] for k, vs in d["slots"].items()}, "vendor": grp}
by_v = defaultdict(list)
for k in sorted(docs):
    by_v[docs[k]["vendor"]].append(k)
multi = {v: ks for v, ks in by_v.items() if len(ks) >= 2 and v}
print(f"{root.name} 評測文件 {len(docs)}；店家 / 版型 {len(by_v)}；有 ≥ 2 張的 {len(multi)}（共 {sum(len(x) for x in multi.values())} 張）")


def items(res, cands, slot):
    return T.slot_items(res, cands, T.KIND.get(slot, "text"), S.numbers, S.parse_date)


memory = []
for v, ks in multi.items():
    m = docs[ks[0]]
    cands = S.collect(m["res"], "E4")
    slot_c = {}
    for slot, gts in m["gt"].items():
        if not gts:
            continue
        hit = next((c for val, c in items(m["res"], cands, slot)
                    if any(match(slot, T.slot_value(slot, val, c, S.clean_text), g)[1] for g in gts)), None)
        if hit:
            slot_c[slot] = hit
    e = T.learn(m["res"], slot_c); e["vendor"] = v; e["doc"] = ks[0]
    memory.append(e)
mem_docs = {e["doc"] for e in memory}
learned = defaultdict(int)
for e in memory:
    for s in e["slots"]:
        learned[s] += 1
print(f"記憶 {len(memory)} 筆；學到的欄位：{dict(learned)}")

MODES = ("E4", "memory", "fill", "policy")           # fill：只補 E4 沒有值的欄位；policy：表頭欄位覆蓋、金額 / 地址只補空的（template_memory.FILL_ONLY）
stats = {g: {m: defaultdict(lambda: [0, 0]) for m in MODES} for g in ("same", "single")}
match_stats = {"same_ok": 0, "same_wrong": 0, "same_none": 0, "single_false": 0, "single_none": 0}
sims_same, sims_diff = [], []
for k, d in docs.items():
    if k in mem_docs:
        continue
    grp = "same" if d["vendor"] in multi else "single"
    res = d["res"]
    base = {s["key"]: s.get("value") for s in S.extract_schema(res, "E4")["slots"]}
    entry, sim = T.match(res, memory)
    sig = T.signature(res)
    for e in memory:
        (sims_same if e["vendor"] == d["vendor"] else sims_diff).append(T.cosine(sig, np.asarray(e["sig"], np.float32)))
    if grp == "same":
        match_stats["same_ok" if entry and entry["vendor"] == d["vendor"] else ("same_wrong" if entry else "same_none")] += 1
    else:
        match_stats["single_false" if entry else "single_none"] += 1
    mem, fill, pol = dict(base), dict(base), dict(base)
    if entry:
        cands = S.collect(res, "E4")
        tr = T.transfer(res, entry, {s: items(res, cands, s) for s in entry["slots"]})
        for slot, (val, c, dist) in tr.items():
            mem[slot] = T.slot_value(slot, val, c, S.clean_text)
            if base.get(slot) is None:
                fill[slot] = mem[slot]
            if base.get(slot) is None or slot not in T.FILL_ONLY:
                pol[slot] = mem[slot]
    for slot, gts in d["gt"].items():
        if not gts:
            continue
        for m, out in (("E4", base), ("memory", mem), ("fill", fill), ("policy", pol)):
            st = stats[grp][m][slot]
            st[1] += 1
            st[0] += int(any(match(slot, out.get(slot), g)[0] for g in gts))
print(f"版型配對：同一家店的測試單 正確 {match_stats['same_ok']}、配錯 {match_stats['same_wrong']}、沒配到 {match_stats['same_none']}；"
      f"只有一張的店 誤配 {match_stats['single_false']}、沒配 {match_stats['single_none']}")
print(f"相似度：同店 平均 {np.mean(sims_same):.3f}（最小 {np.min(sims_same):.3f}）；不同店 平均 {np.mean(sims_diff):.3f}（最大 {np.max(sims_diff):.3f}）")
out = {"n_docs": len(docs), "n_vendors_multi": len(multi), "learned": dict(learned), "match": match_stats,
       "sim_same_mean": float(np.mean(sims_same)), "sim_same_min": float(np.min(sims_same)),
       "sim_diff_mean": float(np.mean(sims_diff)), "sim_diff_max": float(np.max(sims_diff)), "acc": {}}
for grp in ("same", "single"):
    for m in MODES:
        sc = stats[grp][m]
        ok = sum(a for a, b in sc.values()); n = sum(b for a, b in sc.values())
        out["acc"][f"{grp}/{m}"] = {"ok": ok, "n": n, "by_slot": {s: v for s, v in sc.items()}}
        print(f"  {grp:<6} {m:<7} {ok}/{n} = {ok / max(1, n):.1%}   " + "  ".join(f"{s} {a}/{b}" for s, (a, b) in sorted(sc.items())))
(HERE / f"exp_template_{root.name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
