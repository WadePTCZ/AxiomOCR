"""Phase 33（305）：第三輪驗收計分（PROTOCOL10）。指標、達標標準、人類參考線、信賴區間和 final33.py 相同（直接用它的函式）；不同處只有：系統輸出是 pair34.py 的配對 json（已經解碼、驗證過）。
python -I final34.py --set 國內=<答案 json>|<pages_f.jsonl>|<pairs34.json>[|<對照系統的配對 json>] --set 國外=… --out <結果 json>
  答案 json：{"docs": {文件 id: {"pairs": [{"key", "value"}…], "group": 國家組或種類, "table": 有沒有品項表（≥ 2 列）, "hand": 有沒有手寫}}}
另外報（PROTOCOL10 §4）：每份文件各算一次 F1 再平均；有／沒有品項表；有手寫的；只輸出 q ≥ 0.5／0.8／0.9／0.95 時的精確率與召回率（門檻固定，不挑）。
達標 = 嚴格召回 ≥ 90% 而且精確 ≥ 90%（照組數加總；合計，國內、國外各自也寫）。"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]
from accept33 import doc, score                           # noqa: E402
from final33 import HUMAN, boot, rates                    # noqa: E402

CONF = (0.5, 0.8, 0.9, 0.95)
SAME = str.maketrans({**dict.fromkeys("’‘‛´`′", "'"), **dict.fromkeys("“”„‟«»″", '"'), **dict.fromkeys("–—−‐‑", "-"), **dict.fromkeys("・•‧˙", "·")})      # 同一個符號的不同字形（掃描圖上分不出來）→ 答案、系統、讀字三邊都換成同一個（PROTOCOL10 §4b）
same = lambda L, *K: [{**x, **{k: (x[k] or "").translate(SAME) for k in K}} for x in L]                                      # noqa: E731


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--set", action="append", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(_a[1:]); D = []
    for s in a.set:
        name, rest = s.split("=", 1); gt, pages, pairs, *b = rest.split("|"); G = json.loads(Path(gt).read_text(encoding="utf-8"))["docs"]; S = json.loads(Path(pairs).read_text(encoding="utf-8")); B = json.loads(Path(b[0]).read_text(encoding="utf-8")) if b else None; P = defaultdict(list)
        for r in map(json.loads, open(pages, encoding="utf-8")):
            P[re.sub(r"#p\d+$", "", r["doc"])].append(r)
        if x := [d for d in P if d not in G]: print(f"{name}：先讀過、但答案沒有收的影像不計：{len(x)} 張")
        if x := [d for d in G if d not in P]: print(f"注意：{name} 有 {len(x)} 份沒有系統輸出（算全部漏抓）：{x}")
        for d, x in G.items():
            g = doc(same(x["pairs"], "key", "value"), same([l for r in P[d] for l in r["lines"]], "text")); pr = same([p for r in P[d] for p in S.get(r["id"], [])], "key", "value")
            q = {"set": name, "doc": d, "group": x.get("group", ""), "table": x.get("table"), "hand": x.get("hand"), "n": list(score(g, pr)[:5]), "pred": [{k: p[k] for k in ("key", "value", "q")} for p in pr], "conf": [list(score(g, [p for p in pr if p["q"] >= t])[:2]) for t in CONF]}
            if B is not None: y = B.get(d, {"pairs": [], "lines": []}); q["base"] = list(score(doc(same(x["pairs"], "key", "value"), same(y["lines"], "text")), same(y["pairs"], "key", "value"))[:5])
            D.append(q)
    names = list(dict.fromkeys(q["set"] for q in D)); V = [("合計", D)] + [(n, [q for q in D if q["set"] == n]) for n in names] + [(f"{n}／{g}", [q for q in D if q["set"] == n and q["group"] == g]) for n in names for g in sorted({q["group"] for q in D if q["set"] == n and q["group"]})]
    V += [(t, [q for q in D if q[k] is v]) for t, k, v in (("有品項表", "table", True), ("沒有品項表", "table", False), ("有手寫", "hand", True))]; out = {}
    for n, Q in V:
        if not Q: continue
        t = [sum(q["n"][c] for q in Q) for c in range(5)]; r = rates(t); ci = boot([q["n"] for q in Q]) if len(Q) > 4 else None; m = sum(rates(q["n"])["F1"] for q in Q) / len(Q); f = lambda k: f"{r[k]:.1f}" + (f" [{ci[k][0]:.1f}, {ci[k][1]:.1f}]" if ci else "")     # noqa: E731
        print(f"{n}：{len(Q)} 份 {t[2]} 組｜① 讀字 {f('讀字')}｜② 讀得到時配對 {f('讀得到時配對')}（{t[4]}/{t[3]}）｜③ 召回 {f('召回')}、精確 {f('精確')}、F1 {f('F1')}｜每份平均 F1 {m:.1f}"); cv = [[sum(q["conf"][i][c] for q in Q) for c in range(2)] for i in range(len(CONF))]
        if n in ("合計", *names): print("      只輸出有把握的：" + "、".join(f"q ≥ {c}：精確 {100 * h / max(1, k):.1f}、召回 {100 * h / max(1, t[2]):.1f}" for c, (h, k) in zip(CONF, cv)))
        out[n] = {"文件": len(Q), "組數": t, "分數": r, "區間": ci, "每份平均F1": m, "有把握": cv}
        if all("base" in q for q in Q):
            b = [sum(q["base"][c] for q in Q) for c in range(5)]; rb = rates(b); d = boot([q["n"] for q in Q], [q["base"] for q in Q]) if len(Q) > 4 else None
            print("      部署中的系統：" + "、".join(f"{k} {v:.1f}" for k, v in rb.items()) + ("｜差（F1）{:+.1f} [{:+.1f}, {:+.1f}]".format(r["F1"] - rb["F1"], *d["F1"]) if d else "")); out[n]["對照"] = {"組數": b, "分數": rb, "差的區間": d}
    for n in ["合計", *names]:
        r = out[n]["分數"]; ok = r["召回"] >= 90 and r["精確"] >= 90; out[n]["達標"] = ok
        print(f"判定 {n}：" + ("達標" if ok else f"沒達標（端到端召回 {r['召回']:.1f}、精確 {r['精確']:.1f}）"))
    if out["合計"]["區間"]:
        lo, hi = out["合計"]["區間"]["F1"]; h = "高於" if lo > HUMAN else "低於" if hi < HUMAN else "分不出高低"
        print(f"人類參考線 {HUMAN:.0f}：{h}（F1 {out['合計']['分數']['F1']:.1f} [{lo:.1f}, {hi:.1f}]）"); out["合計"]["人類參考線"] = {"線": HUMAN, "結果": h}
    Path(a.out).write_text(json.dumps({"結果": out, "文件": D}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
