"""Phase 33（201）：驗收計分（PROTOCOL9 §3、§4；判定寫死在這裡，不看結果改）。
python -I final33.py --set 國內=<答案 json>|<pages_f.jsonl>|<raw.pt>[|<對照系統的配對 json>] --set 國外=… [--seen <訓練資料裡出現過的上傳者的文件 id json>] --out <結果 json>
  答案 json：{"docs": {文件 id: {"pairs": [{"key", "value"}…]}}}；pages_f 的 doc = 文件 id 或「前綴_文件 id」
  對照 json：{文件 id: {"pairs": [{"key", "value"}…], "lines": [{"text", "box"}…]}}
三段：① 讀字 = key 與值都一字不差出現在 OCR 行裡的答案組數比例；② 讀得到時的配對正確率；③ 端到端嚴格召回 R、精確 P、F1 = 2PR / (P + R)。
次要指標（不影響判定）：只輸出信心 p ≥ 0.9 / 0.99 / 0.999 的配對時的精確率與召回率（門檻固定，不挑）。
信賴區間：以文件為單位重抽 2,000 次的 2.5% 與 97.5% 分位數。達標 = R ≥ 90% 而且 P ≥ 90%（合計；國內、國外各自也寫）。
人類參考線（PROTOCOL9 補充 j；不影響判定）：合計 F1 的區間整個高於 82 → 高於；整個低於 → 低於；其他 → 分不出高低。"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]
from accept33 import doc, score                           # noqa: E402


CONF = (0.9, 0.99, 0.999)
HUMAN = 82.0                                               # 三組真人標同一批表單的平均嚴格一致率（human33.py agree）


def rates(t):
    r, p = 100 * t[0] / max(1, t[2]), 100 * t[0] / max(1, t[1])
    return {"讀字": 100 * t[3] / max(1, t[2]), "讀得到時配對": 100 * t[4] / max(1, t[3]), "召回": r, "精確": p, "F1": 2 * r * p / max(1e-9, r + p)}


def boot(rows, base=None, n=2000):
    """rows：每份文件的 (抓對, 輸出, 答案, 讀得到, 讀得到而且抓對)；給 base（同樣順序）→ 差的區間"""
    rng, S = random.Random(20261224), defaultdict(list)
    for _ in range(n):
        ix = [rng.randrange(len(rows)) for _ in rows]
        a = rates([sum(rows[i][c] for i in ix) for c in range(5)]); b = rates([sum(base[i][c] for i in ix) for c in range(5)]) if base else None
        for k, v in a.items():
            S[k].append(v - (b[k] if b else 0))
    return {k: (sorted(v)[int(0.025 * n)], sorted(v)[int(0.975 * n) - 1]) for k, v in S.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True); ap.add_argument("--seen", default=""); ap.add_argument("--out", required=True)
    a = ap.parse_args(_a[1:])
    import torch
    from post33 import decode, labels
    L, D = labels(), []                                    # D：每份文件一列
    for s in a.set:
        name, rest = s.split("=", 1); gt, pages, raw, *b = rest.split("|")
        G = json.loads(Path(gt).read_text(encoding="utf-8"))["docs"]; R = torch.load(raw, weights_only=False); B = json.loads(Path(b[0]).read_text(encoding="utf-8")) if b else None
        P = defaultdict(list)
        for l in open(pages, encoding="utf-8"):
            r = json.loads(l); c = [r["doc"], re.sub(r"#p\d+$", "", r["doc"])]; P[next((d for d in (*c, *[x.split("_", 1)[-1] for x in c]) if d in G), None)].append(r)
        if P.pop(None, None):
            print(f"{name}：先讀過、但答案沒有收的影像不計（收不收只看圖決定，PROTOCOL9 補充 g）")
        miss = [d for d in G if d not in P]
        if miss:
            print(f"注意：{name} 有 {len(miss)} 份沒有系統輸出（算全部漏抓）：{miss}")
        for d, x in G.items():
            rs = P.get(d, []); lines = [l for r in rs for l in r["lines"]]; pr = [p for r in rs for p in decode(r, R[f"{r['ds']}|{r['id']}"], L=L)]
            g = doc(x["pairs"], lines); z = score(g, pr); q = {"set": name, "doc": d, "stratum": d.split("_")[0], "n": list(z[:5]), "pred": [{k: p[k] for k in ("key", "value", "p")} for p in pr]}
            q["conf"] = [list(score(g, [p for p in pr if p["p"] >= t])[:2]) for t in CONF]
            if B is not None:
                y = B.get(d, {"pairs": [], "lines": []}); q["base"] = list(score(doc(x["pairs"], y["lines"]), y["pairs"])[:5])
            D.append(q)
    seen = set(json.loads(Path(a.seen).read_text(encoding="utf-8"))) if a.seen else None
    names = list(dict.fromkeys(q["set"] for q in D))
    V = [("合計", D)] + [(n, [q for q in D if q["set"] == n]) for n in names] + [(f"{n}／{s}", [q for q in D if q["set"] == n and q["stratum"] == s]) for n in names for s in sorted({q["stratum"] for q in D if q["set"] == n})]
    if seen is not None:
        V += [("上傳者沒有出現在訓練資料", [q for q in D if q["doc"] not in seen])]
    out = {}
    for n, Q in V:
        t = [sum(q["n"][c] for q in Q) for c in range(5)]; r = rates(t); ci = boot([q["n"] for q in Q]) if len(Q) > 4 else None
        f = lambda k: f"{r[k]:.1f}" + (f" [{ci[k][0]:.1f}, {ci[k][1]:.1f}]" if ci else "")     # noqa: E731
        print(f"{n}：{len(Q)} 份 {t[2]} 組｜① 讀字 {f('讀字')}｜② 讀得到時配對 {f('讀得到時配對')}（{t[4]}/{t[3]}）｜③ 召回 {f('召回')}、精確 {f('精確')}、F1 {f('F1')}")
        cv = [[sum(q["conf"][i][c] for q in Q) for c in range(2)] for i in range(len(CONF))]
        if n in ("合計", *names):
            print("      只輸出有把握的：" + "、".join(f"p ≥ {c}：精確 {100 * h / max(1, m):.1f}、召回 {100 * h / max(1, t[2]):.1f}" for c, (h, m) in zip(CONF, cv)))
        out[n] = {"文件": len(Q), "組數": t, "分數": r, "區間": ci, "有把握": cv}
        if all("base" in q for q in Q):
            b = [sum(q["base"][c] for q in Q) for c in range(5)]; rb = rates(b); d = boot([q["n"] for q in Q], [q["base"] for q in Q]) if len(Q) > 4 else None
            print("      部署中的系統：" + "、".join(f"{k} {v:.1f}" for k, v in rb.items()) + ("｜差（F1）{:+.1f} [{:+.1f}, {:+.1f}]".format(r["F1"] - rb["F1"], *d["F1"]) if d else "")); out[n]["對照"] = {"組數": b, "分數": rb, "差的區間": d}
    for n in ["合計", *names]:                              # PROTOCOL9 §4
        r = out[n]["分數"]; ok = r["召回"] >= 90 and r["精確"] >= 90
        print(f"判定 {n}：" + ("達標" if ok else f"沒達標（端到端召回 {r['召回']:.1f}、精確 {r['精確']:.1f}）" + ("；讀得到時的配對率有到 90%" if r["讀得到時配對"] >= 90 else "")))
        out[n]["達標"] = ok
    if out["合計"]["區間"]:                                 # PROTOCOL9 補充 j
        lo, hi = out["合計"]["區間"]["F1"]; h = "高於" if lo > HUMAN else "低於" if hi < HUMAN else "分不出高低"
        print(f"人類參考線 {HUMAN:.0f}：{h}（F1 {out['合計']['分數']['F1']:.1f} [{lo:.1f}, {hi:.1f}]）"); out["合計"]["人類參考線"] = {"線": HUMAN, "結果": h}
    Path(a.out).write_text(json.dumps({"結果": out, "文件": D}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
