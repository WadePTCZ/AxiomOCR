"""Phase 33（329）：計分之後的檢查。只讀結果，不改正式分數。
python -I review35.py <驗收夾> [--final final_V3.json] [--gt tw=<json> intl=<json>] [--list <逐份清單 txt>] [--out <json>]
  ① 用同一套 doc／score 重算，要和正式結果一樣（不一樣就停）
  ② 漏掉的答案錯在哪裡、多給的輸出是什麼（只看答案、讀到的字、最後輸出）
  ③ 把長得很像的字當成相同，會差多少（只用 PROTOCOL10 §6 寫的那些字）
  ③b「內容相同」：metric33 ②（PROTOCOL8 定義的，算人對人一致率時也用它）—— 去掉標點、大小寫、重音，標籤與值都有 ≥ 80% 相同就算；不影響判定
  ④ 逐份清單：拿去和影像核對。--gt 給核對之後改過的答案 → 印「複核後」分數
分類（漏掉的答案 (k, v)，依序）：讀字 = k 或 v 沒有一字不差讀到；範圍不同 = 有一組輸出的標籤、值都和它相同或互相包含（很短的值碰巧包含不算）；標籤對、值是別的；值對、標籤是別的；沒有輸出。"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
_a, sys.argv = sys.argv, sys.argv[:1]
from accept33 import doc, score                           # noqa: E402
from final33 import rates                                 # noqa: E402
from final34 import SAME                                  # noqa: E402
from metric33 import nk, nv, score_content                # noqa: E402
from rapidfuzz import fuzz                                # noqa: E402

ALIKE = str.maketrans(dict(zip("º〜～ţşŢŞ爲衞産値啓説台裏着敎録緑眞", "°~~țșȚȘ為衛產值啟說臺裡著教錄綠真")))            # PROTOCOL10 §6「長得很像、但計分不會當成相同的字」
KIND = ("字沒有讀對", "切的範圍不同", "標籤對，值是別的", "值對，標籤是別的", "沒有輸出")


def tr(L, T, *K):
    return [{**x, **{k: (x[k] or "").translate(T) for k in K}} for x in L]


def within(a, b):
    return a in b or b in a


def cut(a, b):
    """值多一段或少一段：互相包含，而且短的那一個不是碰巧（「1」和「10」不算）"""
    m, n = sorted((len(a), len(b))); return within(a, b) and (m >= 4 or 2 * m >= n)


def loose(gs, ps, skip):
    """→ (抓對, 輸出, 答案)；不計的標籤和嚴格比對相同"""
    G = list(gs); return score_content({"ents": {(i, j): {"text": x[j]} for i, x in enumerate(G) for j in (0, 1)}, "pairs": [((i, 0), (i, 1)) for i in range(len(G))]}, [{"key": k, "value": v} for k, v in ps if (k, v) in gs or k not in skip])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--final", default=""); ap.add_argument("--gt", nargs=2, default=[]); ap.add_argument("--list", default=""); ap.add_argument("--out", default=""); a = ap.parse_args(_a[1:])
    V = Path(a.dir); third = (V / "final_V3.json").exists(); F = json.loads((V / (a.final or ("final_V3.json" if third else "final_V2.json"))).read_text(encoding="utf-8")); T0 = SAME if third else {}      # 第二輪計分時還沒有「同一個符號的不同字形算相同」這條
    F = {(q["set"], q["doc"]): q for q in F["文件"]}; new = dict(x.split("=", 1) for x in a.gt); C, E, M, R, S = defaultdict(Counter), defaultdict(Counter), Counter(), {k: [0] * 5 for k in ("正式", "長得像的字當成相同")}, {}; out = []; W = {}
    for s, z in (("tw", "國內"), ("intl", "國外")):
        G = json.loads(Path(new.get(s, V / f"{s}.gt.json")).read_text(encoding="utf-8"))["docs"]; P = defaultdict(list)
        for r in map(json.loads, open(V / s / "pages_f.jsonl", encoding="utf-8")):
            d = re.sub(r"#p\d+$", "", r["doc"]); P[next((x for x in (d, d.split("_", 1)[-1]) if x in G), None)].append(r)
        for d, x in G.items():
            q = F[z, d]; L = [l for r in P[d] for l in r["lines"]]; g = doc(tr(x["pairs"], T0, "key", "value"), tr(L, T0, "text")); n = list(score(g, q["pred"])[:5])
            if not new and n != q["n"]: sys.exit(f"{d}：重算 {n} 和正式結果 {q['n']} 不同 → 停")
            m = list(score(doc(tr(tr(x["pairs"], T0, "key", "value"), ALIKE, "key", "value"), tr(tr(L, T0, "text"), ALIKE, "text")), tr(q["pred"], ALIKE, "key", "value"))[:5])
            for k, w in (("正式", n), ("長得像的字當成相同", m)): R[k] = [i + j for i, j in zip(R[k], w)]
            if m[0] != n[0]: S[d] = m[0] - n[0]
            gs = set(g["gt"]); ps = {(nk(p["key"]), nv(p["value"])): p for p in q["pred"] if p.get("value")}; ex = [e for e in ps if e not in gs and e[0] not in g["skip"]]; near = dict(g["miss"]); T = []; used = set(); w = loose(gs, ps, g["skip"])
            for k in ("合計", z): W[k] = [i + j for i, j in zip(W.get(k, [0] * 3), w)]
            for (k, v), ka, va in zip(g["gt"], g["k"], g["v"]):
                if (k, v) in ps: continue
                rel = [e for e in ex if e[0] == k or e[1] == v or (within(e[0], k) and cut(e[1], v)) or (fuzz.ratio(e[0], k) >= 80 and fuzz.ratio(e[1], v) >= 80)]; used |= set(rel)
                c = 0 if not (ka and va) else 1 if any(within(e[0], k) and cut(e[1], v) for e in rel) else 2 if any(e[0] == k for e in rel) else 3 if any(e[1] == v for e in rel) else 4
                C[z][KIND[c]] += 1; M["標籤" if va else "值" if ka else "兩個都"] += c == 0
                T.append(f"  漏［{KIND[c]}］{k} → {v}" + ("" if c else f"（標籤{'✓' if ka else f'✗ 最像 {near.get(k, 0):.0f}'}、值{'✓' if va else f'✗ 最像 {near.get(v, 0):.0f}'}）") + ("｜系統：" + "；".join(f"{e[0]} → {e[1]}" for e in rel) if rel else ""))
            for e in ex:
                t = "和漏掉的答案有關" if e in used else "標籤在答案裡，值不是" if any(e[0] == k for k, _ in gs) else "值在答案裡，標籤不是" if any(e[1] == v for _, v in gs) else "標籤和值都不在答案裡"; E[z][t] += 1
                if e not in used: T.append(f"  多［{t}］{e[0]} → {e[1]}（{ps[e].get('q', ps[e].get('p', 0)):.2f}）")
            if T: out += [f"== {z} {d}（{x.get('group', '')}）答案 {n[2]}、輸出 {n[1]}、對 {n[0]}、讀得到 {n[3]}", *T]
    f = lambda t: "、".join(f"{k} {v:.1f}" for k, v in rates(t).items()); J = {"分數": {k: rates(t) for k, t in R.items()}, "長得像的字多對的組數": S}      # noqa: E731
    for k, t in R.items(): print(f"{'複核後' if new and k == '正式' else k}：{f(t)}（對 {t[0]}／輸出 {t[1]}／答案 {t[2]}）")
    print("長得像的字：多對的文件", S); q = {k: (100 * h / max(1, c), 100 * h / max(1, p)) for k, (h, p, c) in W.items()}; J["內容相同"] = {k: {"召回": r, "精確": p, "F1": 2 * r * p / max(1e-9, r + p)} for k, (r, p) in q.items()}
    print("內容相同（不影響判定）：" + "｜".join(f"{k} 召回 {x['召回']:.1f}、精確 {x['精確']:.1f}、F1 {x['F1']:.1f}" for k, x in J["內容相同"].items()))
    for n, X, K in (("漏掉的答案", C, KIND), ("多給的輸出", E, ("和漏掉的答案有關", "標籤在答案裡，值不是", "值在答案裡，標籤不是", "標籤和值都不在答案裡"))):
        t = sum(sum(c.values()) for c in X.values()); J[n] = {k: [X["國內"][k], X["國外"][k]] for k in K}; print(f"{n} {t} 組：" + "、".join(f"{k} {sum(w)}（國內 {w[0]}、國外 {w[1]}；{100 * sum(w) / max(1, t):.0f}%）" for k, w in J[n].items()))
    J["沒有讀對的是"] = dict(M); print("字沒有讀對的是：", dict(M))
    if a.list: Path(a.list).write_text("\n".join(out), encoding="utf-8"); print(f"逐份清單 {len(out)} 行 → {a.list}")
    if a.out: Path(a.out).write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
