"""Phase 44（400 i）：先配對、後換字（E4、E5 都可以用；不用 VLM、不生成字）。配對完全用原本的字；輸出之後，只重讀「有被輸出的行」，挑讀法（pick44.py）覺得別的讀法比較好（機率 ≥ 0.6）才把那幾個字換掉。
為什麼不先換字再配對：幾個字不同，編碼器的切段與連結也會跟著變，有好有壞；最後才換，只有換過的行會不同，而且只要重讀三到四成的行。
python -I late34.py need --work <夾>   → pages_l.jsonl：配對沒有用到的行加上 src（second33.py probs、open33.py 會跳過）→ 這兩支讀出 ctc2、ctc2_o
python -I late34.py put  --work <夾>   → 改 pairs.json、pairs5.json 的字（原本的字留在 key0、value0）、late.json（換了哪幾行）；權重 P33/nb/pick44.pkl、P33/tw/lm44.pkl"""
import argparse
import json
import os
import pickle
import sys
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "webapp"), str(HERE)]; _a, sys.argv = sys.argv, sys.argv[:1]
OUT = ("pairs.json", "pairs5.json")


def where(a, b):
    """a 的每一個位置（0…len(a)）對到 b 的哪裡"""
    m = [0] * (len(a) + 1)
    for g, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        for i in range(i1, i2 + 1): m[i] = j1 + (i - i1 if g == "equal" else round((i - i1) * (j2 - j1) / max(1, i2 - i1)))
    m[0], m[-1] = 0, len(b); return m


def late(P, old, new):
    """P = 輸出的配對（有框 kb、vb）；old、new = 換字前、後的行（框與順序相同）→ 換過字、重新去掉頭尾符號的配對"""
    from block34 import spans
    from box34 import tidy
    CH = {l: (a["text"], b["text"], where(a["text"], b["text"])) for l, (a, b) in enumerate(zip(old, new)) if a["text"] != b["text"]}; out = []
    for p in P:
        q = dict(p)
        for f, B in (("key", "kb"), ("value", "vb")):
            for l, s, e in sorted(set(spans(p[B], old))) if CH and p.get(B) else ():
                if l not in CH or e <= s or CH[l][0][s:e] == CH[l][1][CH[l][2][s]:CH[l][2][e]]: continue
                a, b, m = CH[l]
                for x, y in sorted(((x, y) for x in range(5) for y in range(5) if e - y - s - x > 0), key=sum):      # 頭尾的符號可能已經被整理掉
                    if (t := a[s + x:e - y]).strip() and t in q[f]: q[f] = q[f].replace(t, b[m[s + x]:m[e - y]], 1); break
        if (q["key"], q["value"]) != (p["key"], p["value"]):
            k, v = tidy(q["key"], q["value"])
            if v: q.update(key=k, value=v, key0=p["key"], value0=p["value"])
            else: q = p
        out.append(q)
    return out


def used(r, S):
    """這一頁輸出的配對用到哪幾行"""
    from block34 import spans
    return {l for P in S for p in P.get(r["id"], []) for B in ("kb", "vb") if p.get(B) for l, *_ in spans(p[B], r["lines"])}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["need", "put"]); ap.add_argument("--work", required=True); a = ap.parse_args(_a[1:]); sys.stdout.reconfigure(encoding="utf-8"); w = Path(a.work); J = lambda f: [json.loads(l) for l in open(w / f, encoding="utf-8")]; W = lambda f, R: (w / f).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in R), encoding="utf-8")      # noqa: E731
    from pick44 import lines_of, page, pick
    R, L0 = J("pages_f.jsonl"), {r["id"]: r for r in J("pages.jsonl")}; S = {f: json.loads((w / f).read_text(encoding="utf-8")) for f in OUT if (w / f).exists()}; U = {r["id"]: used(r, S.values()) for r in R}
    if a.cmd == "need":
        N, n = [], 0
        for r in R:
            q = L0[r["id"]]; k = {j for i in U[r["id"]] for j in lines_of(r["lines"][i], q["lines"])}; n += len(k); N.append(dict(q, lines=[l if j in k else dict(l, src=l.get("src") or "-") for j, l in enumerate(q["lines"])]))
        W("pages_l.jsonl", N); print("要重讀", n, "行／", sum(len(r["lines"]) for r in N)); return
    P = Path(os.environ["P33"]); M = pick(P / "nb/pick44.pkl", P / "tw/lm44.pkl"); LOG = {}
    for r in R:
        T = M(r, page(r, L0[r["id"]]["lines"], [w / d for d in ("ctc", "ctc_o", "ctc2", "ctc2_o")], w / "ocr_k", U[r["id"]]))
        if not T: continue
        new = [dict(l, text=T.get(i, l["text"])) for i, l in enumerate(r["lines"])]; LOG[r["id"]] = [[i, r["lines"][i]["text"], t] for i, t in sorted(T.items())]
        for s in S.values():
            if r["id"] in s: s[r["id"]] = late(s[r["id"]], r["lines"], new)
    for f, s in S.items(): (w / f).write_text(json.dumps(s, ensure_ascii=False), encoding="utf-8")
    (w / "late.json").write_text(json.dumps(LOG, ensure_ascii=False), encoding="utf-8"); print("換了", sum(map(len, LOG.values())), "行；配對的字有變", {f: sum("key0" in p for P in s.values() for p in P) for f, s in S.items()})


if __name__ == "__main__": main()
