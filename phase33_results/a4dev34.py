"""Phase 33（313）：A4 文件上的配對（開發用，52 頁；這些頁與同一網站的頁都不訓練）。python -I a4dev34.py <w/pages_f.jsonl> <名稱=raw.pt 或 名稱=pairs.json> …
標準不是人工答案：① 有把握的 = 老師 S2 在 PDF 原文字上機率 ≥ 0.95 的配對（文字是 PDF 裡的）→ 只看召回 ② 全部 = 老師在 PDF 原文字上的完整輸出 → 一致率（F1）。兩個標準都先用 party34.py 接回買賣方區塊與品項表的續行。只用來比較模型（pick35.py 平手時看它），不是成績"""
import collections, json, sys
sys.path[:0] = ["D:/Workspace/OCR experiment/phase33_results", "D:/Workspace/OCR experiment/webapp"]; av = sys.argv[1:]; sys.argv = ["x"]; sys.stdout.reconfigure(encoding="utf-8")
import torch
from accept33 import doc, score
from party34 import fix, fixcells, join, joincells
from post33 import decode, labels
L, W = labels(), "D:/p33/r3/webread"; ids = [x["id"] for x in json.load(open(f"{W}/list.json", encoding="utf-8"))]
S = {r["id"]: r for r in map(json.loads, open("D:/p33/x/webpl/p_00.jsonl", encoding="utf-8")) if r["id"] in ids}; T = torch.load("D:/p33/x/webpl/p_00.raw.pt", weights_only=False); P = {}
for r in map(json.loads, open(av[0], encoding="utf-8")): P.setdefault(next(i for i in ids if r["id"].startswith(i)), []).append(r)
A, B = {}, {}
for i, R in P.items():
    ln = [l for r in R for l in r["lines"]]; g = json.load(open(f"{W}/gt/{i}.json", encoding="utf-8")); fix(g); fixcells(g); s = collections.defaultdict(list); [s[x[5]].append(g["lines"][x[0]]["text"][x[1]:x[2]].strip(" ：:")) for x in g["spans"]]
    A[i] = doc([{"key": " ".join(s[a]), "value": " ".join(s[b])} for a, b in g["links"] if a in s and b in s], ln); r = S[i]; x = T.get(f"{r['ds']}|{r['id']}"); B[i] = doc(joincells(join(decode(r, x, L=L))) if x is not None else [], ln)
n = sum(len(a["gt"]) for a in A.values()); print("頁", len(P), "｜有把握的", n, "組，讀得到", round(100 * sum(x and y for a in A.values() for x, y in zip(a["k"], a["v"])) / n, 1), "%｜老師完整輸出", sum(len(b["gt"]) for b in B.values()), "組")
for q in av[1:]:
    m, f = q.split("="); R = torch.load(f, weights_only=False) if f.endswith(".pt") else json.load(open(f, encoding="utf-8")); t, u, mac = [0, 0], [0, 0, 0], []
    for i, rs in P.items():
        pr = [p for r in rs for p in (decode(r, R[f"{r['ds']}|{r['id']}"], L=L) if f.endswith(".pt") else R.get(r["id"], []))]; a, b = score(A[i], pr), score(B[i], pr); t[0] += a[0]; t[1] += a[2]; u = [x + y for x, y in zip(u, b[:3])]; mac.append(2 * b[0] / max(1, b[1] + b[2]))
    print(f"{m}｜有把握的召回 {100 * t[0] / t[1]:.1f}｜和老師完整輸出：召回 {100 * u[0] / u[2]:.1f} 精確 {100 * u[0] / max(1, u[1]):.1f} F1 {200 * u[0] / (u[1] + u[2]):.1f}｜每頁平均 F1 {100 * sum(mac) / len(mac):.1f}｜輸出 {u[1]} 組")
