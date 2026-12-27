"""第二批網路 PDF 頁（315）：和 web_join.py 相同的規則（去掉 V3 候選網域、同網域最多 CAP 頁、重複版面只留一份），另外去掉第一批已經用過的頁與讀字測試的網站；→ x/webpl2/p_XX.jsonl（每檔 ≤ 480 頁）＋ .norm.jsonl
web_join2.py <最多幾頁> <語言,…>"""
import hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path
MAX, LG = int(sys.argv[1]), sys.argv[2].split(","); sys.path.insert(0, "D:/p33"); sys.argv = ["x"]; sys.stdout.reconfigure(encoding="utf-8")
from web_cand_dom import dom
BAN = set(json.load(open("D:/p33/V3/domains.json"))); URL = {hashlib.sha1(r["id"].encode()).hexdigest()[:12]: r["url"] for f in Path("D:/p33/web").glob("url*/*.jsonl") for r in map(json.loads, open(f, encoding="utf-8"))}; random.seed(34); st, L = Counter(), {}
D = lambda i: dom(URL[i.split("_")[3]]); S = lambda r: hashlib.sha1("|".join(l["text"] for l in r["lines"][:12]).encode()).hexdigest(); old = [json.loads(l) for f in sorted(Path("D:/p33/x/webpl").glob("p_0[0-9].jsonl")) for l in open(f, encoding="utf-8")]; used, cnt, seen = {r["id"] for r in old}, Counter(D(r["id"]) for r in old), {S(r) for r in old}
BAN |= {D(i) for i in json.load(open("D:/p33/x/webpl/held.json"))}
for l in LG:
    R = [r for r in map(json.loads, open(f"D:/p33/web/page3/{l}.jsonl", encoding="utf-8")) if r["id"] not in used]; random.shuffle(R); K = []
    for r in R:
        h, s = D(r["id"]), S(r)
        if h in BAN: st["候選或保留的網域"] += 1; continue
        if cnt[h] >= 3: st["同網域太多"] += 1; continue
        if s in seen: st["重複"] += 1; continue
        cnt[h] += 1; seen.add(s); K.append(r)
    L[l] = K; print(l, "新的頁", len(R), "→", len(K))
Q = [r for i in range(max(map(len, L.values()))) for c in L for r in L[c][i:i + 1]][:MAX]; O = Path("D:/p33/x/webpl2"); O.mkdir(parents=True, exist_ok=True); n = max(1, -(-len(Q) // 480)); sp = re.compile(r"(?<![\d.,])(\d{1,3}(?: \d{3})+)([.,])(\d{2})(?!\d)"); f = lambda m: m[1].replace(" ", "," if m[2] == "." else ".") + m[2] + m[3]
for k in range(n):
    with open(O / f"p_{k:02d}.jsonl", "w", encoding="utf-8") as o, open(O / f"p_{k:02d}.norm.jsonl", "w", encoding="utf-8") as q:
        for r in Q[k::n]:
            o.write(json.dumps(r, ensure_ascii=False) + "\n")
            for x in r["lines"]: t = sp.sub(f, x["text"]); assert len(t) == len(x["text"]); x["text"] = t
            q.write(json.dumps(r, ensure_ascii=False) + "\n")
print("合計", len(Q), "頁 →", n, "檔", dict(st))
