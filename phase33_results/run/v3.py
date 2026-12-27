"""第三輪（PROTOCOL10）的看圖與答案工具。只處理圖與我打的字，不碰任何系統輸出。環境變數 V3DIR（預設 D:/p33/V3）、V3PART（預設 v3；試跑用 dev）
v3.py render <語言>                     候選清單的順序 → 第 1 頁 150 dpi（長邊 ≤ 2400）→ <V3DIR>/img/<id>.png；<V3DIR>/index_<語言>.json（順序、id、有沒有取回）
v3.py other                             「其他」組：匈、土、羅、瑞典、丹麥、芬蘭、韓的候選合在一起，用同一個 sha1 由小到大重排 → index_other.json（之後 sheet other … 照這個順序看）
v3.py sheet <語言> <從第幾份> <幾份> <輸出>      縮圖總覽（左上角 = 順序、id）
v3.py view <輸出> <id>[!][@x0,y0,x1,y1（0–1）][*倍率] …      「!」＝加強對比；橫排
v3.py conv                              <V3DIR>/ans/*.txt → tw.gt.json、intl.gt.json、*.list.json；檢查順序、重複、格式
答案檔：# <id> <tw|語言組> [table] [hand]   ／   標籤 → 值   ／   # <id> x 不收的原因   ／   ## 備註"""
import collections, hashlib, json, os, re, sys, zlib
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8"); V, PART = Path(os.environ.get("V3DIR", "D:/p33/V3")), os.environ.get("V3PART", "v3"); a = sys.argv[1:]
GRP = {"eng": "英", "deu": "德", "fra": "法", "ita": "義", "spa": "西", "por": "葡", "nld": "荷", "pol": "波蘭", "ces": "捷克", "jpn": "日", "cmn": "中文"}      # 其他語言 → 「其他」


def render(lang):
    import pypdfium2 as P
    d = Path(f"D:/p33/web/spdf/{PART}/{lang}"); m = {r["url"]: r["file"] for r in map(json.loads, open(f"{d}.map.jsonl", encoding="utf-8"))}; C = json.load(open(V / "cand.json", encoding="utf-8"))[lang] if PART == "v3" else sorted(m, key=lambda u: hashlib.sha1(("20261226|" + u).encode()).hexdigest()); (V / "img").mkdir(parents=True, exist_ok=True); X = []
    for n, u in enumerate(C, 1):
        i = f"{lang[:3]}_{m.get(u, '')}"; f = d / f"{m.get(u, '-')}.pdf"; e = {"n": n, "id": i, "ok": False}; X.append(e)
        if not f.exists(): e["why"] = "沒有取回"; continue
        try:
            q = P.PdfDocument(str(f)); p = q[0]; w, h = p.get_size(); s = min(150 / 72, 2400 / max(w, h)); o = V / "img" / f"{i}.png"
            if not o.exists(): p.render(scale=s).to_pil().convert("RGB").save(o)
            e.update(ok=True, pages=len(q))
        except Exception as z: e["why"] = f"打不開：{type(z).__name__}"      # noqa: BLE001
    json.dump(X, open(V / f"index_{lang}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0); print(lang, "候選", len(X), "有圖", sum(e["ok"] for e in X), collections.Counter(e.get("why", "") for e in X if not e["ok"]))


def other():
    K = lambda u: hashlib.sha1(("20261226|" + u).encode()).hexdigest(); C = json.load(open(V / "cand.json", encoding="utf-8")); X = []      # noqa: E731
    for l in ("hun_Latn", "tur_Latn", "ron_Latn", "swe_Latn", "dan_Latn", "fin_Latn", "kor_Hang"):
        E = {e["n"]: e for e in json.load(open(V / f"index_{l}.json", encoding="utf-8"))}; X += [(K(u), {**E[n], "lang": l}) for n, u in enumerate(C[l], 1)]
    X = [{**e, "n": n} for n, (_, e) in enumerate(sorted(X, key=lambda x: x[0]), 1)]; json.dump(X, open(V / "index_other.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0); print("其他", len(X), "有圖", sum(e["ok"] for e in X), collections.Counter(e["lang"] for e in X[:40]))


def sheet(lang, s, n, out):
    from PIL import Image, ImageDraw, ImageFont
    X = [e for e in json.load(open(V / f"index_{lang}.json", encoding="utf-8")) if e["ok"] and e["n"] >= int(s)][:int(n)]; c = 4 if len(X) <= 8 else 6; w, h = 2000 // c, int(2000 / c * 1.42); M = Image.new("RGB", (w * c, h * -(-len(X) // c)), "white"); D = ImageDraw.Draw(M); F = ImageFont.truetype("arial.ttf", 18)
    for k, e in enumerate(X):
        im = Image.open(V / "img" / f"{e['id']}.png"); im.thumbnail((w - 8, h - 26), Image.LANCZOS); x, y = k % c * w, k // c * h; M.paste(im, (x, y + 22)); D.text((x + 2, y + 1), f"{e['n']} {e['id']}", fill="red", font=F)
    M.save(out, quality=88); print(M.size, [(e["n"], e["id"]) for e in X])


def view(out, T):
    from PIL import Image
    S = []
    for t in T:
        t, _, z = t.partition("*"); n, _, c = t.partition("@"); e = n.endswith("!"); im = Image.open(V / "img" / f"{n.rstrip('!')}.png").convert("RGB"); w, h = im.size
        if c: x = [float(v) for v in c.split(",")]; im = im.crop((int(x[0] * w), int(x[1] * h), int(x[2] * w), int(x[3] * h)))
        if e:
            import cv2, numpy as np
            g = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY); g = cv2.divide(g, cv2.GaussianBlur(g, (0, 0), max(im.size) / 40), scale=235); im = Image.fromarray(cv2.createCLAHE(3.0, (4, 4)).apply(g)).convert("RGB")
        if z: im = im.resize((int(im.width * float(z)), int(im.height * float(z))), Image.LANCZOS)
        S.append(im)
    M = Image.new("RGB", (sum(i.width + 8 for i in S), max(i.height for i in S)), "white"); x = 0
    for i in S: M.paste(i, (x, 0)); x += i.width + 8
    r = min(1, 2000 / M.width, 2000 / M.height); M = M.resize((int(M.width * r), int(M.height * r)), Image.LANCZOS) if r < 1 else M; M.save(out, quality=93); print(out, M.size, "縮放", round(r, 2))


def conv():
    X = {e["id"]: (l.stem[6:], e["n"]) for l in sorted(V.glob("index_*.json"), key=lambda f: f.stem == "index_other") for e in json.load(open(l, encoding="utf-8"))}; O, cur, bad = collections.OrderedDict(), None, []
    for f in sorted((V / "ans").glob("*.txt")):
        for i, l in enumerate(open(f, encoding="utf-8-sig").read().split("\n"), 1):
            if not l.strip(): continue
            if l.startswith("## "): O[cur]["note"] = O[cur].get("note", "") + l[3:]; continue
            if m := re.fullmatch(r"# (\w+)(?: x (.+)| (\w+)((?: (?:table|hand))*))", l.strip()):
                cur = m[1]; assert cur in X and cur not in O, (f.name, i, l); O[cur] = {"why": m[2]} if m[2] else {"set": "tw" if m[3] == "tw" else "intl", "group": "" if m[3] == "tw" else GRP.get(cur[:3], "其他"), "table": "table" in m[4], "hand": "hand" in m[4], "pairs": []}; continue
            k, s, v = l.partition(" →"); assert s and k.strip() and cur and "pairs" in O[cur], (f.name, i, l); k, v = k.strip(), v.strip(); O[cur]["pairs"].append({"key": k, "value": v or None})
            if re.search(r"[/\-=>：:]$", k) or re.search(r"[,;，]$", v): bad.append((cur, l))
    see = collections.defaultdict(list); [see[X[i][0]].append((X[i][1], "pairs" in o)) for i, o in O.items()]
    for g, r in see.items(): n = sorted(a for a, _ in r); print(g, "看過", len(n), "收", sum(b for _, b in r), "最後一份", n[-1], "跳過（沒有圖）", [x for x in range(1, n[-1] + 1) if x not in n])
    print("格式要看一下", bad); [print("  太少", i, len(o["pairs"])) for i, o in O.items() if "pairs" in o and sum(bool(p["value"]) for p in o["pairs"]) < 3]
    for s in ("tw", "intl"):
        G = {i: {k: v for k, v in o.items() if k != "set"} for i, o in O.items() if o.get("set") == s}; json.dump({"docs": G}, open(V / f"{s}.gt.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); json.dump([{"id": i, "image": (V / "img" / f"{i}.png").as_posix(), "pdf": True} for i in G], open(V / f"{s}.list.json", "w", encoding="utf-8"), indent=0)
        print(s, len(G), "份", sum(bool(p["value"]) for o in G.values() for p in o["pairs"]), "組有值；含 □", sum("□" in p["key"] + (p["value"] or "") for o in G.values() for p in o["pairs"]), "；有品項表", sum(o["table"] for o in G.values()), "手寫", sum(o["hand"] for o in G.values()), dict(collections.Counter(o["group"] for o in G.values())))
    print("不收的原因", collections.Counter(o["why"].split("：")[0] for o in O.values() if "why" in o).most_common())


if a[0] == "render": render(a[1])
elif a[0] == "other": other()
elif a[0] == "sheet": sheet(*a[1:5])
elif a[0] == "view": view(a[1], a[2:])
elif a[0] == "conv": conv()
