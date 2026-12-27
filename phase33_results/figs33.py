"""Phase 33（257）：報告與簡報用的圖。輸出到 phase33_results/figs/（整個資料夾不進 git；說明、來源、授權寫在 figs/index.csv）。
python -I figs33.py pairs --pages <pages_f.jsonl> --raw <raw.pt> --gt <答案 json> --docs <id,…> [--mask <要遮的字的正規式>]   單據＋系統配對：框＝標籤（藍）與值（綠 = 對、紅 = 錯），右邊列出每一組與漏掉的答案
python -I figs33.py readers --pages <pages.jsonl> --dir <工作夾> --doc <id> --rows <第幾張編號圖> [--mask …]                  三個讀者對同一批褪色的行各讀成什麼
python -I figs33.py ink --dir <讀字工作夾> --doc <id>                                                                     原圖與墨色影像並排
python -I figs33.py tilt --file <原圖> --name <轉正後的圖> --doc <id>                                                      歪斜校正前後
python -I figs33.py degrade --pages <pages.jsonl> --docs <id,…>                                                             真實的行（左）與人工褪色後（右）：辨識模型的訓練資料
python -I figs33.py types --file <final_*.json> --name <檔名> --tag <標題>                                                    各類單據的 F1：部署中的系統對這一輪（誤差線 = 95% 區間、虛線 = 目標 90）
python -I figs33.py human                                                                                                  人對人的一致率（human33.py agree）與系統的驗收分數
python -I figs33.py rounds --name <檔名> --cap <說明> [--file <final_V3.json>]                                                三輪驗收的 F1：本系統對部署中的系統
python -I figs33.py sheet --lists <清單 json,…> --name <檔名> --tag <第幾輪>                                                  驗收照片總覽：一類一列，照 rank 順序；同時查好每一張的作者與授權
python -I figs33.py reading --file <webread 的 score.json>                                                               A4 讀字測試：四種掃描品質各讀對多少
python -I figs33.py credits --docs <id,…>                                                                                 查 Wikimedia Commons 上的作者與授權 → figs/credits.csv（pairs／readers 自動帶入）
python -I figs33.py add --file <圖> --name <新檔名> --cap <說明> --src <來源與授權>                                      收一張現成的圖"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "webapp"), str(HERE.parent / "phase21_results")]
_a, sys.argv = sys.argv, sys.argv[:1]
sys.stdout.reconfigure(encoding="utf-8")
FIG = HERE / "figs"
INK, SUB, KEYC, OKC, BADC, MISS = "#191919", "#666666", "#257de0", "#008a17", "#ec4647", "#b26a00"


def index(name, cap, src):
    """figs/index.csv：同名的蓋掉"""
    FIG.mkdir(exist_ok=True); f = FIG / "index.csv"; R = {r["檔名"]: r for r in csv.DictReader(open(f, encoding="utf-8-sig"))} if f.exists() else {}
    R[name] = {"檔名": name, "說明": cap, "來源與授權": src}
    with open(f, "w", encoding="utf-8-sig", newline="") as fo:
        w = csv.DictWriter(fo, ["檔名", "說明", "來源與授權"]); w.writeheader(); w.writerows(R[k] for k in sorted(R))


def credits(a):
    """作者、授權：Commons API 的 extmetadata（一次問 50 個檔名；通用的 User-Agent）"""
    import urllib.parse
    import urllib.request
    import commons_sample as cs
    T = {}
    for m in ("intl/manifest.json", "commons4/manifest4.json", "v2/manifest.json"):
        for z in json.loads(Path(HERE / "p33", m).read_text(encoding="utf-8"))["strata"].values():
            T.update({Path(x["file"]).stem: x["title"] for x in z if x.get("file")})
    f = FIG / "credits.csv"; C = {r["id"]: r for r in csv.DictReader(open(f, encoding="utf-8-sig"))} if f.exists() else {}; D = [i for i in a.docs.split(",") if i not in C]
    if D:
        q = urllib.parse.urlencode({"action": "query", "format": "json", "prop": "imageinfo", "iiprop": "extmetadata|url", "iiextmetadatafilter": "Artist|LicenseShortName|LicenseUrl|Credit", "titles": "|".join(T[i] for i in D)})
        J = json.load(urllib.request.urlopen(urllib.request.Request("https://commons.wikimedia.org/w/api.php?" + q, headers={"User-Agent": cs.UA}), timeout=60))["query"]; N = {n["from"]: n["to"] for n in J.get("normalized", [])}; I = {p["title"]: p for p in J["pages"].values()}
        for i in D:
            m = I[N.get(T[i], T[i])]["imageinfo"][0]; e = {k: re.sub(r"<[^>]+>|\s+", " ", v["value"]).strip() for k, v in m["extmetadata"].items()}
            C[i] = {"id": i, "title": T[i], "author": e.get("Artist", "")[:80], "licence": e.get("LicenseShortName", ""), "licence_url": e.get("LicenseUrl", ""), "page": m["descriptionurl"].split("?")[0]}
        FIG.mkdir(exist_ok=True)
        with open(f, "w", encoding="utf-8-sig", newline="") as fo:
            w = csv.DictWriter(fo, ["id", "title", "author", "licence", "licence_url", "page"]); w.writeheader(); w.writerows(C[k] for k in sorted(C))
    for i in a.docs.split(","):
        print(i, "｜", C[i]["author"], "｜", C[i]["licence"], "｜", C[i]["title"])
    return C


def source(a, i):
    c = credits(argparse.Namespace(docs=i))[i]; return a.src or f"照片：{c['author']}，{c['licence']}，Wikimedia Commons「{c['title'][5:]}」"


def font(s, b=False):
    from PIL import ImageFont
    return ImageFont.truetype(f"C:/Windows/Fonts/msjh{'bd' if b else ''}.ttc", s)


def fit(d, t, f, w):
    while t and d.textlength(t, font=f) > w:
        t = t[:-2] + "…" if len(t) > 2 else ""
    return t


def pairs(a):
    import torch
    from PIL import Image, ImageDraw
    from accept33 import doc, score
    from metric33 import nk, nv
    from post33 import decode, labels
    from rerec33 import page_image
    L = labels(); R = torch.load(a.raw, weights_only=False); G = json.loads(Path(a.gt).read_text(encoding="utf-8"))["docs"]; mk = re.compile(a.mask) if a.mask else None
    hide = lambda t: mk.sub(lambda m: m[0][0] + "○" * (len(m[0]) - 1), t) if mk else t                     # noqa: E731
    for l in open(a.pages, encoding="utf-8"):
        r = json.loads(l); i = re.sub(r"#p\d+$", "", r["doc"]); i = next((x for x in (i, i.split("_", 1)[-1]) if x in G), None)
        if i not in a.docs.split(","):
            continue
        P = decode(r, R[f"{r['ds']}|{r['id']}"], L=L); g = doc(G[i]["pairs"], r["lines"]); ok = score(g, P)[5]; im = page_image(r)[:, :, ::-1]; H0 = 1500; s = H0 / im.shape[0]
        if im.shape[1] * s > 1500:
            s = 1500 / im.shape[1]
        m = Image.fromarray(im.copy()).resize((round(im.shape[1] * s), round(im.shape[0] * s)), Image.LANCZOS); d = ImageDraw.Draw(m, "RGBA")
        if mk:                                             # 個人資料：整行塗掉
            for x in r["lines"]:
                if mk.search(x["text"]):
                    d.rectangle([v * s for v in x["box"]], fill=(90, 90, 90, 255))
        T, seen = [], set()
        for n, p in enumerate(P, 1):
            q = nk(p["key"]), nv(p["value"]); good = q in ok; c = OKC if good else BADC
            if q not in seen:                              # 和計分一樣：同一組印兩次只算一次（框照畫）
                seen.add(q); T.append((n, good, hide(p["key"]), hide(p["value"])))
            for B, q in ((p["kb"], KEYC), (p["vb"], c)):
                for b in B:
                    d.rectangle([v * s for v in b], outline=q, width=3)
            k, v = p["kb"][-1], p["vb"][0]; x0, y0, x1, y1 = (min(k[2], v[0]) if v[0] >= k[2] else (k[0] + k[2]) / 2) * s, (k[1] + k[3]) / 2 * s if v[0] >= k[2] else k[3] * s, (v[0] if v[0] >= k[2] else (v[0] + v[2]) / 2) * s, (v[1] + v[3]) / 2 * s if v[0] >= k[2] else v[1] * s
            d.line([x0, y0, x1, y1], fill=c, width=3)
        lost = [(hide(k), hide(v)) for k, v in g["gt"] if (k, v) not in ok]; f, fb = font(31), font(35, True); W = 1320; rh = 46; h = max(m.height, 120 + rh * (len(T) + (len(lost) + 2 if lost else 0)) + 20); o = Image.new("RGB", (m.width + W, h), "white"); o.paste(m, (0, 0)); d = ImageDraw.Draw(o); x = m.width + 28; y = 20
        n0 = len(g["gt"]); d.text((x, y), f"系統輸出 {len(T)} 組，對 {sum(t[1] for t in T)}；答案 {n0} 組", fill=INK, font=fb); y += 70
        for n, good, k, v in T:
            d.text((x, y), "✓" if good else "✗", fill=OKC if good else BADC, font=ImageFont_symbol(32)); d.text((x + 46, y), fit(d, k, f, 510), fill=KEYC, font=f); d.text((x + 574, y), fit(d, "→ " + v, f, W - 634), fill=OKC if good else BADC, font=f); y += rh
        if lost:
            y += 18; d.text((x, y), "沒抓到或讀錯的答案", fill=INK, font=fb); y += 60
            for k, v in lost:
                d.text((x + 46, y), fit(d, k, f, 510), fill=SUB, font=f); d.text((x + 574, y), fit(d, "→ " + v, f, W - 634), fill=SUB, font=f); y += rh
        FIG.mkdir(exist_ok=True); n = f"配對_{a.tag}{i}.png"; o.save(FIG / n); index(n, f"{i}：藍框 = 標籤，綠框 = 抓對的值，紅框 = 抓錯的值；右邊是系統輸出與漏掉的答案（{a.tag.strip('_') or '目前的系統'}）", source(a, i)); print(n, o.size, "對", sum(t[1] for t in T), "/", n0)
        B = [x["box"] for x in r["lines"]]; g0 = 25; m.crop((max(0, round(min(b[0] for b in B) * s) - g0), max(0, round(min(b[1] for b in B) * s) - g0), min(m.width, round(max(b[2] for b in B) * s) + g0), min(m.height, round(max(b[3] for b in B) * s) + g0))).save(FIG / f"照片_{a.tag}{i}.png")   # 簡報的實例頁：照片一張、配對用原生表格
        (FIG / f"照片_{a.tag}{i}.json").write_text(json.dumps({"out": [[g1, k, v] for _, g1, k, v in T], "miss": lost, "n": n0, "src": source(a, i)}, ensure_ascii=False), encoding="utf-8")


def ImageFont_symbol(s):
    from PIL import ImageFont
    return ImageFont.truetype("C:/Windows/Fonts/seguisym.ttf", s)


def readers(a):
    """左：第三讀者看到的編號圖；右：三個讀者的讀法（和答案或三者一致的寫法相同 = 綠）"""
    from PIL import Image, ImageDraw
    from lexfix33 import load_probs
    from reread33 import crops, unsure
    from third33 import GATE, N, ns, sheet
    from trad import to_trad
    D = Path(a.dir); r = next(r for r in map(json.loads, open(a.pages, encoding="utf-8")) if r["id"].endswith(a.doc)); fn = r["id"].replace("#", "_") + ".json"; V, Q = (json.loads((D / s / fn).read_text(encoding="utf-8")) for s in ("rr", "q35")); F = next(json.loads(l) for l in open(D / "pages_f.jsonl", encoding="utf-8") if json.loads(l)["id"] == r["id"])
    J = [i for i, (x, c, v) in enumerate(zip(r["lines"], load_probs(D / "ctc", r["id"]), V)) if x["text"].strip() and not x.get("src") and unsure(c[1]) >= GATE and v["t"] and ns(to_trad(v["t"])) != ns(x["text"])]
    J.sort(key=lambda i: (r["lines"][i]["box"][1], r["lines"][i]["box"][0])); J = J[a.rows * N:(a.rows + 1) * N]; cs = crops(r); m = sheet([cs[i] for i in J]); m = m.resize((round(m.width * 1.25), round(m.height * 1.25)), Image.LANCZOS)
    C = [330, 330, 330]; o = Image.new("RGB", (m.width + 40 + sum(C), m.height + 60), "white"); o.paste(m, (0, 60)); d = ImageDraw.Draw(o); f, fb = font(23), font(24, True); x0 = m.width + 20
    for k, (t, w) in enumerate(zip(("PP-OCRv6（第一讀者）", "PaddleOCR-VL（第二讀者）", "Qwen3.6-35B（第三讀者）"), C)):
        d.text((x0 + sum(C[:k]), 16), t, fill=INK, font=fb)
    y = 60 + 16 * 1.25
    for i in J:
        c = cs[i]; h = max(40, round(c.height * min(64 / c.height, 1280 / c.width))) * 1.25
        for k, t in enumerate((r["lines"][i]["text"], to_trad(V[i]["t"]), to_trad(Q[i]["t"]))):
            t = "（亂碼）" if re.search(r"\\(?:frac|text|[a-z]+)|(.{2,}?)\1{3,}", t) else t; d.text((x0 + sum(C[:k]), y + h / 2 - 16), fit(d, t, f, C[k] - 16), fill=INK if k == 2 else SUB, font=f)
        y += h + 16 * 1.25
    n = f"三讀者_{a.doc}_{a.rows}.png"; FIG.mkdir(exist_ok=True); o.save(FIG / n); index(n, "同一張褪色發票裡前兩個讀者不一致的行：疊成一張有編號的圖交給第三讀者，一次抄 10 行", source(a, a.doc)); print(n, o.size)


def vote(a):
    """零 VLM 的多讀者投票：左 = 原圖裁出的文字行；右 = 各個 CTC 讀者的讀法與投票後的結果（和結果相同 = 黑、不同 = 灰）"""
    from PIL import Image, ImageDraw
    from lexfix33 import load_probs
    from second33 import crop, greedy
    from rerec33 import page_image
    from trad import to_trad
    import vote33 as vt
    D = Path(a.dir); L = lambda f: next(json.loads(l) for l in open(D / f, encoding="utf-8") if json.loads(l)["id"].endswith(a.doc)); r, q = L("pages.jsonl"), L("pages_f3f.jsonl"); C = load_probs(D / "ctc_f3", r["id"]); O = vt.Others({"K": str(D / "ocr_k"), "O": str(D / "ctc_o")}, r)
    im, n0 = page_image(r), lambda t: re.sub(r"\s", "", t); R = []
    for i, (x, y) in enumerate(zip(r["lines"], q["lines"])):
        o = O[i]; v = [x["text"], greedy(*C[i]) if len(C[i][1]) else "", o.get("K", ("",))[0], o.get("O", ("",))[0], y["text"]]
        if not x.get("src") and len({n0(to_trad(t)) for t in v if t}) > 1: R.append((i, [to_trad(t) for t in v]))
    R = R[a.rows * 14:(a.rows + 1) * 14]; W, H, w = 430, 62, [270, 270, 270, 270, 270]; o = Image.new("RGB", (W + 30 + sum(w), 64 + H * len(R)), "white"); d = ImageDraw.Draw(o); f, fb = font(23), font(21, True)
    for k, t in enumerate(("原版 PP-OCRv6", "微調後的 PP-OCRv6", "原版讀墨色影像", "OpenOCRv2", "投票後")): d.text((W + 30 + sum(w[:k]), 16), t, fill=INK, font=fb)
    for k, (i, v) in enumerate(R):
        c = crop(im, r["lines"][i]); c = Image.fromarray(c[:, :, ::-1].copy()); z = min((H - 14) / c.height, W / c.width); o.paste(c.resize((max(1, round(c.width * z)), max(1, round(c.height * z))), Image.LANCZOS), (8, 64 + k * H + 5)); d.line((0, 60 + k * H, o.width, 60 + k * H), fill="#e6e6e6")
        for j, t in enumerate(v): d.text((W + 30 + sum(w[:j]), 64 + k * H + 14), fit(d, t or "—", f, w[j] - 12), fill=INK if n0(t) == n0(v[-1]) else "#a0a0a0", font=f)
    n = f"投票_{a.doc}_{a.rows}.png"; FIG.mkdir(exist_ok=True); o.save(FIG / n); index(n, "不用 VLM 的多讀者投票：同一行由好幾個 CTC 辨識結果投票（黑 = 和最後結果相同，灰 = 不同）", source(a, a.doc)); print(n, o.size)


def side(ims, heads, name, cap, src, h=1250):
    """幾張圖等高並排，上面各一行標題"""
    from PIL import Image, ImageDraw
    ims = [m.resize((round(m.width * h / m.height), h), Image.LANCZOS) for m in ims]; o = Image.new("RGB", (sum(m.width for m in ims) + 30 * (len(ims) - 1), h + 52), "white"); d = ImageDraw.Draw(o); x = 0
    for m, t in zip(ims, heads):
        o.paste(m, (x, 52)); d.text((x + 4, 8), fit(d, t, font(26, True), m.width - 8), fill=INK, font=font(26, True)); x += m.width + 30
    FIG.mkdir(exist_ok=True); o.save(FIG / name); index(name, cap, src); print(name, o.size)


def ink(a):
    import cv2
    import numpy as np
    from PIL import Image
    from rerec33 import page_image
    D = Path(a.dir); r = next(r for r in map(json.loads, open(D / "pages.jsonl", encoding="utf-8")) if r["id"].endswith(a.doc)); k = cv2.imdecode(np.fromfile(str(D / "ink" / f"{r['id'].replace('#', '_')}.png"), np.uint8), 1)
    side([Image.fromarray(m[:, :, ::-1].copy()) for m in (page_image(r), k)], ["原圖", "墨色影像（底紋、紅章變淡，褪色的字變深）"], f"墨色影像_{a.doc}.png", "褪色單據先轉成「墨色影像」再讀一次，當作另一個讀者參加投票", source(a, a.doc))


def tilt(a):
    from PIL import Image
    side([Image.open(f).convert("RGB") for f in (a.file, a.name)], ["校正前", "校正後（再讀一次）"], f"歪斜校正_{a.doc}.png", "歪 2° 以上的單據先轉正，再排行、配對", source(a, a.doc), 1000)


def degrade(a):
    import random
    import numpy as np
    from PIL import Image, ImageDraw
    from recft33 import degrade as deg, h48
    from rerec33 import page_image
    from second33 import crop
    py, rng = random.Random(3), np.random.default_rng(3); L = []; S = []
    for r in map(json.loads, open(a.pages, encoding="utf-8")):
        i = next((x for x in a.docs.split(",") if r["id"].endswith(x)), None)
        if i:
            im = page_image(r); C = [(l, crop(im, l)) for l in r["lines"] if l.get("poly") and 5 <= len(l["text"]) <= 22]; C = [c for l, c in C if min(c.shape[:2]) >= 14]; L += py.sample(C, min(4, len(C))); S.append(source(a, i))
    B = [(h48(np.ascontiguousarray(c)), deg(h48(np.ascontiguousarray(c)), rng, py)) for c in L]; w = max(x.shape[1] for x, _ in B); o = Image.new("RGB", (2 * w + 90, 60 + 62 * len(B)), "white"); d = ImageDraw.Draw(o)
    for x, t in ((10, "真實的行"), (w + 60, "人工褪色 / 點化 / 模糊後（訓練用）")):
        d.text((x, 10), t, fill=INK, font=font(26, True))
    for n, (x, y) in enumerate(B):
        for q, u in ((x, 10), (y, w + 60)):
            o.paste(Image.fromarray(q[:, :, ::-1].copy()), (u, 60 + 62 * n))
    FIG.mkdir(exist_ok=True); o.save(FIG / "辨識微調_人工褪色.png"); index("辨識微調_人工褪色.png", "辨識模型的微調資料之一：把讀得清楚的真實文字行弄褪色、變成點陣、變模糊，答案 = 原模型在清楚版上的讀法", "；".join(dict.fromkeys(S))); print(o.size)


TYPES = {"合計": "全部", "國內": "國內", "國內／s1": "　電子發票", "國內／s2": "　收銀機統一發票", "國內／s3": "　收據、保單、繳費單", "國內／s4": "　車票、票券", "國外": "國外", "國外／i1": "　收據", "國外／i2": "　車票、票券", "國外／i3": "　帳單、發票", "國外／i4": "　表單",
         **{f"國外／{k}": f"　{v}" for k, v in {"中文": "中文（港澳、大陸）", "日": "日文", "英": "英文", "德": "德文", "荷": "荷蘭文", "法": "法文", "義": "義大利文", "西": "西班牙文", "葡": "葡萄牙文", "波蘭": "波蘭文", "捷克": "捷克文", "其他": "其他（羅馬尼亞、匈牙利、丹麥文）"}.items()}, "有品項表": "有品項表（2 列以上）", "沒有品項表": "沒有品項表", "有手寫": "有手寫的值"}


def types(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Microsoft JhengHei", "axes.unicode_minus": False}); R = {re.sub("v2(s|j)", lambda m: {"s": "s", "j": "i"}[m[1]], k): v for k, v in json.loads(Path(a.file).read_text(encoding="utf-8"))["結果"].items()}; K = [k for k in TYPES if k in R]
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(K) + 1.7), dpi=150); y = 0.0
    for k in K:
        v, (lo, hi), b = R[k]["分數"]["F1"], (R[k]["區間"] or {}).get("F1") or (R[k]["分數"]["F1"],) * 2, R[k]["對照"]["分數"]["F1"]; big = not TYPES[k].startswith("　")
        ax.barh(y - 0.2, v, 0.34, color=KEYC, label="這一輪" if k == K[0] else None); ax.barh(y + 0.2, b, 0.34, color="#b8b8b8", label="部署中的系統" if k == K[0] else None)
        ax.plot([lo, hi], [y - 0.2] * 2, color=INK, lw=1.2, solid_capstyle="butt"); ax.text(hi + 1, y - 0.2, f"{v:.1f}", va="center", fontsize=11, color=INK, fontweight="bold" if big else "normal", bbox=dict(fc="white", ec="none", pad=0.6)); ax.text(b + 1, y + 0.2, f"{b:.1f}", va="center", fontsize=9.5, color=SUB)
        ax.text(-1, y, f"{TYPES[k]}（{R[k]['文件']} 份）", ha="right", va="center", fontsize=11.5, color=INK, fontweight="bold" if big else "normal"); y += 1
    ax.axvline(90, color=INK, lw=1.2, ls=(0, (4, 3))); ax.text(90, -0.62, "目標 90", ha="center", va="bottom", fontsize=10.5, color=INK); ax.set(xlim=(0, 104), ylim=(y - 0.45, -0.6), yticks=[], xticks=range(0, 101, 20)); ax.tick_params(colors=SUB, length=0)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); [ax.spines[p].set_visible(False) for p in ax.spines]; ax.set_xlabel("嚴格 F1（標籤與值都要一字不差，%）；黑線 = 95% 信賴區間", color=SUB, fontsize=10); fig.suptitle(a.tag, x=0.01, ha="left", fontsize=15, fontweight="bold", color=INK); fig.legend(loc="upper right", ncol=2, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); FIG.mkdir(exist_ok=True); fig.savefig(FIG / a.name, facecolor="white"); index(a.name, a.cap or a.tag, a.src or "本專案"); print(a.name)


def rounds(a):
    """三輪驗收的 F1：本系統對部署中的系統（同一批單據）；黑線 = 95% 區間，虛線 = 人類參考線與目標"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from final33 import HUMAN
    plt.rcParams.update({"font.family": "Microsoft JhengHei", "axes.unicode_minus": False}); fig, ax = plt.subplots(figsize=(11, 7.2), dpi=150); y = 0.0; T = []; first = True
    for n, f in (("第一輪（照片；讀字用了 VLM）", HERE / "p33/V/final_V1.json"), ("第二輪（照片）", HERE / "p33/v2/final_V2.json"), ("第三輪（網路上的掃描件）", a.file or HERE / "p33/V3/final_V3.json")):
        R = json.loads(Path(f).read_text(encoding="utf-8"))["結果"]; ax.text(-1, y - 0.72, n, ha="right", va="center", fontsize=12, color=INK, fontweight="bold")
        for k in ("合計", "國內", "國外"):
            v, (lo, hi), b = R[k]["分數"]["F1"], R[k]["區間"]["F1"], R[k]["對照"]["分數"]["F1"]; ax.barh(y - 0.18, v, 0.32, color=KEYC, label="本系統" if first else None); ax.barh(y + 0.18, b, 0.32, color="#b8b8b8", label="部署中的系統" if first else None); first = False
            ax.plot([lo, hi], [y - 0.18] * 2, color=INK, lw=1.2, solid_capstyle="butt"); ax.text(2, y - 0.18, f"{v:.1f}", va="center", fontsize=11, color="white", fontweight="bold"); ax.text(b + 1, y + 0.18, f"{b:.1f}", va="center", fontsize=9.5, color=SUB); ax.text(-1, y, f"{k}（{R[k]['文件']} 份）", ha="right", va="center", fontsize=11.5, color=INK); T.append((n, k, v)); y += 1
        y += 0.75
    for x, s, h in ((HUMAN, f"人類參考線 {HUMAN:.0f}", "right"), (90, "目標 90", "left")):
        ax.axvline(x, color=INK, lw=1.2, ls=(0, (4, 3))); ax.text(x + (0.6 if h == "left" else -0.6), -1.05, s, ha=h, va="bottom", fontsize=10.5, color=INK)
    ax.set(xlim=(0, 104), ylim=(y - 1.2, -1.0), yticks=[], xticks=range(0, 101, 20)); ax.tick_params(colors=SUB, length=0); ax.grid(axis="x", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); [ax.spines[p].set_visible(False) for p in ax.spines]
    ax.set_xlabel("嚴格 F1（標籤與值都要一字不差，%）；黑線 = 95% 信賴區間", color=SUB, fontsize=10); fig.legend(loc="upper right", ncol=2, frameon=False, fontsize=10.5); fig.tight_layout(rect=(0, 0, 1, 0.95)); FIG.mkdir(exist_ok=True); fig.savefig(FIG / a.name, facecolor="white"); index(a.name, a.cap or a.tag, a.src or "本專案"); print(a.name, T)


def human(a):
    """人對人的一致率（human33.py agree）與系統的驗收分數，同一把尺；虛線 = 人類參考線（final33.HUMAN）與目標 90"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from final33 import HUMAN
    plt.rcParams.update({"font.family": "Microsoft JhengHei", "axes.unicode_minus": False}); J = lambda f: json.loads(Path(f).read_text(encoding="utf-8")) if Path(f).exists() else {}   # noqa: E731
    A = J(HERE / "p33/human/agree.json"); rows = [("人對人", n, A[k]["嚴格"], A[k]["嚴格區間"], KEYC) for n, k in (("英文表單：原版 對 2020 修訂版（199 份）", "FUNSD 原版 對 Vu"), ("英文表單：原版 對 2024 重標版（199 份）", "FUNSD 原版 對 RFUND"),
                                                                                                         ("英文表單：2020 版 對 2024 版（199 份）", "FUNSD Vu 對 RFUND"), ("中、日、法、義、葡表單（250 份）", "XFUND 五種語言"))]
    for n, f in (("第一輪驗收", HERE / "p33/V/final_V1.json"), ("第二輪驗收", HERE / "p33/v2/final_V2.json"), ("第三輪驗收", HERE / "p33/V3/final_V3.json")):
        r = (J(f).get("結果") or {}).get("合計")
        if r:
            rows.append(("系統", f"{n}（{r['文件']} 份）", r["分數"]["F1"], r["區間"]["F1"], "#f47230"))
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(rows) + 1.9), dpi=150); seen = set()
    for y, (g, n, v, (lo, hi), c) in enumerate(rows):
        ax.barh(y, v, 0.56, color=c, label={"人對人": "兩組真人的標籤互比", "系統": "本系統 對 答案"}[g] if g not in seen else None); seen.add(g)
        ax.plot([lo, hi], [y, y], color=INK, lw=1.2, solid_capstyle="butt"); ax.text(2, y, f"{v:.1f}", va="center", fontsize=11.5, color="white", fontweight="bold"); ax.text(-1, y, n, ha="right", va="center", fontsize=11.5, color=INK)
    for x, s, h in ((HUMAN, f"人類參考線 {HUMAN:.0f}", "right"), (90, "目標 90", "left")):
        ax.axvline(x, color=INK, lw=1.2, ls=(0, (4, 3))); ax.text(x + (0.6 if h == "left" else -0.6), -0.62, s, ha=h, va="bottom", fontsize=10.5, color=INK)
    ax.set(xlim=(0, 104), ylim=(len(rows) - 0.55, -0.6), yticks=[], xticks=range(0, 101, 20)); ax.tick_params(colors=SUB, length=0); ax.grid(axis="x", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); [ax.spines[p].set_visible(False) for p in ax.spines]
    ax.set_xlabel("嚴格 F1（標籤與值都要一字不差，%）；黑線 = 95% 信賴區間", color=SUB, fontsize=10); fig.legend(loc="upper right", ncol=2, frameon=False, fontsize=10.5); fig.tight_layout(rect=(0, 0, 1, 0.93)); FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "人類參考線.png", facecolor="white"); index("人類參考線.png", "兩組真人對同一批表單的標籤互比，和系統的驗收分數用同一把尺", "資料：FUNSD（2019）、Vu & Nguyen 修訂版（2020）、XFUND、RFUND（2024）；計算：本專案"); print("人類參考線.png")


def reading(a):
    """A4 讀字測試（webread.py score）：標籤與值都一字不差的比例，依掃描品質；只有一個系列 → 不放圖例"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Microsoft JhengHei", "axes.unicode_minus": False}); S = json.loads(Path(a.file).read_text(encoding="utf-8")); T = {tuple(k) if isinstance(k, list) else k: v for k, v in S["分組"]}
    R = [(n, T[k]) for n, k in (("全部", "全部"), ("一般掃描", ("劣化", 0)), ("輕微模糊、偏淡", ("劣化", 1)), ("影印機的黑白二值", ("劣化", 3)), ("重度模糊、偏淡", ("劣化", 2)))]
    fig, ax = plt.subplots(figsize=(11, 0.62 * len(R) + 1.5), dpi=150)
    for y, (n, (g, k, v, b)) in enumerate(R):
        ax.barh(y, 100 * b / g, 0.56, color=KEYC); ax.text(100 * b / g + 1, y, f"{100 * b / g:.1f}", va="center", fontsize=11.5, color=INK, fontweight="bold"); ax.text(-1, y, f"{n}（{g} 組）", ha="right", va="center", fontsize=11.5, color=INK, fontweight="bold" if not y else "normal")
    ax.set(xlim=(0, 104), ylim=(len(R) - 0.55, -0.55), yticks=[], xticks=range(0, 101, 20)); ax.tick_params(colors=SUB, length=0); ax.grid(axis="x", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True); [ax.spines[q].set_visible(False) for q in ax.spines]
    ax.set_xlabel("標籤與值都一字不差的比例（%）", color=SUB, fontsize=10); fig.tight_layout(); FIG.mkdir(exist_ok=True); fig.savefig(FIG / "讀字測試_A4.png", facecolor="white"); index("讀字測試_A4.png", f"A4 文件的讀字測試：{S['份']} 頁有文字層的網路 PDF 畫成掃描圖，再和 PDF 裡的文字比", "本專案"); print("讀字測試_A4.png")


def sheet(a):
    """一類一列的縮圖總覽（縮到看不出字，只看得出種類）"""
    from PIL import Image, ImageDraw, ImageOps
    D = [(Path(x["image"]).stem, x["image"]) for f in a.lists.split(",") for x in json.loads(Path(f).read_text(encoding="utf-8"))]
    for i in range(0, len(D), 45):
        credits(argparse.Namespace(docs=",".join(n for n, _ in D[i:i + 45])))
    N = {"s1": "電子發票", "s2": "統一發票", "s3": "收據", "s4": "車票票券", "1": "國外收據", "2": "國外票證", "3": "國外帳單", "4": "國外表單"}; G = {}
    for n, f in D:
        c = n.replace("v2", "").split("_")[0]; G.setdefault(N[c if c[0] == "s" else c[1]], []).append(f)
    w, h, g, L = 146, 196, 8, 250; nc = max(map(len, G.values())); M = Image.new("RGB", (L + nc * (w + g), len(G) * (h + g)), "white"); d = ImageDraw.Draw(M)
    for r, (k, fs) in enumerate(G.items()):
        y = r * (h + g); d.text((0, y + h / 2 - 62), k, font=font(52, True), fill=INK); d.text((0, y + h / 2 + 8), f"{len(fs)} 份", font=font(42), fill=SUB)
        for c, f in enumerate(fs):
            im = ImageOps.exif_transpose(Image.open(f)).convert("RGB"); im.thumbnail((w, h), Image.LANCZOS); M.paste(im, (L + c * (w + g) + (w - im.width) // 2, y + (h - im.height) // 2))
    M.save(FIG / a.name); index(a.name, f"{a.tag}的 {len(D)} 份單據（每一列是一類）", "照片：Wikimedia Commons，自由授權；每一張的作者與授權見附錄"); print(a.name, M.size, {k: len(v) for k, v in G.items()})


def add(a):
    import shutil
    FIG.mkdir(exist_ok=True); shutil.copy(a.file, FIG / a.name); index(a.name, a.cap, a.src); print(a.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["pairs", "readers", "vote", "ink", "tilt", "degrade", "types", "human", "credits", "add", "sheet", "reading", "rounds"])
    for k in ("pages", "raw", "gt", "docs", "mask", "dir", "doc", "file", "name", "cap", "src", "tag", "lists"):
        ap.add_argument(f"--{k}", default="")
    ap.add_argument("--rows", type=int, default=0); a = ap.parse_args(_a[1:])
    {"pairs": pairs, "readers": readers, "vote": vote, "ink": ink, "tilt": tilt, "degrade": degrade, "types": types, "human": human, "credits": credits, "add": add, "sheet": sheet, "reading": reading, "rounds": rounds}[a.cmd](a)
