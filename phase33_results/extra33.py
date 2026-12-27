"""Phase 33（192）：外加的公開資料集 → align33 用的統一格式（每份文件自帶 GT："g"）。
python -I extra33.py sibr            → D:/p33/extra/sibr/items.json ＋ ocr_list.json
SIBR（ModelScope iic/SIBR，Apache-2.0；1,000 份：醫療單據 600、英文單據 300、飯店單據 100；標籤用 PEneo 作者修正版 SIBR-revised-v1.0）：
  官方 train 600 → train 560 / val 40（種子 20261223，依類別分層）；官方 test 400 → test（只在最後跑一次）。
python -I extra33.py kvp10k [張數]  → D:/p33/extra/kvp10k/…（影像解到 img/）
KVP10k（IBM，標註 CDLA-Permissive 2.0；影像取自第三方上傳的 zip，授權沒寫 → 只在本機訓練用、不散布）：英文商業文件頁面，每組 key / 值一個框。
  只取 ≥ 3 組「key 與值都有框」的頁；依來源網域分組抽樣（同一網域最多 25 頁）；同網域不跨 train / val。標註沒有逐字的字詞框 → "geo": True（align33 用位置對字元）。
python -I extra33.py kvp10k_lines    → D:/p33/extra/kvp10k/ocr/：不重跑 PP-OCR，用資料集自帶的 OCR 字詞湊成「行」（同一列、水平空隙 < g 個字高就接起來；
  g 每頁從 0.8–1.6 抽，模擬 PP-OCR 把 key 與值黏成一行的程度）
python -I extra33.py naf             → D:/p33/extra/naf/…
NAF（CDLA-Permissive 1.0，美國國家檔案館的表單，多半有手寫）：text ↔ field 的關係；samePairs 併成同一個實體；整欄 / 整列的大框（fieldCol / fieldRow）不用（標成忽略）。
g = {"entities": [{"id","box","text","role","field","words": [[框, 文字]…]}], "links": [[key, value]], "rows": [], "has": {...}, ["geo","rest","ignore"]}"""
import json
import random
import sys
import zipfile
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path("D:/p33")
LAB = {"question": "key", "answer": "value", "header": "header", "other": "other"}


def join(ts):
    s = ""
    for t in ts:
        t = t.strip()
        if s and s[-1].isascii() and t[:1].isascii():
            s += " "
        s += t
    return s


def rfund_g(d):
    """PEneo 的格式：entities（每個實體的 lines）＋ relations。"""
    ents = []
    for e in d["entities"]:
        ls = [l for l in e["lines"] if (l.get("text") or "").strip()]
        if not ls:
            continue
        bs = [l["bbox"] for l in ls]
        ents.append({"id": e["id"], "box": [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)],
                     "text": join(l["text"] for l in ls), "role": LAB.get(e["label"], "other"), "field": None, "words": [[l["bbox"], l["text"]] for l in ls]})
    role = {e["id"]: e["role"] for e in ents}
    links = set()
    for r in d["relations"]["kv_entity"]:
        a, b = r["from_id"], r["to_id"]
        if role.get(a) == "value" and role.get(b) == "key":
            a, b = b, a
        if role.get(a) == "key" and role.get(b) == "value":
            links.add((a, b))
    return {"entities": ents, "links": sorted(links), "rows": [], "has": {"role": True, "field": False, "link": True, "row": False}}


def sibr():
    src, out = ROOT / "data" / "SIBR", ROOT / "extra" / "sibr"
    out.mkdir(parents=True, exist_ok=True)
    img = src / "x"
    if not (img / "images").exists():
        zipfile.ZipFile(src / "images.zip").extractall(img)
    lab = ROOT / "data" / "SIBR_revised" / "x" / "SIBR_revised" / "converted_label"
    rng = random.Random(20261223)
    items, nr, nl = [], 0, 0
    for sp in ("train", "test"):
        ids = sorted(Path(x).stem for x in (src / f"{sp}.txt").read_text(encoding="utf-8").split())
        val = set()
        if sp == "train":
            for c in ("med", "eng", "hot"):
                g = [i for i in ids if i.startswith(c)]
                val |= set(rng.sample(g, round(40 * len(g) / len(ids))))
        for i in ids:
            d = json.loads((lab / f"{i}.json").read_text(encoding="utf-8"))
            p = img / "images" / d["img"]["fname"]
            assert p.exists(), p
            g = rfund_g(d)
            nr += len(d["relations"]["kv_entity"]); nl += len(g["links"])
            items.append({"ds": "sibr", "split": "val" if i in val else sp, "id": i, "image": str(p), "g": g})
    (out / "items.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    (out / "ocr_list.json").write_text(json.dumps([{"id": f"sibr__{x['id']}", "image": x["image"]} for x in items], ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print(Counter(x["split"] for x in items), "relations", nr, "→ key/value 連結", nl)


def save(name, items):
    out = ROOT / "extra" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    (out / "ocr_list.json").write_text(json.dumps([{"id": f"{name}__{x['id']}", "image": x["image"]} for x in items], ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print(name, Counter(x["split"] for x in items), "實體", sum(len(x["g"]["entities"]) for x in items), "連結", sum(len(x["g"]["links"]) for x in items))


def kvp10k(n=3000, n_val=60):
    from collections import defaultdict
    from urllib.parse import urlparse
    z = zipfile.ZipFile(ROOT / "data" / "KVP10k_images" / "KVP10k.zip")
    names = sorted(x[len("train/gts/"):-5] for x in z.namelist() if x.startswith("train/gts/") and x.endswith(".json"))
    rng = random.Random(20261223)
    rng.shuffle(names)
    by, pool = defaultdict(int), []
    for h in names:
        kv = json.loads(z.read(f"train/gts/{h}.json"))["kvps_list"]
        if sum(1 for p in kv if p["type"] == "kvp" and p["key"].get("bbox") and p["value"].get("bbox")) < 3:
            continue
        dom = urlparse(json.loads(z.read(f"train/items/{h}.json"))["image_url"]).netloc.lower()
        if by[dom] >= 25:
            continue
        by[dom] += 1
        pool.append((h, dom, kv))
        if len(pool) >= n + n_val:
            break
    doms = sorted(by); rng.shuffle(doms)
    val, c = set(), 0
    for d in doms:
        if c < n_val and by[d] <= 5:
            val.add(d); c += by[d]
    img = ROOT / "extra" / "kvp10k" / "img"
    img.mkdir(parents=True, exist_ok=True)
    items = []
    for h, dom, kv in pool:
        ents, links, at = [], [], {}

        def ent(role, o):
            k = (role, tuple(o["bbox"]))
            if k not in at:
                at[k] = len(ents)
                ents.append({"id": len(ents), "box": o["bbox"], "text": o.get("text") or "", "role": role, "field": None, "words": [[o["bbox"], o.get("text") or ""]]})
            return at[k]
        for p in kv:
            kb, vb = p["key"].get("bbox"), (p.get("value") or {}).get("bbox")
            if p["type"] == "kvp" and kb and vb:
                links.append([ent("key", p["key"]), ent("value", p["value"])])
            elif p["type"] == "unvalued" and kb:
                ent("key", p["key"])
            elif p["type"] == "unkeyed" and vb:
                ent("skip", p["value"])                    # 沒有印出 key 的值（名稱、地址…）：FUNSD 的習慣是 header / other → 不監督
        f = img / f"{h}.png"
        if not f.exists():
            f.write_bytes(z.read(f"train/images/{h}.png"))
        items.append({"ds": "kvp10k", "split": "val" if dom in val else "train", "id": h[:24], "image": str(f),
                      "g": {"entities": ents, "links": links, "rows": [], "has": {"role": True, "field": False, "link": True, "row": False}, "geo": True, "rest": "other"}})
    print("網域", len(by))
    save("kvp10k", items)


def kvp10k_lines():
    z = zipfile.ZipFile(ROOT / "data" / "KVP10k_images" / "KVP10k.zip")
    out = ROOT / "extra" / "kvp10k" / "ocr"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261223)
    n = m = 0
    for it in json.loads((ROOT / "extra" / "kvp10k" / "items.json").read_text(encoding="utf-8")):
        pg = json.loads(z.read(f"train/ocrs/{Path(it['image']).stem}.json"))["pages"][0]
        ws = [(w["bbox"], w["text"].strip()) for w in pg["words"] if w["text"].strip() and w["bbox"][2] > w["bbox"][0] and w["bbox"][3] > w["bbox"][1]]
        g = rng.uniform(0.8, 1.6)
        ws.sort(key=lambda w: (w[0][1] + w[0][3]) / 2)
        rows = []
        for b, t in ws:                                    # 同一列：與那一列最後放進去的幾個字高度重疊 ≥ 60%
            for r in reversed(rows[-12:]):
                y0, y1 = r["y"]
                if min(b[3], y1) - max(b[1], y0) >= 0.6 * min(b[3] - b[1], y1 - y0):
                    r["w"].append((b, t))
                    r["y"] = [sum(x[0][1] for x in r["w"]) / len(r["w"]), sum(x[0][3] for x in r["w"]) / len(r["w"])]
                    break
            else:
                rows.append({"w": [(b, t)], "y": [b[1], b[3]]})
        lines = []
        for r in rows:
            r["w"].sort(key=lambda w: w[0][0])
            h = sorted(b[3] - b[1] for b, _ in r["w"])[len(r["w"]) // 2]
            cur = []
            for b, t in r["w"]:
                if cur and b[0] - cur[-1][0][2] >= g * h:
                    lines.append(cur); cur = []
                cur.append((b, t))
            lines.append(cur)
        ls = [{"box": [min(b[0] for b, _ in c), min(b[1] for b, _ in c), max(b[2] for b, _ in c), max(b[3] for b, _ in c)],
               "text": " ".join(t for _, t in c), "score": 1.0} for c in lines]
        (out / f"kvp10k__{it['id']}.json").write_text(json.dumps({"image": it["image"], "orig_wh": [pg["width"], pg["height"]], "synthetic_lines": round(g, 2),
                                                                 "pages": [{"width": pg["width"], "height": pg["height"], "upscale": None, "lines": ls}], "sec": 0}, ensure_ascii=False), encoding="utf-8")
        n += 1; m += len(ls)
    print("kvp10k", n, "頁，平均", round(m / n, 1), "行")


def naf():
    src = ROOT / "data" / "NAF"
    split = {}
    for sp, gs in json.loads((src / "repo" / "train_valid_test_split.json").read_text(encoding="utf-8")).items():
        for g, files in gs.items():
            for f in files:
                split[Path(f).stem] = {"valid": "val"}.get(sp, sp)
    box = lambda b: [min(p[0] for p in b["poly_points"]), min(p[1] for p in b["poly_points"]), max(p[0] for p in b["poly_points"]), max(p[1] for p in b["poly_points"])]   # noqa: E731
    items = []
    for f in sorted((src / "repo" / "groups").glob("*/*.json")):
        im = src / "x" / "labeled_images" / f"{f.stem}.jpg"
        if not im.exists():
            continue
        d = json.loads(f.read_text(encoding="utf-8"))
        T = {b["id"]: b for b in d["textBBs"] if b["type"] in ("text", "textP", "textMinor", "textInst", "textNumber")}
        V = {b["id"]: b for b in d["fieldBBs"] if b["type"] in ("field", "fieldP") and b.get("isBlank") in (0, 1, 2, 4)}
        big = [box(b) for b in d["fieldBBs"] if b["type"] in ("fieldCol", "fieldRow", "fieldCircle", "fieldRegion")] + [box(b) for b in d["textBBs"] if b["id"] not in T]
        big += [box(b) for b in d["fieldBBs"] if b["type"] == "comment"]
        A = {**T, **V}
        par = {i: i for i in A}

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]; a = par[a]
            return a
        for a, b in d["samePairs"]:
            if a in A and b in A and (a in T) == (b in T):
                par[find(b)] = find(a)
        rel = [(a, b) if a in T else (b, a) for a, b in d["pairs"] if (a in T and b in V) or (a in V and b in T)]
        keys = {find(a) for a, _ in rel}
        no, ents = {}, []
        for i in A:
            r = find(i)
            if r not in no:
                no[r] = len(ents)
                ents.append({"id": len(ents), "box": box(A[i]), "text": "", "role": "value" if r in V else "key" if r in keys else "other", "field": None, "words": []})
            e, b = ents[no[r]], box(A[i])
            e["words"].append([b, d.get("transcriptions", {}).get(i, "")])
            e["box"] = [min(e["box"][0], b[0]), min(e["box"][1], b[1]), max(e["box"][2], b[2]), max(e["box"][3], b[3])]
        links = sorted({(no[find(a)], no[find(b)]) for a, b in rel})
        if not links:
            continue
        items.append({"ds": "naf", "split": split.get(f.stem, "train"), "id": f.stem, "image": str(im),
                      "g": {"entities": ents, "links": links, "rows": [], "has": {"role": True, "field": False, "link": True, "row": False}, "geo": True, "ignore": big}})
    save("naf", items)


if __name__ == "__main__":
    {"sibr": sibr, "kvp10k": kvp10k, "kvp10k_lines": kvp10k_lines, "naf": naf}[sys.argv[1]](*map(int, sys.argv[2:]))
