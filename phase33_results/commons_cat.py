"""Phase 33（211）：訓練用的真實單據照片，走 Wikimedia Commons 的分類樹（deepcat；自由授權）。只當訓練（模型標弱標籤 ＋ 換標籤），不當 val / test。
排除：任何一份既有清單裡的檔案（國內第一～四批的候選、國外的候選）、驗收集 V 的上傳者（國外每層 rank 1–60、國內第四批 60 份）、分類名稱帶 2000 年以前年份或世紀的、
dHash ≤ 24 與任何既有影像相近的（download 時）。每位上傳者最多 CAP 張；依檔名排序後用種子 20261224 洗牌，照順序取。不印標題（可能含單據號碼）。
python -I commons_cat.py list                 → D:/p33/cat/list.json
python -I commons_cat.py pick → 國外依類型配額挑、保留兩成上傳者
python -I commons_cat.py download tw|intl <K>  → D:/p33/cat/<tw|intl>/（每張間隔 4 秒；已有的跳過）＋ D:/p33/x/cat_<tw|intl>/list.json"""
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "phase21_results"))
sys.stdout.reconfigure(encoding="utf-8")
import commons_batch4 as b4                              # noqa: E402
import commons_sample as cs                              # noqa: E402

OUT = Path("D:/p33/cat")
ROOT = {"tw": ["Receipts of Taiwan", "Tickets of Taiwan", "Invoices of Taiwan", "Forms of Taiwan"],
        "intl": ["Receipts by country", "Receipts", "Invoices by country", "Invoices", "Boarding passes", "Rail transport tickets", "Bus tickets by country", "Parking tickets", "Tickets by country",
                 "Entrance tickets", "Customs forms", "Shipping labels", "Forms (documents)", "Bills of lading", "Utility bills", "Delivery notes", "Certificates"]}
CAP = {"tw": 25, "intl": 6}
OLD = re.compile(r"century|世紀|(?<!\d)1[5-9]\d\d(?!\d)", re.I)
EXT = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


def used():
    """→ (既有清單的所有標題, 驗收集的上傳者)"""
    m2, m4 = json.loads(b4.M2.read_text(encoding="utf-8")), json.loads(b4.MAN.read_text(encoding="utf-8"))
    mi = json.loads(Path("D:/p33/intl/manifest.json").read_text(encoding="utf-8"))
    T = {it["title"] for m in (m2, m4, mi) for items in m["strata"].values() for it in items}
    U = {it["user"] for items in mi["strata"].values() for it in items[:60]}
    v4 = sorted({it["title"] for items in m4["strata"].values() for it in items if it.get("file")})
    for i in range(0, len(v4), 25):
        for p in cs.api(action="query", prop="imageinfo", iiprop="user", titles="|".join(v4[i:i + 25])).get("query", {}).get("pages", {}).values():
            U |= {x.get("user") for x in p.get("imageinfo") or []}
    return T, U


def listing():
    T, U = used(); print("既有標題", len(T), "驗收集上傳者", len(U), flush=True)
    res, seen = {}, set()
    for g, roots in ROOT.items():
        got, c = {}, Counter()
        for r in roots:
            P, cont = {}, {}
            while len(P) < 3000:                           # 續傳：分類資料會分好幾次回來，全部收齊才會換下一批搜尋結果
                d = cs.api(action="query", generator="search", gsrsearch=f'deepcat:"{r}"', gsrnamespace=6, gsrlimit=250, prop="imageinfo|categories", iiprop="size|mime|user", cllimit=500, **cont)
                for p in d.get("query", {}).get("pages", {}).values():
                    q = P.setdefault(p["title"], {"ii": None, "cat": []}); q["ii"] = q["ii"] or (p.get("imageinfo") or [None])[0]; q["cat"] += [k["title"] for k in p.get("categories") or []]
                cont = {k: v for k, v in d.get("continue", {}).items()}
                if not cont:
                    break
            n = len(P)
            for t, q in P.items():
                ii = q["ii"]
                if t in seen or not ii:
                    continue
                seen.add(t); w, h = ii.get("width") or 0, ii.get("height") or 0
                why = "既有" if t in T else "驗收上傳者" if ii.get("user") in U else "格式" if ii.get("mime") not in EXT else "太小" if min(w, h) < 600 or cs.std_width(w) < 0.75 * min(w, 1920) else \
                    "舊" if OLD.search(t) or any(OLD.search(k) for k in q["cat"]) else ""
                c[why or "可用"] += 1
                if not why:
                    got[t] = {"title": t, "user": ii["user"], "w": w, "h": h, "mime": ii["mime"], "root": r}
            print(g, r, n, dict(c), flush=True)
        q = [got[t] for t in sorted(got)]; random.Random(20261224).shuffle(q); u, keep = Counter(), []
        for it in q:
            u[it["user"]] += 1
            if u[it["user"]] <= CAP[g]:
                keep.append(it)
        res[g] = keep; print(g, "可用", len(q), "每人限量後", len(keep), "上傳者", len({i["user"] for i in keep}), Counter(i["root"] for i in keep).most_common(), flush=True)
        OUT.mkdir(parents=True, exist_ok=True); (OUT / "list.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


QUOTA = {"Invoices by country": 138, "Invoices": 9, "Forms (documents)": 109, "Delivery notes": 1, "Receipts by country": 130, "Receipts": 130, "Rail transport tickets": 60, "Bus tickets by country": 50,
         "Parking tickets": 40, "Entrance tickets": 30, "Tickets by country": 30, "Certificates": 40}


def pick():
    """國外 4,106 張 → 保留兩成上傳者（sha1(帳號) % 5 == 0）給以後的第二套驗收集，不下載、不訓練；其餘依類型配額取（偏重請款單與表單）→ list.json 的 intl_pick"""
    import hashlib
    f = OUT / "list.json"; d = json.loads(f.read_text(encoding="utf-8")); c, keep, res = Counter(), [], []
    for it in d["intl"]:
        if int(hashlib.sha1(it["user"].encode()).hexdigest(), 16) % 5 == 0:
            res.append(it); continue
        c[it["root"]] += 1
        if c[it["root"]] <= QUOTA.get(it["root"], 0):
            keep.append(it)
    random.Random(20261224).shuffle(keep); d["intl_pick"] = keep; f.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "reserve.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("保留", len(res), "張 /", len({i["user"] for i in res}), "人；挑出", len(keep), "張 /", len({i["user"] for i in keep}), "人", Counter(i["root"] for i in keep).most_common())


def download(g, k):
    import numpy as np
    todo = json.loads((OUT / "list.json").read_text(encoding="utf-8"))["intl_pick" if g == "intl" else g][:k]; img = OUT / g; img.mkdir(parents=True, exist_ok=True)
    ref = b4.refs()
    for d in (b4.IMG, Path("D:/p33/intl/img"), Path("D:/p33/intl/pool"), Path("D:/p33/pool/img"), OUT / "tw", OUT / "intl"):
        for p in d.glob("*.*"):
            if d != img or p.stem not in {f"{g}_{i:04d}" for i in range(len(todo))}:
                ref[f"{d.name}:{p.name}"] = cs.dhash(p)
    want, url, ok, dup = defaultdict(list), {}, [], 0
    for it in todo:
        want[cs.std_width(it["w"])].append(it["title"])
    for wd, ts in want.items():
        for i in range(0, len(ts), 40):
            url.update(cs.thumb_urls(ts[i:i + 40], wd))
    x = Path(f"D:/p33/x/cat_{g}"); x.mkdir(parents=True, exist_ok=True)
    for i, it in enumerate(todo):
        f = img / f"{g}_{i:04d}{EXT[it['mime']]}"
        if it["title"] not in url:
            continue
        if not f.exists():
            try:
                f.write_bytes(cs.get(url[it["title"]][0]))
            except Exception as e:
                print(f.name, "失敗", repr(e)[:120], flush=True); continue
            time.sleep(4.0)
        h = cs.dhash(f)
        if h is None or any(rh is not None and int(np.count_nonzero(h != rh)) <= 24 for rh in ref.values()):
            dup += 1; continue
        ref[f.name] = h; ok.append({"id": f"cat{g}_{i:04d}", "image": f.as_posix()})
        if len(ok) % 12 == 0:
            (x / "list.json").write_text(json.dumps(ok, ensure_ascii=False), encoding="utf-8"); print(len(ok), "張可用、近似複本", dup, flush=True)
    (x / "list.json").write_text(json.dumps(ok, ensure_ascii=False), encoding="utf-8"); print(g, "完成", len(ok), "張可用、近似複本", dup)


if __name__ == "__main__":
    listing() if sys.argv[1] == "list" else pick() if sys.argv[1] == "pick" else download(sys.argv[2], int(sys.argv[3]))
