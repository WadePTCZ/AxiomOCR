"""Phase 33（228）：第二輪驗收集 V2 的候選清單與下載（來源在 PROTOCOL9 補充 g 指定；第一輪的結果出來之前就排好順序。不看圖、不印標題）。
國內 4 層：第四批下載了但還沒看過的候選（照原本的 rank），車票再接照片池的 S4_車票（照 rank），每層最多 60 張。
國外 4 層：D:/p33/cat/reserve.json（保留的上傳者，沒有用在任何訓練）依分類樹的根分層；依標題排序後用種子 20261225 洗牌 = rank，每層同一位上傳者最多 3 張，取前 60 張。
近似複本（dHash ≤ 24，和既有的所有影像、使用者的樣本比）標 dup，不用。標準縮圖先下載（每張 4 秒），原圖之後用 commons_orig.py v2 照 rank 補。
python -I commons_v2.py   → D:/p33/v2/manifest.json、D:/p33/v2/img/<層>_<rank>.jpg（可以中途停掉再接著跑）"""
import json
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "phase21_results"))
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np                                        # noqa: E402
import commons_batch4 as b4                              # noqa: E402
import commons_sample as cs                              # noqa: E402
from commons_cat import EXT                               # noqa: E402

OUT, N = Path("D:/p33/v2"), 60
ROOT = {"Receipts": "j1", "Receipts by country": "j1", "Rail transport tickets": "j2", "Bus tickets by country": "j2", "Parking tickets": "j2", "Entrance tickets": "j2", "Tickets by country": "j2",
        "Invoices": "j3", "Invoices by country": "j3", "Forms (documents)": "j4", "Certificates": "j4", "Delivery notes": "j4"}
J = lambda f: json.loads(Path(f).read_text(encoding="utf-8"))                              # noqa: E731


def candidates():
    S = defaultdict(list)                                 # 層 → [{"title", "w", "h", "mime", "user", "old"（已經下載過的縮圖）}…]
    m4, g4 = J(b4.MAN)["strata"], J("D:/p33/commons4/gt.json"); done = {x["file"] for x in g4["docs"].values()} | {x["file"] for x in g4["excluded"]}
    pool = sorted(J("D:/p33/pool/manifest.json")["S4_車票"], key=lambda e: e["rank"])
    for s, v in m4.items():
        S[s.split("_")[0].lower()] = [{**e, "old": str(b4.IMG / e["file"])} for e in sorted(v, key=lambda e: e["rank"]) if e.get("file") and e["file"] not in done and not e.get("dup")]
    S["s4"] += [{**e, "old": f"D:/p33/pool/img/{e['file']}"} for e in pool if e.get("file") and not e.get("dup")]
    R = defaultdict(list); u = Counter()
    for e in J("D:/p33/cat/reserve.json"):
        R[ROOT[e["root"]]].append(e)
    for s in sorted(R):
        q = sorted(R[s], key=lambda e: e["title"]); random.Random(20261225).shuffle(q)
        for e in q:
            u[s, e["user"]] += 1
            if u[s, e["user"]] <= 3:
                S[s].append(e)
    return {s: [{**{k: e[k] for k in ("title", "w", "h", "mime", "old") if k in e}, "user": e.get("user") or e.get("artist") or "", "rank": i + 1, "file": f"v2{s}_{i + 1:03d}{EXT[e['mime']]}"} for i, e in enumerate(v[:N])] for s, v in sorted(S.items())}


def main():
    img = OUT / "img"; img.mkdir(parents=True, exist_ok=True); man = OUT / "manifest.json"
    if not man.exists():
        man.write_text(json.dumps({"seed": 20261225, "strata": candidates()}, ensure_ascii=False, indent=1), encoding="utf-8")
    M = J(man); L = [e for v in M["strata"].values() for e in v]; print({s: len(v) for s, v in M["strata"].items()}, flush=True)
    T = [e["title"] for e in L if "url" not in e]; at = {e["title"]: e for e in L}
    for i in range(0, len(T), 40):                        # 原圖的網址（commons_orig.py v2 用）
        for p in cs.api(action="query", prop="imageinfo", iiprop="url|size", titles="|".join(T[i:i + 40])).get("query", {}).get("pages", {}).values():
            if p.get("imageinfo") and p["title"] in at:
                at[p["title"]]["url"] = p["imageinfo"][0]["url"]
    print("沒有原圖網址", sum("url" not in e for e in L), flush=True); man.write_text(json.dumps(M, ensure_ascii=False, indent=1), encoding="utf-8")
    want, url = defaultdict(list), {}
    for e in L:
        if "old" not in e and not (img / e["file"]).exists():
            want[cs.std_width(e["w"])].append(e["title"])
    for wd, ts in want.items():
        for i in range(0, len(ts), 40):
            url.update(cs.thumb_urls(ts[i:i + 40], wd))
    for k, e in enumerate(L):
        f = img / e["file"]
        if f.exists():
            continue
        if "old" in e:
            shutil.copy(e["old"], f); continue
        if e["title"] not in url:
            continue
        try:
            f.write_bytes(cs.get(url[e["title"]][0]))
        except Exception as x:
            print(e["file"], "失敗", repr(x)[:100], flush=True); continue
        time.sleep(4.0)
        if k % 20 == 0:
            print(e["file"], flush=True)
    ref = b4.refs()                                       # 既有各批與使用者的樣本
    own = {Path(e["old"]).name for e in L if "old" in e}
    for d in (b4.IMG, Path("D:/p33/intl/img"), Path("D:/p33/intl/pool"), Path("D:/p33/pool/img"), Path("D:/p33/cat/tw"), Path("D:/p33/cat/intl")):
        ref.update({f"{d.name}:{p.name}": cs.dhash(p) for p in d.glob("*.*") if p.name not in own})
    c = Counter()
    for v in M["strata"].values():
        for e in v:
            f = img / e["file"]; h = cs.dhash(f) if f.exists() else None
            e["dup"] = h is None or any(r is not None and int(np.count_nonzero(h != r)) <= 24 for r in ref.values())
            if h is not None:
                ref[f.name] = h
            c[e["file"][:4], "沒有檔案" if not f.exists() else "近似複本" if e["dup"] else "可用"] += 1
    man.write_text(json.dumps(M, ensure_ascii=False, indent=1), encoding="utf-8"); print("完成", dict(c))


if __name__ == "__main__":
    main()
