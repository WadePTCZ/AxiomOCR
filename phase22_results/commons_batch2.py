"""Phase 22 ②：第二批沒看過的測試集（Wikimedia Commons，自由授權）。規則在看任何一張圖之前寫定（PROTOCOL2.md）。
S1–S4：沿用第一批的候選順序（phase21_results/commons_test/manifest.json，同一個種子），從第一批看過的最後一個 rank 之後接著取
       → 這些圖第一批沒看過、系統沒跑過。
S5（新增）：表單 / 報告 / 證明類（使用者回報的環境檢驗報告這類「複雜的未知單據」），新的搜尋詞、同樣的過濾與種子。
下載：Commons 標準縮圖（與第一批相同），每張間隔 4 秒；dHash 與開發集 15 張、第一批 64 張（納入 ＋ 排除）比對，重複的標 dup。
python -I commons_batch2.py search          → commons_test2/manifest2.json（S5 的搜尋；S1–S4 從第一批複製）
python -I commons_batch2.py download K      → 每層取 K 個候選下載到 commons_test2/img/（第一批已下載的同一張直接複製）
所有下載的檔案都是不可信的資料：只當影像讀，不執行；這支程式不印標題（標題常含發票號碼）。"""
import hashlib
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
P21 = HERE.parent / "phase21_results"
sys.path.insert(0, str(P21))
import commons_sample as cs                              # noqa: E402  get / api / thumb_urls / std_width / dhash（同一套下載規則）

OUT = HERE / "commons_test2"
IMG = OUT / "img"
MAN = OUT / "manifest2.json"
DEV = HERE.parent / "參考資料" / "台灣發票收據"
SEED = 20261209
S5 = {"S5_表單報告證明": ["檢驗報告", "檢測報告", "繳費單", "繳款書", "繳費通知單", "證明書 臺灣", "證明書 台灣", "申請書 台灣",
                       "報價單", "估價單", "送貨單", "出貨單", "訂購單", "收費證明", "台灣 表單"]}
START = {"S1_電子發票": 11, "S2_統一發票": 12, "S3_收據": 12, "S4_車票": 33}   # 第一批看過的最後一個 rank + 1


def search():
    m1 = json.loads((P21 / "commons_test" / "manifest.json").read_text(encoding="utf-8"))
    seen1 = {it["title"] for items in m1["strata"].values() for it in items}
    man = {"seed": SEED, "queries": {**m1["queries"], **S5}, "start_rank": START,
           "rule": "S1–S4 沿用第一批的順序、從 start_rank 接著取；S5：每個搜尋詞前 100 筆 → 去掉第一批出現過的 → jpg/png/webp 且短邊 ≥ 300 → 排序後固定種子洗牌",
           "strata": {k: [it for it in v if it["rank"] >= START[k]] for k, v in m1["strata"].items()}}
    titles = []
    for q in S5["S5_表單報告證明"]:
        for off in (0, 50):
            d = cs.api(action="query", list="search", srnamespace=6, srlimit=50, sroffset=off, srsearch=q)
            for h in d.get("query", {}).get("search", []):
                if h["title"] not in seen1 and h["title"] not in titles:
                    titles.append(h["title"])
            time.sleep(1.0)
    info = {}
    for i in range(0, len(titles), 50):
        d = cs.api(action="query", prop="imageinfo", iiprop="url|size|mime|extmetadata", titles="|".join(titles[i:i + 50]))
        for p in d.get("query", {}).get("pages", {}).values():
            ii = (p.get("imageinfo") or [{}])[0]
            em = ii.get("extmetadata") or {}
            info[p.get("title")] = {"url": ii.get("url"), "w": ii.get("width"), "h": ii.get("height"), "mime": ii.get("mime"),
                                    "bytes": ii.get("size"), "page": ii.get("descriptionurl"),
                                    "license": (em.get("LicenseShortName") or {}).get("value"),
                                    "artist": re.sub(r"<[^>]+>", "", (em.get("Artist") or {}).get("value") or "").strip()}
        time.sleep(1.0)
    ok = [t for t in sorted(titles) if (info.get(t) or {}).get("mime") in ("image/jpeg", "image/png", "image/webp")
          and min((info[t].get("w") or 0), (info[t].get("h") or 0)) >= 300]
    random.Random(SEED).shuffle(ok)
    man["strata"]["S5_表單報告證明"] = [{"rank": i + 1, "title": t, **info[t]} for i, t in enumerate(ok)]
    OUT.mkdir(parents=True, exist_ok=True)
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in man["strata"].items():
        print(f"{k}: 候選 {len(v)}（從 rank {v[0]['rank'] if v else '-'} 開始）")


def download(k):
    import numpy as np
    man = json.loads(MAN.read_text(encoding="utf-8"))
    IMG.mkdir(parents=True, exist_ok=True)
    ref = {f"dev:{p.name}": cs.dhash(p) for p in DEV.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")}
    gt1 = json.loads((P21 / "commons_test" / "gt.json").read_text(encoding="utf-8"))
    for f in [d["file"] for d in gt1["docs"].values()] + [e["file"] for e in gt1["excluded"]]:
        ref[f"batch1:{f}"] = cs.dhash(P21 / "commons_test" / "img" / f)
    m1 = json.loads((P21 / "commons_test" / "manifest.json").read_text(encoding="utf-8"))
    have1 = {it["title"]: it for items in m1["strata"].values() for it in items if it.get("file")}
    for name, items in man["strata"].items():
        tag = name.split("_")[0].lower()
        todo = items[:k]
        want = {}
        for it in todo:
            if it["title"] in have1 and (P21 / "commons_test" / "img" / have1[it["title"]]["file"]).exists():
                continue
            if not it.get("dl_url"):
                want.setdefault(cs.std_width(it["w"]), []).append(it["title"])
        for wd, ts in want.items():
            for t, (u, tw, th) in cs.thumb_urls(ts, wd).items():
                for it in todo:
                    if it["title"] == t:
                        it.update(dl_url=u, dl_w=tw, dl_h=th, dl_req_w=wd)
        for it in todo:
            ext = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[it["mime"]]
            it["file"] = f"{tag}_{it['rank']:03d}{ext}"
            p = IMG / it["file"]
            if not p.exists():
                src = have1.get(it["title"])
                if src and (P21 / "commons_test" / "img" / src["file"]).exists():
                    shutil.copy2(P21 / "commons_test" / "img" / src["file"], p)
                    it.update(dl_kind="thumb_std", dl_w=src.get("dl_w"), dl_h=src.get("dl_h"), copied_from_batch1_download=True)
                else:
                    p.write_bytes(cs.get(it["dl_url"]))
                    it["dl_kind"] = "thumb_std"
                    time.sleep(4.0)
                MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
            it["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
            h = cs.dhash(p)
            it["dup"] = None
            if h is not None:
                for rn, rh in ref.items():
                    if rh is not None and int(np.count_nonzero(h != rh)) <= 24:
                        it["dup"] = rn
            print(f"  {it['file']}  {it['w']}×{it['h']} → {it.get('dl_w')}×{it.get('dl_h')}  {it['license']}"
                  + (f"  ＝{it['dup']}" if it["dup"] else ""), flush=True)
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "search":
        search()
    else:
        download(int(sys.argv[2]))
