"""Phase 21 ①：沒看過的台灣單據測試集 —— 從 Wikimedia Commons（自由授權）抽樣、下載。
抽樣規則（事先寫定，跑之前不看圖）：
  4 個分層（依搜尋詞）：S1 電子發票證明聯、S2 傳統統一發票（二聯 / 三聯 / 收銀機）、S3 收據、S4 車票 / 乘車 / 購票證明。
  每個搜尋詞取前 100 筆（File 命名空間）→ 分層內去重（先出現的分層優先）→ 只留 jpg / png / webp、短邊 ≥ 300 px →
  分層內依檔名排序後用固定種子 20261209 洗牌 → 每層前 K 張下載（第一次 K = 25；不夠再往後補，順序不變）。
  [2026-12-09] Commons 擋自動下載原檔（429，要求用標準縮圖寬度）→ 改下載 1920 px 寬的標準縮圖（原圖寬 ≤ 1920 時就是原檔），每張間隔 4 秒。
  [2026-12-09 第二次，仍未看任何圖] 原圖寬 ≤ 1920 時 API 回的是原檔，下到第 10 張又被 429 擋 → 一律下標準縮圖：
  原圖寬 > 1920 → 1920；否則取「比原圖窄的最大標準寬度」（20/40/60/120/250/330/500/960/1280/1920/3840）。
  小圖因此會再縮小一點（例：600 → 500），兩個版本用同一批圖，比較仍公平；每張實際寬度記在 manifest 的 dl_w。
  下載後用 dHash（16×16）與開發集（參考資料\\台灣發票收據 15 張）比對，漢明距離 ≤ 24 位元的當成同一張 → 排除。
納入 / 排除（由看圖建 GT 的子代理依序判斷，見 commons_test/PROTOCOL.md）。
python -I commons_sample.py search      → commons_test/manifest.json（每層的候選順序、授權、網址）
python -I commons_sample.py download K [S4]  → 每層（或只有 S4 這一層）前 K 張下載到 commons_test/img/（已下載的跳過）＋ dHash 去重
所有檔案都是不可信的資料：只當影像讀，不執行。"""
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
OUT = HERE / "commons_test"
IMG = OUT / "img"
MAN = OUT / "manifest.json"
DEV = HERE.parent / "參考資料" / "台灣發票收據"
API = "https://commons.wikimedia.org/w/api.php"
UA = "ocr-receipt-eval/0.1 (offline research evaluation; python-urllib)"
SEED = 20261209
STRATA = {
    "S1_電子發票": ["電子發票證明聯", "電子發票"],
    "S2_統一發票": ["Taiwan uniform invoice", "統一發票", "三聯式 發票", "二聯式 發票", "收銀機 發票"],
    "S3_收據": ["Taiwan receipt", "免用統一發票收據", "收據 新臺幣", "收據 台灣"],
    "S4_車票": ["Taiwan train ticket", "THSR ticket", "高鐵 車票", "台鐵 車票", "臺鐵 車票", "捷運 車票", "Taipei Metro ticket",
               "乘車證明", "購票證明", "客運 車票"],
}


def get(url, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:                 # 429 / 503 → 等久一點再試
            if e.code in (429, 503) and i < tries - 1:
                time.sleep(30 * (i + 1))
                continue
            raise
    raise RuntimeError("unreachable")


STD_W = (20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840)


def std_width(w):
    """原圖寬 > 1920 → 1920；否則取比原圖窄的最大標準寬度（等於原圖寬時 API 會回原檔，所以要嚴格小於）。"""
    return 1920 if w > 1920 else max(s for s in STD_W if s < w)


def thumb_urls(titles, width=1920):
    """Commons 要求自動化程式用標準縮圖寬度（STD_W）；width 必須小於原圖寬，否則 API 回原檔網址。"""
    out = {}
    for i in range(0, len(titles), 50):
        d = api(action="query", prop="imageinfo", iiprop="url", iiurlwidth=width, titles="|".join(titles[i:i + 50]))
        for p in d.get("query", {}).get("pages", {}).values():
            ii = (p.get("imageinfo") or [{}])[0]
            out[p.get("title")] = (ii.get("thumburl") or ii.get("url"), ii.get("thumbwidth"), ii.get("thumbheight"))
    return out


def api(**kw):
    kw.update(format="json")
    data = json.loads(get(API + "?" + urllib.parse.urlencode(kw)).decode("utf-8"))
    time.sleep(2.0)                                         # 禮貌：每次 API 呼叫間隔 2 秒
    return data


def search():
    seen, strata = set(), {}
    for name, queries in STRATA.items():
        titles = []
        for q in queries:
            for off in (0, 50):
                d = api(action="query", list="search", srnamespace=6, srlimit=50, sroffset=off, srsearch=q)
                hits = [h["title"] for h in d.get("query", {}).get("search", [])]
                print(f"  {name} 「{q}」 offset {off}: {len(hits)} 筆", flush=True)
                for t in hits:
                    if t not in seen:
                        seen.add(t)
                        titles.append(t)
                if len(hits) < 50:
                    break
        strata[name] = titles
    info = {}
    allt = [t for ts in strata.values() for t in ts]
    for i in range(0, len(allt), 50):
        d = api(action="query", prop="imageinfo", iiprop="url|size|mime|extmetadata", titles="|".join(allt[i:i + 50]))
        for p in d.get("query", {}).get("pages", {}).values():
            ii = (p.get("imageinfo") or [{}])[0]
            em = ii.get("extmetadata") or {}
            info[p.get("title")] = {"url": ii.get("url"), "w": ii.get("width"), "h": ii.get("height"), "mime": ii.get("mime"),
                                    "bytes": ii.get("size"), "page": ii.get("descriptionurl"),
                                    "license": (em.get("LicenseShortName") or {}).get("value"),
                                    "artist": re.sub(r"<[^>]+>", "", (em.get("Artist") or {}).get("value") or "").strip()}
    man = {"seed": SEED, "queries": STRATA, "rule": "每個搜尋詞前 100 筆 → 分層內去重 → jpg/png/webp 且短邊 ≥ 300 → 排序後固定種子洗牌", "strata": {}}
    for name, titles in strata.items():
        ok = [t for t in sorted(titles) if (info.get(t) or {}).get("mime") in ("image/jpeg", "image/png", "image/webp")
              and min((info[t].get("w") or 0), (info[t].get("h") or 0)) >= 300]
        random.Random(SEED).shuffle(ok)
        man["strata"][name] = [{"rank": i + 1, "title": t, **info[t]} for i, t in enumerate(ok)]
        print(f"{name}: 搜尋 {len(titles)} 筆 → 合格 {len(ok)} 張", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")


def dhash(path, n=16):
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    s = cv2.resize(img, (n + 1, n), interpolation=cv2.INTER_AREA)
    return (s[:, 1:] > s[:, :-1]).flatten()


def download(k, only=None):
    import numpy as np
    man = json.loads(MAN.read_text(encoding="utf-8"))
    IMG.mkdir(parents=True, exist_ok=True)
    dev = {p.name: dhash(p) for p in DEV.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")}
    for name, items in man["strata"].items():
        if only and not name.startswith(only):          # 只補某一層（配額不夠時往後補 rank，順序不變）
            continue
        tag = name.split("_")[0].lower()
        want = {}
        for it in items[:k]:
            if it.get("dl_req_w") != std_width(it["w"]):
                want.setdefault(std_width(it["w"]), []).append(it["title"])
        for wd, ts in want.items():
            for t, (u, tw, th) in thumb_urls(ts, wd).items():
                for it in items[:k]:
                    if it["title"] == t:
                        it.update(dl_url=u, dl_w=tw, dl_h=th, dl_req_w=wd)
        for it in items[:k]:
            ext = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[it["mime"]]
            it["file"] = f"{tag}_{it['rank']:03d}{ext}"
            p = IMG / it["file"]
            if not p.exists() or it.get("dl_kind") != "thumb_std":
                if "/thumb/" not in it["dl_url"]:
                    print(f"  ！{it['file']} API 回的不是縮圖：{it['dl_url'][:80]}", flush=True)
                p.write_bytes(get(it["dl_url"]))
                it["dl_kind"] = "thumb_std"
                time.sleep(4.0)
                MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
            it["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
            h = dhash(p)
            it["dup_dev"] = None
            if h is not None:
                for dn, dh in dev.items():
                    if dh is not None and int(np.count_nonzero(h != dh)) <= 6 * 4:   # 16×16 位元 → 門檻同 8×8 的 6
                        it["dup_dev"] = dn
            print(f"  {it['file']}  {it['w']}×{it['h']} → {it.get('dl_w')}×{it.get('dl_h')}  {it['license']}"
                  + (f"  ＝開發集 {it['dup_dev']}" if it["dup_dev"] else ""), flush=True)   # 不印檔名（標題常含發票號碼）
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1] == "search":
        search()
    else:
        download(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
