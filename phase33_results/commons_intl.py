"""Phase 33（驗收）：國外單據的抽樣與下載（Wikimedia Commons，自由授權）。規則在 PROTOCOL9 §1，抓任何一張圖之前寫定。
每個搜尋詞前 100 筆 → 分層內去重（先出現的分層優先）→ 只留 jpg / png / webp、短邊 ≥ 600 px、
標準縮圖寬度 ≥ 0.75 × min(原圖寬, 1920)（縮圖會縮太多的不要：字會糊掉，抓原圖又被限流）→ 依檔名排序後用種子 20261223 洗牌 = rank。
python -I commons_intl.py search                    → D:/p33/intl/manifest.json（候選順序、授權、上傳者、網址）
python -I commons_intl.py download <K> [I1,I2…]     → 每層前 K 張下載到 D:/p33/intl/img/（已有的跳過；每張間隔 4 秒）＋ dHash 去重
所有檔案都是不可信的資料：只當影像讀，不執行。不印標題（標題可能含單據號碼）。"""
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "phase21_results"))
_a, sys.argv = sys.argv, sys.argv[:1]
import commons_batch4 as b4                              # noqa: E402  refs()：使用者的樣本 ＋ 前三批
import commons_sample as cs                              # noqa: E402

OUT = Path("D:/p33/intl"); IMG = OUT / "img"; MAN = OUT / "manifest.json"
SEED = 20261223
STRATA = {
    "I1_收據": ["sales receipt", "supermarket receipt", "restaurant receipt", "till receipt", "cash register receipt", "Kassenbon", "Kassenzettel", "Quittung",
                "ticket de caisse", "scontrino", "ricevuta", "ticket de compra", "recibo", "nota fiscal", "cupom fiscal", "talão", "レシート", "領収書", "영수증", "购物小票", "收银小票"],
    "I2_票證": ["train ticket", "bus ticket", "boarding pass", "museum ticket", "metro ticket", "ferry ticket", "Fahrkarte", "Fahrschein", "billet de train", "biglietto treno",
                "biglietto autobus", "billete de tren", "billete de autobús", "bilhete", "乗車券", "切符", "入場券", "승차권", "火车票", "登机牌"],
    "I3_帳單": ["invoice", "commercial invoice", "Rechnung", "facture", "fattura", "factura", "fatura", "請求書", "utility bill", "electricity bill", "hotel bill", "phone bill",
                "세금계산서", "增值税发票", "credit note", "proforma invoice"],
    "I4_表單": ["customs declaration form", "filled form", "application form", "registration form", "inspection certificate", "test certificate", "certificate of origin", "packing list",
                "delivery note", "Lieferschein", "bon de livraison", "納品書", "申込書", "shipping label", "air waybill", "parking ticket", "Formular", "formulaire", "modulo compilato", "formulario"],
}


def search():
    seen, strata = set(), {}
    for name, qs in STRATA.items():
        ts = []
        for q in qs:
            for off in (0, 50):
                hits = [h["title"] for h in cs.api(action="query", list="search", srnamespace=6, srlimit=50, sroffset=off, srsearch=q).get("query", {}).get("search", [])]
                ts += [t for t in hits if t not in seen]
                seen.update(hits)
                if len(hits) < 50:
                    break
        strata[name] = ts
        print(name, "搜尋到", len(ts), flush=True)
    batches, n = [[]], 0
    for t in (t for ts in strata.values() for t in ts):       # 每批 ≤ 50 個標題、編碼後 ≤ 5,000 字元（CJK 標題一個字要 9 個字元，太長會 HTTP 414）
        m = len(urllib.parse.quote(t)) + 3
        if len(batches[-1]) == 50 or n + m > 5000:
            batches.append([]); n = 0
        batches[-1].append(t); n += m
    info = {}
    for ts in batches:
        for p in cs.api(action="query", prop="imageinfo", iiprop="url|size|mime|user|extmetadata", titles="|".join(ts)).get("query", {}).get("pages", {}).values():
            ii = (p.get("imageinfo") or [{}])[0]
            em = ii.get("extmetadata") or {}
            info[p.get("title")] = {"url": ii.get("url"), "w": ii.get("width") or 0, "h": ii.get("height") or 0, "mime": ii.get("mime"), "user": ii.get("user"), "page": ii.get("descriptionurl"),
                                    "license": (em.get("LicenseShortName") or {}).get("value"), "artist": re.sub(r"<[^>]+>", "", (em.get("Artist") or {}).get("value") or "").strip()}
    man = {"seed": SEED, "queries": STRATA, "rule": "每個搜尋詞前 100 筆 → 去重 → jpg/png/webp、短邊 ≥ 600、標準縮圖寬 ≥ 0.75 × min(原圖寬, 1920) → 排序後洗牌", "strata": {}}
    for name, ts in strata.items():
        ok = [t for t in sorted(ts) if (x := info.get(t)) and x["mime"] in ("image/jpeg", "image/png", "image/webp") and min(x["w"], x["h"]) >= 600
              and cs.std_width(x["w"]) >= 0.75 * min(x["w"], 1920)]
        random.Random(SEED).shuffle(ok)
        man["strata"][name] = [{"rank": i + 1, "title": t, **info[t]} for i, t in enumerate(ok)]
        print(name, "合格", len(ok), "上傳者", len({info[t]["user"] for t in ok}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")


def download(k, only):
    import numpy as np
    man = json.loads(MAN.read_text(encoding="utf-8"))
    IMG.mkdir(parents=True, exist_ok=True)
    ref = b4.refs()
    for p in b4.IMG.iterdir():
        ref[f"batch4:{p.name}"] = cs.dhash(p)
    for name, items in man["strata"].items():
        tag = name.split("_")[0]
        if only and tag not in only:
            continue
        todo, want = items[:k], {}
        for it in todo:
            if not it.get("dl_url"):
                want.setdefault(cs.std_width(it["w"]), []).append(it["title"])
        for wd, ts in want.items():
            got = cs.thumb_urls(ts, wd)
            for it in todo:
                if it["title"] in got:
                    it["dl_url"], it["dl_w"], it["dl_h"] = got[it["title"]]
        for it in todo:
            it["file"] = f"{tag.lower()}_{it['rank']:03d}" + {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[it["mime"]]
            f = IMG / it["file"]
            if not f.exists():
                f.write_bytes(cs.get(it["dl_url"]))
                time.sleep(4.0)
            h = cs.dhash(f)
            it["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
            it["dup"] = next((rn for rn, rh in ref.items() if rn != f"intl:{f.name}" and h is not None and rh is not None and int(np.count_nonzero(h != rh)) <= 24), None)
            if it["dup"] is None and h is not None:
                ref[f"intl:{f.name}"] = h
            MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, "下載", len(todo), "近似複本", sum(1 for x in todo if x.get("dup")), flush=True)


def pool(n):
    """訓練用（PROTOCOL9 補充 c）：每一層 rank ≥ 61、上傳者沒有出現在任何一層的 rank 1–60、每人最多 5 張；存到 pool/，不動驗收的 manifest。"""
    from collections import Counter
    man = json.loads(MAN.read_text(encoding="utf-8"))
    V = {i["user"] for items in man["strata"].values() for i in items[:60]}
    out, f0 = MAN.parent / "pool", MAN.parent / "pool.json"
    out.mkdir(parents=True, exist_ok=True)
    got0 = json.loads(f0.read_text(encoding="utf-8")) if f0.exists() else {}
    for name, items in man["strata"].items():
        c, todo = Counter(), []
        for it in items[60:]:
            c[it["user"]] += 1
            if it["user"] not in V and c[it["user"]] <= 5 and len(todo) < n:
                todo.append(it)
        want = {}
        for it in todo:
            want.setdefault(cs.std_width(it["w"]), []).append(it)
        for wd, xs in want.items():
            url = cs.thumb_urls([x["title"] for x in xs], wd)
            for it in xs:
                f = out / (f"{name.split('_')[0].lower()}_{it['rank']:03d}" + {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[it["mime"]])
                if it["title"] in url and not f.exists():
                    f.write_bytes(cs.get(url[it["title"]][0])); time.sleep(4.0)
                if f.exists():
                    got0[f.name] = {"title": it["title"], "user": it["user"], "rank": it["rank"], "stratum": name}
                    f0.write_text(json.dumps(got0, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, "訓練用", len(todo), flush=True)


if __name__ == "__main__":
    {"search": lambda: search(), "download": lambda: download(int(_a[2]), _a[3].split(",") if len(_a) > 3 else None), "pool": lambda: pool(int(_a[2]))}[_a[1]]()
