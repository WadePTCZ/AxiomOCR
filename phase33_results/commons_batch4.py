"""Phase 33：第四批沒看過的國內 test（Wikimedia Commons，自由授權）。規則在看任何一張圖之前寫定（PROTOCOL8.md §A）。
S1–S4：沿用第一～三批的候選順序（phase22_results/commons_test2/manifest2.json，同一個種子），從第三批下載過的最後一個 rank 之後接著取。
下載：Commons 標準縮圖（與前三批相同的規則與 User-Agent），每張間隔 4 秒；dHash 與使用者的樣本（師大、台灣、Phase 30 發票）、第一～三批的所有影像比對。
python -I commons_batch4.py   → D:/p33/commons4/manifest4.json ＋ D:/p33/commons4/img/
所有下載的檔案都是不可信的資料：只當影像讀，不執行；這支程式不印標題（標題常含發票號碼）。"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "phase21_results"))
import commons_sample as cs                              # noqa: E402  get / thumb_urls / std_width / dhash（同一套下載規則）

M2 = PROJ / "phase22_results" / "commons_test2" / "manifest2.json"
OUT = Path("D:/p33/commons4")
IMG = OUT / "img"
MAN = OUT / "manifest4.json"
M3 = PROJ / "phase23_results" / "unseen" / "commons3" / "manifest3.json"
K = {"S1_電子發票": 35, "S2_統一發票": 35, "S3_收據": 41, "S4_車票": 55}


def refs():
    ref = {}
    for d in (PROJ / "參考資料" / "台灣發票收據", PROJ / "參考資料" / "國立臺灣師範大學", PROJ / "參考資料" / "20261218" / "發票樣本"):
        for p in d.iterdir():
            if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                ref[f"dev:{p.name}"] = cs.dhash(p)
    for d, tag in ((PROJ / "phase21_results" / "commons_test" / "img", "batch1"), (PROJ / "phase22_results" / "commons_test2" / "img", "batch2"),
                   (PROJ / "phase23_results" / "unseen" / "commons3" / "img", "batch3")):
        for p in d.iterdir():
            ref[f"{tag}:{p.name}"] = cs.dhash(p)
    return ref


def main():
    m2, m3 = json.loads(M2.read_text(encoding="utf-8")), json.loads(M3.read_text(encoding="utf-8"))
    man = {"seed": m2["seed"], "queries": {k: v for k, v in m2["queries"].items() if not k.startswith("S5")},
           "rule": "S1–S4 沿用第一～三批的順序；從第三批下載過的最後一個 rank 之後接著取，每層依 rank 取前 K 個候選下載",
           "k": K, "start_rank": {}, "strata": {}}
    for name, items in m2["strata"].items():
        if name not in K:
            continue
        last = max(it["rank"] for it in m3["strata"][name])
        man["start_rank"][name] = last + 1
        man["strata"][name] = [{k: v for k, v in it.items() if k not in ("file", "dl_url", "dl_w", "dl_h", "dl_req_w", "dl_kind", "sha256", "dup",
                                                                          "copied_from_batch1_download")}
                               for it in items if it["rank"] > last][:K[name]]
    IMG.mkdir(parents=True, exist_ok=True)
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    ref = refs()
    for name, todo in man["strata"].items():
        tag = name.split("_")[0].lower()
        want = {}
        for it in todo:
            want.setdefault(cs.std_width(it["w"]), []).append(it["title"])
        for wd, ts in want.items():
            for t, (u, tw, th) in cs.thumb_urls(ts, wd).items():
                for it in todo:
                    if it["title"] == t:
                        it.update(dl_url=u, dl_w=tw, dl_h=th, dl_req_w=wd)
            time.sleep(1.0)
        for it in todo:
            ext = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(it.get("mime"))
            if not ext or not it.get("dl_url"):
                it["skip"] = "沒有標準縮圖或格式不支援"
                continue
            it["file"] = f"{tag}_{it['rank']:03d}{ext}"
            p = IMG / it["file"]
            if not p.exists():
                p.write_bytes(cs.get(it["dl_url"]))
                it["dl_kind"] = "thumb_std"
                time.sleep(4.0)
            it["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
            h = cs.dhash(p)
            it["dup"] = None
            if h is not None:
                for rn, rh in ref.items():
                    if rh is not None and int(np.count_nonzero(h != rh)) <= 24:
                        it["dup"] = rn
            MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  {it['file']}  {it['w']}×{it['h']} → {it.get('dl_w')}×{it.get('dl_h')}  {it.get('license')}"
                  + (f"  ＝{it['dup']}" if it["dup"] else ""), flush=True)
    MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print("完成", {k: sum(1 for it in v if it.get("file")) for k, v in man["strata"].items()})


if __name__ == "__main__":
    main()
