"""Phase 33（192）：沒有標註的國內單據照片（訓練用：由 agent 看圖標註，或模型自己標弱標籤；不當 val / test）。
來源：第一～四批同一份候選清單（phase22 的 manifest2.json）剩下的 S2 統一發票（rank ≥ 107）與 S4 車票（rank ≥ 168），每張間隔 4 秒；
只取標準縮圖寬 ≥ 0.75 × min(原圖寬, 1920) 的（縮太多的字會糊），每層最多 K 張。
dHash ≤ 24 與使用者的樣本、第一～四批任何一張相近 → dup（不用），避免 test 的近似複本進到訓練。
python -I commons_pool.py   → D:/p33/pool/manifest.json ＋ D:/p33/pool/img/"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "phase21_results"))
sys.stdout.reconfigure(encoding="utf-8")
import commons_batch4 as b4                              # noqa: E402
import commons_sample as cs                              # noqa: E402

OUT = Path("D:/p33/pool"); IMG = OUT / "img"; MAN = OUT / "manifest.json"
START = {"S4_車票": (168, 130), "S2_統一發票": (107, 60)}

if __name__ == "__main__":
    IMG.mkdir(parents=True, exist_ok=True)
    m2 = json.loads(b4.M2.read_text(encoding="utf-8"))
    ref = b4.refs()
    for p in b4.IMG.iterdir():
        ref[f"batch4:{p.name}"] = cs.dhash(p)
    man = {}
    for name, (lo, K) in START.items():
        todo = [{k: v for k, v in it.items() if k in ("rank", "title", "w", "h", "mime", "license", "artist")} for it in m2["strata"][name] if it["rank"] >= lo and cs.std_width(it["w"]) >= 0.75 * min(it["w"], 1920)][:K]
        want = {}
        for it in todo:
            want.setdefault(cs.std_width(it["w"]), []).append(it["title"])
        for wd, ts in want.items():
            for i in range(0, len(ts), 40):
                got = cs.thumb_urls(ts[i:i + 40], wd)
                for it in todo:
                    if it["title"] in got:
                        it["dl_url"], it["dl_w"], it["dl_h"] = got[it["title"]]
                time.sleep(1.0)
        man[name] = todo
        for it in todo:
            ext = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}.get(it.get("mime"))
            if not ext or not it.get("dl_url"):
                continue
            f = IMG / f"{name.split('_')[0].lower()}_{it['rank']:03d}{ext}"
            if not f.exists():
                f.write_bytes(cs.get(it["dl_url"]))
                time.sleep(4.0)
            h = cs.dhash(f)
            it.update(file=f.name, sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                      dup=next((rn for rn, rh in ref.items() if h is not None and rh is not None and int(np.count_nonzero(h != rh)) <= 24), None))
            if it["dup"] is None and h is not None:
                ref[f"pool:{f.name}"] = h
            MAN.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, "候選", len(todo), "下載", sum(1 for x in todo if x.get("file")), "近似複本", sum(1 for x in todo if x.get("dup")), flush=True)
