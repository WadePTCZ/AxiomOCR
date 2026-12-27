"""掃描件（surl）：依網域固定切成 dev（可以看、當開發資料）與 v3（系統凍結前不下載、不打開）。web_sget.py <語言> <dev|v3> → web/spdf/<dev|v3>/<語言>/<編號>.pdf"""
import json, sys, time, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
av = sys.argv[1:]; sys.argv = ["x", "none"]; sys.stdout.reconfigure(encoding="utf-8")
src = open("D:/p33/web_get.py", encoding="utf-8").read().split("\nfor c in L:")[0].replace("web/pdf2", "web/spdf/" + av[1]); exec(compile(src, "web_get", "exec"))
dom = lambda u: ".".join(urlsplit(u).netloc.lower().split(":")[0].split(".")[-3:])
sp = lambda u: "dev" if zlib.crc32(("v3|" + dom(u)).encode()) % 4 == 0 else "v3"
if __name__ == "__main__":
    if av[1] == "v3" and not Path("D:/p33/V3/freeze.json").exists(): sys.exit("V3 的系統還沒凍結 → 不下載")
    F = [f for f in (f"D:/p33/web/surl/{av[0]}.jsonl", f"D:/p33/web/url4/{av[0]}.jsonl") if Path(f).exists()]; R = list({r["url"]: r for f in F for r in map(json.loads, open(f, encoding="utf-8")) if sp(r["url"]) == av[1] and r.get("scan", True)}.values()); t = time.time()
    if av[1] == "v3": C = set(json.load(open("D:/p33/V3/cand.json", encoding="utf-8"))[av[0]]); R = [r for r in R if r["url"] in C]      # 只抓候選清單裡的
    with ThreadPoolExecutor(3) as ex: ok = sum(ex.map(one, [(av[0], r) for r in R]))
    with open(OUT / f"{av[0]}.map.jsonl", "w", encoding="utf-8") as fo:
        for r in R: fo.write(json.dumps({"file": hashlib.sha1(r["id"].encode()).hexdigest()[:12], "url": r["url"]}, ensure_ascii=False) + "\n")
    print(av, "候選", len(R), "取回", ok, round(time.time() - t), "s")
