"""[Phase 15] 街道表（K9 用）：從財政部營業登記（registry.sqlite，約 170 萬筆地址）整理出「縣市 → 街道名稱」。
python -I build_streets.py <registry.sqlite> <out streets.json>
地址解析：縣市（2 字 ＋ 縣 / 市）→ 鄉鎮市區（可省）→ 村里（可省）→ 鄰（可省）→ 街道（… 路 / 街 / 大道）。台 → 臺（登記資料用臺）。"""
import json
import re
import sqlite3
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

R_STREET = re.compile(r"^(?P<city>[一-鿿]{2}[縣市])(?:[一-鿿]{1,3}?[區鄉鎮市])?(?:[一-鿿]{1,4}?[村里])?"
                      r"(?:\d+鄰)?(?P<street>[一-鿿0-9]{1,8}?(?:路|街|大道))")


def main():
    src, out = sys.argv[1], Path(sys.argv[2])
    con = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    streets = defaultdict(lambda: defaultdict(int))
    n = ok = 0
    for (addr,) in con.execute("SELECT addr FROM biz"):
        n += 1
        a = re.sub(r"\s+", "", unicodedata.normalize("NFKC", addr or "")).replace("台", "臺")
        m = R_STREET.match(a)
        if m and len(m.group("street")) >= 2:
            streets[m.group("city")][m.group("street")] += 1
            ok += 1
    meta = dict(con.execute("SELECT k, v FROM meta").fetchall())
    data = {"source": meta.get("source"), "data_date": meta.get("data_date"), "n_addr": n, "n_parsed": ok,
            "cities": {c: sorted(s) for c, s in sorted(streets.items()) if sum(s.values()) >= 50}}
    out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"{n} 筆地址，解析 {ok}（{ok / max(1, n):.1%}）；{len(data['cities'])} 個縣市、"
          f"{sum(len(v) for v in data['cities'].values())} 條街道 → {out}（{out.stat().st_size / 1e6:.1f} MB）")


if __name__ == "__main__":
    main()
