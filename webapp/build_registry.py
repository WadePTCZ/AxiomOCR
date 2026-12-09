"""財政部「全國營業（稅籍）登記資料集」→ 本機查詢用的 SQLite（統編 → 營業人名稱、營業地址）。
資料來源：https://eip.fia.gov.tw/data/BGMOPEN1.zip（財政部財政資訊中心，每日更新；政府資料開放授權條款－第 1 版）
用法：python build_registry.py <BGMOPEN1.csv> [輸出路徑，預設 data/registry.sqlite]
欄位：營業地址, 統一編號, 總機構統一編號, 營業人名稱, 資本額, 設立日期, 組織別名稱, 使用統一發票, 行業代號, 名稱, …
注意：只收「營業中」的營業人；已歇業、或民國 100 年後改名的不會在裡面（例如師大範例的 2 家店）。機關（例如學校）不是營業人，也不在裡面。"""
import csv
import sqlite3
import sys
import unicodedata
from pathlib import Path


def main():
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "data" / "registry.sqlite"
    tmp = dst.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    con = sqlite3.connect(tmp)
    con.execute("CREATE TABLE biz (id TEXT PRIMARY KEY, name TEXT, addr TEXT, hq TEXT, org TEXT, since TEXT, industry TEXT)")
    con.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT)")
    n = 0
    with src.open(encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        batch = []
        for row in rd:
            tid = (row.get("統一編號") or "").strip()
            if len(tid) != 8 or not tid.isdigit():           # 第 2 列是資料日期（例：28-NOV-26），不是營業人
                d = (row.get("營業地址") or "").strip()
                if d and not tid:
                    con.execute("INSERT OR REPLACE INTO meta VALUES ('data_date', ?)", (d,))
                continue
            nfkc = lambda s: unicodedata.normalize("NFKC", (s or "").strip()).replace("　", "")
            batch.append((tid, nfkc(row["營業人名稱"]), nfkc(row["營業地址"]), (row.get("總機構統一編號") or "").strip(),
                          (row.get("組織別名稱") or "").strip(), (row.get("設立日期") or "").strip(), (row.get("名稱") or "").strip()))
            if len(batch) >= 50000:
                con.executemany("INSERT OR REPLACE INTO biz VALUES (?,?,?,?,?,?,?)", batch); n += len(batch); batch = []
        con.executemany("INSERT OR REPLACE INTO biz VALUES (?,?,?,?,?,?,?)", batch); n += len(batch)
    con.execute("INSERT OR REPLACE INTO meta VALUES ('source', 'https://eip.fia.gov.tw/data/BGMOPEN1.zip')")
    con.execute("INSERT OR REPLACE INTO meta VALUES ('rows', ?)", (str(n),))
    con.commit(); con.execute("VACUUM"); con.close()
    if dst.exists():
        dst.unlink()
    tmp.rename(dst)
    print(f"{n:,} 筆 → {dst}（{dst.stat().st_size / 2**20:.0f} MB）")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
