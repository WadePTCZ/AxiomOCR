"""營業登記資料庫的結構與名稱查詢速度（店章名稱查詢的前置檢查）。"""
import sqlite3
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
c = sqlite3.connect(r"file:c:/Users/gilbe/Desktop/OCR experiment/webapp/data/registry.sqlite?mode=ro", uri=True)
print(c.execute("select type, name, sql from sqlite_master").fetchall())
print(c.execute("select count(*) from biz").fetchone())
t = time.time()
print(c.execute("select id, name, addr from biz where name like '阿溪水果%' or name like '阿漢水果%'").fetchall(), f"{time.time() - t:.1f} s")
t = time.time()
print(c.execute("select id, name, addr from biz where name = '阿溪水果專賣店'").fetchall(), f"{time.time() - t:.1f} s")
print(c.execute("select id, name from biz where id = '01434553'").fetchall())
print(c.execute("select count(*) from biz where name like '%水果專賣店'").fetchone())
