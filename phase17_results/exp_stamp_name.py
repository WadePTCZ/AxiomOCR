"""p.174 #3 店章名稱查營業登記名稱（沒有統編可查時）：字元三元組索引（SQLite FTS5 trigram，SimString / CPMerge 的做法）找候選
→ Sellers 近似子字串距離排序 → 唯一且距離 ≤ 1（≤ 20% 字數）才改寫。
python exp_stamp_name.py build   # 建索引（phase17_results/reg_names.sqlite，實驗用，不放進網頁）
python exp_stamp_name.py eval    # (a) 找回：師大裡 K4（統編查登記）改寫過的賣方名稱，假裝沒有統編，只用名稱能不能找回同一個登記名稱
                                 # (b) 誤改：師大 / 增值税发票 / CORD / SROIE 所有文字欄位（E4K）丟進去，會被改寫的有幾個（GT 對照）"""
import json
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "webapp"))
IDX = HERE / "reg_names.sqlite"
SUFFIX = re.compile(r"(行|店|社|公司|號|坊|館|廠|所|部|中心|商行|企業|工作室|事務所)$")


def norm(s):
    s = unicodedata.normalize("NFKC", s or "")
    return re.sub(r"[\s\W_]+", "", s)


def build():
    src = sqlite3.connect((PROJ / "webapp" / "data" / "registry.sqlite").as_uri() + "?mode=ro", uri=True)
    IDX.unlink(missing_ok=True)
    c = sqlite3.connect(IDX)
    c.execute("create virtual table t using fts5(name, id unindexed, tokenize='trigram')")
    t = time.time()
    rows = [(norm(n), i) for i, n in src.execute("select id, name from biz") if n and len(norm(n)) >= 3]
    c.executemany("insert into t(name, id) values (?, ?)", rows)
    c.commit()
    print(f"索引 {len(rows):,} 個名稱，{time.time() - t:.0f} s，{IDX.stat().st_size / 2**20:.0f} MB")


def sellers(p, t):
    """p 對 t 任一子字串的最小編輯距離。"""
    prev = [0] * (len(t) + 1)
    for i, a in enumerate(p, 1):
        cur = [i]
        for j, b in enumerate(t, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return min(prev)


class NameIndex:
    def __init__(self):
        self.c = sqlite3.connect(IDX.as_uri() + "?mode=ro", uri=True)
        self.reg = sqlite3.connect((PROJ / "webapp" / "data" / "registry.sqlite").as_uri() + "?mode=ro", uri=True)

    def match(self, text, k=40, page_text=None):
        """A：距離 ≤ 1、唯一、有店名字尾才改寫；完全包含（距離 0，例：分公司 / 營業所的全名）不改寫。
        B（page_text 有給）：距離 ≤ 2（≤ 30%）也可以，但登記地址要有 ≥ 6 個連續字出現在頁面上（與 K4 的佐證相同），而且只有一個候選有佐證。"""
        q = norm(text)
        if len(q) < 4:
            return None
        tris = sorted({q[i:i + 3] for i in range(len(q) - 2)})
        expr = " OR ".join('"' + x.replace('"', '""') + '"' for x in tris)
        try:
            rows = self.c.execute("select name, id from t where t match ? order by bm25(t) limit ?", (expr, k)).fetchall()
        except sqlite3.OperationalError:
            return None
        scored = sorted({(sellers(n, q), -len(n), n, i) for n, i in rows if len(n) >= 4})
        if not scored:
            return None
        d, _, n, i = scored[0]
        second = next((x for x in scored[1:] if x[2] != n), None)
        exact_sub = d == 0
        ok = 1 <= d <= 1 and d <= 0.2 * len(n) and (second is None or second[0] > d) and SUFFIX.search(n) is not None
        out = {"name": n, "id": i, "dist": d, "second": second[2] if second else None, "second_dist": second[0] if second else None,
               "accept": ok and not exact_sub, "via": "A" if ok and not exact_sub else None}
        if not out["accept"] and not exact_sub and page_text:
            pt = norm(page_text)
            sup = []
            for dd, _, nn, ii in scored:
                if dd > 2 or dd > 0.3 * len(nn) or not SUFFIX.search(nn):
                    continue
                r = self.reg.execute("select addr from biz where id = ?", (ii,)).fetchone()
                a = norm(r[0]) if r and r[0] else ""
                if a and any(a[j:j + 6] in pt for j in range(0, max(0, len(a) - 5))):
                    sup.append((dd, nn, ii))
            if len({x[1] for x in sup}) == 1:
                out.update(name=sup[0][1], id=sup[0][2], dist=sup[0][0], accept=True, via="B（登記地址佐證）")
        return out


def evaluate():
    idx = NameIndex()
    out = {"recover": [], "fp": {}}
    # (a) 找回
    for p in sorted((HERE / "runs_p17" / "NTNU").glob("n??.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        for pg in d["pages"]:
            page_text = " ".join(ln["text"] for ln in pg["lines"])
            for f in pg["fields"]:
                ki = (f.get("kb_info") or {}).get("E4") or {}
                if ki.get("rule") == "registry_name" and ki.get("from"):
                    t = time.time()
                    r = idx.match(ki["from"], page_text=page_text)
                    out["recover"].append({"doc": p.stem, "ocr": ki["from"], "registry": f["values"]["E4"], "found": r,
                                           "ok": bool(r and r["accept"] and norm(r["name"]) == norm(f["values"]["E4"])), "ms": round(1000 * (time.time() - t))})
        for pg in d["pages"]:                             # 環狀章 / 章裡的店名（沒有統編的）
            for f in pg["fields"]:
                if f.get("ring") or f["group"] == "stamp":
                    r = idx.match(f["values"].get("E4") or "")
                    if r and r["accept"]:
                        out["recover"].append({"doc": p.stem, "ocr": f["values"]["E4"], "registry": None, "found": r, "ok": None, "stamp": True})
    for x in out["recover"]:
        print(f"找回 {x['doc']} OCR={x['ocr']!r} 登記={x['registry']!r} → {x['found'] and (x['found']['name'], x['found']['dist'], x['found']['accept'], x['found']['via'])} "
              f"{'✓' if x['ok'] else ('?' if x['ok'] is None else '✗')} {x.get('ms', '')} ms")
    # (b) 誤改：所有文字欄位
    for ds in ("NTNU", "VAT", "CORD", "SROIE"):
        root = HERE / ("runs_p17" if ds == "NTNU" else "runs") / ds
        n_f, n_acc, ex, t0 = 0, 0, [], time.time()
        for p in sorted(root.glob("*.json"))[:120]:
            if p.name.endswith(".e5p.json"):
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            for pg in d["pages"]:
                page_text = " ".join(ln["text"] for ln in pg["lines"])
                for f in pg["fields"]:
                    v = f["values"].get("E4")
                    if f["type"] != "text" or not v or len(norm(v)) < 4 or (f.get("kb_info") or {}).get("E4"):
                        continue
                    n_f += 1
                    r = idx.match(v, page_text=page_text)
                    if r and r["accept"] and norm(r["name"]) != norm(v):
                        n_acc += 1
                        if len(ex) < 8:
                            ex.append((p.stem, v[:30], r["name"], r["dist"], r["via"]))
        out["fp"][ds] = {"n_fields": n_f, "n_rewrites": n_acc, "examples": ex, "sec": round(time.time() - t0, 1)}
        print(f"誤改 {ds}：{n_f} 個文字欄位，會被改寫 {n_acc} 個（{time.time() - t0:.0f} s）；例 {ex[:5]}")
    (HERE / "exp_stamp_name.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else evaluate()
