"""師大 10 張單據評分（與系統無關）：每個系統的輸出先轉成 units（字串清單，閱讀順序），再與 GT 比對。
python score_ntnu.py <gt.json> <units_dir> [detail_out.json]
  units_dir/<id>.units.json = ["...", "...", ...]（我們的管線：每個欄位的值；外部模型：每個區塊 / 表格儲存格）

指標（只算 GT 中「確定」的欄位；u = 不確定、n = 非欄位文字另列）：
  exact（主分數）：欄位值正規化後完整出現在輸出中。同一值在 GT 出現 k 次（例如金額 = 小計），輸出也要出現 k 次。
                  數字類（金額、統編、電話、日期碼）要求前後不是數字（「1」不能從「16:29」裡找到）。
                  中文大寫（total_words）：把輸出中的大寫 / 數字串解析成整數，等於 GT 金額才算對。
                  勾選（M）：輸出中「應稅」旁有 ✓ / V / [x] 之類的勾選記號。
  cover（不漏抓）：輸出中有近似片段，字元準確率 ≥ 0.5（抓到了但可能讀錯）。
  char：1 − 編輯距離 / GT 長度（輸出中最接近的子字串，Sellers 近似子字串比對），平均。
正規化：NFKC（全形 → 半形）、臺 → 台、○ → 〇、去空白、去數字間的千分位逗號、統一破折號；
        文字類另外去掉標點（括號、頓號、句號、冒號…），數字類保留 . - / :。"""
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np

VARIANTS = str.maketrans({"臺": "台", "○": "〇", "◯": "〇", "零": "〇"})
TEXT_PUNCT = re.compile(r"[()\[\]{}「」『』【】〔〕<>《》、，,。．.:：;；!！?？※*＊\"'`·•_|]")
NUMLIKE = re.compile(r"[0-9.,\-/:$#]+")
CN_DIG = {c: i for i, c in enumerate("〇一二三四五六七八九")}
CN_DIG.update({c: i for i, c in enumerate("〇壹貳參肆伍陸柒捌玖")})
CN_DIG.update({"零": 0, "兩": 2, "貮": 2, "叁": 3, "两": 2})
CN_DIG.update({str(i): i for i in range(10)})
CN_UNIT = {"十": 10, "拾": 10, "百": 100, "佰": 100, "千": 1000, "仟": 1000}
CN_SEC = {"萬": 10 ** 4, "万": 10 ** 4, "億": 10 ** 8, "亿": 10 ** 8}
CN_RUN = re.compile("[" + "".join(CN_DIG) + "".join(CN_UNIT) + "".join(CN_SEC) + "]+")
MARK = re.compile(r"應\s*稅\s*[|:：]?\s*(\[[xX✓]\]|[✓√✔☑VvXx■])|(\[[xX✓]\]|[✓√✔☑■])\s*應\s*稅")


def nfkc(s):
    return unicodedata.normalize("NFKC", s or "")


def norm_base(s):
    s = nfkc(s).translate(VARIANTS).upper()
    s = re.sub(r"(?<=\d)\s+(?=\d)", "|", s)            # 數字與數字之間的空白是分隔（「2740-7000 53125182」是兩個值）
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"(?<=\d)[,，](?=\d{3})", "", s)
    return re.sub(r"[－—–‐−~～]", "-", s)


def norm_text(s):
    return TEXT_PUNCT.sub("", norm_base(s).replace("|", ""))


def kind_of(f):
    if f["src"] == "M":
        return "mark"
    if f["k"].endswith("total_words"):
        return "words"
    return "num" if NUMLIKE.fullmatch(f["v"]) else "text"


def parse_cn(run):
    """中文大寫 / 數字混寫 → 整數。沒有數字的單位字（制式欄位的「億 千 百 拾 萬」）當 0。"""
    total, section, digit = 0, 0, None
    for ch in run:
        if ch in CN_DIG:
            if digit is not None:            # 連續兩個數字（「0 元」前的 0、或 OCR 漏單位）→ 前一個當個位數加進去
                section += digit
            digit = CN_DIG[ch]
        elif ch in CN_UNIT:
            if digit is not None:
                section += digit * CN_UNIT[ch]
            digit = None
        elif ch in CN_SEC:
            if digit is not None:
                section += digit
            total += section * CN_SEC[ch]
            section, digit = 0, None
    if digit is not None:
        section += digit
    return total + section


def words_values(text):
    t = re.sub(r"\s+", "", nfkc(text)).replace("元", "|").replace("整", "|").replace("角", "|")   # 「0 佰 0 拾」中間的空白
    return [parse_cn(r) for r in CN_RUN.findall(t) if any(c in CN_UNIT or c in CN_SEC for c in r)]


def sellers(p, t):
    """p 對 t 的任一子字串的最小編輯距離（Sellers）；回傳 (距離, 結束位置)。"""
    m, n = len(p), len(t)
    if n == 0:
        return m, 0
    tt = np.array([ord(c) for c in t])
    prev = np.zeros(n + 1, dtype=np.int32)
    ar = np.arange(n + 1, dtype=np.int32)
    for i in range(1, m + 1):
        cost = (tt != ord(p[i - 1])).astype(np.int32)
        x = np.empty(n + 1, dtype=np.int32)
        x[0] = i
        x[1:] = np.minimum(prev[1:] + 1, prev[:-1] + cost)
        cur = np.minimum.accumulate(x - ar) + ar          # 插入（同一列往右）用累積最小值向量化
        prev = cur
    j = int(prev.argmin())
    return int(prev[j]), j


def count_num(v, units_n):
    c = 0
    for u in units_n:
        for m in re.finditer(re.escape(v), u):
            a, b = m.start(), m.end()
            if (a == 0 or not u[a - 1].isdigit()) and (b == len(u) or not u[b].isdigit()):
                c += 1
    return c


def count_nonoverlap(v, s):
    return len(re.findall(re.escape(v), s)) if v else 0


def score_doc(fields, units):
    un_num = [norm_base(u) for u in units]
    un_txt = [norm_text(u) for u in units]
    joined_txt = "".join(un_txt)
    joined_raw = " | ".join(nfkc(u) for u in units)
    out = []
    groups = {}
    for i, f in enumerate(fields):
        kd = kind_of(f)
        nv = norm_base(f["v"]) if kd == "num" else (norm_text(f["v"]) if kd == "text" else f["v"])
        groups.setdefault((kd, nv), []).append(i)
        out.append({"k": f["k"], "v": f["v"], "src": f["src"], "flags": f.get("flags", ""), "kind": kd,
                    "exact": False, "char": 0.0, "best": ""})
    for (kd, nv), idx in groups.items():
        if kd == "num":
            found = count_num(nv, un_num)
        elif kd == "text":
            found = count_nonoverlap(nv, joined_txt)
        elif kd == "words":
            target = int(nv)
            found = sum(target in words_values(u) for u in units)
            if not found:
                found = int(any(target in words_values("".join(units[a:a + w]))
                                for w in range(2, 7) for a in range(len(units))))
        else:
            found = len(MARK.findall(joined_raw))
        for i in idx[:found]:
            out[i]["exact"] = True
        for i in idx:
            o = out[i]
            if kd in ("words", "mark"):
                o["char"] = 1.0 if o["exact"] else 0.0
                if kd == "words":
                    o["best"] = next((u for u in units if any(c in u for c in "仟佰拾萬千百")), "")
                continue
            p = nv
            cands = un_num if kd == "num" else un_txt
            # 同一值在 GT 出現多次、輸出次數不夠：沒對到的那幾個只能跟「沒有完整出現這個值」的 unit 比
            used = found > 0 and not o["exact"]
            best_d, best_u = len(p), ""
            for u, raw in zip(cands, units):
                if used and (count_num(p, [u]) if kd == "num" else p in u):
                    continue
                d, _ = sellers(p, u)
                if d < best_d:
                    best_d, best_u = d, raw
            if not used:
                dj, _ = sellers(p, "".join(cands))        # 跨 unit（值被切成兩段）
                best_d = min(best_d, dj)
            o["char"] = 1.0 if o["exact"] else max(0.0, 1 - best_d / max(1, len(p)))
            o["best"] = best_u
    return out


def summarize(rows):
    def agg(rs):
        n = len(rs)
        if not n:
            return {"n": 0}
        return {"n": n, "exact": sum(r["exact"] for r in rs) / n, "cover": sum(r["char"] >= 0.5 for r in rs) / n,
                "char": sum(r["char"] for r in rs) / n}
    cert = [r for r in rows if not r["flags"]]
    res = {"certain": agg(cert), "by_src": {s: agg([r for r in cert if r["src"] == s]) for s in "PHSM"},
           "uncertain": agg([r for r in rows if "u" in r["flags"] and "n" not in r["flags"]]),
           "notes": agg([r for r in rows if "n" in r["flags"]])}
    return res


def main():
    gt = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    udir = Path(sys.argv[2])
    all_rows, per_doc = [], {}
    for did, d in gt["docs"].items():
        p = udir / f"{did}.units.json"
        units = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        rows = score_doc(d["fields"], units)
        for r in rows:
            r["doc"] = did
        all_rows += rows
        per_doc[did] = summarize(rows)["certain"]
    s = summarize(all_rows)
    s["per_doc"] = per_doc
    c = s["certain"]
    print(f"[{udir.name}] 確定欄位 {c['n']}：exact {c['exact']:.1%}  cover {c['cover']:.1%}  char {c['char']:.1%}")
    print("  依來源：" + "  ".join(f"{k} {v['exact']:.0%}({v['n']})" for k, v in s["by_src"].items() if v["n"]))
    print("  每張：" + "  ".join(f"{k} {v['exact']:.0%}" for k, v in per_doc.items()))
    u, nt = s["uncertain"], s["notes"]
    if u["n"]:
        print(f"  不確定欄位 {u['n']}：exact {u['exact']:.0%}  char {u['char']:.0%}；說明文字 {nt['n']}：char {nt['char']:.0%}")
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps({"summary": s, "rows": all_rows}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    return s


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
