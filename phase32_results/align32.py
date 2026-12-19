"""Phase 32（176）：GT（gt32.py 的統一實體）→ OCR 段落（推論時模型看到的同一種段落：kv_learned.segments ＋ 閱讀順序）的標籤。
python -I align32.py [--splits train,val,test] → D:/p32/aligned/<split>.jsonl（一份文件一行）＋ align_stats.json（每個資料集的覆蓋率）
每頁：{"W", "H", "segs": [{"text", "box", "inline"?, "inline_value"?}], "role": [0–3 | −100], "field": [0–28 | −100],
       "links": [[i, j]]（key 段 → value 段）, "rows": [[i…]], "has": {...}}；−100 = 不算損失。
對應規則（事先定好，不看任何模型的輸出）：
  段落 s 對到實體 e：s 的字有 ≥ 50% 出現在 e 的文字裡（NFKC ＋ 繁體 ＋ 去空白），而且 s 有 ≥ 50% 的面積在 e 的框裡
  （或 e 有 ≥ 80% 在 s 的框裡、e 的字也有 ≥ 50% 在 s 裡：OCR 的框比 GT 的緊框大一圈）；有好幾個就取「字的比例 ＋ 面積比例」最大的。一個段落同時「包住」兩個以上的實體（各自 ≥ 50% 在段落裡）而且角色不同（key ＋ value 讀成同一行、沒有冒號）
  → 合併段落：角色不算損失、欄位取其中唯一的值實體的欄位（不唯一就不算）、連結丟掉。
  實體的連結 → 對到的段落的所有組合（多行的值 → 每一段都連）。沒對到任何實體的段落：角色不算；欄位在「全部文字都有標」的資料集
  （WildReceipt、SROIE、FATURA）是 none，其他不算。
  FATURA（只有區域）：段落 ≥ 50% 在區域裡、字 ≥ 50% 在區域文字裡 → 區域的欄位；「X：Y」切出來的 key 段 → key、值段 → value、
  其他段落 → value（標題 → header；附註 → other）；連結 = 每個 key → 自己那一行的值段，區域的標籤 key（第一個）另外 → 下面沒有 key 的值行。
  買方區域：標籤 key 的值（或第一個值行）= buyer.name、Tel / Email / Site 的 key 與值 = buyer.other、其他值行 = buyer.address。表格 / 付款資訊 / 其他區域 → 不算損失。
一頁裡有好幾張單據時，load_document 會用 split_documents 切成好幾「頁」（XFUND 3–19% 的文件）→ 這裡用同一個函式重算切的範圍，
GT 框依「縮放 → 減去切的起點 → 乘以該頁的放大倍數」轉到每一頁的框架；每一頁是一筆訓練資料（id#p<k>），跨頁的連結丟掉。"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
import gt32                                               # noqa: E402
from kv_neural import page_segments                        # noqa: E402（推論時的段落，同一份程式）
from trad import to_trad                                  # noqa: E402

FIDX = {f: i for i, f in enumerate(gt32.FIELDS)}
RIDX = {r: i for i, r in enumerate(gt32.ROLES)}
FULL_TEXT = {"wildreceipt", "sroie", "fatura"}           # 這些資料集每一段文字都有標 → 沒對到實體的段落 = 欄位 none
ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="train,val,test")
ap.add_argument("--ocr", default="D:/p32/ocr")
ap.add_argument("--out", default="D:/p32/aligned")
A = ap.parse_args()


def norm(t):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", to_trad(t or "")).lower())


def char_frac(a, b):
    if not a:
        return 0.0
    ca, cb = Counter(a), Counter(b)
    return sum(min(n, cb[c]) for c, n in ca.items()) / len(a)


def inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def area(b):
    return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


def _on_page(b, W, H):
    return min(b[2], W) - max(b[0], 0) > 0 and min(b[3], H) - max(b[1], 0) > 0


def align_entities(segs, g, tf, W, H, ds):
    ents = [dict(e, fbox=tf(e["box"]), ntext=norm(e["text"])) for e in g["entities"]]
    ents = [e for e in ents if _on_page(e["fbox"], W, H)]                       # 只留這一頁（切開的話）範圍裡的實體
    ids = {e["id"] for e in ents}
    g = dict(g, links=[(k, v) for k, v in g["links"] if k in ids and v in ids], rows=[[x for x in r if x in ids] for r in g["rows"]])
    n = len(segs)
    role, field, erole = [-100] * n, [-100] * n, [-100] * n      # erole = 對到的實體的角色（role 遮掉的資料集也記，給連結損失的遮罩用）
    seg_of = {e["id"]: [] for e in ents}
    merged = 0
    for i, s in enumerate(segs):
        st, sb = norm(s["text"]), s["box"]
        best, bcs = None, 0.0
        inside = []
        for e in ents:
            it = inter(sb, e["fbox"])
            if it <= 0:
                continue
            cs, ce = it / area(sb), it / area(e["fbox"])
            fe = char_frac(e["ntext"], st)                  # 實體的字有多少在段落裡
            fs = char_frac(st, e["ntext"])                  # 段落的字有多少在實體裡
            if ce >= 0.5 and e["ntext"] and fe >= 0.5:
                inside.append(e)
            # 段落 ≥ 50% 在實體框裡；或實體 ≥ 80% 在段落框裡而且兩邊的字互相 ≥ 50%（OCR 的框比 GT 的緊框大一圈）
            if fs >= 0.5 and (cs >= 0.5 or (ce >= 0.8 and fe >= 0.5)) and fs + max(cs, ce) > bcs:
                best, bcs = e, fs + max(cs, ce)
        roles_in = {e["role"] for e in inside if e["role"] in ("key", "value")}
        if len(inside) >= 2 and len(roles_in) >= 2:         # key ＋ value 在同一段（沒有冒號可以切）
            merged += 1
            vals = [e for e in inside if e["role"] == "value" and e.get("field")]
            if g["has"]["field"] and len({e["field"] for e in vals}) == 1:
                field[i] = FIDX[vals[0]["field"]]
            continue
        if best is None:
            if g["has"]["field"] and ds in FULL_TEXT:
                field[i] = FIDX["none"]
            continue
        seg_of[best["id"]].append(i)
        if best["role"] in RIDX:
            erole[i] = RIDX[best["role"]]
        if g["has"]["role"] and best["role"] in RIDX:
            role[i] = RIDX[best["role"]]
        if g["has"]["field"] and best.get("field") in FIDX:
            field[i] = FIDX[best["field"]]
    links = sorted({(a, b) for k, v in g["links"] for a in seg_of.get(k, []) for b in seg_of.get(v, []) if a != b})
    rows = [sorted({i for eid in r for i in seg_of.get(eid, [])}) for r in g["rows"]]
    rows = [r for r in rows if len(r) >= 2]
    st = {"ents": len(ents), "ents_hit": sum(1 for e in ents if seg_of[e["id"]]), "links_gt": len(g["links"]),
          "links_hit": sum(1 for k, v in g["links"] if seg_of.get(k) and seg_of.get(v)), "segs": n,
          "segs_lab": sum(1 for x in role if x != -100) if g["has"]["role"] else sum(1 for x in field if x != -100), "merged": merged}
    return role, field, erole, [list(x) for x in links], rows, st


BUYER_OTHER = re.compile(r"^(tel|phone|mobile|email|e-mail|site|web|fax)\b", re.I)


def align_fatura(segs, g, tf, W, H):
    n = len(segs)
    role, field = [-100] * n, [FIDX["none"]] * n
    regs = [dict(r, fbox=tf(r["box"]), ntext=norm(r["text"])) for r in g["regions"]]
    regs = [r for r in regs if _on_page(r["fbox"], W, H)]
    members = {k: [] for k in range(len(regs))}
    for i, s in enumerate(segs):
        st, sb = norm(s["text"]), s["box"]
        best, bcs = None, 0.0
        for k, r in enumerate(regs):
            it = inter(sb, r["fbox"])
            if it <= 0:
                continue
            cs = it / area(sb)
            ok_txt = (not r["ntext"]) or char_frac(st, r["ntext"]) >= 0.5
            if cs >= 0.5 and ok_txt and cs > bcs:
                best, bcs = k, cs
        if best is not None:
            members[best].append(i)
    links, hit = [], 0
    for k, r in enumerate(regs):
        idx = members[k]
        if idx:
            hit += 1
        f = r["field"]
        if f in ("mask", "ignore"):
            for i in idx:
                role[i], field[i] = -100, -100
            continue
        keys = [i for i in idx if segs[i].get("inline")]
        vals = [i for i in idx if not segs[i].get("inline")]
        if f == "doc.title":
            for i in idx:
                role[i], field[i] = RIDX["header"], FIDX["doc.title"]
            continue
        if f == "none":
            for i in idx:
                role[i] = RIDX["other"]
            continue
        lab_txt = norm(re.split(r"[:：]", r["text"].split("\n")[0])[0]) if re.search(r"[:：]", r["text"].split("\n")[0]) else ""
        for i in keys:
            role[i] = RIDX["key"]
        for i in vals:
            role[i] = RIDX["value"]
            if not segs[i].get("inline_value") and lab_txt and norm(segs[i]["text"]).startswith(lab_txt) and \
                    len(norm(segs[i]["text"])) > len(lab_txt) + 1:
                role[i] = -100                              # 「INVOICE ID INV…」這種 key ＋ 值黏在一段 → 角色不算

        def own_value(k):                                   # 同一行「X：Y」切出來的值段（框的上下緣與 key 段相同、在它右邊）
            kb = segs[k]["box"]
            return next((v for v in vals if segs[v].get("inline_value") and abs(segs[v]["box"][1] - kb[1]) < 0.5
                         and abs(segs[v]["box"][3] - kb[3]) < 0.5 and segs[v]["box"][0] >= kb[2] - 1), None)
        label_key = min(keys) if keys else None              # 區域的標籤（閱讀順序第一個 key：Bill to:、Address:…）
        own = {k: own_value(k) for k in keys}
        plain = [v for v in vals if not segs[v].get("inline_value") and role[v] == RIDX["value"]]
        if f == "buyer":
            other_k = {k for k in keys if k != label_key and BUYER_OTHER.match(segs[k]["text"].strip())}
            name_v = own.get(label_key) if label_key is not None else None
            if name_v is None and plain:
                name_v = plain[0]
            for k in keys:
                field[k] = FIDX["buyer.other"] if k in other_k else FIDX["buyer.name"]
            for v in vals:
                if v == name_v:
                    field[v] = FIDX["buyer.name"]
                elif any(own.get(k) == v for k in other_k) or BUYER_OTHER.match(segs[v]["text"].strip()):
                    field[v] = FIDX["buyer.other"]
                else:
                    field[v] = FIDX["buyer.address"]
        else:
            for i in idx:
                field[i] = FIDX[f]
        # 連結：每個 key → 自己那一行的值；區域的標籤 key 另外 → 下面沒有 key 的值行（多行的地址 / 買方）
        links += [(k, v) for k, v in own.items() if v is not None and role[v] == RIDX["value"]]
        if label_key is not None:
            links += [(label_key, v) for v in plain if v != own.get(label_key)]
    st = {"ents": len(regs), "ents_hit": hit, "links_gt": None, "links_hit": len(links), "segs": n,
          "segs_lab": sum(1 for x in field if x != -100), "merged": 0}
    return role, field, list(role), sorted(set(links)), [], st


def main():
    import cv2
    import numpy as np
    from layout import split_documents
    m = json.loads(Path("D:/p32/manifest.json").read_text(encoding="utf-8"))["items"]
    out_dir = Path(A.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split in A.splits.split(","):
        sub = "test" if split == "test" else "trainval"
        n_out = 0
        with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as fo:
            for it in [x for x in m if x["split"] == split]:
                of = Path(A.ocr) / sub / f"{it['ds']}__{it['id']}.json"
                if not of.exists():
                    stats.setdefault(it["ds"], {}).setdefault("no_ocr", 0)
                    stats[it["ds"]]["no_ocr"] += 1
                    continue
                o = json.loads(of.read_text(encoding="utf-8"))
                im = cv2.imdecode(np.fromfile(it["image"], np.uint8), cv2.IMREAD_COLOR)
                oh, ow = im.shape[:2]
                sc = min(1.0, 2400 / max(oh, ow))                              # 同 runner.load_document
                if sc < 1:
                    im = cv2.resize(im, (int(ow * sc), int(oh * sc)), interpolation=cv2.INTER_AREA)
                hs, ws = im.shape[:2]
                regs = split_documents(im) if len(o["pages"]) > 1 else [[0, 0, ws, hs]]
                g = gt32.load(it)
                s = stats.setdefault(it["ds"], {})
                if len(regs) != len(o["pages"]):
                    s["page_mismatch"] = s.get("page_mismatch", 0) + 1
                    continue
                s["docs"] = s.get("docs", 0) + 1
                s["pages_split"] = s.get("pages_split", 0) + (len(regs) > 1)
                for k, (pg, (x0, y0, x1, y1)) in enumerate(zip(o["pages"], regs)):
                    fx, fy = ws / ow, hs / oh
                    u = pg["width"] / max(1, x1 - x0)
                    tf = lambda bx, fx=fx, fy=fy, x0=x0, y0=y0, u=u: [(bx[0] * fx - x0) * u, (bx[1] * fy - y0) * u,   # noqa: E731
                                                                     (bx[2] * fx - x0) * u, (bx[3] * fy - y0) * u]
                    segs = page_segments(pg["lines"])
                    if it["ds"] == "fatura":
                        role, field, erole, links, rows, st = align_fatura(segs, g, tf, pg["width"], pg["height"])
                    else:
                        role, field, erole, links, rows, st = align_entities(segs, g, tf, pg["width"], pg["height"], it["ds"])
                    for kk, v in st.items():
                        if v is not None:
                            s[kk] = s.get(kk, 0) + v
                    rec = {"ds": it["ds"], "split": split, "id": it["id"] + (f"#p{k}" if len(regs) > 1 else ""), "doc": it["id"], "page": k,
                           "crop": [x0, y0, x1, y1] if len(regs) > 1 else None, "image": it["image"], "cluster": it.get("cluster"),
                           "W": pg["width"], "H": pg["height"],
                           "segs": [{"text": x["text"], "box": [round(v, 1) for v in x["box"]], **({"inline": True} if x.get("inline") else {}),
                                     **({"inline_value": True} if x.get("inline_value") else {})} for x in segs],
                           "role": role, "field": field, "erole": erole, "links": links, "rows": rows, "has": g["has"]}
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_out += 1
        print(f"{split}: {n_out} 份", flush=True)
    for ds, s in stats.items():
        if s.get("docs"):
            s["ent_cover"] = round(s["ents_hit"] / max(1, s["ents"]), 4)
            s["link_cover"] = round(s["links_hit"] / s["links_gt"], 4) if s.get("links_gt") else None
            s["seg_labeled"] = round(s["segs_lab"] / max(1, s["segs"]), 4)
        print(f"{ds:12s} {json.dumps(s, ensure_ascii=False)}")
    (out_dir / "align_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
