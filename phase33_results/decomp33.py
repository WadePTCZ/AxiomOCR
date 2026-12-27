"""Phase 33（188）：損失分解 —— 目前的系統在「文字層級的 key → value 配對」上，每個環節最多還能拿到多少（只用 train / val，不碰 test）。
python -I decomp33.py [--splits train,val] → phase33_results/decomp33.json ＋ 畫面上的表

每一個 GT 配對（資料集原本的 key 實體文字, 值實體文字；每份去重，同 eval32.gt_text_pairs）問四件事（逐層放寬，後面一定 ≥ 前面）：
  A 一段一實體：key 與值各自「剛好等於」某一個 OCR 段落（= 目前系統的上限：一個 OCR 行 = 一段）
  B 多段合併：key 與值各自等於「對到它的整段」依閱讀順序接起來（多行合併，但不能切行）
  C 任意切合：OCR 的字元（每行依字元比例給位置）落在實體框裡的，依閱讀順序接起來（能切行、能合併）
  D 有讀到：GT 文字在實體框附近的 OCR 文字裡找得到（切合位置不必準）→ OCR 讀字的上限
每一層都報兩種「相同」：嚴格（NFKC ＋ 繁體 ＋ 去空白，key 再去冒號）與容錯（正規化後的編輯相似度 1 − 編輯距離 / 較長的長度 ≥ 0.8）。
實體數、多行比例（XFUND 的字框依 y 分行）、合併段落（key ＋ 值黏在同一個 OCR 段落）也一起統計。"""
import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ / "phase32_results"))
sys.path.insert(0, str(PROJ / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
import gt32                                               # noqa: E402
from rapidfuzz.distance import Levenshtein                # noqa: E402
from trad import to_trad                                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--splits", default="train,val")
ap.add_argument("--data", default="D:/p32/aligned")
A = ap.parse_args()
COMPLETE = ["xfund_zh", "xfund_ja", "xfund_es", "xfund_fr", "xfund_it", "xfund_de", "xfund_pt", "funsd", "cord", "vat"]
OLD = str(Path.home() / "Desktop" / "Workspace" / "OCR experiment")


def fix(p):
    return p.replace(OLD, str(PROJ)) if isinstance(p, str) else p


def nv(t):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", to_trad(str(t))))


def nk(t):
    return re.sub(r"[:：]", "", nv(t))


def sim(a, b):
    m = max(len(a), len(b))
    return 1.0 if m == 0 else 1 - Levenshtein.distance(a, b) / m


def same(a, b):
    return a == b, sim(a, b) >= 0.8


def inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def main():
    from PIL import Image
    man = {}
    for it in json.loads(Path("D:/p32/manifest.json").read_text(encoding="utf-8"))["items"]:
        it["image"] = fix(it["image"])
        it["ann"] = {k: fix(v) for k, v in it["ann"].items()}
        man[(it["ds"], it["id"])] = it
    recs = defaultdict(list)
    for sp in A.splits.split(","):
        for line in open(Path(A.data) / f"{sp}.jsonl", encoding="utf-8"):
            d = json.loads(line)
            if d["ds"] in COMPLETE:
                recs[(d["ds"], d["doc"])].append(d)
    S = defaultdict(lambda: defaultdict(float))
    ex = defaultdict(list)
    for (ds, doc), pages in recs.items():
        it = man[(ds, doc)]
        g = gt32.load(it)
        with Image.open(it["image"]) as im:
            ow, oh = im.size
        sc = min(1.0, 2400 / max(oh, ow))
        ws, hs = (int(ow * sc), int(oh * sc)) if sc < 1 else (ow, oh)
        ents = {e["id"]: e for e in g["entities"]}
        s = S[ds]
        s["docs"] += 1
        got = {}                                          # 實體 → (A 候選, B, C, D 上下文)
        for e in ents.values():
            tx = nk(e["text"]) if e["role"] == "key" else nv(e["text"])
            nrm = nk if e["role"] == "key" else nv
            best = {"A": (False, False), "B": (False, False), "C": (False, False), "D": (False, False)}
            for p in pages:
                x0, y0, x1, y1 = p["crop"] or [0, 0, ws, hs]
                u = p["W"] / max(1, x1 - x0)
                b = [(e["box"][0] * ws / ow - x0) * u, (e["box"][1] * hs / oh - y0) * u,
                     (e["box"][2] * ws / ow - x0) * u, (e["box"][3] * hs / oh - y0) * u]
                if min(b[2], p["W"]) <= max(b[0], 0) or min(b[3], p["H"]) <= max(b[1], 0):
                    continue
                chars, whole, near = [], [], []
                for si, sg in enumerate(p["segs"]):
                    sb = sg["box"]
                    a = same(nrm(sg["text"]), tx)
                    h = sb[3] - sb[1]
                    it_ = inter(sb, b)
                    if a[1] and (it_ > 0):
                        best["A"] = (best["A"][0] or a[0], True)
                    if it_ <= 0:
                        continue
                    near.append(sg["text"])
                    if it_ / max(1.0, (sb[2] - sb[0]) * h) >= 0.5:
                        whole.append(sg["text"])
                    yc = (sb[1] + sb[3]) / 2
                    if not (b[1] - 0.2 * h <= yc <= b[3] + 0.2 * h):
                        continue
                    L = max(1, len(sg["text"]))
                    for k, ch in enumerate(sg["text"]):
                        xc = sb[0] + (sb[2] - sb[0]) * (k + 0.5) / L
                        if b[0] - 0.3 * h <= xc <= b[2] + 0.3 * h:
                            chars.append(ch)
                for name, txt in (("B", "".join(whole)), ("C", "".join(chars))):
                    r = same(nrm(txt), tx)
                    best[name] = (best[name][0] or r[0], best[name][1] or r[1])
                ctx = nrm("".join(near))
                d_ok = bool(tx) and tx in ctx
                best["D"] = (best["D"][0] or d_ok, best["D"][1] or d_ok or best["C"][1])
            # 逐層放寬
            for lo, hi in (("A", "B"), ("B", "C"), ("C", "D")):
                best[hi] = (best[hi][0] or best[lo][0], best[hi][1] or best[lo][1])
            got[e["id"]] = best
            if e["role"] in ("key", "value"):
                s[f"n_{e['role']}"] += 1
                for lv in "ABCD":
                    s[f"{e['role']}_{lv}_strict"] += best[lv][0]
                    s[f"{e['role']}_{lv}_tol"] += best[lv][1]
        seen = set()
        multi = defaultdict(int)
        for k, v in g["links"]:
            multi[("k", k)] += 1
        for k, v in g["links"]:
            pt = (ents[k]["text"].strip(), ents[v]["text"].strip())
            if pt in seen:
                continue
            seen.add(pt)
            s["pairs"] += 1
            s["pairs_multi_value"] += multi[("k", k)] > 1
            for lv in "ABCD":
                s[f"pair_{lv}_strict"] += got[k][lv][0] and got[v][lv][0]
                s[f"pair_{lv}_tol"] += got[k][lv][1] and got[v][lv][1]
            if not (got[k]["D"][1] and got[v]["D"][1]) and len(ex[ds]) < 12:
                ex[ds].append((doc, ents[k]["text"][:40], ents[v]["text"][:40], got[k]["D"][1], got[v]["D"][1]))
    print(f"{'':10s} 份   GT對 | 嚴格 A一段  B合併  C切合  D讀到 | 容錯≥0.8 A一段  B合併  C切合  D讀到 | key D嚴/容  值 D嚴/容")
    out = {}
    for ds in COMPLETE:
        s = S.get(ds)
        if not s:
            continue
        n = max(1, s["pairs"])
        row = {lv + "_" + m: round(100 * s[f"pair_{lv}_{m}"] / n, 1) for m in ("strict", "tol") for lv in "ABCD"}
        row.update(docs=int(s["docs"]), pairs=int(s["pairs"]),
                   key_D=[round(100 * s[f"key_D_{m}"] / max(1, s["n_key"]), 1) for m in ("strict", "tol")],
                   value_D=[round(100 * s[f"value_D_{m}"] / max(1, s["n_value"]), 1) for m in ("strict", "tol")],
                   one_key_many_values=round(100 * s["pairs_multi_value"] / n, 1))
        out[ds] = row
        print(f"{ds:10s} {row['docs']:4d} {row['pairs']:5d} | " + " ".join(f"{row[lv + '_strict']:6.1f}" for lv in "ABCD") + "  | " +
              " ".join(f"{row[lv + '_tol']:6.1f}" for lv in "ABCD") + f"  | {row['key_D']}  {row['value_D']}  一key多值 {row['one_key_many_values']}")
    (HERE / "decomp33.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    json.dump({k: v for k, v in ex.items()}, open("D:/p33/decomp_examples.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
