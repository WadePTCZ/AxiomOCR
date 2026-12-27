"""Phase 33：② 內容指標的錯誤分類（只用 val；看下一步該改哪裡）。
python -I err33.py --pred D:/p33/pred/A1_val.json [--split val] [--show 5] [--ds sibr,tw]
每一組沒拿到的 GT 配對（召回的損失）：
  ocr      ：就算切分 / 合併 / 連結全對，OCR 讀到的字也不夠像（key 或值 < 0.8）
  no_value ：系統沒有任何配對的值碰到這個值（角色判錯或連到「沒有」）
  cut_value：系統有碰到這個值，但切 / 合併錯（文字包含或被包含）
  cut_key  ：值對、key 是同一個但切 / 合併錯
  link     ：值對、key 是別的
每一組多出來的系統配對（精確率的損失）：值是 GT 的值但 key 錯（link / cut_key）、值切錯（cut_value）、值根本不是 GT 的值（extra：other / header 當成值，或 GT 漏標）。"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True); ap.add_argument("--split", default="val"); ap.add_argument("--show", type=int, default=0); ap.add_argument("--ds", default="")
B = ap.parse_args()
sys.argv = [sys.argv[0]]
import eval33 as E                                        # noqa: E402
import metric33 as M                                      # noqa: E402


def part(a, b):
    """a、b 有一個大致包含另一個（切分 / 合併錯）。"""
    if not a or not b:
        return False
    s, l = (a, b) if len(a) <= len(b) else (b, a)
    return s in l and len(s) >= max(1, 0.15 * len(l)) or M.sim(a, b) >= 0.5


def main():
    E.A.split = B.split
    pred = json.loads(Path(B.pred).read_text(encoding="utf-8"))
    its, pages = E.items(B.split), E.load_pages(B.split)
    R, P, ex = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    for k, it in its.items():
        ds = it["ds"]
        if ds in E.PARTIAL or B.ds and ds not in B.ds.split(","):
            continue
        gt, _ = E.prep(it, pages.get(k, []))
        read = defaultdict(str)
        for p in pages.get(k, []):
            for s in p["spans"]:
                read[s[5]] += p["lines"][s[0]]["text"][s[1]:s[2]]
        tp, ns, ng, miss, extra = M.score_content(gt, pred.get(k, []), detail=True)
        R[ds]["hit"] += tp; R[ds]["n"] += ng; P[ds]["n"] += ns; P[ds]["hit"] += tp
        C = M.content
        sp = [(C(s["key"]), C(s["value"])) for s in pred.get(k, [])]
        gp = [(C(gt["ents"][a]["text"]), C(gt["ents"][b]["text"])) for a, b in gt["pairs"]]
        for a, b in miss:
            gk, gv = C(gt["ents"][a]["text"]), C(gt["ents"][b]["text"])
            if ds != "tw" and (M.sim(C(read[a]), gk) < 0.8 or M.sim(C(read[b]), gv) < 0.8):
                r = "ocr"
            else:
                v = [s for s in sp if M.sim(s[1], gv) >= 0.8]
                if v:
                    r = "cut_key" if any(part(s[0], gk) for s in v) else "link"
                elif any(part(s[1], gv) and (len(gv) > 2 or part(s[0], gk)) for s in sp):
                    r = "cut_value"
                else:
                    r = "no_value"
            R[ds][r] += 1
            ex[ds, "R", r].append((k.split("|")[1], gt["ents"][a]["text"][:40], gt["ents"][b]["text"][:40], [s for s in sp if M.sim(s[1], gv) >= 0.8 or part(s[1], gv)][:2]))
        for a, b in extra:
            v = [g for g in gp if M.sim(g[1], b) >= 0.8]
            if v:
                r = "dup/ocr" if any(M.sim(g[0], a) >= 0.8 for g in v) else "cut_key" if any(part(g[0], a) for g in v) else "link"
            elif any(part(g[1], b) and (len(b) > 2 or part(g[0], a)) for g in gp):
                r = "cut_value"
            else:
                r = "extra"
            P[ds][r] += 1
            ex[ds, "P", r].append((k.split("|")[1], a[:40], b[:40]))
    rs, ps = ["ocr", "no_value", "cut_value", "cut_key", "link"], ["extra", "cut_value", "cut_key", "link", "dup/ocr"]
    print("召回的損失（% GT 配對）        " + "".join(f"{r:>10s}" for r in rs) + "   | 精確率的損失（% 系統配對） " + "".join(f"{r:>10s}" for r in ps))
    for ds in E.SETS:
        if ds in R:
            n, m = max(1, R[ds]["n"]), max(1, P[ds]["n"])
            print(f"  {ds:10s} R {100 * R[ds]['hit'] / n:5.1f} / {R[ds]['n']:5d}  " + "".join(f"{100 * R[ds][r] / n:10.1f}" for r in rs)
                  + f"   | P {100 * P[ds]['hit'] / m:5.1f} / {P[ds]['n']:5d}      " + "".join(f"{100 * P[ds][r] / m:10.1f}" for r in ps))
    if B.show:
        for (ds, w, r), v in ex.items():
            if r != "ocr":
                print(f"--- {ds} {w} {r}（{len(v)}）")
                for x in v[:: max(1, len(v) // B.show)][: B.show]:
                    print("   ", x)


if __name__ == "__main__":
    main()
