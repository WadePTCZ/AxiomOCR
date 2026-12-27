"""Phase 33（231）：第二輪驗收集 V2 的答案與影像清單（第二輪系統凍結之後才跑；規則照 PROTOCOL9 §1、§2 與補充 k）。
python -I mkv2_33.py --ans D:/p33/anno/out/v2.jsonl --out D:/p33/V2
  v2.jsonl：一張一行 {"file", "ok", "why" 或 "pairs": [[key, 值或 null]…], "note"}（同一張寫兩次 → 用後面那次）。
  每層照 rank 看 → 收 ok、≥ 2 組有值的配對；國外（j1–j4）同一層同一個上傳者 ≤ 3 份（國內只有幾位上傳者，不設上限）；收滿 15 份為止，收不滿就照實報。
輸出 {tw,intl}.gt.json、{tw,intl}.list.json、seen.json（上傳者也出現在訓練照片裡的文件）；標點照 post33.TYPO 統一；印出份數、組數、上傳者數、sha256。"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
from mkv33 import J, P, Q, clean, who                      # noqa: E402

NAME = {"s1": "S1_電子發票", "s2": "S2_統一發票", "s3": "S3_收據", "s4": "S4_車票", "j1": "J1_收據", "j2": "J2_票證", "j3": "J3_帳單", "j4": "J4_表單"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ans", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=15); ap.add_argument("--man", default="D:/p33/v2/manifest.json")
    a = ap.parse_args(_a[1:]); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); A = {x["file"]: x for x in Q(a.ans)}; gt, lst, why, up = {"tw": {}, "intl": {}}, {"tw": [], "intl": []}, Counter(), {}
    for s, v in sorted(J(a.man)["strata"].items()):
        g = "tw" if s[0] == "s" else "intl"; n, use = 0, Counter()
        for e in sorted(v, key=lambda e: e["rank"]):
            if n == a.n or e.get("dup"):
                continue
            x = A.get(e["file"])
            if x is None:
                print(f"{s} rank {e['rank']} {e['file']}：還沒看，但這一層才 {n} 份"); break
            p = clean(x["pairs"]) if x["ok"] else []
            w = x["why"] if not x["ok"] else "有值的配對不到 2 組" if sum(q["value"] is not None for q in p) < 2 else "同一個上傳者已經 3 份" if g == "intl" and use[who(e)] == 3 else ""
            if w:
                why[s, w] += 1; continue
            use[who(e)] += 1; n += 1; i = Path(e["file"]).stem; gt[g][i] = {"file": e["file"], "stratum": NAME[s], "pairs": p, "note": x.get("note", "")}; lst[g].append({"id": i, "image": f"D:/p33/commons_orig/v2/{e['file']}"}); up[i] = who(e)
        print(f"{NAME[s]} {n} 份、{len(use)} 位上傳者")
    U = set()                                             # 訓練（含最後加進去的驗證）照片與第一輪驗收照片的上傳者
    for f in ("phase21_results/commons_test/manifest.json", "phase22_results/commons_test2/manifest2.json", "phase23_results/unseen/commons3/manifest3.json"):
        U |= {who(e) for v in J(P / f)["strata"].values() for e in v if e.get("file")}
    U |= {who(e) for v in J("D:/p33/pool/manifest.json").values() for e in v} | {who(e) for e in J("D:/p33/intl/pool.json").values()}
    C = J("D:/p33/cat/list.json"); U |= {who(e) for k in ("tw", "intl_pick") for e in C[k]}
    for f in ("D:/p33/commons4/manifest4.json", "D:/p33/intl/manifest.json"):
        U |= {who(e) for v in J(f)["strata"].values() for e in v if e.get("file")}
    U.discard(""); seen = [i for i, u in up.items() if u in U]
    miss = [x["image"] for v in lst.values() for x in v if not Path(x["image"]).exists()]
    if miss:
        print("還沒有原圖：", miss)
    for n, o in (*((f"{g}.gt", {"docs": gt[g]}) for g in gt), *((f"{g}.list", lst[g]) for g in lst), ("seen", seen)):
        f = out / f"{n}.json"; f.write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8"); print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())
    c = lambda g: sum(q["value"] is not None for x in g.values() for q in x["pairs"])                        # noqa: E731
    print(f"國內 {len(gt['tw'])} 份 {c(gt['tw'])} 組、國外 {len(gt['intl'])} 份 {c(gt['intl'])} 組；上傳者出現在訓練或第一輪照片裡的 {len(seen)} 份"); print("不收：", *[f"{NAME[s]} {w} {n}" for (s, w), n in sorted(why.items())], sep="\n  ")


if __name__ == "__main__":
    main()
