"""Phase 33（197）：驗收集 V 的答案與影像清單（系統凍結之後才跑；規則照 PROTOCOL9 §1、§2）。
python -I mkv33.py --intl D:/p33/anno/out/vint.jsonl --tw D:/p33/anno/out/vtw.jsonl --out D:/p33/V
  國外 vint.jsonl：一張一行 {"file", "ok", "why" 或 "pairs": [[key, 值或 null]…], "note"}，每層照 rank 看 → 收 ok、≥ 2 組有值的配對、同一層同一個上傳者 ≤ 3 份，收滿 15 份為止
  國內 vtw.jsonl：第四批 60 份用原圖核對後的完整配對（每份一行；"changed" = 改了什麼）
輸出 {tw,intl}.gt.json、{tw,intl}.list.json、seen.json（上傳者也出現在訓練照片裡的文件）；標點照 post33.TYPO 統一；印出份數、組數、sha256。"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "webapp"))
sys.stdout.reconfigure(encoding="utf-8")
_a, sys.argv = sys.argv, sys.argv[:1]
from post33 import TYPO                                   # noqa: E402

J = lambda f: json.loads(Path(f).read_text(encoding="utf-8"))                              # noqa: E731
Q = lambda f: [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]               # noqa: E731
P = HERE.parent
who = lambda e: re.sub(r"<[^>]+>|\s+", " ", str(e.get("user") or e.get("artist") or "")).strip().lower()     # noqa: E731


def clean(ps):
    return [{"key": k.strip().translate(TYPO), "value": v.strip().translate(TYPO) if v and v.strip() else None} for k, v in ps]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--intl", required=True); ap.add_argument("--tw", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=15)
    a = ap.parse_args(_a[1:]); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    M = {e["file"]: (s, e) for s, v in J("D:/p33/intl/manifest.json")["strata"].items() for e in v if e.get("file")}
    A = {x["file"]: x for x in Q(a.intl)}; gt, lst, why, use = {}, [], Counter(), Counter()
    for s in sorted({s for s, _ in M.values()}):
        n = 0
        for f, (s_, e) in sorted(M.items(), key=lambda t: t[1][1]["rank"]):
            if s_ != s or n == a.n or e.get("dup"):
                continue
            if f not in A:
                print(f"{s} rank {e['rank']} {f}：還沒看，但這一層才 {n} 份"); break
            x = A[f]
            if not x["ok"]:
                why[s, x["why"]] += 1; continue
            p = clean(x["pairs"])
            if sum(q["value"] is not None for q in p) < 2:
                why[s, "有值的配對不到 2 組"] += 1; continue
            if use[s, who(e)] == 3:
                why[s, "同一個上傳者已經 3 份"] += 1; continue
            use[s, who(e)] += 1; n += 1; i = Path(f).stem; gt[i] = {"file": f, "stratum": s, "pairs": p, "note": x.get("note", "")}; lst.append({"id": i, "image": f"D:/p33/commons_orig/intl/{f}"})
        print(s, n, "份")
    B = {x["file"]: x for x in Q(a.tw)}; old = J("D:/p33/commons4/gt.json")["docs"]; tw, tl, ch = {}, [], 0
    miss = [d for d, x in old.items() if x["file"] not in B]
    assert not miss, f"國內還沒核對：{miss[:8]}（{len(miss)}）"
    for d, x in old.items():
        p = clean(B[x["file"]]["pairs"]); i = Path(x["file"]).stem; tw[i] = {"file": x["file"], "stratum": x["stratum"], "pairs": p, "note": B[x["file"]].get("changed", "")}
        ch += {(q["key"], q["value"]) for q in p} != {(q["key"], q["value"]) for q in clean([(q["key"], q.get("value")) for q in x["pairs"]])}
        tl.append({"id": f"b4_{i}", "image": f"D:/p33/commons_orig/b4/{x['file']}"})
    U = set()                                             # 訓練（含最後加進去的驗證）照片的上傳者
    for f in ("phase21_results/commons_test/manifest.json", "phase22_results/commons_test2/manifest2.json", "phase23_results/unseen/commons3/manifest3.json"):
        U |= {who(e) for v in J(P / f)["strata"].values() for e in v if e.get("file")}
    U |= {who(e) for v in J("D:/p33/pool/manifest.json").values() for e in v} | {who(e) for e in J("D:/p33/intl/pool.json").values()}
    C = J("D:/p33/cat/list.json"); U |= {who(e) for k in ("tw", "intl_pick") for e in C[k]}; U.discard("")
    m4 = {Path(e["file"]).stem: e for v in J("D:/p33/commons4/manifest4.json")["strata"].values() for e in v if e.get("file")}
    seen = [i for i in tw if who(m4[i]) in U] + [i for i in gt if who(M[gt[i]["file"]][1]) in U]
    for n, o in (("tw.gt", {"docs": tw}), ("tw.list", tl), ("intl.gt", {"docs": gt}), ("intl.list", lst), ("seen", seen)):
        f = out / f"{n}.json"; f.write_text(json.dumps(o, ensure_ascii=False, indent=1), encoding="utf-8"); print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())
    c = lambda g: sum(q["value"] is not None for x in g.values() for q in x["pairs"])                        # noqa: E731
    print(f"國內 {len(tw)} 份 {c(tw)} 組（核對後改了 {ch} 份）、國外 {len(gt)} 份 {c(gt)} 組；上傳者出現在訓練照片裡的 {len(seen)} 份"); print("不收：", *[f"{s} {w} {n}" for (s, w), n in sorted(why.items())], sep="\n  ")


if __name__ == "__main__":
    main()
