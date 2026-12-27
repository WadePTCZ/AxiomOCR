"""Phase 33（200）：新讀字步驟的頁面（sys33 的 pages_f.jsonl）＋ 看圖做的答案 → 重新對齊成訓練資料（切分 / 角色 / 連結的字元位置）。
python -I relabel33.py <工作夾>…      → <工作夾>/train.jsonl（資料夾名稱 val 開頭的 → val.jsonl）"""
import json
import sys

sys.stdout.reconfigure(encoding="utf-8")
A, sys.argv = sys.argv[1:], sys.argv[:1]
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from anno33 import build                                  # noqa: E402
from fixrec33 import gt_pairs                             # noqa: E402

G = gt_pairs()
for w in A:
    n = ok = k = 0; sp = "val" if w.rstrip("/").split("/")[-1].startswith("val") else "train"
    with open(f"{w}/{sp}.jsonl", "w", encoding="utf-8") as fo:
        for l in open(f"{w}/pages_f.jsonl", encoding="utf-8"):
            r = json.loads(l)
            if r["doc"] not in G:
                continue
            r["spans"], r["links"], a, b = build(G[r["doc"]], r["lines"]); r["split"] = sp
            n += 1; ok += a; k += b; fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{w}：{n} 份，{k} 組裡對到 {ok}（{100 * ok / max(1, k):.1f}%）")
