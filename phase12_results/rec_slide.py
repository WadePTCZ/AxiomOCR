"""把換辨識模型（rec_hard.json）與印章管線（seal.json）的結果整理成簡報一頁的內容（rec_slide.json，build_deck.py 讀取）。
python rec_slide.py <phase12_results_dir>"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
P = Path(sys.argv[1])
rh = json.loads((P / "rec_hard.json").read_text(encoding="utf-8"))
seal = json.loads((P / "seal.json").read_text(encoding="utf-8"))
items = rh["items"]
desc = {"PP-OCRv6_medium_rec": "PP-OCRv6 medium（目前使用，19M）", "PP-OCRv5_server_rec": "PP-OCRv5 server（PP-HGNetV2）",
        "PP-OCRv5_mobile_rec": "PP-OCRv5 mobile", "PP-OCRv4_server_rec_doc": "PP-OCRv4 server doc",
        "chinese_cht_PP-OCRv3_mobile_rec": "繁中專用 PP-OCRv3 mobile", "ch_SVTRv2_rec": "SVTRv2（CTC）"}
short = [f"{it['doc']} {it['field']}" for it in items]
rows = [["辨識模型（全部是 CTC，非生成式）", "8 個難例讀對", "讀對的是", "例：n02 手寫日期（GT 100年6月15日）"]]
any_hit = [False] * len(items)
for mn, r in rh["models"].items():
    if "reads" not in r:
        rows.append([desc.get(mn, mn), "—", f"下載失敗：{r.get('error', '')[:30]}", "—"])
        continue
    hits = [s for s, x in zip(short, r["reads"]) if x["hit"]]
    for i, x in enumerate(r["reads"]):
        any_hit[i] = any_hit[i] or x["hit"]
    ex = r["reads"][3]["text"] if len(r["reads"]) > 3 else ""
    rows.append([desc.get(mn, mn), f"{r['hits']} / {len(items)}", "、".join(hits) or "—", ex or "（空）"])
seal_txt = "；".join(f"{it['doc']}：{'、'.join(t for t in it['texts'] if t) or '（空）'}" for it in seal["items"])
seal_hits = [f"{it['doc']} {k}" for it in seal["items"] for k, v in it["hits"].items() if v]
union = sum(any_hit)
out = {
    "notes": "8 個剩下的錯，直接用人工框好的裁切（等於假設偵測完美）讓各個辨識模型讀。全部是 CTC 辨識器（非生成式）；"
             "ch_SVTRv2_rec 只放在 HF 以外的來源時下載會失敗，改用 HF 來源後可以下載。"
             f"結果：沒有一個模型單獨超過 2 / 8；不同模型讀對的不一樣，聯集 {union} / 8。"
             "手寫的 6 常被讀成 b、1 被讀成「)」——這類形近字可以用日期文法的字形對照修（K7 的做法）。"
             "印章專用管線（PaddleOCR SealRecognition：PP-OCRv4 印章文字偵測 → 拉直 → 辨識）讀到 n02 章內的地址，但三個店名都讀不出來："
             + seal_txt + "。結論：剩下的錯主要是偵測不到（n02 / n03 的日期整行沒被偵測）與潦草手寫；"
             "換現成的辨識模型幫助有限，要靠真實手寫資料微調，或在偵測端補框。",
    "table": rows + [["印章專用管線（SealRecognition）", f"{len(seal_hits)} 個值", "、".join(seal_hits) or "—", "店名 3 個都讀不出"]],
    "col_w": [3.5, 1.5, 3.6, 3.6],
    "align": ["l", "c", "l", "l"],
    "text_y": 5.15,
    "bullets": [f"假設偵測完美（人工框）：單一模型最多 2 / 8，聯集 {union} / 8 → 換現成的 CTC 模型幫助有限",
                "手寫 6 → b、1 → 「)」這類形近字可由日期文法修正；但 n02 / n03 的日期在管線裡根本沒被偵測到",
                "印章專用管線只讀到 n02 章內地址；三個店名都讀不出 → 有統編時靠 K4 登記資料，沒有統編的店章仍需人工或 E6"],
}
(P / "rec_slide.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1)[:1500])
