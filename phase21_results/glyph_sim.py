"""Phase 21 ②：字形相似度（形近字）表 —— 給 key 詞庫的模糊比對用（替換代價 = 1 − 相似度）。
做法：把辨識模型字典（PP-OCRv6，18,708 字）的每個字用 3 種字型（細明體 mingliu、正黑體 msjh、標楷體 kaiu）畫成 40×40 灰階，
高斯模糊（σ = 1.5 px，模擬低解析度 / 失焦），去平均、L2 正規化 → 兩字的相似度 r = 3 種字型的相關係數平均。
只算「key 詞庫用到的字」對全部字典的相似度，每個 key 字留前 40 名 → webapp/data/glyph_sim.json。
python -I glyph_sim.py [key 字清單檔] → 寫出 json 並印出已知誤讀對的分數與隨機字對的分布"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "webapp"))
from model_paths import paddle_dir                      # noqa: E402

FONTS = [r"C:\Windows\Fonts\mingliu.ttc", r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\kaiu.ttf"]
S = 40


def render(font, ch):
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    bb = d.textbbox((0, 0), ch, font=font)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    d.text(((S - w) / 2 - bb[0], (S - h) / 2 - bb[1]), ch, fill=255, font=font)
    a = cv2.GaussianBlur(np.asarray(im, np.float32) / 255.0, (0, 0), 1.5).ravel()
    return a


def feats(chars):
    out = []
    for fp in FONTS:
        font = ImageFont.truetype(fp, 32)
        tofu = render(font, "\U000F0000")                   # 字型裡沒有的字 → 都畫成同一個「豆腐」框
        M = np.stack([render(font, c) for c in chars])
        miss = np.abs(M - tofu[None]).sum(1) < 1e-3
        M = M - M.mean(1, keepdims=True)
        M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-6
        M[miss] = np.nan
        out.append(M)
    return out


def main():
    d = paddle_dir("PP-OCRv6_medium_rec")
    chars = [c for c in yaml.safe_load(open(Path(d) / "inference.yml", encoding="utf-8"))["PostProcess"]["character_dict"]
             if len(c) == 1 and "\u3400" <= c <= "\u9fff"]          # 只比中日韓漢字
    key_chars = sorted(set(Path(sys.argv[1]).read_text(encoding="utf-8")) - set(" \n\r\t")) if len(sys.argv) > 1 else []
    print("字典漢字", len(chars), "；key 用到的字", len(key_chars))
    allc = list(dict.fromkeys(chars + key_chars))
    idx = {c: i for i, c in enumerate(allc)}
    F = feats(allc)

    def sim_vec(c):
        rs = [np.nan_to_num(M @ np.nan_to_num(M[idx[c]]), nan=np.nan) for M in F]
        rs = [np.where(np.isnan(M[:, 0]), np.nan, r) for M, r in zip(F, rs)]
        return np.nanmean(np.stack(rs), 0)

    rng = np.random.default_rng(0)
    samp = rng.choice(len(chars), 400, replace=False)
    rnd = np.concatenate([sim_vec(chars[i])[rng.choice(len(chars), 200, replace=False)] for i in samp])
    q = {p: float(np.nanpercentile(rnd, p)) for p in (50, 90, 99, 99.9)}
    print("隨機字對的相似度分位數：", {k: round(v, 3) for k, v in q.items()})
    known = [("全", "金"), ("早", "單"), ("就", "號"), ("地", "總"), ("凱", "售"), ("周", "國"), ("頸", "額"), ("領", "額"), ("偕", "備"),
             ("注", "註"), ("篇", "編"), ("帳", "賬"), ("己", "已"), ("末", "未"), ("票", "栗"), ("稅", "税"), ("銷", "鎖"), ("計", "訂")]
    for a, b in known:
        if a in idx and b in idx:
            print(f"  {a}–{b}: {sim_vec(a)[idx[b]]:.3f}")
    table = {}
    for c in key_chars:
        if c not in idx:
            continue
        v = sim_vec(c)
        v[idx[c]] = -1
        top = np.argsort(-np.nan_to_num(v, nan=-1))[:40]
        table[c] = [[allc[j], round(float(v[j]), 3)] for j in top if v[j] > q[99]]
    out = Path(__file__).with_name("glyph_sim.json")    # 實驗紀錄（沒有採用：隨機字對的 99 百分位 0.85，早–單只有 0.836 → 分不開）
    out.write_text(json.dumps({"note": "Phase 21：字形相似度（3 種字型 40×40、σ=1.5 模糊後的相關係數平均）；每個 key 字留前 40 名且高於隨機字對的 99 百分位",
                               "random_quantiles": q, "sim": table}, ensure_ascii=False), encoding="utf-8")
    print("寫出", out, "；字數", len(table))
    for c in "單金號售額總計編價稅":
        if c in table:
            print(f"  {c}: " + " ".join(f"{x}{s:.2f}" for x, s in table[c][:12]))


if __name__ == "__main__":
    main()
