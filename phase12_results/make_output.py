"""建立 output/：依方法（E1…E6）分資料夾存放各方法用到的模型與參數。
- 模型檔用 NTFS 硬連結（來源在同一顆 C: 磁碟，不佔額外空間）；不能硬連結時改成複製。
- 每個模型資料夾附 SHA256SUMS.txt；每個方法資料夾附 README.md；閘門參數從 webapp/data/gate.json 拆開存放。
- 注意：E1–E6 的類神經網路都是官方預訓練權重，沒有任何一個是本專案訓練 / 微調的。
用法：python make_output.py <project_dir>"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

PROJ = Path(sys.argv[1]).resolve()
OUT = PROJ / "output"
HOME, LAD = Path.home(), Path(os.environ["LOCALAPPDATA"])
HF = HOME / ".cache" / "huggingface" / "hub"


def hf_snap(repo):
    d = HF / ("models--" + repo.replace("/", "--")) / "snapshots"
    snaps = [p for p in d.iterdir() if p.is_dir()]
    if len(snaps) != 1:
        raise SystemExit(f"{repo}: 預期 1 個快照，找到 {len(snaps)}")
    return snaps[0]


MODELS = {   # 名稱 → (來源資料夾, 參數量, 出處, 授權, 角色)
    "PP-OCRv6_medium_det": (HOME / ".paddlex/official_models/PP-OCRv6_medium_det", "15.5M",
                            "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det（PaddleX 3.7.2 自動下載）；論文 arXiv 2606.13108",
                            "Apache-2.0", "文字偵測（LCNetV4 + RepLKFPN + DB 頭）"),
    "PP-OCRv6_medium_rec": (HOME / ".paddlex/official_models/PP-OCRv6_medium_rec", "19M",
                            "https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec（PaddleX 3.7.2 自動下載）；論文 arXiv 2606.13108",
                            "Apache-2.0", "文字辨識（LCNetV4 + EncoderWithLightSVTR + CTC 頭；推論只用 CTC）"),
    "H2O-Lightning-4B": (hf_snap("h2oai/h2o-lightning-4b"), "4B（Qwen3.5-4B 微調）",
                         "https://huggingface.co/h2oai/h2o-lightning-4b", "Apache-2.0",
                         "決策模型：看緊貼裁切圖，在 OCR 候選中選一個 / 驗證推導值（只讀選項標籤的機率，不生成文字）"),
    "OCRia-1": (hf_snap("llamaindex/OCRia-1"), "4B（Qwen3.5-4B 微調，SFT + RLVR）",
                "https://huggingface.co/llamaindex/OCRia-1；技術報告：參考資料/OCRia-1/OCRia-1 Technical Report.pdf",
                "修改版 OpenRAIL-M（研究 / 評估 / 個人免費；年營收或募資 > 200 萬美元的組織商用需另外授權）",
                "E6 第二讀者：逐欄位裁切重讀 + 整頁轉錄（生成式 VLM）"),
    "Nemotron-3.5-Parse": (hf_snap("nvidia/Nemotron-3.5-Parse"), "0.63B（C-RADIOv4-SO400M + 10 層 mBART 解碼器）",
                           "https://huggingface.co/nvidia/Nemotron-3.5-Parse；https://docs.api.nvidia.com/nim/reference/nvidia-nemotron-3_5-parse",
                           "OpenMDW 1.1（可商用）", "比較用：整頁解析（文字 + 類別 + 框）"),
    "OCRia-nano-1": (LAD / "liteparse/models/ocria-nano", "約 8.1M（偵測 0.08M、CJK 辨識 1.27M、TableNet 4.3M…）",
                     "LiteParse（pip install liteparse）的 ocria-nano 後端；報告：參考資料/OCRia-nano-1/",
                     "OCRia-nano-1 Model License（以 Open RAIL-M 修改）", "比較用：CPU 文件解析（ONNX）"),
    # [Phase 15] 第二辨識模型（SVTRv2 系列的 RepSVTR）
    "ch_RepSVTR_rec": (HOME / ".paddlex/official_models/ch_RepSVTR_rec", "約 6.3M（由 25.3 MB 參數檔估計）",
                       "https://huggingface.co/PaddlePaddle/ch_RepSVTR_rec（PaddleX 3.7.2 自動下載）；SVTRv2（Du et al., ICCV 2025）",
                       "Apache-2.0", "第二辨識模型（Phase 15）：日期類欄位上下多留 20% 再讀一次，讀值當額外候選（R2 軌），由日期文法挑選"),
}

PADDLE = ["PP-OCRv6_medium_det", "PP-OCRv6_medium_rec"]
REC2 = ["ch_RepSVTR_rec"]           # [Phase 15] R2 軌進入 E2 投票、E3 候選，之後的方法都看得到
METHODS = [   # 資料夾 → (方法名稱, 模型, 額外檔案, 說明)
    ("E1_fullpage_ocr", "E1 整頁 OCR（純 PaddleOCR）", PADDLE, [], "整頁偵測 + 辨識（PaddleOCR 預設流程，關閉文件方向 / 去彎曲 / 文字行方向）。也是版面分析的輸入。"),
    ("E1b_roi_rec_once", "E1b 每個欄位框只辨識一次（最強的純 OCR 基準）", PADDLE, ["E1b_gate.json"],
     "版面分析（格線 → 儲存格 → 標籤 / 表頭指派角色）給出欄位框，對緊貼框的裁切圖只做一次 rec-only。"),
    ("E2_tta_multitrack_vote", "E2 多軌 OCR 投票", PADDLE + REC2, [],
     "同一個欄位框產生 4 條影像軌（原圖 / 去紅章 / 去章 + 去格線 / Otsu 二值化），各做 rec-only，加上 E1 的讀值（0.5 票）多數決。"
     "Phase 15 起日期類欄位另加第二辨識模型 ch_RepSVTR_rec 的讀值（R2 軌，框上下多留 20%）。"),
    ("E3_charset_ctc_nbest", "E3 限定字元集 CTC + N-best", PADDLE + REC2, [],
     "用類別層級 hook 取得 CTC 機率矩陣，依欄位型別限定字元集後重新解碼，產生前 k 個候選（含 R2 軌的讀值）。"),
    ("E4_constraint_solver", "E4 領域約束求解 + 領域知識層 + 選擇性閘門", PADDLE + REC2, ["E4_gate.json", "solver_params.json"],
     "在候選中找滿足算術（Q×P=金額、Σ=小計、稅 5%、總計）、統編檢核碼、日期、大寫 = 總計、收銀機算術的組合（約束 MAP）；"
     "之後的領域知識層 K1–K9（webapp/knowledge.py，Phase 12 / 15）用財政部營業登記資料、街道表、已知買受人、發票固定字詞與日期文法"
     "在候選中選擇或推導（零 VLM / 零 LLM）。資源檔：knowledge/registry.sqlite、knowledge/known_parties.json、knowledge/streets.json。"
     "國外單據的固定欄位角色用 kie_ranker.pkl（Phase 15，本專案訓練的梯度提升樹）。"),
    ("E5_decider_h2o_lightning_4b", "E5 E4 + 決策模型（H2O-Lightning-4B）", PADDLE + REC2 + ["H2O-Lightning-4B"], ["E5_gate.json"],
     "約束無法分辨時，讓決策模型看緊貼裁切圖做排列去偏的多選題 / 驗證題；決策模型不生成文字。"),
    ("E6_dual_reader_ocria1", "E6 雙讀者融合（E4 / E5 + OCRia-1）", PADDLE + REC2 + ["OCRia-1"], ["fusion_params.json"],
     "讀者 A = E4 / E5、讀者 B = OCRia-1 逐欄位裁切重讀、裁判 C = OCRia-1 整頁轉錄；整頁轉錄補漏。E5 的決策模型可選用（在 E5 資料夾）。"),
    ("external_baselines", "比較用的外部模型（不屬於 E1–E6）", ["Nemotron-3.5-Parse", "OCRia-nano-1"], [],
     "Phase 11 的比較對象：Nemotron 3.5 Parse（double pass 56.0%）、OCRia-nano-1（23.1%）。"),
]

SOLVER = {
    "說明": "E4 約束 MAP：minimize Σ −log P(v_k) + λ·#violations。觀察值 P(v) = (1−ε_f)·ev(v)/Σev；推導值 P = ε_f；"
            "ε_f = EPS_MIN + EPS_MAX·(1 − ev_top / max(Σev, EV_FULL))",
    "EPS_MIN": 0.002, "EPS_MAX": 0.2, "LAMBDA_VIOL": 6.0, "EV_FULL": 4.5,
    "votes": {"tracks": ["T0_raw", "T1_destamp", "T2_destamp_deline", "T3_binary"], "E1_vote": 0.5},
    "charsets": {"int": "0123456789,", "money": "0123456789,.$NT", "date": "0123456789/-.", "taxid": "0123456789",
                 "code": "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"},
    "nbest": {"k": 4, "max_edits": 4, "insert_min_prob": 0.15, "insert_only_at_blank_argmax": True},
    "taxid": {"weights": [1, 2, 1, 2, 1, 2, 4, 1], "rule": "Σ digits(w_i·d_i) ≡ 0 (mod 10)；新制另允許 mod 5；兩者都有時舊制 mod 10 優先；"
              "第 7 位是 7 時，取 (sum+1) 也可"},
    "receipt": {"DERIVE": 4.0, "MAX_CHANGE": 2000, "BANKNOTE": 1.0,
                "constraints": "Σ 單價×數量 = 小計 = 現金；找零 = 收錢 − 現金；0 ≤ 找零 < 2000；收錢為 100 的倍數加分"},
    "total_words": "中文大寫 = 總計（沒有總計 → 小計 × 1.05 或 Σ 金額）；信心 = 0.5 + 0.45 × LCS 比例",
    "date": "民國年 ≤ 今年、月 1–12、日 1–31，不合理就取 N-best 中第一個合理候選",
    "source": "webapp/ocr_core.py（EPS_MIN、EPS_MAX、LAMBDA_VIOL、EV_FULL、CHARSETS、nbest_constrained）、webapp/receipt.py、webapp/runner.py",
}
FUSION = {
    "說明": "E6 決定規則（webapp/fusion.py decide，依序）與參數",
    "rules": ["一致（含讀反、簡繁 / 日文字形正規化）→ 一致", "A 有約束支持（收銀機算術 / 推導 / 合計檢查 / 日期修正）→ A",
              "只差數字混淆字（5↔S、0↔O…）→ 數字那邊", "A ⊂ B 且 B 多 ≤ 2 字 → B（框切掉了字）",
              "數值 / 代碼 / 統編：保留 A，除非 B 格式合格而 A 不合格", "文字：整頁轉錄支持度差 ≥ 0.15 → 支持者；否則信心高者"],
    "support_margin": 0.15, "completion_max_extra_chars": 2,
    "crop_skip": {"p_ours_min": 0.9, "min_chars": 3, "whole_word": True},
    "gap_units": {"similarity_thr": 0.6, "label_vocab": "layout.LABEL_VOCAB", "long_digit_exact": True},
    "vlm": {"crop_batch": 4, "crop_min_height_px": 96, "page_pixel_budget_MP": 4.1, "max_new_tokens": 4096,
            "decoding": "greedy, enable_thinking=False, system prompt = prompt.txt"},
    "confidence": {"agree": "1 − (1 − p_A)(1 − p_B)", "pick_A": "p_A(1 − p_B) / (p_A(1 − p_B) + p_B(1 − p_A))",
                   "gap": "0.9 · p_B", "p_B": "exp(mean log p(content tokens))"},
    "source": "webapp/fusion.py、webapp/vlm_reader.py、webapp/runner.py fuse_page",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


HASH_CACHE = {}


def place_model(name: str, dst_root: Path):
    src = MODELS[name][0]
    dst = dst_root / name
    n_link = n_copy = 0
    sums = []
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = f.relative_to(src)
        if rel.parts[0] in (".cache",):
            continue
        d = dst / rel
        d.parent.mkdir(parents=True, exist_ok=True)
        if d.exists():
            d.unlink()
        try:
            os.link(f, d); n_link += 1
        except OSError:
            shutil.copy2(f, d); n_copy += 1
        if f not in HASH_CACHE:
            HASH_CACHE[f] = sha256(f)
        sums.append(f"{HASH_CACHE[f]}  {rel.as_posix()}")
    (dst / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    size = sum(p.stat().st_size for p in src.rglob("*") if p.is_file())
    return {"files": len(sums), "linked": n_link, "copied": n_copy, "bytes": size, "src": str(src)}


def fmt_size(b):
    return f"{b / 2**30:.2f} GB" if b >= 2**30 else f"{b / 2**20:.1f} MB"


def main():
    OUT.mkdir(exist_ok=True)
    gate = json.loads((PROJ / "webapp/data/gate.json").read_text(encoding="utf-8"))
    extras = {"solver_params.json": SOLVER, "fusion_params.json": FUSION}
    for s in ("E1b", "E4", "E5"):
        extras[f"{s}_gate.json"] = {"system": s, "delta": gate["delta"], "n_cal_fields": gate["n_cal_fields"],
                                    "note": "選擇性閘門：特徵 → 標準化 (x−mean)/scale → logistic(coef·x + intercept) → 分數 ≥ θ_α 才自動接受；"
                                            "θ_α 由 SGR（Clopper-Pearson 上界 + Bonferroni，δ）在 140 頁合成基準集的偶數頁擬合。"
                                            "本專案擬合的參數只有這些閘門，以及 Phase 15 的國外欄位角色排序器（E4 資料夾的 kie_ranker.pkl）。",
                                    **gate["systems"][s]}
    summary = []
    for folder, title, models, files, desc in METHODS:
        root = OUT / folder
        root.mkdir(exist_ok=True)
        info = {m: place_model(m, root) for m in models}
        linked = []
        if folder == "E4_constraint_solver":          # 領域知識層的資源（不是模型）：營業登記 SQLite、已知買受人、街道表
            kd = root / "knowledge"; kd.mkdir(exist_ok=True)
            for src, dd in ((PROJ / "webapp/data/registry.sqlite", kd), (PROJ / "webapp/data/known_parties.json", kd),
                            (PROJ / "webapp/data/streets.json", kd), (PROJ / "webapp/data/kie_ranker.pkl", root)):
                if src.exists():
                    d = dd / src.name
                    if d.exists():
                        d.unlink()
                    try:
                        os.link(src, d)
                    except OSError:
                        shutil.copy2(src, d)
                    if dd is root:
                        linked.append(src.name)
            (kd / "README.md").write_text("# 領域知識層的資源（E4 之後的 K1–K9，零 VLM / 零 LLM）\n\n"
                                          "- `registry.sqlite`：財政部「全國營業（稅籍）登記資料集」BGMOPEN1（https://eip.fia.gov.tw/data/BGMOPEN1.zip，"
                                          "政府資料開放授權條款－第 1 版）由 webapp/build_registry.py 轉成；統編 → 營業人名稱、地址。每日更新，可重建。\n"
                                          "- `known_parties.json`：已知買受人（部署單位自己），預設 03735202 → 國立臺灣師範大學。\n"
                                          "- `streets.json`（Phase 15，K9）：由 registry.sqlite 的 170 萬筆地址整理的「縣市 → 街道」表（webapp/build_streets.py；"
                                          "21 縣市、28,017 條街道）。\n  地址裡的街道不在表上、且只差一個字的街道只有一條（或辨識機率明顯偏向其中一條）→ 更正。"
                                          "update_registry.py 會一起重建。\n"
                                          "- 這些是資料，不是訓練出來的模型。網頁從 webapp/data/ 讀取同一份檔案（硬連結）。\n", encoding="utf-8")
        for fn in files:
            (root / fn).write_text(json.dumps(extras[fn], ensure_ascii=False, indent=1), encoding="utf-8")
        rows = "\n".join(f"| `{m}/` | {MODELS[m][4]} | {MODELS[m][1]} | {fmt_size(info[m]['bytes'])} | {MODELS[m][3]} | {MODELS[m][2]} |"
                         for m in models)
        extra = "\n".join([f"- `{fn}`" for fn in files] +
                          [f"- `{fn}`：國外單據的欄位角色排序器（Phase 15；scikit-learn HistGradientBoosting，本專案用公開資料集的訓練切分訓練；"
                           f"重新訓練：phase15_results/train_ranker.py）" for fn in linked]) or "- （沒有）"
        (root / "README.md").write_text(f"""# {title}

{desc}

## 模型

| 資料夾 | 用途 | 參數量 | 大小 | 授權 | 出處 |
|---|---|---|---|---|---|
{rows}

- 這些權重都是官方預訓練版本，本專案**沒有**訓練或微調。
- 每個模型資料夾的 `SHA256SUMS.txt` 是各檔案的 sha256，可以用來檢查檔案是否完整。

## 參數檔

{extra}

## 使用方式

- 網頁（`start.bat`）預設從原本的快取載入同一份檔案：PaddleOCR 在 `%USERPROFILE%\\.paddlex\\official_models`，Hugging Face 模型在 `%USERPROFILE%\\.cache\\huggingface\\hub`。
- 要改用這個資料夾的檔案：決策模型設環境變數 `DECIDER_PATH=<這裡>\\H2O-Lightning-4B`，OCRia-1 設 `VLM_PATH=<這裡>\\OCRia-1`；
  PaddleOCR 可傳 `PaddleOCR(text_detection_model_name="PP-OCRv6_medium_det", text_detection_model_dir=..., text_recognition_model_name="PP-OCRv6_medium_rec", text_recognition_model_dir=...)`。
- 第二辨識模型（E2–E6，Phase 15）：預設 `OCR_REC2=ch_RepSVTR_rec`（PaddleX 依名稱從快取載入；`TextRecognition(model_name=..., model_dir=<這裡>\\ch_RepSVTR_rec)` 可指定這個資料夾）；設成空字串關閉。
""", encoding="utf-8")
        for m in models:
            summary.append((folder, m, info[m]))
    # 總表
    uniq = {}
    for folder, m, i in summary:
        uniq.setdefault(m, i)
    total_unique = sum(i["bytes"] for i in uniq.values())
    total_apparent = sum(i["bytes"] for _, _, i in summary)
    lines = "\n".join(f"| `{f}/` | {t} | {', '.join(ms)} | "
                      f"{', '.join(fs + (['kie_ranker.pkl'] if f == 'E4_constraint_solver' else [])) or '—'} |" for f, t, ms, fs, _ in METHODS)
    (OUT / "README.md").write_text(f"""# 各方法（E1–E6）使用的模型與參數

**重要：E1–E6 的辨識、決策、VLM 模型都是官方釋出的預訓練權重，本專案沒有重新訓練。** 例外（本專案微調、**非商業**）：Phase 20 的 LiLT 店名模型（`webapp/data/lilt_seller/`）與 Phase 32 部署的 key → value 連結器：NEW（`E4_constraint_solver/kv_neural_NEW/`，13 個資料集訓練，預設）、D4（`E4_constraint_solver/kv_neural_D4/`，XFUND 微調）。 辨識、決策、VLM 模型都是官方釋出的預訓練權重；
本專案擬合 / 訓練出來的只有：選擇性閘門的 logistic 參數與門檻（`E1b_gate.json`、`E4_gate.json`、`E5_gate.json`，用 140 頁合成基準集擬合），
以及 Phase 15 的國外欄位角色排序器（`E4_constraint_solver/kie_ranker.pkl`，梯度提升樹、不是類神經網路；用 SROIE / CORD / WildReceipt / FATURA 的訓練切分 617 份訓練）。
其餘是演算法與規則，參數寫在 `solver_params.json`（E2–E4）與 `fusion_params.json`（E6）。
E4 之後的領域知識層（Phase 12 / 15，零 VLM / 零 LLM）用到的資料在 `E4_constraint_solver/knowledge/`：財政部營業登記資料（SQLite）、街道表（JSON）與已知買受人（JSON），也不是模型。

| 資料夾 | 方法 | 模型 | 參數檔 |
|---|---|---|---|
{lines}

## 檔案是「硬連結」

- 模型檔是 NTFS 硬連結，指向和快取相同的磁碟資料，所以 output/ **不佔額外空間**（表面大小 {fmt_size(total_apparent)}，實際只有一份 {fmt_size(total_unique)}）。
- 在檔案總管裡看起來和一般檔案完全一樣；複製到別的磁碟或隨身碟時，會變成真正的檔案（那時才佔空間）。
- 刪掉 output/ 不影響網頁使用的快取；反過來，刪掉快取後這裡的檔案仍然完整。要真正釋放空間，兩邊都要刪。
- 每個方法資料夾都放了它需要的 PaddleOCR 模型（det + rec，133 MB；E2–E6 另含第二辨識模型 ch_RepSVTR_rec，25 MB），所以單獨拿走一個資料夾也是完整的。

## 重建

`python phase12_results/make_output.py <專案資料夾>`（模型已在快取時才能建立）。

## Phase 14（2026-11-28）的變更：模型相同，執行方式不同

- **模型檔沒有變**（仍是官方預訓練權重，沒有重新訓練）。
- PaddleOCR 改用 GPU 推論：`paddlepaddle-gpu 3.3.1`（CUDA 12.9）裝在另一個環境 `%LOCALAPPDATA%\\ocr-experiment\\py312gpu`（沒有 torch，
  因為與 torch 的 cuDNN DLL 衝突）；同一份 det / rec 權重，輸出與 CPU 幾乎逐字相同（師大 182 欄退步 0），每頁 1.2–4.5 s。
- E6：OCRia-1 改在另一個程序執行（`webapp/vlm_worker.py`），加上 flash-linear-attention 與靜態 KV cache 編譯；預設只做整頁轉錄
  （不逐欄裁切重讀，`E6_CROPS=none`），每頁 13–39 s。fusion_params.json 的融合規則不變。
- E5（決策模型）：GPU 模式不啟用（加了知識層之後沒有幫助）；CPU 模式（`start.bat -Cpu`）仍可用。
- 新增的是程式、不是模型：`webapp/schema.py`（核銷固定欄位）、`webapp/einvoice_qr.py`（電子發票 QR Code）。

## Phase 15（2026-11-30）的變更

- 新增第二辨識模型 `ch_RepSVTR_rec`（官方預訓練權重，沒有重新訓練；E2–E6 各放一份硬連結）：日期類欄位的框上下多留 20% 再讀一次，
  讀值當額外候選（R2 軌），由 K2 日期文法挑選（師大 182 欄 95.6% → 96.2%，退步 0）；`OCR_REC2=` 空字串關閉。
- 新增 `E4_constraint_solver/kie_ranker.pkl`：國外單據的欄位角色排序器（特徵 ＋ 規則的選擇〔stacking〕→ HistGradientBoosting；
  國外 4 資料集固定欄位 72.3% → 81.7%）。**這是本專案訓練的模型**（不是類神經網路）；重新訓練：`phase15_results/train_ranker.py`；
  `KIE_MODE=ranker`（預設）/ `hybrid` / `rules`。
- 新增 `E4_constraint_solver/knowledge/streets.json`：K9 街道表（`webapp/build_streets.py`；`webapp/update_registry.py` 會一起重建）。
- 新增的程式（不是模型）：`webapp/kie_ranker.py`、`webapp/template_memory.py`（版型記憶；記憶檔由網頁「記住此版型」累積）、
  `webapp/ring_stamp.py`（環狀章展開；`OCR_RING=0` 關閉）。

## Phase 16（2026-12-01）：這個資料夾就是部署包

整個 `output\\` 複製到另一台電腦 → `setup.bat`（一次，建立 Python 環境）→ `start.bat`。完整步驟（含 Docker、手動安裝、疑難排解）：**`部署說明.md`**。
（Phase 18 起不用執行 `setup.bat`：`runtime\\` 已經附了 Python，見最後一節。）

- `webapp\\`：網頁程式與資料的快照（`deploy\\make_bundle.py` 產生；開發機改了程式就重新執行）；`setup\\`：安裝腳本、鎖定版本的套件清單、`uv.exe`、torch CUDA wheel；
  `docker\\`：Dockerfile ＋ docker-compose（web CPU / GPU ＋ OCRia-1 worker）。
- 網頁自動判斷 GPU（`OCR_DEVICE=auto`：Paddle 看得到 GPU 才用，否則 CPU、E6 停用）；模型優先從這個資料夾的 `E*\\` 載入（`webapp\\model_paths.py`），不需要下載。
- 實測（開發機，2026-12-01；當時 NVIDIA 顯示卡沒有接上 / 不能用 → 測到的是「沒有 GPU」的路徑）：

| 項目 | 結果 |
|---|---|
| `setup.ps1`（全新的環境資料夾，`-Gpu` 強制建 CPU ＋ GPU 兩個環境） | 6 分鐘（套件大多在 uv 快取）；兩個環境驗證全部通過 |
| 從部署包啟動（新環境、自動判斷 → CPU） | 31 秒就緒；n06 一張 86 秒；結果與開發機 GPU 版相同；5 個模型都從 `output\\E*\\` 載入 |
| 網頁 | 顯示「裝置：CPU（沒有可用的 GPU）」、E6 勾選框停用並說明 |
| Docker CPU 映像檔 | 建置 6 分鐘、2.35 GB；n06 33 秒，結果相同 |
| GPU 路徑（Windows：`py312gpu` ＋ OCRia-1 worker） | 同一份程式 2026-11-30 在 GPU 上實測過（n06 4.3 秒；師大 10 張 E6 98.4%）；這次只加了自動判斷，沒有在 GPU 上重測 |
| Docker GPU 映像檔 | 已寫好、`docker compose config` 驗證通過；沒有建置 / 執行（當時沒有可用的 GPU） |

## Phase 17（2026-12-02 / 03）：E5 在 GPU 模式、全資料集驗證

- **模型檔沒有變**。E5 決策模型（`E5_decider_h2o_lightning_4b\\`）現在 GPU 模式也會用到：在另一個程序（`webapp\\decider_worker.py`）執行，網頁有 GPU 時預設勾選。
- E5 預設改成「知識層優先」（`webapp\\decider_kb.py`，`E5_MODE=kfirst`）：E4 → 知識層 → 決策模型只處理剩下的歧義。
  6 個資料集 3,137 份的成對比較：每個資料集都不比 E4K 差；測試集 WildReceipt +0.77 pp（p = 2 × 10⁻¹⁹）、FATURA +1.02 pp（p = 6 × 10⁻²⁷）。
- 新增手寫日期偵測補框（`webapp\\date_complete.py`）：師大 182 欄 96.15% → 97.80%。版型記憶的金額 / 地址改成只補空的。
- 實測（GPU 在）：

| 項目 | 結果 |
|---|---|
| 部署包 GPU 路徑 | 自動判斷 gpu:0；5 個模型都從 `output\\E*\\` 載入；n06 勾 E1–E6 102 秒、n02 勾 E1–E5 56 秒；`stop.bat` 釋放 GPU |
| 換模型（16 GB GPU） | 決策模型 → OCRia-1（載入 ＋ 編譯）90.9 秒；OCRia-1 → 決策模型 46.4 秒 |
| 師大 10 張 | E4K 97.80%、E5 97.80%、E6 98.35% |
| Docker GPU（web-gpu ＋ vlm ＋ decider） | 建置成功（11.1 GB / 7.32 GB）；n06 勾 E1–E6 254 秒（Windows 磁碟經 WSL2 讀取較慢） |

## Phase 18（2026-12-03）：立即部署、區網、模型輪流使用、OpenVINO / NPU

整個 `output\\` 複製到另一台電腦 → 雙擊 `start.bat` 就能用：`runtime\\` 已經附了 Python 與套件，不用安裝、不用網路。
`.bat` 全部是 cmd（不用 PowerShell）。完整說明：**`部署說明.md`**。

- 新增 `runtime\\py312\\`（4.5 GB：PaddleOCR CPU、OpenVINO、torch）與 `runtime\\py312gpu\\`（5.4 GB：PaddleOCR GPU，只有 NVIDIA 顯示卡需要）。
- 新增 `onnx\\`（0.15 GB）：PP-OCRv6 det / rec 與 RepSVTR 的 ONNX 版本，沒有 NVIDIA GPU 時用 OpenVINO 執行。
  **不是新模型**：同一組權重換格式（轉換方法：`phase18_results/convert_onnx.md`）。
- 網頁預設讓同網域的人連（`http://<這台電腦的 IP>:8000/demo`）；防火牆用 `allow_lan.bat`（系統管理員）開；只給本機用：`start.bat local`。
- 記憶體 ≤ 20 GB 時模型輪流使用：E1–E4（PaddleOCR）→ 放掉 → E5（決策模型）→ 放掉 → E6 → 放掉。
  E1–E4 用的是同一組 PaddleOCR 模型，所以輪流的單位是模型。
- 實測：

| 項目 | 結果 |
|---|---|
| OpenVINO CPU（沒有 NVIDIA 時的預設） | 師大 182 欄 97.80%（與 Paddle 相同）；13.8 秒 / 份（Paddle CPU 每頁 75–451 秒） |
| NPU（Intel AI Boost，`start.bat npu`） | 93.96%、22.9 秒 / 份：偵測模型在 NPU 編譯失敗，只有辨識放 NPU；FP16 改變辨識結果 → 不建議 |
| Intel 內顯（`start.bat igpu`） | 97.80%、64.6 秒 / 份（每種新的輸入尺寸都要編譯） |
| 模型輪流使用（沒有 GPU、n06 勾 E1–E5） | 峰值 10.5 GB（不輪流 11.1 GB）；工作之間 1.0 GB（不輪流 10.9 GB）；E5 在 CPU 上每個選擇題約 3 分鐘 |
| 部署包搬到別的資料夾（路徑有空白與中文）、只用 cmd 啟動 | 修正後可以（Paddle 讀不了中文路徑 → 模型自動複製到 `C:\\ProgramData\\ocr-experiment\\models`）；po_047 經由區網 IP 執行，E4 22 / 22 欄正確；從區網 IP 呼叫關閉 API 被拒絕（403）；`stop.bat` 後沒有殘留程序 |
| 16 GB 筆電情境（只帶必要項目 ＋ E5、沒有 GPU、模型輪流使用、全新的使用者資料夾） | 44 秒就緒；po_047 勾 E1–E5：E4 / E5 都是 22 / 22，41 秒（沒有需要決策模型的欄位 → 不載入；改之前先載入要 105 秒）；決策模型的程序用部署包自己的 Python，用完就關閉；下一份重新載入 PaddleOCR 約 7 秒 |
| GPU 模式從部署包啟動 | 這次沒有實測（外接 GPU 沒有接上）；Phase 17 的 PowerShell 版部署包在 GPU 上測過 |

## Phase 19（2026-12-04）：不同格式的單據，欄位都對得上（零 VLM）

- **沒有新的神經網路模型**。新增的程式與小模型：
  - `webapp\\kv_link.py`：通用 key → value 配對（多語 key 詞庫 ＋ 版面幾何 ＋ 值的型別；不需要訓練）。
  - `webapp\\seller_rank.py` ＋ `webapp\\data\\seller_ranker.pkl`：國外單據店名的行排序器（梯度提升樹；**本專案訓練**，
    重新訓練：`phase19_results/train_seller.py`）。
- 網頁：固定欄位卡片下方多了「文件上所有的 key → value」（每個 key 配到的值；找不到值的 key 標紅）。
- 實測（零 VLM 的 E4，固定欄位正確率；原本 → 現在）：

| 資料集 | 結果 |
|---|---|
| FATURA（測試，10 個沒看過的版型） | 83.6% → **97.3%**（變好 1,836、變壞 1；版型層級 95% CI +8.2 ~ +18.4 pp） |
| 增值税发票（大陸增值稅發票，38 張） | 18.1% → **97.7%**（發票號碼、買方、買方稅號、金額、稅額從幾乎 0 到 95–100%） |
| SROIE / WildReceipt / CORD | 65.4 → 69.5% / 63.5 → 67.8% / 89.2 → 90.6% |
| 師大 10 張（固定欄位 160 個值） | 137 → 137（不變：台灣單據的配對只補空的欄位） |

## Phase 32（2026-12-19）：key → value 連結器 NEW（D4 可切回）、PaddleOCR 3.8.0

- `E4_constraint_solver/kv_neural_NEW/`（預設）：NEW = ENS(M1+M2)+ser（M1：LiLT 多工；M2：GeoLayoutLM-large），用 13 個公開資料集的 OCR 段落訓練
  （PROTOCOL7、只用 val 選、test 只跑一次）；`E4_constraint_solver/kv_neural_D4/`：Phase 30R 的 D4 = ENS(C4+B2)+ser（XFUND 微調）。
  兩者都是 fp32 safetensors（各 2.65 GB，與訓練的 checkpoint 逐位元相同，sha256 在 `manifest.json`），說明見各自的 `MODEL_CARD.md`；**非商業**（訓練資料的授權）。
- 用法（`webapp/kv_neural.py`）：規則的 key → value 配對先放，模型只補規則沒用到的 key / 值；固定欄位不動。`KV_NEURAL=0` 關閉、`KV_NEURAL_MODEL=D4` 切回 D4。
  GPU 模式（網頁程序 `runtime\\py312gpu` 沒有 torch）→ 模型在另一個程序 `kv_neural_worker.py`（`runtime\\py312`）。
- 使用者的 19 份發票（E4full KV）：29.0% → D4 40.9% → NEW 44.3%；每頁約 0.2–0.3 s（GPU）。
- `runtime\\py312`、`runtime\\py312gpu` 的 paddleocr / paddlex 升到 3.8.0（傳統 OCR 的程式沒變，13 頁回歸逐字相同）。
""", encoding="utf-8")
    manifest = {f"{folder}/{m}": {k: v for k, v in i.items()} for folder, m, i in summary}
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in manifest.items():
        print(f"{k:60s} files={v['files']:4d} linked={v['linked']:4d} copied={v['copied']:3d} {fmt_size(v['bytes'])}")
    print("unique", fmt_size(total_unique), "apparent", fmt_size(total_apparent))


if __name__ == "__main__":
    main()
