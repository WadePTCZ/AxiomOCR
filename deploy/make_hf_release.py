"""[Phase 21b] AxiomOCR 的 Hugging Face 發佈：把部署包 output/E*/ 做成 7 個上傳資料夾（release_hf/<倉庫名>/，NTFS 硬連結、不佔空間），
每個附一份模型卡 README.md（方法、內容、來源與授權、推論範例、輸出格式、GitHub 連結）。
python -I deploy/make_hf_release.py <專案資料夾> [HF 帳號] [GitHub 倉庫網址]
- 排除：checkpoint-*、runs/、__pycache__、原本的 README.md（換成模型卡；原文收在模型卡的「部署包說明」一節）。
- E4 另外放 webapp_data/：網頁 webapp/data/ 需要、但不進 git 的檔案（排序器 .pkl、key 分類器、LiLT 店名模型；registry.sqlite 與
  kie_ranker.pkl 已在 E4 資料夾裡，模型卡寫明要複製到哪裡）。
- 輸出 phase21_results/release.json（簡報用）並印出 hf upload 指令。上傳由使用者 / 助手另外執行。"""
import json
import os
import shutil
import sys
from pathlib import Path

PROJ = Path(sys.argv[1]).resolve()
HF_USER = sys.argv[2] if len(sys.argv) > 2 else "WadePTCZ"
GH = sys.argv[3] if len(sys.argv) > 3 else "https://github.com/wadePTCZ/AxiomOCR"
OUT, STAGE = PROJ / "output", PROJ / "release_hf"
SKIP_DIR = {"__pycache__", "runs", "wandb", "kv_neural_D4",      # [Phase 32b] 連結器固定用 NEW，D4 不發佈（權重 2026-12-27 已刪除）
            ".cache", "webapp_data"}      # setup.bat 用 hf download 下載到 output/ 時留下的快取與 webapp_data（webapp_data 一律從 webapp/data 組）

PADDLE = [("PP-OCRv6_medium_det", "文字偵測", "PaddlePaddle/PP-OCRv6_medium_det", "Apache-2.0"),
          ("PP-OCRv6_medium_rec", "文字辨識（CTC）", "PaddlePaddle/PP-OCRv6_medium_rec", "Apache-2.0")]
REC2 = [("ch_RepSVTR_rec", "第二辨識模型（日期類欄位的額外候選）", "PaddlePaddle/ch_RepSVTR_rec", "Apache-2.0")]
E4_DATA = ["addr_ranker.pkl", "kv_keys.pkl", "seller_ranker.pkl", "lilt_seller", "kv_linker.pkl"]

REPOS = [
    dict(id="E1", folder="E1_fullpage_ocr", name="AxiomOCR-E1-fullpage-ocr", title="E1 整頁 OCR（純 PaddleOCR）",
         en="Full-page OCR baseline of the AxiomOCR pipeline: PaddleOCR PP-OCRv6 detection + recognition, no layout, no constraints.",
         what="整頁文字偵測 ＋ 辨識，每一行當一個文字欄位；核銷固定欄位（schema）直接從這些文字行抽。最快，也是所有方法的第一步。",
         models=PADDLE, upto="E1", lic="apache-2.0",
         result="合成台灣 PO 基準集（140 頁 / 3,340 欄位）：91.20%（以欄位框對應 E1 文字行）"),
    dict(id="E1b", folder="E1b_roi_rec_once", name="AxiomOCR-E1b-roi-rec-once", title="E1b 每個欄位只辨識一次（最強的純 OCR 基準）",
         en="Layout analysis + one recognition pass per field ROI (the strongest pure-OCR baseline), with a fitted selective gate.",
         what="版面分析（格線 → 儲存格 → 欄位角色）後，每個欄位框在原圖上只辨識一次；選擇性閘門（logistic）決定自動接受或送人工。",
         models=PADDLE, upto="E1b", lic="apache-2.0", params=["E1b_gate.json"],
         result="合成台灣 PO 基準集：92.78%（α = 1% 時每頁送人工 10.07 欄）"),
    dict(id="E2", folder="E2_tta_multitrack_vote", name="AxiomOCR-E2-tta-multitrack-vote", title="E2 多軌 OCR 投票（測試時增強）",
         en="Test-time augmentation: 4 recognition tracks per field (tight ROI, red-stamp removal, contrast, second recognizer) + voting.",
         what="每個欄位 4 條辨識軌（緊貼 ROI、紅章濾除、對比增強、第二辨識模型）→ 多數決；蓋章欄位的主要增益來源。",
         models=PADDLE + REC2, upto="E4", lic="apache-2.0",
         result="合成台灣 PO 基準集：95.03%（蓋章欄位 62.0% → 78.3%）"),
    dict(id="E3", folder="E3_charset_ctc_nbest", name="AxiomOCR-E3-charset-ctc-nbest", title="E3 限定字元集 CTC ＋ N-best",
         en="Charset-constrained CTC decoding with N-best candidates per field type (digits, dates, tax IDs, amounts).",
         what="依欄位型別限定字元集（數字、日期、統編、金額）重新解碼 CTC，保留 N-best 候選給 E4 的約束求解。",
         models=PADDLE + REC2, upto="E4", lic="apache-2.0",
         result="合成台灣 PO 基準集：94.34%（手寫 92.4% → 94.2%；蓋章 78.3% → 72.0%，所以 E4 才決定用哪個候選）"),
    dict(id="E4", folder="E4_constraint_solver", name="AxiomOCR-E4-constraint-solver", title="E4 領域約束求解 ＋ 領域知識層（零 VLM，預設）",
         en="Zero-VLM default of AxiomOCR: constraint MAP over OCR candidates (Q×P=amount, sums, 5% tax, tax-ID checksum, dates), "
            "knowledge layer (Taiwan business registry, street table, date grammar), key→value linking (rules + a learned LiLT/GeoLayoutLM linker, non-commercial), slot rankers and a LiLT seller-line ranker.",
         what="在 E2 / E3 的候選裡找同時滿足算術（數量 × 單價 = 金額、Σ = 小計、稅 5%、總計）、統編檢核碼、日期與大寫 = 總計的組合；"
              "之後的領域知識層 K1–K9 用財政部營業登記、街道表、已知買受人、日期文法在候選中選擇或推導（不生成新字）；"
              "通用 key → value 配對（kv_link，含 Phase 21 的 key 讀錯容錯與勾選框；Phase 32 起再加上學習的連結器 NEW，只補規則沒配到的 key / 值）、核銷固定欄位、國外單據的欄位角色排序器與 LiLT 店名行排序器。"
              "**這是部署包的預設（零 VLM、零 LLM）。**",
         models=PADDLE + REC2, upto="E4", lic="apache-2.0", params=["E4_gate.json", "solver_params.json", "kie_ranker.pkl", "knowledge/"],
         extra=E4_DATA,
         result="合成台灣 PO 基準集：99.31%；師大 10 張（182 欄，開發集）E4 ＋ 知識層 97.8%；FATURA 測試版型固定欄位 97.5%；**沒看過的台灣單據 40 張（Phase 21 預先登記的測試集）：核銷欄位 58.2%、key → value 配對 37.9%（開發集 79.2%）**，錯的主要是新格式的 key → value 配對（OCR 讀得到值 96%）。"
                "**Phase 22（嚴格計分：值與 key 完全相同、多出來的配對算錯）**：第二批沒看過的台灣單據 37 張（凍結、只跑一次）key → value 配對 "
                "Phase 21 版 35.3% → Phase 22 版 41.4%（p = 2.4e-7）、精確率 45.3%、整份全對 5%；沒看過的中文表單（XFUND-zh val）9.3% → 27.8%。"
                "**Phase 32（學習的 key → value 連結器 NEW，`kv_neural_NEW/`）**：沒看過的 19 份發票（Phase 30R）整份輸出的 key → value "
                "29.0% → 44.3%（關閉 vs NEW，+15.4 [+4.6, +21.4]）；10 個公開資料集 test 的連結 F1 平均比 Phase 30R 的 D4 高 3.5 [+2.7, +4.4] 點"
                "（收據 / 發票大幅較好，如 CORD 29.4 → 69.2%；XFUND 表單稍差）。"
                "合成與開發集的數字不能代表新格式 —— 新格式的單據請先檢查配對結果"),
    dict(id="E5", folder="E5_decider_h2o_lightning_4b", name="AxiomOCR-E5-decider-h2o-lightning-4b", title="E5 E4 ＋ 決策模型（H2O-Lightning-4B，只在候選中挑選）",
         en="E4 + a 4B decision model (H2O-Lightning-4B) that only chooses among existing OCR candidates via option-letter probabilities, "
            "applied after the knowledge layer (knowledge-first).",
         what="E4 → 知識層 → 只剩歧義的欄位才問決策模型：把候選列成選項，取每個選項字母的機率（不生成新字）；有證據的值不問、有把握才換。"
              "Phase 44 起也確認 key → value 清單：E4 沒把握的配對，看圖回答「對／不對」的機率（`kv_judge/`）。"
              "需要 NVIDIA GPU（約 9 GB；8 GB 的顯示卡用 4 位元）或很慢的 CPU 模式（確認配對一定要 NVIDIA GPU）。**依賴 E4**（同一套 PaddleOCR、知識層資料與配對系統）。",
         models=PADDLE + REC2 + [("H2O-Lightning-4B", "決策模型（4B，選擇題機率）", "h2oai/h2o-lightning-4b（base：Qwen/Qwen3.5-4B）", "Apache-2.0")],
         upto="E5", lic="apache-2.0", params=["E5_gate.json"], depends=["E4"],
         result="合成台灣 PO 基準集（欄位位置由模板給定）：99.70%（α = 1% 時每頁送人工 0.04 欄）；6 個資料集 3,137 份成對比較都不比 E4K 差。"
                "**真實單據的核銷欄位上沒有可量測的效果**（Phase 22：師大 10 張 ±0、第二批沒看過的台灣單據 37 張 ±0）。"
                "**key → value 清單有幫助（Phase 44，`kv_judge/`）**：35 份沒拿來訓練的公開單據 F1 70.1 → 73.4（+3.3 [+1.1, +6.1]），開發用的 228 份 79.0 → 80.7（+1.7 [+0.9, +2.5]）；召回與精確都 90% 的目標仍然沒有達到"),
    dict(id="E6", folder="E6_dual_reader_ocria1", name="AxiomOCR-E6-dual-reader-ocria1", title="E6 雙讀者融合（E4 / E5 ＋ OCRia-1）",
         en="Dual-reader fusion: E4/E5 plus OCRia-1 (a 4B document VLM) as a second reader of the whole page; fusion rules decide per field.",
         what="OCRia-1 讀整頁（Markdown），與 E4 / E5 的每個欄位比對：兩個讀者一致就接受，不一致時依融合規則（fusion_params.json）與約束決定；"
              "整頁轉錄也用來補抓漏框的欄位。需要 NVIDIA GPU（約 10.5 GB）。**依賴 E4（與 E5）**。這是唯一用到 VLM 的方法。",
         models=PADDLE + REC2 + [("OCRia-1", "第二讀者（4B 文件 VLM）", "llamaindex/OCRia-1（base：Qwen/Qwen3.5-4B）",
                                  "OCRia-1 License（修改版 OpenRAIL-M）")],
         upto="E6", lic="other", params=["fusion_params.json"], depends=["E4", "E5"],
         result="師大 10 張（182 欄，開發集）：E6 96.7%，加知識層 98.4%（OCRia-1 單獨 82.4%）。"
                "Phase 22：整頁轉錄的退化重複已修正（GitHub 的 webapp/vlm_reader.py：重複 ≥ 8 次就停、≥ 4 次只留一組；高鐵乘車證明的假欄位 357 → 9，師大 98.4% 不變）。"
                "第二批沒看過的台灣單據 37 張：核銷欄位 E6 56.8%（E4 57.1%）→ 真實的未知單據上沒有可量測的效果；每頁約 31 秒（沒有 Triton 的 Windows 用不編譯的解碼）"),
]


def link_tree(src: Path, dst: Path):
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if rel.parts[0] == "kv_phase33":                          # [Phase 34] 這裡的 runs/ 要發佈；下載的底模與詞頻表不發佈
            if not p.is_file() or rel.parts[1] == "models" or p.name == "lang33.pkl" or "__pycache__" in rel.parts:
                continue
        elif any(part in SKIP_DIR or part.startswith("checkpoint-") for part in rel.parts) or not p.is_file():
            continue
        if rel.as_posix() in ("README.md", ".gitattributes"):     # 模型卡另外產生；.gitattributes 用 Hugging Face 倉庫自己的
            continue
        q = dst / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(p, q)
        except OSError:
            shutil.copy2(p, q)


def size(d: Path) -> int:
    return sum(p.stat().st_size for p in d.rglob("*") if p.is_file())


def human(n: int) -> str:
    return f"{n / 2**30:.1f} GB" if n >= 2**30 else f"{n / 2**20:.0f} MB"


def card(r: dict, n_bytes: int, files: list, orig: str) -> str:
    repo = f"{HF_USER}/{r['name']}"
    base = [m[2].split("（")[0] for m in r["models"]]
    if r["id"] in ("E5", "E6"):
        base = [b for b in base if "/" in b]
    y = ["---", f"license: {r['lic']}"]
    blob = f"https://huggingface.co/{HF_USER}/{r['name']}/blob/main"      # Hugging Face 要求 license_link 是 https 網址
    if r["lic"] == "other":
        y += ["license_name: ocria-1-license", f"license_link: {blob}/OCRia-1/LICENSE"]
    elif r.get("params") or r.get("extra"):     # 含本專案的參數（尚未選定授權）→ 不標成整個 Apache-2.0
        y = ["---", "license: other", "license_name: axiomocr-mixed", f"license_link: {blob}/README.md"]
    y += ["language:", "  - zh", "  - en", "library_name: paddleocr", "pipeline_tag: image-to-text",
          "tags:", "  - ocr", "  - invoice", "  - receipt", "  - key-information-extraction", "  - taiwan", "  - axiomocr", "base_model:"]
    y += [f"  - {b}" for b in base] + ["---", ""]
    others = "\n".join(f"| {x['id']} | [{HF_USER}/{x['name']}](https://huggingface.co/{HF_USER}/{x['name']}) | {x['title']} |" for x in REPOS)
    mrows = "\n".join(f"| `{m[0]}/` | {m[1]} | {m[2]} | {m[3]} |" for m in r["models"])
    params = "".join(f"\n| `{p}` | 本專案的參數 / 資料 | AxiomOCR | 見「授權與出處」 |" for p in r.get("params", []))
    extra = ""
    if r.get("extra"):
        extra = ("\n### `webapp_data/`（E4 專用：網頁 `webapp/data/` 需要、但不進 git 的檔案）\n\n"
                 "| 檔案 | 內容 |\n|---|---|\n"
                 "| `addr_ranker.pkl` | 地址行排序器（Phase 20，梯度提升樹，本專案訓練） |\n"
                 "| `kv_keys.pkl` | key 分類器（Phase 20，規則詞庫找不到的 key，本專案訓練） |\n"
                 "| `seller_ranker.pkl` | 店名行排序器（Phase 19，梯度提升樹，本專案訓練；LiLT 的備援） |\n"
                 "| `lilt_seller/` | LiLT 店名行排序器（Phase 20；由 [nielsr/lilt-xlm-roberta-base](https://huggingface.co/nielsr/lilt-xlm-roberta-base)（MIT）"
                 "在 WildReceipt train ＋ FATURA 訓練版型上微調，fp16） |\n"
                 "| `kv_linker.pkl` | 學習的 key → value 連結器（Phase 22；key 文字分類 ＋ 幾何的梯度提升樹；只用在「其他」類單據：表單、報告）。"
                 "在 [XFUND-zh](https://github.com/doc-analysis/XFUND) train 上訓練 → **依 XFUND 的 CC BY-NC-SA 4.0，這個檔案只限非商業使用、以相同授權散布** |\n\n"
                 "放置：`knowledge/registry.sqlite`、`kie_ranker.pkl` 與 `webapp_data/*` 都複製到 GitHub 程式碼的 `webapp/data/`（見下方「安裝」）。\n\n"
                 "### `onnx/`（沒有可用的 GPU 版 PaddleOCR 時，在處理器上讀字用）\n\n"
                 "上面三個 PaddleOCR 模型用 paddle2onnx 2.1.0 轉成 ONNX（沒有重新訓練；Apache-2.0），給 OpenVINO 用，比 Paddle 的處理器版快約 10 倍。"
                 "留在這裡就好，網頁會自己找到。\n")
    neural = ""
    if r["id"] == "E4" and (OUT / r["folder"] / "kv_neural_NEW").is_dir():      # [Phase 32b] 學習的 key → value 連結器 NEW
        neural = ("\n### `kv_neural_NEW/`（學習的 key → value 連結器，Phase 32；預設開啟，需要 torch ＋ timm）\n\n"
                  "| 檔案 | 內容 |\n|---|---|\n"
                  "| `M1.safetensors` | LiLT（[SCUT-DLVCLab/lilt-infoxlm-base](https://huggingface.co/SCUT-DLVCLab/lilt-infoxlm-base)，MIT）＋ 角色頭 ＋ 欄位類型頭 "
                  "＋ GeoLayoutLM 的關係頭；本專案訓練，fp32 |\n"
                  "| `M2.safetensors` | GeoLayoutLM-large（[AlibabaResearch/AdvancedLiterateMachinery](https://github.com/AlibabaResearch/AdvancedLiterateMachinery)，"
                  "Apache-2.0）全模型微調；本專案訓練，fp32 |\n"
                  "| `lilt-infoxlm-base/`、`bert-base-uncased/` | 兩個模型的 tokenizer 與設定檔（上游原檔，MIT / Apache-2.0） |\n"
                  "| `manifest.json`、`MODEL_CARD.md` | 推論設定（門檻、集成方式、權重的 sha256）與模型說明 |\n\n"
                  "用法：GitHub 程式碼的 `webapp/kv_neural.py` 會在 `output/E4_constraint_solver/kv_neural_NEW/` 找到它（GeoLayoutLM 的原始碼在 "
                  "`webapp/third_party/geolayoutlm/`，Apache-2.0）。每頁的 OCR 段落 → 兩個模型的配對機率平均 → 每個值取最可能的 key（≥ 0.5）→ "
                  "**規則的配對先放，模型只補規則沒用到的 key / 值**（`how = \"neural\"`；核銷固定欄位不受影響）。`KV_NEURAL=0` 關閉。"
                  "GPU 約 3 GB、每頁約 0.3–0.8 s；沒有 GPU 時改在 CPU 上跑（比較慢）。\n\n"
                  "訓練資料：13 個公開資料集 / 語言的 OCR 段落（XFUND 7 語、FUNSD、CORD、WildReceipt、SROIE、FATURA、增值税发票；train 4,699 份；"
                  "切分與標籤轉移見 GitHub 的 `phase32_results/`，PROTOCOL7 在訓練前寫定）。使用者的私人單據**沒有**用來訓練或挑選 checkpoint（只當測試集）。\n\n"
                  "**授權：只限非商業使用。** 訓練資料含 XFUND（CC BY-NC-SA 4.0），以及只限研究 / 非商業用途的 FUNSD、SROIE、增值税发票 → "
                  "`M1.safetensors` 與 `M2.safetensors` 依 CC BY-NC-SA 4.0 散布（姓名標示、非商業、相同方式分享）；"
                  "底層模型 LiLT / InfoXLM（MIT）、GeoLayoutLM（Apache-2.0）、bert-base-uncased（Apache-2.0）的授權照舊。\n")
    if r["id"] == "E4" and (OUT / r["folder"] / "kv_phase33").is_dir():         # [Phase 34] Phase 33 的配對系統（2026-12-29 起是第四輪驗收的版本）
        neural += ("\n### `kv_phase33/`（Phase 33 的標籤 → 值配對；網頁的「確認配對」頁與首頁的 key → value 清單用的；要另外下載底模，沒有它時首頁用 `kv_neural_NEW/`）\n\n"
                   "微調過的 PP-OCRv6 辨識模型 ＋ 兩個遮字訓練的雙向編碼器（mmBERT-base、EuroBERT-2.1B 的 LoRA）＋ 驗證器；執行時不用 VLM、不用語言模型，每一組都有可靠度 q。\n\n"
                   "- **2026-12-29 更新**：換了兩個檔（約 227 MB），要搭配 GitHub 2026-12-29 之後的程式；舊程式請用 `--revision 56f884e`。\n"
                   "- **目標（召回與精確都 ≥ 90%）沒有達到**：第四輪驗收（35 份沒看過的國外單據、615 組，凍結後只計分一次）F1 69.5 [61.5, 75.9]，召回 61.8%、精確 79.3%；"
                   "同一批單據上，更新前的版本是 65.5。答案由 AI 助理（Claude）看圖抄寫，沒有人工複核。\n"
                   "- 有把握的部分可以先用：q ≥ 0.8 的輸出精確 90.8%、拿得到 45.2% 的答案。\n"
                   "- 內容、執行步驟、訓練資料與限制：[`kv_phase33/MODEL_CARD.md`](" + blob + "/kv_phase33/MODEL_CARD.md)。\n"
                   "- **授權：只限非商業使用（CC BY-NC-SA 4.0）**；底模 mmBERT-base（MIT）、EuroBERT-2.1B（Apache-2.0）請從原廠下載。\n")
    if r["id"] == "E5" and (OUT / r["folder"] / "kv_judge").is_dir():           # [Phase 44] 確認配對用的 LoRA ＋ 第二個驗證器
        neural = ("\n### `kv_judge/`（確認 key → value 配對，Phase 44；要搭配 E4 的 `kv_phase33/` 與 GitHub 2026-12-30 之後的程式）\n\n"
                  "E4 沒把握的配對（可靠度 0.03～0.97）各裁一塊圖，標籤畫藍框、值畫紅框，問 H2O-Lightning-4B（4 位元 ＋ 這裡的 LoRA）「對不對」；只讀「對」的機率，由第二個驗證器決定留不留。"
                  "**不生成文字、不改字、不會多出新的配對**；但它是視覺語言模型（VLM），不想用 VLM 就用 E4。\n\n"
                  "- 35 份沒拿來訓練的公開單據：F1 70.1 → **73.4**（+3.3 [+1.1, +6.1]），召回 62.3 → 64.8、精確 80.2 → 84.7。答案由 AI 助理（Claude）看圖抄寫，沒有人工複核。\n"
                  "- 需要 NVIDIA 顯示卡（最多約 5.7 GB）、`bitsandbytes`、`peft`。最簡單的安裝：GitHub 程式碼的 `setup.bat e5`（E4、配對系統的底模與這裡的檔案一次裝好；GTX 10 系列會自動改裝 CUDA 12.6 版的 torch）。\n"
                  "- 檔案、成績、訓練資料與限制：[`kv_judge/README.md`](" + blob + "/kv_judge/README.md)。\n"
                  "- **授權：只限非商業使用（CC BY-NC-SA 4.0）**：訓練資料含 XFUND、FUNSD、SROIE 等只限非商業或研究用途的資料集。\n")
    dep = ""
    if r.get("depends"):
        dep = ("\n> **依賴**：" + "、".join(f"[{d}](https://huggingface.co/{HF_USER}/{next(x['name'] for x in REPOS if x['id'] == d)})" for d in r["depends"])
               + "（E5 / E6 建立在 E4 的約束求解與知識層之上，請一起下載）。\n")
    plan = {"E1": '{"upto": "E1"}', "E1b": '{"upto": "E1b"}'}.get(r["upto"], "None")
    use_dec = "True" if r["upto"] in ("E5", "E6") else "False"
    dl = [f"hf download {repo} --local-dir output/{r['folder']}"]
    for d in r.get("depends", []):
        x = next(x for x in REPOS if x["id"] == d)
        dl.append(f"hf download {HF_USER}/{x['name']} --local-dir output/{x['folder']}")
    if r["id"] == "E4" or "E4" in r.get("depends", []):
        dl += ["copy output\\E4_constraint_solver\\knowledge\\registry.sqlite webapp\\data\\",
               "copy output\\E4_constraint_solver\\kie_ranker.pkl webapp\\data\\",
               "xcopy /E /I output\\E4_constraint_solver\\webapp_data webapp\\data"]
    if r["id"] == "E5":
        dl += ["rem kv_judge 還需要這兩個套件與 E4 配對系統的底模（步驟見 E4 模型庫的 kv_phase33/MODEL_CARD.md）；全部一次裝好：setup.bat e5",
               "python -m pip install --no-deps bitsandbytes==0.51.0 peft==0.22.0"]
    e6 = ""
    if r["upto"] == "E6":
        e6 = ("    if r_upk := res.get(\"upscale\"):           # 字太小時管線用放大的頁面 → E6 也用同一張\n"
              "        img = upscale_image(img, r_upk)\n"
              "    pipe.fuse_page(img, res, True, print)       # E6：OCRia-1 整頁 ＋ 融合（需要 GPU）\n")
    elif r["upto"] == "E5":
        e6 = ("    if r_upk := res.get(\"upscale\"):\n"
              "        img = upscale_image(img, r_upk)\n"
              "    pipe.decide_page(img, res, print)           # E5：知識層優先的決策模型（需要 GPU）\n")
    pyfirst = "False" if r["upto"] in ("E5", "E6") else use_dec
    lic_note = ""
    if r["id"] == "E6":
        lic_note = ("\n**OCRia-1 的使用限制（照錄上游授權 Attachment A 的重點；完整條款見 `OCRia-1/LICENSE`）**：使用、重製、修改或散布 OCRia-1 及其輸出，"
                    "須遵守 Attachment A 的用途限制；其中包括：前一年營收超過 200 萬美元的組織（或其員工 / 關係人）除個人使用或研究用途外不得使用；"
                    "不得用於與授權方競爭的服務（研究用途除外）。本倉庫重新散布 OCRia-1 的權重時一併附上原授權檔，"
                    "下載者同樣受該授權約束。OCRia-1 由 LlamaIndex, Inc. 釋出（https://huggingface.co/llamaindex/OCRia-1），本專案未修改其權重。\n")
    if r["id"] == "E5":
        lic_note = ("\nH2O-Lightning-4B 由 H2O.ai 以 Apache-2.0 釋出（https://huggingface.co/h2oai/h2o-lightning-4b），本專案未修改 `H2O-Lightning-4B/` 裡的權重；"
                    "原授權檔在 `H2O-Lightning-4B/LICENSE`。`kv_judge/`（LoRA 與第二個驗證器）是本專案訓練的：CC BY-NC-SA 4.0，只限非商業使用。\n")
    own = ("本專案自己擬合 / 訓練的參數（閘門 JSON、求解器參數、排序器 .pkl、LiLT 店名模型）由倉庫擁有者保留權利（尚未選定授權）；"
           "第三方權重依各自的授權（上表）。`.pkl` 是 scikit-learn 的 pickle：只載入你信任的檔案。")
    body = f"""# AxiomOCR — {r['title']}

{r['en']}

**AxiomOCR** 是零 VLM（E1–E5）為主的台灣單據 OCR 與欄位抽取管線：PaddleOCR → 版面分析 → 多軌 OCR → 限定字元集 CTC → 領域約束求解 → 領域知識層 →
（可選）決策模型 / VLM 第二讀者。程式碼：**{GH}**。這個模型庫是其中的 **{r['id']}**：{r['what']}
{dep}
## 七個方法（每個都是一個模型庫，依需要選擇）

| 方法 | 模型庫 | 說明 |
|---|---|---|
{others}

E1 → E1b → E2 → E3 → E4 是逐步加上去的同一條管線（E2–E4 共用同一組 PaddleOCR 模型，成本相同）；E5 / E6 建立在 E4 之上。

## 內容（{human(n_bytes)}，{len(files)} 個檔案）

| 資料夾 / 檔案 | 用途 | 出處 | 授權 |
|---|---|---|---|
{mrows}{params}
{extra}{neural}
第三方權重都是官方釋出的版本，本專案**沒有**修改{"（例外：`kv_phase33/` 裡的辨識模型與編碼器是微調過的）" if r["id"] == "E4" and "kv_phase33" in neural else "（例外：`kv_judge/` 是本專案訓練的）" if "kv_judge" in neural else ""}；每個模型資料夾裡的 `SHA256SUMS.txt` 可以檢查檔案是否完整。

## 安裝與推論

```bat
git clone {GH}.git AxiomOCR
cd AxiomOCR
{chr(10).join(dl)}
python -m pip install -r requirements.txt
```

網頁（預設 http://127.0.0.1:8000/demo，上傳圖片或 PDF，勾選要看的方法）：`python webapp/app.py`；模型會優先從 `output/E*/` 載入（`webapp/model_paths.py`）。

Python：

```python
import sys; sys.path.insert(0, "webapp")
from runner import Pipeline, load_document, upscale_image

pipe = Pipeline()
for img in load_document("invoice.jpg"):                     # 圖片或 PDF（每頁一張）
    res, _ = pipe.process_page(img, {pyfirst}, print, plan={plan})   # {"E1 整頁 OCR" if r["upto"] == "E1" else ("到 E1b" if r["upto"] == "E1b" else "E1–E4 ＋ 知識層（零 VLM）")}
{e6}    print({{f["key"]: f["values"]["{r['id']}"] for f in res["fields"]}})     # 每個欄位 {r['id']} 的值
    print(res.get("schema", {{}}).get("slots"))                 # 核銷固定欄位（日期、總計、賣方、統編…）
```

## 輸出格式（E1–E6 相同）

每一頁一個 JSON 物件：`width`、`height`、`fields[]`（每個欄位的 `values` / `canon` 都是 7 個鍵 `E1`、`E1b`、`E2`、`E3`、`E4`、`E5`、`E6`，沒跑的系統是 `null`；
`flags` 約束檢查、`gate` 選擇性閘門）、`lines[]`（整頁 OCR 的行：`box`、`text`、`score`）、`cells[]`、`summary`（`timing`、`plan`）、
`schema`（核銷固定欄位：`slots`、`items`、`checks`、`pairs`）、`schema_by`（依系統分開）；可選 `checkboxes`、`upscale`、`einvoice_qr`、`vlm_markdown`。
同一份程式用網頁 API、Python 或部署包都得到同一種 JSON；詳見 GitHub 的 README。

## 結果（摘要）

{r['result']}。數字的資料集、評分方式與限制見 GitHub 倉庫的 `findings.md` 與簡報（開發集 / 測試集如實標示）。

## 授權與出處

{own}
{lic_note}
- PaddleOCR 模型：PaddlePaddle（Apache-2.0），https://huggingface.co/PaddlePaddle
- 財政部「全國營業（稅籍）登記資料集」（E4 的 `registry.sqlite`）：政府資料開放授權條款－第 1 版

## 部署包說明（原 README）

{orig}
"""
    return "\n".join(y) + body


def main():
    STAGE.mkdir(exist_ok=True)
    info = []
    for r in REPOS:
        src, dst = OUT / r["folder"], STAGE / r["name"]
        if dst.exists():
            shutil.rmtree(dst)
        link_tree(src, dst)
        for x in r.get("extra", []):
            p = PROJ / "webapp" / "data" / x
            if p.is_dir():
                link_tree(p, dst / "webapp_data" / x)
            else:
                (dst / "webapp_data").mkdir(exist_ok=True)
                os.link(p, dst / "webapp_data" / x)
        if r["id"] == "E4":                                       # [Phase 44] OpenVINO 用的 ONNX：從原始碼安裝的電腦也要有（部署包另外放在 output/onnx）
            link_tree(PROJ / "onnx", dst / "onnx")
        orig = (src / "README.md").read_text(encoding="utf-8") if (src / "README.md").exists() else ""
        orig = orig.replace("\n# ", "\n### ").replace("\n## ", "\n#### ")
        if orig.startswith("# "):
            orig = "### " + orig[2:]
        files = [p for p in dst.rglob("*") if p.is_file()]
        n = size(dst)
        (dst / "README.md").write_text(card(r, n, files, orig), encoding="utf-8")
        info.append({"id": r["id"], "name": f"{HF_USER}/{r['name']}", "url": f"https://huggingface.co/{HF_USER}/{r['name']}",
                     "content": ", ".join(m[0] for m in r["models"]) + ("；" + ", ".join(r.get("params", [])) if r.get("params") else "")
                     + ("；webapp_data（LiLT、排序器）" if r.get("extra") else "")
                     + ("；kv_neural_NEW（key → value 連結器，非商業）" if (dst / "kv_neural_NEW").is_dir() else "")
                     + ("；kv_phase33（Phase 33 的配對系統，非商業，首頁的清單與確認頁用）" if (dst / "kv_phase33").is_dir() else "")
                     + ("；kv_judge（確認配對的 LoRA ＋ 驗證器，非商業）" if (dst / "kv_judge").is_dir() else ""),
                     "size": human(n), "bytes": n,
                     "license": {"apache-2.0": "Apache-2.0", "other": "OCRia-1 License"}[r["lic"]] + ("（＋ 本專案參數）" if r.get("params") else ""),
                     "folder": str(dst)})
        print(f"{r['name']}: {len(files) + 1} 檔、{human(n)}")
    rel = {"github": GH, "hf_user": HF_USER, "repos": info}
    (PROJ / "phase21_results" / "release.json").write_text(json.dumps(rel, ensure_ascii=False, indent=1), encoding="utf-8")
    for x in info:
        print(f'hf upload {x["name"]} "{x["folder"]}" . --private --exclude "checkpoint-*" --exclude "runs/*"')


if __name__ == "__main__":
    main()
