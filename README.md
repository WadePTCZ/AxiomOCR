# AxiomOCR

**零 VLM 為主的台灣單據 OCR 與欄位抽取**：統一發票、收據、車票 / 乘車證明、採購單，以及國外收據與發票。
PaddleOCR 讀字之後，不靠大型視覺語言模型生成文字，而是用「多軌 OCR ＋ 限定字元集 CTC ＋ 領域約束 ＋ 發票制度與登記資料」在既有候選中**選擇**與**推導**；
決策模型（E5）與 VLM 第二讀者（E6）是可選的。

*Zero-VLM OCR and key-information extraction for Taiwan invoices, receipts and tickets: PaddleOCR + multi-track OCR + charset-constrained CTC +
constraint solving + a domain-knowledge layer; an optional 4B decision model (E5) and a VLM second reader (E6).*

- 程式碼：本倉庫（公開）
- 模型：Hugging Face 上 7 個公開模型庫（E1、E1b、E2、E3、E4、E5、E6），見下方「模型」
- 實驗紀錄：[`findings.md`](findings.md)（每個實驗的方法、數字、統計檢定）、[`research_notes.md`](research_notes.md)、[`progress.md`](progress.md)、
  [`task_plan.md`](task_plan.md)；簡報由 [`presentation/src/build_deck.py`](presentation/src/build_deck.py) 產生（Phase 1–33）

## 架構

```
影像 / PDF
  │  load_document（PDF 每頁一張；長邊 ≤ 2400 px）
  ▼
E1  整頁 OCR（PaddleOCR PP-OCRv6 det + rec）──── 字高 < 14 px → 整頁放大 2 倍再跑一次（Phase 21 ③）
  │                                               電子發票 QR Code（財政部規格）、勾選框（Phase 21 ④，純幾何）
  ▼
行重組（Phase 23）：跨列黏連的直框拆開（「電傳」→「電話：…」「傳真：…」）、字距拆開的標籤併成一行
一圖多張切分（Phase 23）：同一張照片裡好幾份同類的單據（車票、收據）→ 各自成一頁
  ▼
版面分析：格線 → 儲存格 → 欄位角色（台灣 PO / 發票模板；沒有格線的收據用 key → value 配對）
  ▼
E1b 每個欄位框只辨識一次 ＋ 選擇性閘門（logistic；最強的純 OCR 基準）
E2  4 條測試時增強軌（緊貼 ROI、紅章濾除、對比、第二辨識模型 RepSVTR）→ 投票
E3  依欄位型別限定字元集的 CTC 解碼 ＋ N-best 候選
E4  約束求解：數量 × 單價 = 金額、Σ = 小計、稅 5%、總計、統編檢核碼、日期、大寫 = 總計
    → 領域知識層 K1–K9（財政部營業登記、街道表、已知買受人、日期文法；只選擇 / 推導、不生成）
    → 通用 key → value 配對（kv_link：多語詞庫 ＋ 幾何 ＋ key 讀錯容錯）→ 核銷固定欄位（schema）
    → 「文件上所有的 key → value」清單：Phase 33 的配對系統（Phase 35 起；KV33=0 或沒有它的模型 → 連結器 NEW）
    → 國外單據：欄位角色排序器（梯度提升樹）、店名行排序器（LiLT）、地址行排序器、明細錨點
  ▼                                                                 ← E1–E4：零 VLM、零 LLM（部署包預設）
E5  決策模型 H2O-Lightning-4B：知識層之後仍有歧義的欄位，把候選列成選項取機率（只挑選、不生成）
    → key → value 清單：沒把握的配對，看圖回答「對／不對」的機率，再由第二個驗證器決定留不留（Phase 44）
E6  OCRia-1 讀整頁當第二讀者 → 與 E4 / E5 逐欄融合（唯一會生成文字的 VLM；E5 的決策模型也看圖，但只回答選項）
  ▼
頁面結果 JSON（E1–E6 同一種格式，見「輸出格式」）→ 網頁 / API / 部署包
```

| 方法 | 做法 | 合成台灣 PO 基準集（140 頁 / 3,340 欄位） | 真實單據 |
|---|---|---|---|
| E1 | 整頁 OCR | 91.20% | — |
| E1b | 每欄只讀一次 ＋ 閘門 | 92.78% | 師大 10 張（Phase 10 版）70.3% |
| E2 | 4 軌投票 | 95.03% | — |
| E3 | 限定字元集 CTC ＋ N-best | 94.34% | — |
| E4 | 約束求解 ＋ 知識層（零 VLM） | 99.31% | 師大 182 欄 97.8%（開發集）；FATURA 測試版型固定欄位 97.5%；**沒看過的台灣單據 40 張（測試集）：核銷欄位 58.2%、key → value 配對 37.9%** |
| E5 | E4 ＋ 決策模型 | 99.70%（每頁送人工 0.04 欄，α = 1%） | 6 個資料集 3,137 份都不比 E4 差；key → value 清單在 35 份沒拿來訓練的公開單據上 F1 73.4（E4 70.1，見 [Phase 44](#phase-44)） |
| E6 | E4 / E5 ＋ OCRia-1 | — | 師大 182 欄 98.4%（開發集） |

開發集 / 測試集如實標示：師大 10 張、台灣 15 張是開發集（規則看著它們設計）；FATURA 的 10 個測試版型與 Phase 21 的 Wikimedia Commons 台灣單據 40 張是測試集
（兩版凍結後只跑一次）。各階段的完整數字與限制見 `findings.md`。

**注意：開發集的數字高估新格式的單據。** Phase 21 預先登記的測試（Commons 台灣單據 40 張：電子發票證明聯、統一發票、收據、車票各 10 張）：
key → value 配對 37.9%（開發集台灣 15 張 79.2%）、核銷欄位 58.2%（開發集 79.6%）；Phase 21 版比 Phase 20 版只多 1 組配對（p = 1）。
事後分析：OCR 讀得到值 96%，錯的主要是新格式的 key → value 配對（電子發票證明聯的「賣方：統編」、沒有分隔符號的 key、一行多個 key）。
新格式的單據請先在網頁上檢查配對結果，或把錯的格式加進開發集。

**Phase 22 的計分稽核**：簡報早期的大數字來自合成資料（99.7%，欄位位置已知）與開發集（師大 97.8% 只問值有沒有出現在輸出；值對且放對欄位 85.6%），配對也只算召回。嚴格重算（值與 key 都要完全相同、多出來的配對算錯）：第一批測試集配對 33.7%、精確率 41.8%、整份全對 5%。**第二批測試集**（37 張，凍結、只跑一次）：Phase 21 版 35.3% → Phase 22 版 **41.4%**（嚴格，+23 / −0，p = 2.4e-7），精確率 45.3%、整份全對 5%。錯的配對 70% 是「值讀到了、key 沒配上」，OCR 沒讀到只有 8%。見 findings §2x。

**Phase 23（零 VLM）**：行重組修好「電」「話」被拆散、「電」與下方「傳」框在一起的問題（偵測器的機率圖在兩字之間沒有谷，調偵測參數無效）；一圖多張切分；交通票證沒有印 key 的值依內容判型。
使用者寫的 GT（24 份，開發集）：key → value 60.9% → 75.6%（+72 / −0）。**沒看過的單據（凍結、只跑一次）與 Phase 22 完全相同**：XFUND 日 / 法 / 義 / 葡 200 份 14.6%、Commons 第三批 39 份 38.9%（嚴格，都 +0 / −0）→ 開發集的增益沒有轉移。見 findings §2y。

**Phase 30R（在本機復現 Phase 30）**：依另一台電腦的 Phase 30 指南，重寫 LiLT ＋ GeoLayoutLM 關係頭（C）、GeoLayoutLM 原版（B）與集成（D），在 RTX 5060 Ti 16 GB 上重現：XFUND-zh 端到端 key → value 嚴格 F1 32.5 → 53.3%（指南 52.5%）；使用者的發票樣本 19 份，整份輸出 KV 29.0 → 41.4%（指南 41.1%；Qwen3.5-4B VLM 29.8–31.9%）。GeoLayoutLM 的移植用官方 FUNSD 權重驗證（F1 89.23，與官方相同）。拿掉 8 GB 顯卡的妥協後，GeoLayoutLM 全模型微調與多語長訓練的 LiLT 在標註段落上更好（81.2 / 83.1），但發票上沒有再進步（剩下的錯是 key 不對與 OCR 沒讀到）。這些模型用 XFUND（CC BY-NC-SA 4.0）微調，只能非商用，還沒有整合進管線。見 findings §2z。

**Phase 32（PaddleOCR 3.8.0、部署學習的 key → value 連結器、全部資料集訓練）**：PaddleOCR / PaddleX 升到 3.8.0（傳統 OCR 的輸出逐字相同）；沒用過的元件逐一評估——文件前處理（方向、攤平、行方向）在拍照單據上都讓讀得到變差、印章辨識沒有多讀到章上的字、PaddleOCR-VL-1.8 單獨讀得比 PP-OCRv6 少（兩者聯集 +5–6 點，但它是 VLM、每份 15–27 s）→ 都沒有放進預設管線。Phase 30R 的 D4 先部署進網頁（`webapp/kv_neural.py`；規則的配對先放、模型只補規則沒用到的）；接著用 13 個公開資料集（XFUND 7 語、FUNSD、CORD、WildReceipt、SROIE、FATURA、增值税发票）的 OCR 段落切 train / val / test，訓練 LiLT 多工模型 ＋ GeoLayoutLM（訓練前寫定 PROTOCOL7、test 只跑一次）：10 個 test 的 key → value 連結平均 +3.5 點（收據 / 發票大幅較好，如 CORD 29.4 → 69.2%；XFUND 表單稍差），使用者的 19 份發票 44.3% vs D4 41.3%（沒有可分辨的差別）→ 依事先寫好的規則部署，之後固定用 NEW（Hugging Face 的 E4 模型庫附 NEW 的權重；非商業）。網頁上 19 份發票的整份輸出 KV 29.0 → 44.3%。這些模型的訓練資料含非商業授權，只能非商用。見 findings §3a。

**Phase 33（標籤 → 值配對，執行時不用 VLM、不用生成式語言模型；目標 90%，沒有達到）**：目標是「任何沒看過的單據，召回與精確都 ≥ 90%」。做法：微調過的 PP-OCRv6 ＋ 另外兩種 CTC 讀法逐行投票 → 兩個遮字訓練的雙向編碼器（mmBERT-base、EuroBERT-2.1B 的 LoRA）加上版面資訊，預測哪段是標籤、哪段是值、誰配誰 → 驗證器給每一組一個可靠度 q。四輪驗收都是系統凍結之後才打開單據、只計分一次，標籤和值都要一字不差（前三輪是 2026-12-27 之前的版本，第四輪是[現在的版本](#phase-42)）：

| 驗收 | 沒看過的單據 | 新系統 F1［95% 區間］ | 召回／精確 | 首頁的 E4 F1（同一批單據） |
|---|---|---|---|---|
| 第一輪 | 照片 95 份、976 組 | 71.4 [65.8, 76.8] | 70.6／72.2 | 41.0 |
| 第二輪 | 照片 66 份、644 組 | 72.3 [65.2, 78.6] | 72.7／72.0 | 44.5 |
| 第三輪 | 網路上的掃描件 69 份、1,835 組 | 69.1 [63.0, 74.4] | 63.2／76.2 | 35.3 |
| 第四輪 | 國外的電子檔、掃描件與照片 35 份、615 組（沒有國內單據） | **69.5 [61.5, 75.9]** | 61.8／79.3 | 65.5（首頁這時已經是第三輪的系統） |

- 每一輪的單據不同，分數不能當成進步或退步；要看同一批單據上的差。答案由 AI 助理（Claude）看圖抄寫，沒有人工複核。第一輪的讀字還用了一個 VLM 當第二讀者，之後就拿掉了；訓練用的弱標籤有一部分是語言模型標的。
- 人的參考線約 82：同一批英文表單（FUNSD）的三個標註版本兩兩互比，平均 F1 82.1。
- **有把握的部分可以先用**：第四輪 q ≥ 0.8 的輸出精確 90.8%、拿得到 45.2% 的答案。漏掉的答案有一半以上是字讀對了、但模型沒有提出來。
- 網頁的「確認配對」頁（`/review`）用的就是這套；**首頁的 E4 從 Phase 35 起也用它**產生 key → value 清單（見下一段與[使用](#使用)）。權重在 E4 模型庫的 [`kv_phase33/`](https://huggingface.co/WadePTCZ/AxiomOCR-E4-constraint-solver/tree/main/kv_phase33)（只限非商業使用），執行步驟見那裡的 `MODEL_CARD.md`；程式在 `phase33_results/`（入口 `sys34.sh`、`pair34.py`），訓練腳本在 `phase33_results/run/`（路徑是開發機的，要自己改）。驗收規則見 `phase33_results/PROTOCOL8.md`～`PROTOCOL10.md`，實驗紀錄見 findings §3b。

**Phase 35（首頁的 E4 換成 Phase 33 的配對系統）**：在使用者自己的兩組單據上比較首頁原本的 E4 與新系統（19 份與 24 份，其中 9 份兩組都有，所以是 34 份不同的單據）。新系統沒有看過它們；原本的規則則是看著第二組調的，所以第二組對原本的系統有利。比法與決定規則先寫定（`phase35_results/PROTOCOL11.md`），只計分一次。比的是首頁「文件上所有的 key → value」清單，標籤和值都要對：

| 樣本 | 召回 | 精確（下限） | F1 | F1 的差［95% 區間］ |
|---|---|---|---|---|
| 發票 19 份、618 組 | 39.0 → 40.8 | 65.2 → 87.7 | 48.8 → 55.7 | +6.9 [0.1, 18.9] |
| 台灣單據 24 份、488 組 | 41.2 → 42.8 | 60.6 → 85.9 | 49.0 → 57.2 | +8.1 [1.0, 15.2] |
| 兩組平均 | | | | **+7.5 [2.6, 14.7]** |

- **進步來自錯的變少，不是抓到更多**：輸出從 1,005 組變成 613 組，精確多 22–25 點；召回的差很小，區間包含 0。逐份看，32 份變好、9 份變差、2 份一樣。
- **只換這份清單**；核銷固定欄位與品項完全不變（56 頁逐頁比對）。單據上沒有印標籤的票證欄位（依內容判型）和勾選框是新系統不做的，沿用原本的結果。
- 兩邊都還遠低於 90%。

<a id="phase-42"></a>
**Phase 42（配對系統更新，2026-12-29）**：讀字的模型不變（只有整頁轉正多一個檢查：轉了之後讀得好的字變少就不轉），換的是配對。有幫助的改動：大編碼器用同樣的資料再練 24,000 份；同一組配對多給幾種折行的接法讓驗證器選；有完整框線的表格與項次欄，由程式直接照格線配。同一批單據上，標籤和值都要一字不差：

| 單據 | 更新前 → 更新後 F1 | 差［95% 區間］ |
|---|---|---|
| 沒看過的公開單據 35 份（第四輪） | 65.5 → 69.5 | +3.9 [−0.3, +9.6] |
| 使用者的發票 19 份（首頁的清單） | 55.7 → 63.4 | +7.7 [+0.6, +11.7] |
| 使用者的台灣單據 24 份（首頁的清單） | 57.2 → 57.8 | +0.7 [−1.6, +2.7] |

- 公開單據那一列的區間包含 0，還不能說確定比較好；使用者的兩組平均 +4.2 [+0.3, +6.5]。發票的進步有一大半來自一份頁數很多的報告（不算它是 +2.6 [−0.1, +5.9]）。
- 第四輪依種類：發票收據 82.4、採購單 78.0、票證 56.1、報價單 55.7、報支單 48.0（只有 1 份）。沒有國內單據，所以這一版在沒看過的國內單據上還沒有成績。
- 推送前修了一個小錯：文字行的框比字寬（蓋到印章或格線）時，表格程式會把頭尾一個字切到隔壁格（「金額」變成「額」）。上面的分數是修正前的；修正後，第四輪 35 份裡只有 1 份的輸出改變（3 組從錯變對）。
- 速度、核銷固定欄位與 API 格式都不變。**90% 的目標仍然沒有達到。**
- 之前下載過 `kv_phase33/` 的人：先更新程式，再執行一次[下載指令](#使用)，只會重抓變動的檔案（約 227 MB）。舊的程式不能搭配新的權重；要留在舊版，下載時加 `--revision 56f884e`。

<a id="phase-44"></a>
**Phase 44（E5 的配對由決策模型確認，2026-12-30）**：E4 提出的配對裡，驗證器沒把握的（可靠度 0.03～0.97，平均每份 20～30 組）各裁一塊圖給決策模型看，標籤畫藍框、值畫紅框，只問「對不對」，只讀「對」的機率，再由第二個驗證器決定留不留。它**不生成文字、不改字、不會多出新的配對**；但它是視覺語言模型（VLM），不想用 VLM 就看 E4。決策模型用公開資料與開發單據微調過（LoRA）。

| 單據 | E4 → E5 的 F1 | 差［95% 區間］ |
|---|---|---|
| 開發用的 228 份公開單據（依單據交叉驗證） | 79.0 → 80.7 | +1.7 [+0.9, +2.5] |
| 35 份公開單據（第四輪，沒有拿來訓練） | 70.1 → 73.4 | +3.3 [+1.1, +6.1] |

- 第四輪：召回 62.3 → 64.8、精確 80.2 → 84.7；20 份變好、9 份變差。這 35 份已經計過一次分，所以不是全新的驗收；70.1 是修正上一段那個小錯之後的 E4。
- 換成更大的 9B 模型沒有比較好（開發頁和 4B 一樣），顯示記憶體卻要 11 GB 以上；有用的是微調。
- 需要 E4 的配對系統（`kv_phase33/`，見[使用](#使用)）、NVIDIA 顯示卡（4 位元，確認時最多約 5.7 GB）、E5 模型庫的 `kv_judge/`，以及 `bitsandbytes`、`peft`（`setup.bat e5` 會全部裝好）。缺任何一樣時 E5 的配對和 E4 相同；`KV33_JUDGE=0` 可以關掉。
- **8 GB、比較舊的顯示卡（GTX 10 系列，例如 1070 Ti）**：`setup.bat e5`（Ubuntu：`bash setup.sh e5`）會改裝 CUDA 12.6 版的 torch。配對與決策模型用顯示卡（一次只載入一個），讀字用 CPU，E6 不能用（要約 10.5 GB）。只在 RTX 5060 Ti 上模擬過（數字格式、少掉的加速套件、8 GB 上限都照 1070 Ti 設定，兩種問題共 129 題的答案全部相同，確認配對時最多用 4.8 GB），還沒有在真的 GTX 10 系列上跑過。
- **90% 的目標仍然沒有達到。**

<a id="phase-44b"></a>
**Phase 44（先配對、後換字，2026-12-30）**：E4、E5 最後都多一步。配對完成後，輸出用到的行再用兩個再練過的讀字模型讀一次，由梯度提升樹決定要不要換成別的讀法。只從各模型讀出來的候選裡挑，**不生成文字**；哪個標籤配哪個值不會變，只改字。只用處理器時每頁大約多 4 秒。

| 單據（標籤和值都要一字不差的 F1） | E4 | E5 |
|---|---|---|
| 開發用的 228 份公開單據（依單據交叉驗證） | 79.1 → 80.0（+0.8 [+0.3, +1.3]） | 81.0 → 81.8（+0.7 [+0.2, +1.2]） |
| 第四輪的 35 份公開單據（之前已經看過，只能參考） | 69.6 → 71.4 | 73.4 → 75.5 |
| 使用者自己的 43 份（首頁的清單；只量一次） | +0.6 [+0.2, +1.4] | +0.1 [−0.3, +0.4]（沒有差別） |

- 開發單據的起點和上一張表差 0.1～0.3，因為用現在的讀字流程重讀過。
- 需要 `kv_phase33/` 裡新增的七個檔（約 208 MB）。之前下載過的人先更新程式，再執行一次[下載指令](#使用)；沒有這些檔時自動略過這一步。
- **90% 的目標仍然沒有達到。**


## 模型

每個方法一個 Hugging Face 模型庫（公開），依需要選擇；每個模型庫的 README（模型卡）有內容、出處、授權與推論範例。
E2–E4 用同一組 PaddleOCR 模型（成本相同）；E5 / E6 建立在 E4 之上，所以也要 E4。

| 方法 | 模型庫 | 大小 | 內容 |
|---|---|---|---|
| E1 | [WadePTCZ/AxiomOCR-E1-fullpage-ocr](https://huggingface.co/WadePTCZ/AxiomOCR-E1-fullpage-ocr) | 133 MB | PP-OCRv6 det ＋ rec |
| E1b | [WadePTCZ/AxiomOCR-E1b-roi-rec-once](https://huggingface.co/WadePTCZ/AxiomOCR-E1b-roi-rec-once) | 133 MB | 同上 ＋ 選擇性閘門 |
| E2 | [WadePTCZ/AxiomOCR-E2-tta-multitrack-vote](https://huggingface.co/WadePTCZ/AxiomOCR-E2-tta-multitrack-vote) | 157 MB | 同上 ＋ 第二辨識模型 RepSVTR |
| E3 | [WadePTCZ/AxiomOCR-E3-charset-ctc-nbest](https://huggingface.co/WadePTCZ/AxiomOCR-E3-charset-ctc-nbest) | 157 MB | 同 E2（限定字元集的 CTC 解碼） |
| E4 | [WadePTCZ/AxiomOCR-E4-constraint-solver](https://huggingface.co/WadePTCZ/AxiomOCR-E4-constraint-solver) | 5.1 GB | 同 E2 ＋ 閘門、求解器參數、營業登記、排序器、LiLT 店名模型、學習的 key → value 連結器 `kv_neural_NEW/`（**零 VLM 預設**）；另有 Phase 33 的配對系統 `kv_phase33/`（0.9 GB，首頁的 key → value 清單與「確認配對」頁用；`setup.bat kv33` 或 `e5` 才會下載，沒有它時首頁用 `kv_neural_NEW/`） |
| E5 | [WadePTCZ/AxiomOCR-E5-decider-h2o-lightning-4b](https://huggingface.co/WadePTCZ/AxiomOCR-E5-decider-h2o-lightning-4b) | 9.0 GB | 同 E2 ＋ H2O-Lightning-4B 決策模型 ＋ `kv_judge/`（確認配對用的 LoRA 與第二個驗證器，只限非商業使用） |
| E6 | [WadePTCZ/AxiomOCR-E6-dual-reader-ocria1](https://huggingface.co/WadePTCZ/AxiomOCR-E6-dual-reader-ocria1) | 9.8 GB | 同 E2 ＋ OCRia-1（VLM 第二讀者）＋ 融合參數 |

## 目錄

| 路徑 | 內容 |
|---|---|
| `webapp/` | 管線與網頁（FastAPI）：`runner.py`（E1–E6 管線）、`layout.py`、`ocr_core.py`、`knowledge.py`（知識層）、`kv_link.py`、`schema.py`、`key_fuzzy.py`、`checkbox.py`、`seller_rank.py`、`fusion.py`（E6）、`decider_*.py`（E5）、`app.py`（網頁 / API）、`measure.py`（部署量測） |
| `webapp/data/` | 小的資料檔（閘門、街道表、繁簡字表、已知買受人）；權重與登記資料從 Hugging Face 的 E4 模型庫下載 |
| `deploy/` | 部署包（`make_bundle.py`、純 cmd 的 `.bat`、Docker）、Hugging Face 發佈（`make_hf_release.py`）、`部署說明.md` |
| `phase8_results/` … `phase35_results/` | 每個階段的實驗程式與驗收規則（`.py`、`.sh`、`PROTOCOL*.md`；快取、圖片與答案不進版控，因為含單據的文字） |
| `presentation/src/` | 產生完整實驗簡報的程式（python-pptx） |

## 安裝

最簡單（Windows）：雙擊或執行 **`setup.bat`**（[Phase 22] 新增）——用 uv 建 Python 3.12 環境到 `webapp\.venv`、裝 `requirements.txt` 與 torch
（有 NVIDIA 顯示卡裝 CUDA 版，否則 CPU 版）、從 Hugging Face 下載 E4 的模型與知識層資料；`setup.bat kv33` 另外裝新的配對系統（連底模約 12 GB；首頁的 key → value 清單與確認配對頁用），
`setup.bat e5` 另外下載 E5（9 GB，已包含 kv33），`setup.bat e6` 另外下載 E6，`setup.bat cpu` 不裝 CUDA 版 torch。選項可以一起用，例如 `setup.bat e5 e6`。
完成後執行 `start.bat`（首頁就是上傳辨識）。

**Ubuntu**（[Phase 44] 新增；選項和 `setup.bat` 相同）：

```bash
git clone https://github.com/WadePTCZ/AxiomOCR.git && cd AxiomOCR
bash setup.sh e5                 # E4 ＋ E5；只要 E4：bash setup.sh kv33；沒有顯示卡：bash setup.sh cpu kv33
./start.sh                       # 只有這台電腦能連；給區網的人用：HOST=0.0.0.0 ./start.sh
webapp/.venv/bin/python deploy/smoke_test.py     # 檢查：跑一張合成範例，和開發機的配對比
./stop.sh
```

- 缺系統套件時，`setup.sh` 會列出要執行的 `apt-get` 指令，裝好再執行一次。
- **GTX 10 系列（例如 1070 Ti）要用 580 版的 NVIDIA 驅動**：Linux 的 590 版起[不再支援這一代](https://www.techpowerup.com/343612/nvidia-deprecates-geforce-gtx-900-series-maxwell-and-gtx-10-series-pascal-with-linux-590-driver)。
- 網頁沒有登入機制，只在可信任的網路開放。「確認配對」頁只有伺服器本機能開；要從別台電腦開，用 SSH 轉接：`ssh -L 8000:127.0.0.1:8000 帳號@伺服器`，再開 <http://127.0.0.1:8000/review>。
- 測試到哪裡：GitHub 的乾淨 Ubuntu 24.04（4 核心、16 GB、沒有顯示卡）照上面的步驟裝一次，合成範例的 45 組配對和開發機一字不差，一頁約 2～5 分鐘（看處理器；含載入模型）；GTX 10 系列用的套件也在同一種機器上裝過。**還沒有在 Ubuntu 上用顯示卡跑過，也沒有在真的 GTX 10 系列上跑過。**

手動安裝（Windows）：

```bat
git clone https://github.com/wadePTCZ/AxiomOCR.git
cd AxiomOCR
conda create -n axiomocr python=3.12 -y && conda activate axiomocr
python -m pip install -r requirements.txt
rem torch（LiLT、E5、E6 需要）：見 requirements.txt 開頭的說明
```

模型與資料（Hugging Face 公開模型庫，不需要登入）：

```bat
rem 零 VLM（E1–E4）只需要 E4；它包含 PaddleOCR 模型、知識層資料與排序器（kv_phase33 是新的配對系統，要另外下載底模，見「使用」一節）
hf download WadePTCZ/AxiomOCR-E4-constraint-solver --exclude "kv_phase33/*" --local-dir output/E4_constraint_solver
copy output\E4_constraint_solver\knowledge\registry.sqlite webapp\data\
copy output\E4_constraint_solver\kie_ranker.pkl webapp\data\
xcopy /E /I output\E4_constraint_solver\webapp_data webapp\data

rem 可選：E5（決策模型，需要 GPU 約 9 GB；8 GB 的顯示卡會改用 4 位元）、E6（OCRia-1，需要 GPU 約 10.5 GB）
hf download WadePTCZ/AxiomOCR-E5-decider-h2o-lightning-4b --local-dir output/E5_decider_h2o_lightning_4b
python -m pip install --no-deps bitsandbytes==0.51.0 peft==0.22.0
hf download WadePTCZ/AxiomOCR-E6-dual-reader-ocria1 --local-dir output/E6_dual_reader_ocria1
```

`webapp/model_paths.py` 會先找 `output/E*/<模型名稱>/`，找不到才用 PaddleX / Hugging Face 的預設快取。
財政部營業登記資料每天更新：`python webapp/update_registry.py` 會下載最新的 BGMOPEN1 並重建 `registry.sqlite` 與 `streets.json`。

沒有 NVIDIA GPU 的電腦（例如 16 GB 的部署電腦），或顯示卡太舊（GTX 10 系列）：PaddleOCR 用 OpenVINO CPU（ONNX 模型在 E4 模型庫的 `onnx/`，會一起下載；轉換方法見 `phase18_results/convert_onnx.md`），
或直接用部署包（`deploy/make_bundle.py` 產生的 `output/`：附可攜的 Python，雙擊 `start.bat`）。詳見 [`deploy/部署說明.md`](deploy/部署說明.md)。

## 使用

網頁：`start.bat`（或 `python webapp/app.py`）→ http://127.0.0.1:8000/ （首頁是上傳辨識：上傳圖片或 PDF，勾選要看的方法 E1…E6；同網域的人可以連：`HOST=0.0.0.0`）。

Python：

```python
import sys; sys.path.insert(0, "webapp")
from runner import Pipeline, load_document, upscale_image

pipe = Pipeline()
for img in load_document("invoice.jpg"):
    res, _ = pipe.process_page(img, False, print)          # E1–E4 ＋ 知識層（零 VLM）；plan={"upto": "E1"} 只跑整頁 OCR
    if res.get("upscale"):                                 # 字太小時管線用放大的頁面；E5 / E6 要用同一張
        img = upscale_image(img, res["upscale"])
    # pipe.decide_page(img, res, print)                    # E5（需要 GPU）
    # pipe.fuse_page(img, res, True, print)                # E6（需要 GPU）
    print({s["key"]: s.get("value") for s in res["schema"]["slots"]})
```

部署電腦的速度與記憶體：`measure.bat [影像…] [--cpus N]`（部署包）或 `python webapp/measure.py`。

### 首頁的 key → value 清單（Phase 35）

電腦裡有 Phase 33 的模型時（下載方式見下一節），首頁分兩步：先顯示 E1–E4 的結果與核銷固定欄位（開發機的 CPU 模式一頁約 15 秒），再配對，完成後「文件上所有的 key → value」自動更新。有 NVIDIA 顯示卡時（實測 RTX 5060 Ti，合成範例）一頁從上傳到全部完成約 5～24 秒，看字多不多；多頁的檔案每 8 頁一批，配對平均每頁約 9 秒。沒有 NVIDIA 顯示卡時配對要幾分鐘。E5、E6 預設不勾，要用再勾。

- 每一組後面標「有把握」（可靠度 ≥ 0.8）或「請確認」。同一頁在首頁和確認頁各跑一次，可靠度會差一點，少數低可靠度的組可能一邊有、一邊沒有。
- 有 NVIDIA 顯示卡時，配對的模型在啟動網頁時就先載入，之後留在記憶體（記憶體約 5～8 GB；顯示記憶體平常約 4.5 GB，字多的頁做的時候最多 8.5 GB）；狀態列的「E4 配對」變成就緒之前也可以上傳，只是第一份要多等。勾了 E5、E6 或電腦記憶體 ≤ 20 GB 時改成輪流載入。
- 沒有這套模型、設了 `KV33=0`、或只有部署包（`output/`）時，清單照舊由連結器 NEW 產生；配對中途失敗也會退回 NEW，並在頁面上寫出原因。

### 確認配對（`/review`）

有把握的先用，其餘由人確認。一次上傳一批單據，背景用 Phase 33 的系統讀字、配對（不用 VLM、不用生成式語言模型），做完一批（最多 8 頁）就可以開始確認。配對的兩個編碼器自動選裝置：NVIDIA 顯示卡（要 5 GB 可用的顯示記憶體）→ Intel 內建顯示晶片 → CPU；讀字有 NVIDIA 顯示卡就用，沒有就用 CPU。下面的時間是沒有 NVIDIA 顯示卡、[Phase 44] 之前量的：在開發機上（18 執行緒的 CPU ＋ Intel 內建顯示晶片）一批 5 頁平均每頁 83 秒，單獨一頁約 3 分鐘；沒有設定顯示晶片時（見 `webapp/kv33.py` 開頭）配對改用 CPU，估計一頁 5 分鐘以上。配對那一步會讓可用記憶體最多少約 13 GB，建議 32 GB 的電腦，處理時不要同時跑其他大模型。

- 可靠度 ≥ 0.8 的**直接採用**（第四輪驗收：精確 90.8%、拿得到 45.2% 的答案；但 35 份裡有 12 份至少有一組直接採用的是錯的，重要的金額、日期請也看一眼）；0.3～0.8 的列在最前面等人確認；沒選上的候選收在「可能漏掉的」。
- 對的按 <kbd>Enter</kbd>、不是配對按 <kbd>X</kbd>、字錯了直接改；漏掉的在圖上點標籤再點值（「標籤：值」點一下就好，也可以拖曳只選一部分）。
- 匯出 CSV / JSON 預設只含直接採用的與人確認過的。
- 一個檔案最多 30 MB、20 頁。關掉網頁伺服器時還沒處理完的要重新上傳；做完的與確認到一半的都已經存好。
- 確認完的頁：`python -I phase33_results/confirm34.py --out <檔>.jsonl` 轉成訓練資料，並算出系統原本的輸出和確認結果差多少。要留著當測試的單據，請把那一頁的「可以拿來訓練」取消勾選：拿去訓練之後就不能再當公平的測試。
- 單據影像與結果只存在 `webapp/review_data/`（不進版控），頁面也只有伺服器那台電腦能開。

需要 E4 模型庫的 `kv_phase33/`（1.1 GB）與底模：`setup.bat kv33`（Ubuntu：`bash setup.sh kv33`）會一次裝好。手動：`hf download WadePTCZ/AxiomOCR-E4-constraint-solver --include "kv_phase33/*" --local-dir output/E4_constraint_solver`，再照裡面 `MODEL_CARD.md` 的步驟 1、2 下載底模（約 11 GB）與詞頻表。放在別的資料夾就用 `KV33_DIR` 指過去。只限非商業使用。

### 開關（環境變數）

| 變數 | 預設 | 作用 |
|---|---|---|
| `OCR_DEVICE` | `auto` | `cpu` / `gpu`；沒有 NVIDIA 時用 OpenVINO（`OCR_ACCEL`） |
| `SELLER_MODEL` | `lilt` | 國外單據店名行：`lilt`（LiLT）/ `gbdt`（梯度提升樹，不載入 torch） |
| `KEY_FUZZY` | `1` | key 本身讀錯的容錯（CTC 候選的對數概似比，τ = ln 10） |
| `CHECKBOX` | `1` | 勾選框偵測與對應 |
| `UPSCALE`、`UPSCALE_T`、`UPSCALE_K` | `1`、`14`、`2` | 字高 < T px 時整頁放大 min(K, 3200 / 長邊) 倍 |
| `E5_MODE` | `kfirst` | 決策模型排在知識層之後 |
| `KV33` | `1` | 首頁的 key → value 清單用 Phase 33 的配對系統；`0` = 用連結器 NEW（快，但錯的比較多） |
| `KV33_DEV` | `cuda` | 配對從哪一種裝置開始試：`cuda` → `xpu`（Intel 內建顯示晶片）→ `cpu`；不能用或顯示記憶體不夠就換下一個，結果相同 |
| `KV33_JUDGE` | `1` | E5 的 key → value 清單由決策模型確認沒把握的配對；`0` = 和 E4 相同 |
| `KV33_DIR`、`KV33_PY` | 自動 | 配對系統的權重資料夾、Python（要有 torch、OpenVINO、scikit-learn） |
| `REVIEW_LAN` | `0` | `1` = 區網裡的人也能開確認頁（單據是私人的，預設只有本機） |
| `LOW_MEM` | 自動（≤ 20 GB RAM） | 模型輪流使用：E1–E4 → 放掉 → E5 → 放掉 → E6 |

## 輸出格式（E1–E6 相同）

每一頁一個 JSON 物件；E1 到 E6 不是各自輸出不同的格式，而是寫進同一個欄位物件的 `values` / `canon`：

```jsonc
{
  "width": 1240, "height": 1754,
  "upscale": 2.0,                       // 可選：③ 的放大倍數（座標以放大後為準）
  "fields": [{
    "id": 0, "key": "total", "label": "總計", "type": "amount", "group": "...", "roi": [x0, y0, x1, y1],
    "values": {"E1": "...", "E1b": "...", "E2": "...", "E3": "...", "E4": "...", "E5": "...", "E6": "..."},   // 顯示值；沒跑 = null
    "canon":  {"E1": "...", "...": "..."},                                                              // 正規化值（日期 YYYY-MM-DD、金額、統編）
    "flags":  {"E4": {"fmt_ok": true, "row_ok": true, "doc_ok": true, "derived": false}, "E5": null},   // 約束檢查
    "gate":   {"E4": {"accept": true, "p": 0.99}},                                                      // 選擇性閘門
    "tracks": [{"name": "tight", "raw": "...", "score": 0.98, "nbest": [["...", 0.97]]}]                // E2 / E3 的軌與候選
  }],
  "lines": [{"box": [x0, y0, x1, y1], "text": "...", "score": 0.99}],   // 整頁 OCR 的每一行
  "cells": [],                                                           // 版面分析的格子
  "summary": {"layout_mode": "...", "timing": {"E1 整頁 OCR": 1.2}, "plan": {"upto": "E4", "methods": ["E1", "E1b", "E2", "E3", "E4"]}},
  "schema": {                                                            // 核銷固定欄位（最後一個系統的版本）
    "category": "...", "doc_type": "...",
    "slots": [{"key": "date", "label": "開立日期", "value": "...", "src": "...", "conf": 0.9, "review": false}],
    "items": [], "checks": [], "missing": [],
    "pairs": [{"key": "...", "value": "...", "slot": "date", "how": "kv33", "score": 0.96, "key_box": [x0, y0, x1, y1], "value_box": [x0, y0, x1, y1]}]
  },
  "schema_by": {"E4": {}, "E5": {}, "E6": {}},                          // 依系統分開的 schema（只跑 E1 時是 E1）
  "checkboxes": [], "einvoice_qr": {}, "vlm_markdown": "..."            // 可選
}
```

`pairs` = 文件上所有的 key → value（首頁的清單）：

- `slot`：這個標籤對應的固定欄位名稱（`date`、`total`、`seller_tax_id`…），不是固定欄位就是 `other`。
- `how`、`score`：`kv33` = Phase 33 的配對系統，`score` 是可靠度（0–1，≥ 0.8 算有把握）；`type` = 單據上沒有印標籤、依內容判型；`checkbox` = 勾選框；`null` = 有標籤、沒有找到值（`value` 與 `value_box` 是 `null`）。`KV33=0` 時是連結器 NEW 的寫法：`inline`、`right`、`below`、`column`、`left`（規則，`score` 不是機率）與 `neural`。
- `key_box`、`value_box`：和 `fields[].roi` 相同的座標（頁面放大過就以放大後為準）；標籤或值折成好幾行時是包住它們的一個框，歪的頁面是換回原圖之後的外框。

一致性檢查：`phase21_results/check_output_format.py` 透過網頁 API 送「只有 E1」「到 E1b」「E1–E6 全部」三種計畫，檢查頂層欄位、`values` / `canon` 的 7 個鍵、
有跑的系統都有值、`schema_by` 每個系統的鍵相同。

## 訓練方式

E1–E6 的辨識、決策、VLM 模型都是官方預訓練權重，本專案**沒有**微調它們（Phase 33 另外微調了一份 PP-OCRv6 辨識模型，只放在 `kv_phase33/`，E1–E6 沒有用到）。本專案訓練 / 擬合的是：

| 產物 | 方法 | 訓練資料 | 指令 |
|---|---|---|---|
| `E1b/E4/E5_gate.json`、`webapp/data/gate.json` | 選擇性閘門：StandardScaler ＋ LogisticRegression；門檻用 SGR（Clopper–Pearson，δ = 0.05） | 合成台灣 PO 基準集的偶數頁（校準集） | `python webapp/fit_gate.py <run_dir>` |
| `kie_ranker.pkl` | 國外單據的欄位角色排序器（HistGradientBoosting；弱標籤：候選值與標註相同 = 正例） | SROIE / CORD / WildReceipt / FATURA 的訓練切分 | `python phase15_results/train_ranker.py <webapp> <train_dir> <out.pkl>` |
| `seller_ranker.pkl` | 店名行排序器（梯度提升樹；三個資料集總權重相同） | SROIE / WildReceipt / FATURA 訓練版型 | `python phase19_results/train_seller.py` |
| `addr_ranker.pkl` | 地址行排序器（只補空的） | 同上 ＋ WildReceipt train、FATURA 40 個訓練版型 | `python phase20_results/train_lines.py` |
| `kv_keys.pkl` | key 分類器（字元 n-gram ＋ 邏輯迴歸；詞庫找不到 key 時的後備） | WildReceipt train、CORD train（CORD dev 保留） | `python -I phase20_results/train_keyclf.py` |
| `lilt_seller/` | LiLT ＋ XLM-RoBERTa（`nielsr/lilt-xlm-roberta-base`，MIT）店名行分類，fp16 | 與店名行排序器相同的候選行與標籤 | `python phase20_results/lilt/lilt_seller.py` |
| `kv_phase33/` | mmBERT-base 與 EuroBERT-2.1B（LoRA）加版面嵌入與四個輸出頭；驗證器（HistGradientBoosting）；PP-OCRv6 辨識模型微調（CTC ＋ 和原模型的 KL） | 公開資料集、Commons 照片、合成單據、弱標籤（清單見 `kv_phase33/MODEL_CARD.md`） | `phase33_results/run/mm.sh`、`big.sh`、`python -I phase33_results/verify34.py fit`、`recft33.py` |
| `registry.sqlite`、`streets.json` | 財政部營業登記 → 統編查詢、縣市 → 街道表 | BGMOPEN1（政府資料開放授權條款－第 1 版） | `python webapp/update_registry.py` |

資料集（不在本倉庫）：SROIE（ICDAR 2019）、CORD、WildReceipt、FATURA、增值税发票数据集，放在 `dataset/`；合成台灣 PO 基準集由 Phase 1–5 的筆記本（`OCR.ipynb`、`OCR_phase5.ipynb`）產生；筆記本含圖片輸出，不在本倉庫。
評測與成對比較：`phase19_results/slot_errors.py`（固定欄位）、`phase19_results/eval_kv.py`（key → value）、`phase20_results/eval_tw.py`、
`phase21_results/eval_tw21.py` ＋ `test_compare.py`（McNemar 精確檢定、文件層級 bootstrap）。

## 資料與授權

- 不進版控：模型權重、資料集、部署包 `output/`、使用者的私人單據（`參考資料/`）、測試集的圖與 GT、含私人單據文字的實驗快取、密鑰（見 `.gitignore`）。
- 第三方模型：PaddleOCR PP-OCRv6 / RepSVTR（Apache-2.0）、H2O-Lightning-4B（Apache-2.0）、OCRia-1（OCRia-1 License，修改版 OpenRAIL-M：
  前一年營收超過 200 萬美元的組織商用要另外授權）、LiLT base（MIT）。
- 本專案的程式與參數：倉庫擁有者保留權利（尚未選定開源授權）。
