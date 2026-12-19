# Task Plan — 零 VLM「PaddleOCR + 決策模型」實驗改善與完成（Phase 5）

## 實驗目標（來自研究對話紀錄）
- 堅持 **零 VLM**，只用 PaddleOCR + 決策模型（H2O-Lightning-4B），要證明效果 **優於純 PaddleOCR**。
- 目標場景：廠商線上 / 手寫 PO 單、發票（台灣：紅章、表格框線、手寫數量）。
- 最終目標：準確率逼近 100%，人工介入次數逼近 0。

## 步驟
1. [x] 閱讀 Gemini 對話紀錄、OCR.ipynb、images/
2. [x] 建立 task_plan.md / findings.md / progress.md
3. [x] 驗證關鍵 bug（paddlex 3.7.2 原始碼 + 最小範例）→ F1 確認
4. [x] 設計 Phase 5（findings.md §3、notebook 的方法說明）
5. [x] 實作 `OCR_phase5.ipynb`（9 個 code cell + 2 個 markdown cell）
6. [x] 本機驗證：單元測試、冒煙測試、mock 決策模型、方案 B 模擬
7. [x] 本機實跑 140 頁 E1–E4 + 損益平衡分析 → `phase5_results/`、`phase5_out.zip`
8. [x] 結論寫入 research_notes.md
9. [x] ~~（使用者）在 Colab 用方案 B 跑 E5~~ → 改成在本機 GPU 跑完（步驟 11–15） → 把 Cell 7 輸出 / summary.json 貼回來分析
10. [ ] **（使用者）** 收集 20–30 張去識別化的真實 PO → 真實資料驗證

## Phase 5b — 本機跑 E5（2026-11-21，使用者問「可以直接在本地跑嗎？」）
本機有 RTX 5060 Ti 16GB（Blackwell sm_120，支援 bf16）、RAM 31.5GB、C: 330GB；網速：HF 約 7.3 MB/s、PyTorch 約 9.2 MB/s → 步驟 9 不必再靠 Colab。
11. [x] 在 py312 venv 裝 torch（cu128，sm_120 需要）+ transformers（需支援 qwen3_5）+ accelerate → 驗證：`torch.cuda.is_available()`、capability (12,0)、GPU matmul 正常
12. [x] 下載 h2oai/h2o-lightning-4b（8.9GB）到 HF 快取 → 驗證：model.safetensors 大小正確、模型可以載入（bf16、GPU）
13. [x] 冒煙測試：1–2 頁 decider_stage → 驗證：選項 token id 都是單一 token、mass 不會太低、沒有錯誤、每次推論時間合理
14. [x] 全部 140 頁跑 E5（從 run_full 的 E1–E4 快取複製到新目錄，不覆寫原結果）→ Cell 7 評估 + Cell 9
15. [x] 分析 E5 和 E4 的差異（McNemar、選擇題 / 驗證題準確率、mass、去偏的效果），寫入 findings / research_notes / phase5_results
15b. [x] 大樣本決策模型測試（probe_decider.py）：2,670 題（OCR 前三名含正確答案、≥2 個候選，排除料號），在同一批題目上比較決策模型和 OCR 第一名的準確率，做 McNemar 檢定；native / letter 都跑 → 補足 E5 呼叫題數太少、檢定力不夠的問題
16. [x] （使用者問「部署能不能只用 CPU」）實測決策模型在 CPU 上的單次延遲（同一批 prompt，GPU 和 CPU 各跑一次，結果要一致）→ 換算每頁成本；E1–E4 的 CPU 時間已經有了（單一行程：整頁 OCR 約 35 秒 + 多軌約 17 秒 + 求解器 5 毫秒）

## Phase 6 — 完整實驗簡報（2026-11-21，使用者要求）
需求：目標、方法、架構、每個 Cell 的取捨與理由、預期 vs 實際結果、所有數據與圖；原創模組畫完整架構圖，引用的模型找論文並畫完整架構圖（仿 Transformer Fig. 1：Input → 處理 → Output）；每頁註明非原創方法的出處；公式另外詳細解釋；頁數不限。
格式：依 CLAUDE.md 用 Python（python-pptx）產生 .pptx，架構圖用 matplotlib 畫成高解析 PNG。
17. [x] 盤點素材：research_notes / findings / OCR.ipynb（Phase 1–4 各 Cell 與輸出圖）/ Gemini 紀錄（各 Cell 取捨理由）/ OCR_phase5.ipynb / images / phase5_results / 模型卡 → 驗證：每個 Cell 都有「做了什麼、結果、下一步取捨」一列
18. [x] 文獻查證：PaddleOCR 3.0 / PP-OCRv5、DBNet、SVTR、CTC、PP-LCNet、Qwen3.5、Gated DeltaNet、Transformer、ViT、McNemar、Bootstrap、選擇性預測、位置偏誤等 → 驗證：每篇有作者 / 年份 / 出處 / 連結，並對應到使用頁
19. [x] 簡報大綱（逐頁：訊息、圖、出處）→ 寫入 findings.md
20. [x] 架構圖（matplotlib）：整體系統（原創）、引用模型（DBNet、SVTR+CTC、Qwen3.5 / H2O-Lightning、Gated DeltaNet 區塊等）→ 驗證：逐張目視檢查
21. [x] 產生 .pptx（python-pptx 腳本）→ 驗證：文字無溢出、所有結果圖都收錄
22. [x] QA：用 PowerPoint COM 匯出每頁 PNG 逐頁檢查，修正後重出（修了 15 處；validate.py 通過）
23. [x] 更新 progress / research_notes

## Phase 7 — 互動網頁（2026-11-21，使用者要求）
需求：(A) 互動式實驗報告網頁；(B) 上傳 jpg / png / pdf → 用 PaddleOCR、E1–E5、決策模型等所有方法辨識 → 右側列出欄位，滑鼠移到欄位時，左側文件上框出對應位置。
設計決策：
- (B) 必須在本機執行：PaddleOCR 與 9 GB 決策模型 → FastAPI 本機伺服器 + 前端。(A) 同時由本機伺服器提供，並發布成 Artifact 方便分享。
- 任意文件沒有模板 ROI → 新增「自動版面分析」：格線偵測切儲存格 + 表頭 / 標籤關鍵字指派角色；沒有格線時改用 det 文字行。網頁上要清楚標示這和基準集（oracle ROI）的差異。
- 選擇性閘門：啟動時用 140 頁基準集的快取擬合 logistic + SGR 門檻（α = 1%），套用到上傳文件，標出建議送人工的欄位。
24. [x] 環境：fastapi / uvicorn / PDF 轉圖 → 驗證：import 成功
25. [x] pipeline 模組：照抄 Phase 5 的 cell 程式（canon、tracks、hook、N-best、solver、decider、decider_stage、閘門）+ 自動版面分析 → 驗證：po_047 自動模式的欄位與模板 ROI 對得上；D3 紅章 PO、PDF 都能跑
26. [x] FastAPI 後端：上傳、背景工作佇列、進度、結果 JSON、頁面影像、範例檔 → 驗證：用 HTTP 實際上傳測試
27. [x] 前端辨識頁：文件 + SVG 框、方法切換、比較表、滑鼠雙向連動、欄位詳情（4 軌裁切、N-best、證據、決策模型機率、閘門） → 驗證：headless Edge 截圖（含強制 hover 參數）
28. [x] 互動報告頁（quickstart / 設計指引 → HTML）→ 驗證：截圖檢查；發布 Artifact（https://claude.ai/artifact/VZ6yxUtQDf4QGjjQ8MyA7i）
29. [x] 更新 progress / findings / research_notes；交付使用說明（webapp/README.md、start_server.bat、requirements.txt）

## Phase 8 — 真實文件失敗分析：3INVOICE.jpg（三聯式統一發票填寫範例，2026-11-22，使用者回報）
使用者回報：文字順序錯、漏框、漏字、辨識錯。這張和基準集差很多：手寫中文（買受人、品名、中文大寫）、手寫數字、統編寫在 8 個小格裡、紅色教學註解（A–K、紅框）、蓋章區、斜線作廢、勾選框。
30. [x] 重現：用 debug_layout + pipeline 跑這張，逐欄列出 E1 文字行、儲存格、指派的欄位與各方法的值 → 驗證：每個使用者指出的問題都對應到一個具體原因
31. [x] 分類失敗原因（版面分析 / det 漏框 / rec 錯 / 文字排序 / 方法本身的限制）→ 寫入 findings.md §2h
32. [x] 修正能修的部分（只改造成問題的程式），每項修正都用這張圖 + 全部範例回歸驗證 → GT 0/10 → 9/10；po_047 100%、po_131 E5 100%、Cell 11 改善、po_105 / cell5 不變
33. [x] 誠實回報修不了的部分（手寫買受人、勾選框、刪除線、po_105 被章蓋住的表頭）

## Phase 9 — 同步更新簡報（2026-11-22，使用者要求）＋回答「決策模型在 OCR 中發揮何種作用」
34. [x] 把 Phase 8 的數據存到專案內的 phase8_results/（影像、GT、修正前後的 job JSON、回歸結果、批次效應、評估腳本）→ 簡報可重新產生
35. [x] 新圖：O9 網頁 / 自動版面分析架構圖（原創，仿 Fig. 1）、S6 修正前後欄位框對照（presentation/src/phase78_figs.py）
36. [x] build_deck.py：新增第 10 節「Phase 7–8」（13 頁，每頁附講者備註與出處），總結改為第 11 節；同步更新封面、時間線、摘要、取捨總表、預期 vs 實際、結論、限制、下一步 → 96 → 109 頁
37. [x] QA：PowerPoint COM 匯出新增 / 修改的 30 頁逐頁檢查，修正 6 處（架構圖太小、規則表超出頁尾、結果表與公式太擠、Cell 5 出處、小結字小、時間線斷行）；validate.py 通過
38. [x] 回答第 2 題（決策模型的作用），附數據；更新 progress / research_notes

## Phase 10 — 使用者回報：簡體字、準確率說法、欄位被省略；用 Expenditure-Certificate-Format.pdf 測試（2026-11-23）
問題：(1) 辨識結果為什麼有簡體字 (2) 很多字錯，怎麼會有 99.9% (3) 很多發票欄位被省略 (4) 用 7 頁 PDF（師大核銷範例：二聯 / 三聯 / 電子 / 收銀機發票、收據、郵局證明單）跑一次給使用者看
39. [x] 重現：PDF 全部 7 頁跑一次，逐頁列出欄位與漏掉的內容；內嵌影像都是 150 dpi（不是解析度問題）
40. [x] 簡體字：trad.py（CTC 機率併到繁體字＋字串轉換）→ 3INVOICE / PDF 不再出現簡體字，數字欄位不受影響
41. [x] 欄位被省略：修正 13 項（findings §2i）→ PDF 9 張單據的主要欄位都有框；全部範例回歸不變差
42. [x] 99.9% 的說法：出處與意義已說明；報告網頁的標題、簡報摘要加上「合成」；3INVOICE 全文字元準確率 88.9%
43. [x] 伺服器（含決策模型）跑 PDF → job 061c62d7456b；更新 findings / progress / research_notes

## Phase 11 — 評估外部文件解析模型（OCRia-1、OCRia-nano-1、Nemotron-3.5-Parse）並把師大範例拉到 ≥ 95%（2026-11-27，使用者要求）
需求：讀三個模型的技術報告 / 連結（含 Nemotron 的 3 個 dataset）→ 評估是否適用 → 可行就下載部署、和我們的管線比較 → 借鏡架構 / 技術理念改善準確率與效率 → 參考資料/國立臺灣師範大學（10 張單據）準確率 ≥ 95%，國內外發票 / 收據 / PO 的欄位不能漏抓 → 每個結果右上角標示信心度（%）。
注意：專案原本的前提是「零 VLM」；這三個模型很可能是 VLM 類的文件解析模型 → 評估時要明講這個取捨，讓使用者決定。
44. [x] 讀資料：OCRia-1 技術報告、OCRia-nano-1 報告、兩個部落格、兩個 HF 模型卡、Nemotron-3.5-Parse 模型卡 + NIM 文件（含 dataset）→ 驗證：每個模型都有「架構、參數量、輸入輸出、語言（繁中？）、授權、硬體需求、速度、benchmark」一張表
45. [x] 評估可行性（16 GB GPU、Windows、離線、繁體中文 / 手寫 / 紅章、授權）→ 寫入 findings；決定要部署哪些
46. [x] 建立師大 10 張單據的 GT（欄位層級：國內外發票 / 收據 / PO 的欄位清單；我逐張看圖轉錄，不確定處標記）+ 評分腳本（欄位召回率 + 值準確率）→ 驗證：先用目前管線跑出基準分數
47. [x] 部署可行的模型，在 10 張單據上跑 → 與我們的管線比較（準確率、漏抓、速度、VRAM）
46b. [x] 基準（確定欄位 182）：我們 E4 69.2%；OCRia-1 77.5%；Nemotron double 54.9% / single 47.3%；我們 ∪ OCRia-1 上限 88.5%（findings §2k）
48 細項（依錯誤分類）→ 每項做完重跑 10 張 + 回歸：
  48a. [x] 直書文字：E1 偵測到的直書行（高 ≥ 1.5 寬）不歸入儲存格、rec-only 前旋轉 90°（與 PaddleOCR 整頁流程一致）
  48b. [x] 統編：候選同時有 mod 10 與只過 mod 5 的 → 優先 mod 10。「超過 8 碼取窗口」沒做（電話號碼裡碰巧有合法 8 碼窗口的機率太高）；印章「438754310」改由 E6 融合讀對（舊制）
  48c. [x] 金額「8.000」（整數部 1–3 位、小數 3 位）→ 千分位 = 8000
  48d. [x] 中文大寫 ↔ 總計：大寫讀值解析 ≠ 總計 → 改成總計的大寫寫法並標「推導」
  48e. [x] 課稅別勾選：找到「應稅 / 零稅率 / 免稅」的格，量去掉印刷字與格線後的墨水 → 輸出「應稅 ✓」
  48f. [x] 收銀機發票算術：($單價)*數量、小計、現金、收錢 − 現金 = 找零 → 用 N-best 求解
  48g. [x] 雙讀者融合（E6）：OCRia-1 逐欄位重讀 + 整頁轉錄補漏（vlm_reader.py），規則由離線模擬決定
48. [x] 借鏡架構 / 理念改進（例如：用外部模型做版面 / 手寫辨識，保留我們的約束求解與閘門；或作為額外候選來源）→ 目標 ≥ 95%；回歸（3INVOICE、po_047 / 131 / 105）不變差
49. [x] 網頁：每個欄位右上角顯示信心度（%）→ 截圖驗證
50. [x] 更新 findings / progress / research_notes；回報（含未達成項目與原因）

## Phase 12 — 使用者 4 項要求（2026-11-28）
需求：(1) 簡報補上這次實驗的完整內容（方法 / 模型、比較結果、架構圖、參數、論文出處等所有技術細節）；(2) start.bat / stop.bat 一鍵啟動 / 關閉網頁；(3) output/ 依方法名稱存放各方法用到的模型；(4) 問題：不用 VLM / LLM，只靠 PaddleOCR + 決策模型或其他方法、或調整模型內部架構，能不能 ≥ 95%？
注意：E1–E6 沒有任何類神經網路是我們訓練的（都是官方預訓練權重）；我們「擬合」的只有閘門的 logistic 參數與門檻 → output/ 要講清楚。Q4 的實驗只要是在這 10 張上看著錯誤設計的，都是開發集數字。
51. [x] start.bat / stop.bat（專案根目錄）：檢查環境、背景啟動、等伺服器回應再開瀏覽器；stop 只關我們的伺服器（PID 檔 + 埠 8000 上的 app.py）→ 驗證：start → HTTP 200 → stop → 埠與 GPU 釋放
52. [x] output/：盤點每個方法實際載入的模型與擬合參數 → 依方法分資料夾（硬連結，不佔額外空間）＋ README（用途、出處、授權、sha256）→ 驗證：sha256 與來源一致
53. [x] Q4 錯誤分析：不用 VLM 的最佳版本（E4 / E5）在 182 欄位上的錯，逐一歸因 → 哪些可用非生成式方法修 → 估上限
54. [x] Q4 實驗（只用 CTC 辨識器 / 規則 / 查表）：領域知識層 K1–K8（財政部營業登記、已知買受人、日期文法、算術…）→ 95.6%；換辨識模型 / 印章管線（難例）；回歸
55. [x] 回答 Q4，寫入 findings / research_notes
56. [x] 簡報：新增 Phase 10、11、12 章節（架構圖、參數、公式、結果圖表、出處）＋ 資料集與文獻（第 14 節）＋ 交付物；同步摘要 / 時間線 / 結論 / 文獻（151 → 162 頁）
57. [x] 簡報 QA：PowerPoint 匯出新頁逐頁檢查；validate.py（第一輪 57 頁已修；資料集實測頁 137、142、143 已檢查；162 頁 validate PASSED）
58. [x] 更新 progress / findings / research_notes；回報

## Phase 13 — 使用者追加（2026-11-28）：公開資料集與文獻評估
需求：「繼續」＋ 評估使用者收集的資料集能否用於本任務：CORD、SROIE、WildReceipt、FATURA、百度 AI Studio 增值稅發票、台灣電子發票產生器（orsonwang/invoice-generator）；
讀參考資料中三篇論文（輕量透明的發票資訊擷取管線、商業文件 KIE 系統性文獻回顧、FATURA 多版面發票擷取）與 Gemini 報告（PaddleOCR 非 LLM 單據金額辨識評估）→ 借鏡無 LLM 的輕量管線。
59. [x] 換辨識模型 / 印章專用管線：8 個剩下的錯直接裁切讀（單一模型最多 2/8、聯集 3/8；印章管線只讀到 n02 地址）
60. [x] 資料集盤點：格式、規模、標註、語言、授權 → 用途判斷（findings §2o）
61. [x] 小規模實測：E4K 管線跑各資料集的樣本（eval_datasets.py，各 8 張）→ 找出國外格式的缺口（3 個修正 → datasets_v2 重跑；修正後師大 10 張 ＋ 回歸重跑確認沒有退步）
62. [x] 讀三篇論文與 Gemini 報告 → 方法摘要、可借鏡處、與本專案的對照；查證財政部 QR Code 規格
63. [x] 簡報第 14 節（資料集與文獻）、findings / research_notes / progress；回報

## Phase 14 — 使用者 3 項要求（2026-11-28）：E6 加速、核銷固定欄位、自主實驗
需求：(1) E6 加速：維持或提升目前精準度（E6 ＋ 知識層 98.4%，師大 10 張 182 欄），每頁處理時間 30–45 秒；
(2) 以公司報銷 / 審核角度列出發票、收據、PO 單的固定欄位（日期、金額、統一編號…），模型只輸出這些欄位，格式如「統一編號: …」「金額: 1000元」；
(3) 自行查文獻 / 開源專案，找到能提升精確度或效率的方法就直接實驗，不必等同意。
追加（使用者，同日）：**零 VLM / LLM 的管線仍是主目標**，VLM 只當對照與備用；多查文獻與開源專案、廣做實驗，
讓國內 / 國外的發票、收據、PO 單都能準確辨識、不漏抓。
成功標準：零 VLM（E4K）準確度再提升且國外資料集不漏抓；E6 每頁 ≤ 45 s（目標 30 s）且 ≥ 98.4%；回歸不退步；固定欄位有真值評測（國內 ＋ 國外）。
64. [x] 量測瓶頸：PaddleOCR 是 CPU 版且關閉 oneDNN（n01：E1 46.6 s、版面 21.1 s、TTA 23.2 s）；E6 平均 105 s / 頁
       （transformers 缺 flash-linear-attention → Gated DeltaNet 走參考實作；決策模型與 OCRia-1 輪流載入；整頁 4.1 MP、最多 4096 token）
65. [x] PaddleOCR 加速：oneDNN 失敗（paddle 3.3.1 報錯）；GPU（paddlepaddle-gpu 3.3.1 cu129，另一個沒有 torch 的環境）→ 每頁 1.2–4.5 s、182 欄退步 0
66. [x] E6 加速：FLA ＋ triton-windows、靜態 KV cache 編譯、VLM 另一程序常駐、只讀整頁（離線模擬：裁切重讀貢獻 0）→ 每頁 12.9–38.7 s、98.4%
67. [x] 固定欄位清單（統一發票使用辦法第 9 條、專用章、核銷 / 三方比對實務）：統一發票、收據、採購單、國外發票 / 收據
68. [x] webapp/schema.py（挑選 ＋ 檢查，不生成）＋ 網頁「核銷固定欄位」卡片（✓ / ✗、待確認、複製文字）
69. [x] 評測：師大 160 值 E4 84.4% / E6 86.9%；SROIE 72.0%（soft 92.9%）、CORD 68.6%、WildReceipt 53.0%、FATURA 68.3%
70. [x] 零 VLM 改進：電子發票 QR（規格 1.9，合成測試正確）、國外日期 / 標籤 / 地址 / 店名規則、偵測參數掃描（預設最好）
71. [x] 同步網頁 / README / output README / 簡報（第 16 節，173 頁，validate PASSED）；findings §2p / research_notes / progress；重新啟動伺服器（GPU 模式）

## Phase 15 — 使用者要求（2026-11-30）：依簡報「下一步」做實驗 ＋ 新文獻（參考資料/20261130，13 篇）
需求：(1) 依簡報「下一步」（第 163 頁的表；使用者說 164 頁）進行實驗；(2) 讀完 參考資料/20261130 的所有文獻，判斷哪些模型 / 方法適用，並加以運用。
「下一步」8 項的可行性：1、5 需要另一批師大單據（使用者提供）→ 本次不能做；8 的 two-way 讀法需要 Linux ＋ vLLM → 不做；其餘可做。
成功標準：每個實驗都有前後對照（師大 182 欄 / 160 固定欄位值、國外 4 資料集固定欄位），零 VLM 不退步；文獻逐篇有摘要與適用性判斷。
72. [x] 讀 13 篇文獻（抽文字 → 摘要、方法、資料、結果、程式 / 權重 / 授權）→ findings；適用性表（適用 / 部分 / 不適用 ＋ 理由）
73. [x] 下一步 #6：國外稅率 / 稅號規則進知識層（含稅價：tax = total × r / (1 + r)；馬來西亞 GST / SST、印尼 PPN / PB1、歐盟 VAT、美國 EIN…）
74. [x] 下一步 #7：國外欄位角色 —— 用 SROIE / CORD / WildReceipt / FATURA 的「訓練集」標註訓練非生成式 KIE（候選排序器），評測集不重疊；與規則比較
75. [x] 文獻方法的實驗（依 72 的判斷）：例如模板分群 ＋ 模板記憶（Unsupervised Document and Template Clustering）、手寫數字分類（Domain Adaptation…HTR）、
       收據規則模型（Joint Multi-Modal Transformer and Rule-Based Model）、辨識器（SVTRv2 / PARSeq）…
76. [x] 下一步 #2：手寫日期 / 金額 —— 第二辨識模型（RepSVTR）＋ 日期文法選擇救回 n01 手寫日期；#3：店章查「已知賣方」清單（供應商主檔）、
       環狀章極座標展開（ring_stamp.py；合成 60 個章：地址 0% → 78%）＋ K9 街道表（n06 地址讀對）
77. [x] 下一步 #4：營業登記資料更新腳本與過期檢查；改名 / 歇業的處理
78. [x] 回歸（師大 10 張、po / 3INVOICE、國外 4 資料集）；同步網頁 / README / 簡報 / findings / research_notes / progress；回報
79. [x] 使用者要求「更新簡報」（2026-12-01）：全份簡報一致性檢查 —— 抽出每頁文字，找出仍是 Phase 14 以前「現況」的數字 / 交付物 / 符號
       （一頁摘要、時間線、交付物、結論、限制、符號表…），更新成 Phase 15 的最新結果；重建 → validate → 匯出改過的頁目視檢查

## Phase 16 — 使用者要求（2026-12-01）：在另一台電腦快速部署 ＋ 文獻應用狀態
需求：(1) 所有模型放進 output/，output/ 也要有 start.bat / stop.bat，能直接啟動網頁；(2) 詳細部署步驟（環境建置、Docker…）；
(3) 網頁自動判斷有沒有 GPU；(4) 回答：13 篇文獻判斷「適用」的，具體有沒有做實驗、有沒有實裝？簡報補上。
解讀：output/ 做成「可攜部署包」——模型（已有，硬連結）＋ 網頁程式與資料的快照 ＋ 啟動 / 關閉 / 安裝腳本 ＋ 部署說明 ＋ Docker 檔；
複製整個 output/ 到另一台電腦 → 執行一次 setup → start.bat。程式快照由 make_output.py 產生（避免與 webapp/ 不同步）。
成功標準：在本機從 output/ 啟動（不靠原本的模型快取路徑）能辨識 n06；GPU / CPU 兩種模式都能自動選到並正常運作；Docker 檔能建置（若本機沒有 Docker 就標明未實測）。
80. [x] 盤點：網頁執行時需要的程式、資料、模型、Python 套件（兩個環境的實際版本）、系統需求；專案資料夾大小；本機有沒有 Docker
81. [x] 模型路徑：網頁優先從部署包（output/E*/）載入模型（PaddleOCR det / rec、RepSVTR、決策模型、OCRia-1），環境變數可覆寫；沒有才用快取 / 下載
82. [x] GPU 自動判斷：程式內 OCR_DEVICE=auto（Paddle 有 CUDA 且看得到 GPU → gpu:0，否則 cpu）；網頁顯示裝置、沒有 GPU 時 E6 / E5 預設關閉並說明；啟動腳本自動選環境
83. [x] 部署包：deploy/make_bundle.py 產生 output/webapp（程式 ＋ 資料快照）、start.bat / stop.bat、setup.bat / setup/、requirements（鎖定版本）、Docker 檔、部署說明.md
84. [x] setup：uv 建 Python 3.12 環境（有 NVIDIA GPU → paddlepaddle-gpu ＋ torch CUDA；沒有 → CPU 版），裝完自動驗證（import、模型檔、GPU）
85. [x] Docker：web（CPU / GPU）＋ vlm worker（GPU）＋ docker-compose；CPU 版建置並實測；GPU 版未建置（當時沒有可用的 GPU）→ 標明
86. [x] 實測：本機從 output/ 啟動（自動判斷 → CPU，因為當天 NVIDIA 顯示卡不在）→ 上傳 n06；關閉 → 資源釋放；GPU 路徑未重測（標明）
87. [x] 文獻應用狀態表（判斷 → 實驗 → 實裝 / 檔案 / 結果）→ 簡報加一頁、更新 README / findings / progress；回報
88. [x] 使用者追加（2026-12-01，Phase 16 進行中）：網頁可以自由開關方法 / 模組，不必等 E1–E6 全部跑完 → 執行計畫（make_plan）、
       E1-only / E1b 單軌、模組開關、部分結果先顯示（E6 先給零 VLM 結果）；並回答「決策模型能用哪個模型、哪些模式能用」

## Phase 17 — 使用者要求（2026-12-02）：E5 決策模型、全資料集驗證、demolab skill、簡報 p.174 下一步
需求：(1) 網頁的 E5 選項保持開啟；(2) 用 dataset\ 的所有資料集嚴謹比較（使用者預期 E5 ≥ E4）；(3) E5 有沒有包含 E1–E4 的方法（知識層、約束求解…）？
沒有的話全部結合 ＋ 決策模型會不會更好；(4) 安裝 demolab skill（github.com/google-gemini/demolab）並研究有沒有其他有助效能的文獻 / 方法；
(5) 執行簡報 p.174「下一步」的實驗；完成後自動更新簡報。
成功標準：每個資料集都有 E4K vs E5K（現行）vs 新的結合方式 的成對比較（McNemar ＋ 文件層級 bootstrap CI）；結論照實寫（E5 沒有比較好也要寫）；
能做的下一步都有前後對照；不能做的寫明原因。
89. [x] 盤點：GPU 狀態（決定規模）、dataset\ 每個資料集的切分 / 張數 / GT、E5 在管線中的位置（決策 → 知識層的順序）、demolab repo 內容
       → GPU 在（RTX 5060 Ti 16 GB、RAM 31.5 GB）；評測集：SROIE task2train 去重後扣掉排序器訓練用的 → 約 466 張（測試集沒有 KIE 標註）、
         CORD test 100（7 張圖在 CORD-1k-002）、WildReceipt test 472、FATURA 10 個未見版型 × 200 = 2000、增值税发票 38、師大 10
90. [x] E5 在 GPU 模式也能用：決策模型放到 torch 程序（decider_worker.py ＋ decider_client.py，port 8002，與 vlm_worker 同模式），
       網頁有 GPU 時預設勾選 E5；E5 ＋ E6 同時勾 → 16 GB 放不下兩個模型 → 每份文件先跑完所有頁的 E5、再換 OCRia-1（量換模型時間、網頁提示）
       → 驗證：GPU 模式（py312gpu）跑 n05 / 一張收據，E5 有值、E4 不變；health 顯示決策模型狀態
91. [x] E5 結合方式：現行（E4 → 決策 → 知識層）vs 知識層先（E4 → 知識層 → 決策只處理剩下的歧義、不推翻有獨立證據的值）
       → decider_kb.py（E5_MODE=kfirst 預設）。v1 只看師大定案；看過 SROIE 後只改一處（數字串守門）→ v2 凍結（hash 9056274A0F2B）；
         開發集 = 師大 / VAT / CORD / SROIE，測試集 = WildReceipt / FATURA（v2 凍結後才第一次評分）
92. [x] 全資料集實驗：E4K / E5K / E5K-new，成對檢定；與以前的數字對照（run_all.py → runs/、apply_e5p.py、eval_all.py → eval_final.json）
93. [x] demolab skill：下載到新的空資料夾 → 逐檔檢查內容 → 安裝；研究相關文獻 / 方法（3 個子代理 → findings §2s）
94. [x] 簡報 p.174 下一步：#2 手寫日期補框 [x 實裝]、#3 店章名稱 [x 不實裝]、#4 真實收據版型記憶 [x 修正 FILL_ONLY；FATURA 93.0%]、
       #5 排序器重訓 [x 交叉配適；不實裝]、#6 校準 [x]、#9 部署包 GPU 重測 ＋ Docker GPU [x]；#1 / #7 沒有資料、#8 two-way 需要 Linux
95. [x] 同步網頁 / 部署包 / README / findings / research_notes / progress；簡報更新（build_phase17.py；validate、逐頁檢查）；回報
       → 簡報 203 頁（第 18 節 16 頁、總結改第 19 節、預期 vs 實際分兩頁）、validate PASSED、新頁逐頁匯出檢查；師大 E6 98.35%；換模型 90.9 / 46.4 秒


## 決策 / 假設
- 欄位 ROI 來自版面模板（oracle）→ 單獨量測辨識準確率。
- 合成基準集 = 受控量測；真實 PO 是下一步。
- 決策模型只用在「同一列有推導值」和「格式欄位有接近的第二名」；違反約束的列交給人工。

## Phase 18 — 使用者要求（2026-12-03）：部署包 v2（cmd、區網、輪流載入、NPU）
需求：(1) output\ 更新成能在其他電腦「立即」部署；(2) 部署包的 .bat 不用 PowerShell，改純 cmd；(3) 網頁可以讓同一個區網的人連；
(4) 可以的話 E1、E2、E3… 每做完一個就不要佔記憶體、輪流使用；(5) 可以的話支援 NPU 加速（部署電腦只有 16 GB RAM）。
盤點：開發機 Core Ultra 5 125H，有 Intel AI Boost NPU（可實測）、Intel Arc 內顯、RTX 5060 Ti；py312 4.2 GB、py312gpu 5.1 GB。
解讀：
- 「立即部署」= 不用連網安裝：把可攜的 Python 3.12（python-build-standalone，可搬移）＋ 兩個環境的套件放進 output\runtime\（硬連結，開發機不多佔空間）。
- E1–E4 用同一個 PaddleOCR 模型（det ＋ rec，約 0.3 GB）；大的是 E5 決策模型（8.7 GB）與 E6 OCRia-1（10 GB）→ 「輪流」做在模型層級：
  一份文件先跑完所有頁的 E1–E4 → 放掉 PaddleOCR → 載入決策模型跑 E5 → 放掉 → OCRia-1 跑 E6 → 放掉；16 GB RAM 的電腦自動開啟（LOW_MEM=auto）。
- NPU：PaddleOCR 的 npu 是華為昇騰，不是 Intel / AMD / 高通 → 用 OpenVINO 跑 det / rec（Paddle 模型 → ONNX / OpenVINO IR；NPU 要固定輸入尺寸），
  決策模型 / OCRia-1 的架構（線性注意力）NPU 不支援 → 只加速 E1–E4。
成功標準：output\ 複製到別的資料夾、不靠 %LOCALAPPDATA% 的環境也能 start.bat 啟動；.bat 裡沒有 powershell；區網其他電腦連得到
（本機用區網 IP 測）；LOW_MEM 時 CPU 模式 E1–E5 的峰值記憶體量測；NPU 與 CPU 的師大 182 欄準確率差異與速度都有數字。
96. [x] 盤點：部署包現有 .bat / ps1 的功能、app 的 HOST / 上傳 / 工作保存、PaddleX 預測器結構（換 OpenVINO 的切入點）、CPU 模式各模型的記憶體
97. [x] NPU：安裝 openvino → 轉換 PP-OCRv6 det / rec → NPU / 內顯 / CPU 跑得動嗎 → 接進 PaddleEngine（OCR_ACCEL=auto/npu/igpu/paddle）→ 師大 182 欄比對、速度
    → OpenVINO CPU 97.80% / 13.8 s（預設）；內顯 97.80% / 64.6 s；NPU 93.96% / 22.9 s（det 編譯不了，只有 rec 上 NPU）→ NPU / 內顯是選項（start.bat npu / igpu）
98. [x] 輪流載入：工作分階段（E1–E4 全部頁 → E5 → E6）、LOW_MEM 放掉 PaddleOCR / 決策模型、決策模型在 CPU 模式也用 worker；量峰值記憶體
    → GPU 可見時峰值 3.73 GB；CPU：輪流 10.50 GB / 不輪流 11.05 GB，工作之間 0.97 / 10.9 GB；決策模型等第一題才載入
99. [x] 區網：網頁綁 0.0.0.0（worker 仍只聽本機）、health 回傳區網網址、網頁顯示、關閉 API 只接受本機、舊工作自動清掉、排隊順位
100. [x] 可攜執行環境 output\runtime\（py312、py312gpu）＋ 純 cmd 的 start / stop / setup / allow_lan.bat；部署包排除 ps1
101. [x] 實測：複製到別的資料夾從零啟動（GPU / CPU / NPU）、區網 IP 連線、stop 釋放；部署說明、README、findings、progress；回報
    → T1–T4（findings §2t）：中文路徑、區網、403、16 GB 最小部署包、全新 LOCALAPPDATA、npu 都通過；GPU 模式沒測（外接 GPU 沒接）
102. [x] CPU 模式的錯誤（模擬沒有 NVIDIA 時發現）：
    (a) FLA 的 Triton kernel 沒有 CUDA 就報錯 → Decider 沒有 CUDA 時 sys.modules["fla"] = None；
    (b) import paddle 把 OMP_NUM_THREADS 設成 1，決策模型 worker 繼承 → torch 1 個核心（一題 > 7 分鐘）→ Decider 沒有 CUDA 時 set_num_threads(實體核心數)；
    (c) worker 正在算時 unload 的 /shutdown 逾時 → 原本放著不管（孤兒程序佔 9 GB）→ 強制結束程序樹
103. [x] 部署包實測時發現並修正：中文路徑（Paddle 讀不了 → 複製到 %ProgramData%）、worker 用到 %LOCALAPPDATA% 的舊環境（VLM_PYTHON）、
    npu / igpu 裝置不存在（退回 OpenVINO CPU）、.bat 只有 LF（改 CRLF）、決策模型在網頁程序內慢一倍（DECIDER_MODE=worker）、
    沒有題目也載入決策模型（_LazyDecider）、npu 時 stop 太早回報（等程序結束）、OpenVINO 遙測（OPTOUT）

## Phase 19 — 使用者要求（2026-12-04）：不同格式的單據欄位都對得上（每個 key 有 value）、少漏框 / 漏辨識、精確度；零 VLM
需求：(1) 閱讀 參考資料\20261204 全部（Google 搜尋紀錄、LayoutXLM、LiLT、Qianfan-OCR 三篇論文）；
(2) 簡報的下一步（#1–#9）之外的新目標：國內 / 國外完全不同格式的發票、收據、PO 單，每個 key 都要對到正確的 value；
(3) 減少漏框 / 漏辨識；(4) 精確度提升；(5) 以完全不用 VLM 為目標。
解讀：
- 「每個 key 有對應的 value」分兩層：
  (a) 固定欄位（核銷 schema / 國外 KIE：總計、日期、單號、店名…）放對欄位 → 指標 slots。
      Phase 17 E4K：SROIE 65.4%、WildReceipt 63.0%、CORD 89.2%、FATURA 83.6%。主要錯誤是「讀到了但放錯欄位」（values 約 90%）。
  (b) 一般的「標籤 → 值」配對：文件上印的任何 key（「交貨日期：」「Invoice No.」「TOTAL」）→ 它的值 → 新指標：KV 配對正確率。
      WildReceipt 有 key / value 類別可以評；XFUND / FUNSD（有 RE 連結）本機沒有。
- 漏框 = 偵測召回率（GT 框被 IoU ≥ 0.5 的偵測框蓋到的比例）；漏辨識 = 對到的框文字錯（字元錯誤率）。WildReceipt / CORD / SROIE 有框。
- 零 VLM：E5（4B 決策模型）、E6（OCRia-1）都不用。只看文字 ＋ 座標的小型編碼器（LiLT）、梯度提升、圖模型都算零 VLM（註明授權、CPU 速度）。
成功標準：每個方法都做成對比較（McNemar），沿用 Phase 17 的切分（開發：SROIE / CORD / 師大；測試：WildReceipt / FATURA，規則定案後才評一次）；
新指標（KV 配對、偵測召回、字元錯誤率）都有基準與改進後的數字；有效的方法實裝進網頁並通過回歸測試。
104. [x] 閱讀 4 份文件：Google 紀錄自己讀；3 篇論文用子代理平行讀（方法、數據、授權、能不能零 VLM / CPU 用）→ findings §2u、research_notes
105. [x] 盤點：各資料集的標註格式（框、類別、key / value）、現有快取（phase17_results/runs、phase15 foreign_train）、GPU 狀態（torch / Paddle 實測）
106. [x] 基準：(a) slots ＋ 錯誤拆解（slot_errors.py）✓；(c) 漏框 / 辨識（det_recall.py）✓；(b) KV 配對（eval_kv.py）✓
107. [x] M1 改成：key → value 配對直接補 / 換固定欄位（schema._apply_kv，KV_MODE=conf；台灣單據只補空的、不補金額）
    → FATURA（測試）83.6 → 89.9%（+851 / −1）；增值税发票 18 → 98%；WildReceipt +3.2；SROIE +0.5；CORD +1.5；師大不變
108. [x] 沒有 key 的欄位：店名行排序器（seller_rank.py）：SROIE 41 → 56%、WildReceipt 63 → 72%、FATURA（測試）44 → 98.6%
    → 合計（KV ＋ 店名）：FATURA 83.6 → 97.3%、增值税发票 18.1 → 97.7%、SROIE 65.4 → 69.5%、WildReceipt 63.5 → 67.8%、CORD 89.2 → 90.6%、師大不變
    （簡報 #4 欄位聯合指派、#5 用更多訓練切分重訓排序器、地址行排序器：留給下一步）
109. [x] M4：通用 key → value 配對器 kv_link.py（規則 ＋ 幾何，沒有訓練）：OCR 模式 增值税发票 95.4%、WildReceipt 81.8%、CORD 76.5%；
    保留驗證 WildReceipt train 78.4%、CORD dev 75.9%；網頁固定欄位卡片下面列出「文件上所有的 key → value」（沒找到值的標紅）
110. [x] M5：減少漏框：低門檻 / 放大 2 倍的第二次偵測只補新框 ＋ 辨識信心過濾 → WildReceipt 漏框 2.40 → 2.10%（補回 12、假框 6）、
    增值税发票 0 補回 / 98 假框 → 偵測不是瓶頸，不啟用
111. [ ] M6 LiLT：這一階段沒有做（規則 ＋ 幾何 ＋ 小型梯度提升已大幅改善；LiLT 要標註資料與 GPU 微調，授權要用 LiLT ＋ XLM-R）→ 下一步
112. [x] 實裝有效的方法（kv_link、店名排序器、時間、算術補小數點）→ 回歸（師大固定欄位 137 / 160 不變）→ 部署包 → 文件 → 回報
    （簡報沒有更新：這次的需求沒有提到；回報時詢問）
### Phase 19 之後的下一步（零 VLM）
- 地址行排序器（同店名的做法 ＋ 連續區塊合併）：SROIE 48%、WildReceipt 23% 是現在最弱的欄位
- 更多訓練資料：WildReceipt train 1,267 張、FATURA 40 個訓練版型跑 E1 OCR → 重訓店名 / 地址排序器
- key 詞庫的長尾：字元 n-gram 的 key 分類器（WildReceipt / CORD 訓練切分），接在規則詞庫後面
- LiLT ＋ XLM-R（MIT，只用文字 ＋ 框）微調成行 / 欄位分類器，與梯度提升樹比較（要 GPU）
- 台灣單據的「沒看過的格式」：需要另一批師大以外的台灣單據（簡報下一步 #1）才能評估配對在台灣單據要不要從「只補空的」放寬
- 明細表：表頭語意對應 ＋ 以金額為錨點合併多行品名 ＋ 每列「數量 × 單價 ＝ 金額」

## Phase 20 — 使用者要求（2026-12-05）：更新簡報 ＋ 開始「下一步」實驗 ＋ 台灣發票收據（參考資料\台灣發票收據，15 張）
需求：(1) 更新簡報；(2) 依 Phase 19 的下一步建議開始實驗；(3) 使用者收集了 15 張台灣常見的發票 / 收據 / 車票 / 乘車證明（沒有標註）。
盤點（15 張）：統一發票二聯式 / 三聯式、免用統一發票收據 ×2（含台師大）、高鐵票 ×2、高鐵乘車證明、高鐵電子票證證明、台鐵車票、
台北捷運乘車證明、計程車乘車證明 ×2、葛瑪蘭客運購票證明、郵局購買票品證明單、日本乘車證明 → 大多是**系統沒處理過的格式**。
解讀：
- 簡報：Phase 18（部署 v2、OpenVINO / NPU、模型輪流）與 Phase 19（KV 配對、店名排序器、漏框實驗）都還沒進簡報 → 各加一節，更新總結（時間線、取捨、下一步）。
- 台灣單據：先建 GT（每張「印出來的 key → value」＋ 核銷固定欄位：日期、金額、開立者 / 店名、統編、起訖站…）→
  量現在的系統（零 VLM）→ 看錯誤 → 改 → 再量。這 15 張被用來調規則後就是開發集（如實標示）。
- 下一步實驗（依 Phase 19 的建議，零 VLM）：地址行排序器、更多訓練資料重訓、key 分類器（長尾）、LiLT ＋ XLM-R 比較、明細表跨格式。
成功標準：台灣 15 張的 KV 配對 / 固定欄位有基準與改進後的數字；每個方法都做成對比較（沿用 Phase 19 的切分）；簡報 validate 通過、新頁逐頁檢查。
113. [x] 台灣 15 張：建 GT（子代理看圖轉錄，標出不確定的字）→ phase20_results/tw_gt.json；跑管線（E1–E4）快取結果
114. [x] 台灣 15 張：基準（KV 配對、固定欄位）→ 錯誤分析 → 改（新文件類型：車票 / 乘車證明 / 計程車 / 郵局…；key 詞庫）→ 再量；師大回歸
     → v8：配對 33/144 → 108/144（75.0%）、固定欄位 37/108 → 85/108（78.7%）；師大 137/160 不變
115. [x] 地址行排序器（同店名的做法 ＋ 連續區塊合併）：SROIE / WildReceipt（開發）、FATURA（測試）
116. [x] 更多訓練資料：WildReceipt train、FATURA 訓練版型跑 E1 OCR → 重訓店名 / 地址排序器
117. [x] key 分類器（字元 n-gram，WildReceipt / CORD 訓練切分）接在規則詞庫後面 → KV 配對
118. [x] LiLT ＋ XLM-R（MIT）微調成行分類器 vs 梯度提升樹（GPU；授權、速度、準確率）
     → 店名行：SROIE 56.1 → 57.5、WR 72.0 → 76.5、FATURA 98.6 → 100（合併 +71/−17，p=5e-9）；1.1 GB、CPU 115 ms / 頁
118b. [x] LiLT 接進管線（可選元件：模型檔在才用，否則梯度提升樹 v1）→ 固定欄位回歸（SROIE / WR / FATURA / 台灣 15 張）→ 有效才預設開
     → SROIE +15/−7、WR +29/−8、FATURA +26/−0，其他不變 → 預設開（CPU、fp16 權重 0.57 GB、LOW_MEM 時釋放）；最後回歸與 GPU fp32 完全相同
119. [x] 明細表跨格式（表頭語意對應、以金額為錨點合併多行、數量 × 單價 ＝ 金額）：CORD / WildReceipt 的品項 GT
120. [x] 簡報：Phase 18、Phase 19（＋ Phase 20 的結果）各一節；總結更新；validate；逐頁匯出檢查
     → 234 頁（第 21 節 Phase 20 共 11 頁；封面、一頁摘要、時間線、總結更新）；validate 通過
121. [x] 實裝有效的方法 → 回歸 → 部署包 → 文件 → 回報
     → README / 部署說明更新；部署包（--no-runtime）實測發現 LiLT 在部署 runtime 載入失敗（先 paddle 後 torch）→ torch_before_paddle 修正、
       部署 runtime 與 dev 結果相同；開發伺服器重開（CPU，dev 環境），API 實測店名來源 = LiLT

## Phase 20（續）— 使用者要求（2026-12-09）：繼續 ＋ 新電腦環境 ＋ 營養標示 OCR 後處理論文
需求：(1) 繼續 Phase 20；(2) 新電腦：套件一律裝進 miniconda 的 dev 環境（D:\miniconda3\envs\dev），之後一律用它；
(3) 讀「參考資料\20261209\自然場景下繁體中文營養標示之強健性OCR後處理演算法研究.pdf」，評估可行就用它的方法做實驗。
現況：dev 已有 Python 3.12.16、torch 2.15.0+cu134、torchvision；RTX 5060 Ti 在（nvidia-smi 看得到）；舊機器的背景工作（簡報子代理、回歸檢查）沒有結果
（簡報子代理因每週用量上限中斷，要確認簡報檔改到哪裡）。專案腳本裡有舊路徑（%LOCALAPPDATA%\ocr-experiment\py312、gilbe）。
成功標準：dev 環境重現舊機器的快取評估數字（台灣 v1_lexicon 53/144、48/108；師大 137/160）；論文有書面評估（可行 / 不可行與理由）；
可行的部分做成對比較；Phase 20 其餘項目照原計畫完成。
122. [x] dev 環境：照 webapp/requirements-lock.txt 安裝（torch / torchvision 保留 dev 現有的 cu134 版；Paddle 用 CPU 版，跟舊的 py312 相同組合）
     → 驗證 import / GPU → 用快取重現數字；server_ctl.ps1 / start_server.bat / VLM_PYTHON 改成優先用 dev
123. [x] 讀論文 → findings §2v、research_notes → 評估（零 VLM？資料需求？授權？跟我們哪一層對應？）
124. [x] 可行的方法 → 實作 → 台灣 15 張 / 各資料集成對比較（McNemar）→ 有效才接進管線
     → 動態列分群（T = α·H̄）在 KV 同列判斷變差（α=0.4 合併 −92/+12）、明細列不顯著（+9/−4）→ 不採用；
       交通票的閱讀順序保留行聚類（改成直接排序 −5/+0）；單位退避等台灣票證規則已採用；明細表接法 P3 採用（WR 測試 51.5 → 62.1%）
125. [x] 簡報：確認子代理改到哪裡（presentation/），補完 Phase 18–20 → validate → 逐頁檢查

## Phase 21 — 使用者要求（2026-12-09）：「好，請先更新簡報，在按照你建議的下一步去做。」
需求：(1) 先更新簡報；(2) 依 Phase 20 回報的下一步（5 項）：①另一批沒看過的台灣單據當測試集（先凍結再評）②key 本身讀錯的容錯
③低解析度掃描 ④勾選框 ⑤在 16 GB 的部署電腦實測 LiLT 的記憶體與速度。
解讀：
- 簡報：Phase 20 已在簡報（234 頁）；缺的是部署包實測的發現（只在備忘稿）與這次的執行順序 → 先小改（合計頁、預期 vs 實際、下一步）；
  Phase 21 做完再加一節。
- ①：使用者沒有給新的一批 → Wikimedia Commons 上自由授權的台灣收據 / 發票 / 車票照片（「Taiwan receipt」7,049 筆、「Taiwan uniform invoice」742 筆）。
  抽樣規則事先寫好（類別、固定亂數種子、納入 / 排除條件）；子代理看圖建 GT（不看系統輸出）；我在評估前不看這批圖。
  順序：②–④ 只用開發集（台灣 15 張、師大、5 個資料集）→ 凍結 Phase 20 版（現在的程式快照）與 Phase 21 版 → 同一批測試只跑一次 →
  兩版都報告（文件層級 bootstrap CI、成對 McNemar）。看了測試結果之後的修改不算測試結果（如實標示）。
- ②：key 讀錯 = 形近字 / 缺字（早價 → 單價、全 → 金、統一號 → 統一編號）＋ 拉開的 key 被拆成單字框。
  方法：詞庫找不到 key 的短文字 → 與詞庫 key 做加權編輯距離（替換代價 = 1 − 字形相似度，字形用字型畫出來比）；能取得 logits 時再用 CTC 機率驗證。
  代價：其他資料集的配對 / 固定欄位不能變差（誤配要量）。
- ③：低解析度：受控實驗（FATURA 測試 / SROIE / WildReceipt 抽樣，縮小到 0.5×、0.35×）→ 量下降 → 自適應放大（字高中位數 < h_min 就放大到 h_target）
  → 成對比較；台灣低解析度 5 張（三聯式、二聯式、高鐵乘車證明、郵局、高鐵票；字框高中位數 16–20 px）。
- ④：勾選框：方框 / 勾選符號偵測 ＋ 墨水量 ＋ 對應選項文字；高鐵乘車證明（票種、起訖站）、課稅別（layout.detect_tax_mark 已有，只用在師大格式）；合成勾選框的受控測試。
- ⑤：16 GB 部署電腦不在手邊 → 量測工具（部署包裡的 .bat：每頁時間、峰值記憶體、LiLT 開 / 關、LOW_MEM）→
  本機（Core Ultra 5 125H、14 核、32 GB）用部署 runtime 量一次當參考，再限制 4 執行緒模擬較弱的 CPU。
成功標準：①測試集 ≥ 30 份（類別、抽樣規則、排除數都有紀錄），兩版都有數字與 CI；②③④各有開發集的成對比較 ＋ 其他資料集回歸
（不能變差，或如實記錄代價）；⑤量測工具在部署 runtime 跑得起來、有本機參考數字；簡報 validate 通過、新頁逐頁檢查。
126. [x] 簡報先更新：部署包實測的發現（LiLT 載入順序）放上投影片；預期 vs 實際加一列；下一步頁改成 Phase 21 的執行順序 → validate
127. [x] ① 測試集：Commons 搜尋 → 抽樣（固定種子）→ 下載到獨立資料夾 → 子代理依納入條件篩選、建 GT（不看系統輸出）
128. [x] ② key 讀錯的容錯：錯誤分析 → 字形相似度 → 模糊 key 比對（＋ CTC 驗證）→ 台灣 15 張 / 師大 / KV 回歸
129. [x] ③ 低解析度：降解析度的受控實驗 → 自適應放大 → 成對比較
130. [x] ④ 勾選框：偵測 ＋ 對應 → 台灣（開發）＋ 合成受控測試
131. [x] ⑤ 量測工具 → 部署包 → 本機參考數字（18 核心 9.05 s / 頁、5.12 GB；4 核心 19.6 s、5.39 GB；LiLT +1.5 GB）
132. [x] 凍結（Phase 20 版快照、Phase 21 版）→ 測試集跑一次 → 兩版結果（配對 134 → 135 / 356、p = 1；欄位 178 → 178 / 306；消融相同；開發 79.2% vs 測試 37.9%）
133. [x] 實裝有效的方法 → 回歸 → 部署包 → 文件（README、部署說明 §6、findings ⑤ ⑥、research_notes ⑥、webapp/README）
134. [x] 簡報：Phase 21 一節（12 頁，含事後分析）＋ 總結更新 → 最後建置 249 頁、validate 通過、改過的頁逐頁看過（2、219–223、230、233、235、236）

## Phase 21b — 使用者要求（2026-12-10）：實驗結束後發佈（專案名 AxiomOCR）
135. [x] 環境檢查（dev Python 3.12.16、hf 2.6.0 = WadePTCZ、gh 2.106.1 = WadePTCZ（repo 權限）、git 2.56.1；GitHub / HF 上都還沒有 AxiomOCR）：dev 環境的 python / hf / gh / git；hf auth whoami、gh auth status、git 身分（不用使用者的 email）
136. [x] 模型輸出一致性（check_output_format.py：3 張 × 3 計畫 9 / 9 通過；E6 的 Triton 備援；E6 整頁轉錄重複 → 記為已知問題）：E1–E6 的頁面結果格式相同（res JSON 欄位）→ 驗證；簡報加「模型輸出格式」頁；封面與文件改名 AxiomOCR
137. [x] .gitignore（完成；webapp/samples 的合成範例例外）、git init -b main（完成）、大檔掃描（234 檔、沒有 > 10 MB；密鑰 / email 掃描無）←（權重、資料集、輸出、私人資料 參考資料/、測試圖、快取、密鑰）→ git init -b main → 大檔掃描（> 10 MB 不得進版控）
138. [x] README.md（架構、安裝、訓練方式）＋ requirements.txt → commit → gh repo create wadePTCZ/AxiomOCR --private → push
139. [x] HF（7 個都完成並驗證：private、檔案與大小相同；第一次 E1b / E4 / E5 / E6 因 license_link 不是 https 被拒 → 修正後重傳）：E1 / E1b / E2 / E3 / E4 / E5 / E6 各一個 private 模型庫（排除 checkpoint-*、runs/），缺 README 就寫 model card（來源、授權、推論範例、GitHub 連結）
140. [x] 完成回報：列出 GitHub 與 HF 網址

## Phase 21c — 使用者要求（2026-12-10）：「github和huggingface改為公開」
141. [x] 公開前掃描會被公開的內容：GitHub 234 檔（電話、email、身分證號、人名欄位）、commit 的作者 email、HF 7 個模型庫的文字檔、OCRia-1 的再散布條款
142. [x] 改寫 GitHub 歷史（作者 → noreply、範例檔的真實電話 → 假號碼）→ force-with-lease 推送 → 驗證遠端只有 noreply
143. [x] GitHub 與 HF 7 個模型庫改成公開；模型卡、README、簡報的「私人」改成「公開」→ 不帶 token 驗證
144. [x] 文件（findings ⑦、progress、task_plan）→ commit（noreply）→ push → 回報

## Phase 22 — 使用者要求（2026-12-16）：在真實、複雜、未知的單據上，辨識能力是否穩定、可靠、可量化
需求（使用者貼上的清單）：
1. 環境檢驗報告（參考資料\20261216\清華科技檢驗股份有限公司歐陸環境檢驗報告.pdf）：電話 / 傳真被拆散、「傳」偶爾讀成「傅」、日期「107 年 01 月 22 日 至 23 日」的「至」不見、
   品項出現「5. 林○繡(GNI = 9」、檢驗室主管簽名完全沒辨識 → 逐項找出發生階段、根因（要有證據）、驗證方式；分成 7 類
   （影像前處理、文字區域偵測、OCR 辨識、版面與閱讀順序、欄位擷取與結構化、後處理與資料清洗、訓練資料 / 泛化）；
   泛化：是否依賴已知版型、分布不一致、對字體 / 掃描品質 / 版型 / 表格過度擬合、後處理規則把未知格式的字改掉或刪掉；多派幾個子代理查文獻（key → value 仍差）。
2. 表現最差的幾張（含環境檢驗報告）畫熱力圖，看模型怎麼錯。
3. 重新評估決策模型能否提高準確度（使用者的設計：多模態決策模型先看圖、知道欄位格式與文字；OCR 信心太低時由它決定用 OCR 的值還是它的值）。
3'. 依簡報的「下一步」開始實驗。
4. 網頁：移除「實驗報告」頁、首頁改成「上傳辨識」；沒有 setup.bat。
5. 能否做到遞迴式自我改善（RSI）？簡報說 9 成以上，但實際體感差很多 → 是不是計分有問題？
原則：以實際實驗結果判斷；沒跑的實驗不寫成已完成；開發 / 測試如實標示；完成後更新簡報。
解讀與順序：
- 先找證據再下結論：環境檢驗報告的每個錯誤都要追到「哪一個階段的輸出第一次出錯」（偵測框、辨識 top-k、版面、配對、後處理逐段傾印）。
- 計分稽核是理解「9 成 vs 體感」的關鍵：列出每個大數字的資料集、分母、比對規則、開發 / 測試，再用嚴格指標（精確比對、多餘配對也算錯、文件全對率）重算。
- 決策模型：GPU 有（RTX 5060 Ti 16 GB），但使用者的網頁伺服器（PID 3748）佔約 9 GB → 先用它的 API；需要自己載模型時再停 / 重啟伺服器。
- 環境檢驗報告是新格式：拿來追查錯誤之後就成為開發資料，不能再當未知單據的證據 → 「未知單據」的數字只能來自另一批凍結的測試集。
147. [x] 環境：專案在 Desktop\Workspace\OCR experiment；dev env；GPU；使用者伺服器在跑（port 8000）
148. [x] 文獻（子代理平行）：(a) 未知版型的 KIE / key → value 配對；(b) 泛化、評測陷阱與分布偏移；(c) OCR 錯誤（形近字、偵測拆字、手寫 / 簽名、熱力圖方法）；(d) VLM 決策 / 選擇性預測 / OCR 後校正 / 自我改善
149. [x] 環境檢驗報告：PDF → 影像 → GT（子代理看圖，不看系統輸出）→ 跑 E1–E4（＋ E5 / E6）→ 逐階段傾印
150. [x] 使用者回報的 5 個錯誤逐項追查（每個都有實驗證據）→ 七類分類表（階段、根因、驗證方式、狀態）
151. [x] 計分稽核：簡報的大數字來源 → 嚴格指標重算（有 GT 的真實單據）
152. [x] 最差樣本（嚴格指標選）→ 熱力圖（偵測機率、辨識信心、欄位對錯、遮蔽敏感度）
153. [x] 決策模型重評（開發、第一批、第二批）：E4 / E5 / E6 / 使用者的設計（VLM 先讀 ＋ 低信心仲裁）成對比較
154. [x] 下一步實驗（#1 根因修正 ＋ 學習的連結器、#7、#2 第二批測試集）：#1 新格式 key → value、#7 E6 重複截斷、#2 新的測試集（凍結後只跑一次）
155. [x] 網頁：移除實驗報告頁、首頁 = 上傳辨識；setup.bat
156. [x] RSI 評估（文獻 ＋ 可行的閉環；只寫做過的實驗結果）
157. [x] 文件（findings、research_notes、README）＋ 簡報（新的一節）→ validate → 逐頁檢查

## Phase 23 — 使用者要求（2026-12-17）：零 VLM、字盡可能讀出來、key → value 都配對成功、沒看過的國內 / 外版型也要讀對
需求：使用者為 參考資料\國立臺灣師範大學（10 張）與 參考資料\台灣發票收據（14 張有 GT；葛瑪蘭汽車客運沒有）寫好每張單據的 GT JSON（GT 資料夾）。
完全不使用 VLM；字盡可能辨識出來；key → value 都要配對成功；沒看過的單據（國內 / 國外）的版型也要讀對；
「電」「話」被拆開、又和下方的「傳」框成一個框 → 不允許（要在偵測 / 成行的階段就分對）。
先派多個子代理查文獻（近 3 年為主，太少放寬到 10 年）→ 仔細讀、評估可行 → 再實驗。
GT 的格式：每張一個巢狀 JSON（語意欄位：seller.phone、date.iso_date、items[].description、tickets[].departure.station_zh…；210 種欄位路徑、661 個值），
有些是印出來的字，有些是推論的值（iso_date、currency、order、position、件數）→ 評分要分開。
解讀與約束：
- 「零 VLM」：不用生成式視覺語言模型（OCRia-1、決策模型 E5 都不用）；小型的判別式模型（PaddleOCR、LiLT 這類 text + layout 編碼器、梯度提升樹）可以用；
  也不用生成式 LLM（與之前的「零 VLM / LLM」一致）。
- 這 24 張是開發集（評分會用、規則會看著改）→ 「沒看過的單據」的數字要另外量：國外 = 公開資料集裡沒用過的（XFUND 其他語言 val、FUNSD test），
  國內 = 新的一批（第三批 Commons），凍結後只跑一次。
158. [x] 子代理平行查文獻（偵測與成行、繁中辨識、未見版型的 key → value、表格欄頭 → 多列值、合成資料 / 領域轉移）
159. [x] 讀文獻、評估可行（授權、CPU / 16 GB、繁中、資料）→ 選要做的實驗（寫進 findings）
160. [x] 使用者 GT 的評分器：(a) 印出來的值讀得到嗎（OCR）；(b) 系統的 key → value / 固定欄位對到 GT 欄位了嗎（欄位對應表）；寬鬆 / 嚴格
161. [x] 基準：現在的版本在 24 張上的分數（與欄位類型分層）→ 讀得到 87.5%、CR 92.9%、配對 60.2%（嚴格 55.1%）
162. [x] 實驗（依文獻）：偵測 / 成行（不跨行合併、字距拉開的標籤成一行）→ 辨識 → key → value → 每一步成對比較 ＋ 回歸
     D1 行重組（line_form.py：跨列直框拆開、字距標籤合併，詞庫驗證）→ 成對比較（gt_paired.py）＋ 環境檢驗報告 ＋ 直書不動
     D2 偵測參數（box_thresh 0.45 / 0.5、模型預設 0.2 / 0.45 / 1.4、score_mode slow）→ 讀得到 / CR / 配對
     R1 解碼時遮掉簡體專用字（取代事後 OpenCC）；R2 合併行整行重讀
     K1 沒有印 key 的值用內容判型（站名、票種、付款方式…）；K2 GBDT linker 加 box-delta / 閱讀順序特徵；K3 欄頭 → 多列值、多行值合併
163. [x] 未見的單據：國外（XFUND ja / fr / it / pt val 200 份，PROTOCOL3）與國內（Commons 第三批，PROTOCOL4）凍結後只跑一次
     （FUNSD 沒有下載：XFUND 四種語言已涵蓋未見的國外表單；FUNSD 是英文、非商業授權）
164. [x] 文件與簡報

## Phase 30R — 使用者要求（2026-12-18）：讀 Phase 30 的實驗紀錄與復現指南；新的一批樣本（參考資料/20261218/發票樣本，19 份 ＋ GT）
使用者選擇：先評估、再復現（Phase 30 的程式依指南重寫）。命名 30R = 在本機（RTX 5060 Ti 16 GB）復現 Phase 30；另一台電腦的 Phase 24–31 不在這裡。
事實：19 份裡 7 份與 Phase 23 的開發集（師大 / 台灣）是同一張圖（dHash ≤ 27）→ 對 Phase 23 只有約 12 份沒看過；GT 是中文語意 key 的巢狀 JSON（含個資，只在本機）。
成功標準：(1) Phase 22 / 23 在這批上的分數用 Phase 30 的計分方式算，P22 要重現 Phase 30 表上的「現行」數字（± 小差）；新 / 舊文件分開報；
(2) 依指南重寫的 A / C / B1 / D / VLM 在 XFUND-zh val 與發票樣本上的數字落在指南 §13.10 的容許範圍附近，差異要解釋；(3) 延伸實驗都有成對比較。

165. [x] 讀指南（888 行）；新樣本去重（7 / 19 同圖）；確認範圍（AskUserQuestion）
166. [x] 評估 Phase 22 / 23（Phase 30 的發票計分，§7.3）→ 計分器重現指南的現行數字；P23 = P22（+0 / −0）
     a. 計分器 score_inv.py：GT 葉節點、V、KV（key 對上路徑任一層）、micro / macro / 不含大型報告、配對精確率、OCR 上限；E4full（固定欄位中文名 ＋ 明細 ＋ 配對）
     b. PROTOCOL5.md（跑之前寫定）：先跑 P22 校準計分器（只對照 Phase 30 已公布的現行數字）→ 凍結計分器 → 再評 P23；新（12）/ 重疊（7）分開
     c. 跑 P22、P23（凍結版、OpenVINO、同樣權重）→ 評分、文件層級 bootstrap（種子 20261218）、McNemar
167. [x] 復現 Phase 30（依指南重寫；大檔放 D:\p30r，程式放 phase30r_results/）→ §13.10 的容許範圍都符合（A1 / B1 向上偏差；4-bit VLM XFUND −6.0）；FUNSD 移植驗證 89.23
     a. 下載：XFUND zh.train.zip、6 語 train json、LiLT（SCUT-DLVCLab/lilt-infoxlm-base）、GeoLayoutLM 權重 ＋ 原始碼（fb6187eb）、bert-base-uncased 詞表、Qwen3.5-4B
     b. re30r.py：LiLT ＋ 雙仿射頭（A）/ GeoLayoutLM 關係頭 CRP ＋ RFE（C）＋ SER；連結損失；訓練；gold 段落評估（no / pred / gold label）
     c. geo30r.py：transformers 5 相容層、B0（官方 FUNSD RE 權重）、B1（XFUND-zh 微調）
     d. 集成 D（C 的類型 ＋ (C ＋ B1) / 2）；端到端：XFUND val（E1 OCR）與發票樣本（E4 OCR）
     e. VLM 對照：Qwen3.5-4B（16 GB → bf16；指南的 4-bit 數字另外比）
     f. 計分 ＋ 統計；與指南的數字比對、解釋差異
168. [x] 延伸（拿掉 8 GB 顯卡的妥協）：不裁切長文件、B1 全模型微調、VLM bf16 ＋ XFUND 50 份、C4（多語 ＋ 長訓練）→ 成對比較（PROTOCOL6）：gold 段落都有差（C2nc +1.8、B2 +2.9、D2 +3.2）；端到端 +1.2（下界接近 0）；發票 −0.2（沒有差別）；D vs VLM bf16：XFUND 沒有差別、發票 D′ +9.5
169. [x] 文件與簡報：findings §2z ②③、research_notes、progress、README；簡報 303 頁（第 25 節 Phase 30R ＋ 總結第 26 節），validate 通過、新頁逐頁看過。沒有 commit / push（使用者沒有要求）

## Phase 32 — 使用者要求（2026-12-19）：PaddleOCR 套件更新與評估、部署最好的組合、全部資料集訓練
需求（原文）：1. 確定當前 paddleocr 套件（例：PP-OCRv6、PaddleOCR-VL、PP-StructureV3…）皆已更新至最新版，若有未用過的請評估是否要加入。
2. 先將本次表現最好的組合實際部屬至系統內。3. 按照你的下一步計畫繼續進行，但現在火力全開把 dataset 所有 dataset 全用上，拆分為 train / val / test
開始進行訓練，讓模型能讀懂國內 / 外單據而非一直看著我的樣本作微調。
命名：另一台電腦有 Phase 24–31 → 本機接著用 32。大檔放 D:\p32（不進 git），程式放 phase32_results/。
已查（2026-12-19）：
- 版本：裝的 paddleocr 3.7.0 / paddlex 3.7.2 / paddlepaddle 3.3.1；最新 3.8.0（2026-12-03）/ 3.8.0 / 3.3.1。3.7.2 → 3.8.0 逐檔比對：
  傳統 OCR（文字偵測 / 辨識 / OCR 產線）的程式完全相同；新增 PaddleOCR-VL-1.8（0.96 B VLM、Apache-2.0）與 PP-DocLayoutV4（版面 ＋ 閱讀順序 ＋ 頁面形變）。
- PP-OCRv6 只有 tiny / small / medium → 我們用的 medium 已是最大。沒用過：PaddleOCR-VL（1.5 / 1.6 / 1.8）、PP-DocLayout V2–V4、表格辨識
  （SLANeXt、RT-DETR 儲存格偵測、表格分類）、印章文字偵測（PP-OCRv4 seal det）、文件前處理（文件方向、UVDoc 攤平、文字行方向：網頁一直關著，沒評估過）。
- 「最好的組合」= E4full[rules+D4]（D4 = ENS(C4+B2)+ser）：發票 41.3%（與 D′ 41.4% 沒有差別，−0.2 [−1.6, +2.6]）、XFUND 嚴格 F1 54.6 vs D′ 51.6
  （+3.0 [+1.6, +4.4]）、推論成本與 D′ 相同 → 部署 D4。30R 的定義：規則配對先放、D4 只補規則沒用到的 key / 值；取代梯度提升樹連結器（原本只在「其他」類別跑），
  每一頁都補；補的配對 slot = other（不改固定欄位）。XFUND 微調 → 非商業。
- 訓練資料：dataset/ 的 CORD 1,000（800 / 100 / 100）、FATURA 10,000（策略二：40 個訓練版型、10 個測試版型）、SROIE 626（只有 train 有 KIE）、
  WildReceipt 1,739（1,267 / 472）、增值税发票 38（train 30 / val 8）、XFUND zh（train 149 ＋ val 50）與 ja / fr / it / pt val；
  另外補 XFUND 其他語言的 train 影像與 FUNSD（D:\p30r\data）。使用者的樣本（師大、台灣、Phase 30 發票）不訓練、不選模型，只當國內的評估。
成功標準：
(1) 升級後 OCR 輸出逐字相同（或差異量化且不變差）；每個沒用過的元件用事先定好的指標在開發資料上評估 → 建議加 / 不加（附數字）。
(2) 部署：(a) 移植等價：30R 快取的頁面 → 部署的程式 → 配對與 30R 相同；(b) 系統在 19 份發票上 E4full KV ≈ 41.3%（差異要解釋）；(c) 固定欄位在開發集不變；
    (d) GPU / CPU 延遲；(e) 部署包更新、凍結複本可以跑。
(3) 訓練：切分清單（固定種子、去重）、全部影像 OCR、GT → OCR 段落的標籤轉移（覆蓋率）；訓練前寫 PROTOCOL7；只用 val 選模型；test 只跑一次；
    與 D4 成對比較（各資料集 test ＋ 國內）；事先定好的標準贏才部署。

170. [x] 套件：升級 paddleocr / paddlex 3.8.0（dev 環境、webapp 需求檔、部署包）→ 回歸：同一批頁面的 OCR 行（文字 ＋ 框）逐字比對 → 13 / 13 逐字相同
171. [x] 評估沒用過的元件（a VL-1.8：單獨讀得少、聯集 +5–6 點、是 VLM → 不放預設；b 前處理：三個都變差 → 不加；d 印章：15 → 15 → 不加；c 表格沒做）（只用開發資料、成對、指標先定）：
     a. PaddleOCR-VL-1.8：當第二讀者 → OCR 上限（GT 值有沒有出現在讀出的文字裡）：19 份發票、台灣 24 份、XFUND-zh val；每頁秒數、GPU 記憶體（VLM → 預設不開，給使用者決定）
     b. 文件前處理（文件方向、UVDoc、文字行方向）：拍照的單據（WildReceipt test 抽 100、台灣的照片）OCR 上限
     c. PP-DocLayoutV4 ＋ 表格模型：表格區域（FATURA 的 TABLE 標註）與品項列；d. 印章文字偵測：有章的樣本的店名讀得到嗎
172. [x] 部署 rules+D4：webapp/kv_neural.py（C4 ＋ B2 推論、ENS、+ser、rules+X 補配對）＋ GeoLayoutLM 原始碼（Apache-2.0）＋ 權重（fp32 safetensors）
     → runner 每頁算候選（要頁面影像）→ schema.kv_pairs 用它取代梯度提升樹；KV_NEURAL=0 關閉、KV_NEURAL_DEVICE=auto
173. [x] 部署驗證（成功標準 2 的 a–e）＋ 部署包（make_bundle）＋ README / 模型卡（非商業）→ a 628 / 628、b 40.9%（+12.0、75 / 1）、c 23 / 23、d GPU 0.18 s / 頁；e 待做
174. [x] 資料：切分清單 manifest32（train / val / test；官方切分優先；val 從 train 固定種子切；FATURA 依版型；SROIE test 避開排序器訓練過的 files[50:210]；dHash 去重）
     ＋ 下載 XFUND 其他語言影像
175. [x] OCR 全部影像（部署的 E1，CPU 多程序，背景）→ D:\p32\ocr
176. [x] 標籤轉移：GT（實體 / 行 / 區域）→ OCR 段落的角色（other / header / key / value）、欄位類型（統一的欄位表）、key → value 連結、品項同列連結；覆蓋率統計
177. [x] PROTOCOL7.md（訓練前寫定；sha256 04c405c3…）：模型、資料、選模型的規則、test、指標、主要比較、統計
178. [x] 訓練（M1 val 0.788、M2 val 0.574）：M1 = LiLT 多工（連結 ＋ 角色 ＋ 欄位類型；全部資料、OCR 段落、中文加繁體版）；M2 = GeoLayoutLM-large（同資料）；NEW = ENS(M1+M2)+ser
179. [x] test 只跑一次（主要比較 1 +3.5 [+2.7, +4.4]；2 +3.1 [−2.8, +6.6]；3 +0.5 [0.0, +1.7]）：各資料集 test、國內（增值税发票 test、XFUND-zh val、使用者樣本〔規則開發過、模型沒看過〕、Commons）→ 與 D4 成對比較
180. [x] 贏了才部署（同 173 的驗證）→ 依規則部署 NEW（typed 不開）；GPU 641 / 641、網頁 44.3%（逐項 618 / 618）
181. [x] 文件與簡報（findings §3a、research_notes、progress、README、webapp / output README；簡報 318 頁：第 26 節 Phase 32 12 頁 ＋ 總結第 27 節；validate 通過、新頁逐頁看過）。沒有 commit / push（使用者沒有要求）

## Phase 32b — 使用者要求（2026-12-19）：修正 start.bat；setup.bat 之後仍是 CPU 模式；E4 固定用 NEW；同步 GitHub / Hugging Face
（中途要求「固定核銷欄位全部移除、只用 key → value」，隨後改口「核銷固定欄位保留」→ 不做，畫面與輸出不變）
182. [x] start.bat：server_ctl.ps1 的 UTF-8 BOM（我先前改壞）補回；timeout 用 System32 的 timeout.exe、結尾 exit /b 0 → start / stop 都 exit 0
183. [x] GPU 模式：%LOCALAPPDATA% 沒有 py312gpu / py312 時，server_ctl.ps1 改用 output\runtime\py312gpu（PaddleOCR GPU）＋ webapp\.venv（torch worker）
184. [x] E4 的連結器固定 NEW：KV_NEURAL_MODEL 預設 NEW（不再自動退回 D4）；runner 註解
185. [x] timm：根目錄 setup.bat 的 webapp\.venv 沒有 timm → NEW 的 M2（GeoLayoutLM）載不起來 → requirements 加 timm、安裝、驗證 worker
186. [x] 驗證：GPU 模式送工作 → 連結器（NEW）有配對；部署包同步
187. [x] 同步：GitHub（隱私掃描 → noreply commit → push）＋ Hugging Face（E4：kv_neural_NEW ＋ 模型卡，非商業）
