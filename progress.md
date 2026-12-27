# Progress Log

## 2026-11-20
- [done] 讀完 Gemini 對話紀錄（6,383 行，最後一輪 = Cell 10/11 結果 + Gemini 分析）、OCR.ipynb 全部 12 個 cell、images/image-001.png（門檻掃描 / Pareto）、image-002.png（可靠度圖）。
- [done] 建立 task_plan.md、findings.md（F1–F8 缺陷診斷）。
- [done] 步驟 3：從 paddlex 3.7.2 原始碼確認 F1（instance hook 被繞過、pipeline 依寬高比排序），並用最小範例重現 Python 的 special method lookup 行為。發現 numpy 輸入的 BGR/RGB 問題（目前沒影響）。
- [done] 步驟 4–5（草稿）：Phase 5 的 cell 寫在 scratchpad/phase5/cell_0*.py（基準集產生器、引擎 + 類別層級 hook + TTA、求解器、決策模型、執行器、評估、FUNSD 重新分析）。另有 markdown 說明 cell（含公式推導）和 notebook 組裝腳本。
- [blocker→workaround] 本機 Python 3.14 在 PyPI 上沒有 paddlepaddle wheel → 用 uv 在 scratchpad 建立隔離的 Python 3.12 venv（下載中，網路慢）。
- [done] Python 3.12 venv 可以用了（opencv 衝突已修）。單元測試（canon / 統編 / N-best / 求解器 / SGR）全部通過。
- [done] 4 頁冒煙測試（含 mock 決策模型）→ 找到並修好 N-best 的插入 bug、加上裁切圖去重、把 E5 拆成可從快取續跑的 decider_stage。組出 OCR_phase5.ipynb（每個 code cell 都能編譯）。
- [done] 100 頁一般頁 + 40 頁壓力頁（新增：多章、大量手寫、重度退化、8% 廠商算錯），全部在本機跑完 E1–E4。
- [done] 從壓力頁 100–108 發現求解器的 2 個失敗模式 → 修正（一定保留違反約束的假設、ε 依一致度調整、加入單價推導）+ 回歸測試；另外回報沒看過的 109–139 頁。
- [done] E5 改成「決策模型參與求解」並收斂呼叫政策；Cell 9 損益平衡分析（需要 ≥ 約 95% 準確率，上限 +0.42 pp）。
- [done] 最終結果：E1b 92.78% → E4 99.31%（McNemar p = 1e-55）；α = 1% 時人工介入 10.07 → 0.20 欄/頁。寫入 research_notes.md。
- [done] 產出：OCR_phase5.ipynb、phase5_out.zip（給 Colab 方案 B 用，已驗證）、phase5_results/（summary.json + 3 張圖 + 執行紀錄）。
- [next/使用者] Colab 方案 B 跑 E5 → 回傳 Cell 7 / summary.json。

## 2026-11-21（Phase 5b：本機跑 E5）
- [done] 確認本機有 RTX 5060 Ti 16GB（sm_120）→ 不必依賴 Colab。之前判斷「本機不能跑」是錯的（只看了 CPU 和網速，沒查 GPU）。
- [done] 查模型：h2oai/h2o-lightning-4b = Qwen3.5-4B 微調（qwen3_5、Gated DeltaNet 混合架構），權重 8.9GB；transformers 5.23 支援。
- [發現] 模型卡規定了原生讀法（serve_config.json + h2o_lightning_shim.py），Cell 5 原本的自訂 prompt 不是訓練格式 → Cell 5 加入 `native` 讀法，舊的保留為 `letter` 消融組（CFG["decider_style"]）。
- [done] 不需 GPU 的驗證：Qwen2Tokenizer 24/24 個 contract probe 一致；組出的 prompt 跟 shim 逐字相同；" A"–" D" 是答案位置的單一 token（357/417/351/414）。
- [blocker→workaround] 網路不穩（7–9 MB/s 掉到 0.2–0.9 MB/s，HF 偶爾 TLS 失敗；hf_xet 平行下載卡住）→ 改用單連線、自動重試續傳、下載後 sha256 驗證（dl_model.py）。torch cu130 也在下載。
- [done] Cell 5：tokenizer / processor / 模型改成從本機快照目錄載入（離線也能跑）；沒有 GPU 時改用 bf16（原本會選 fp16，CPU 不適合）。
- [done] 寫好 bench_decider.py（同一批真實裁切圖，量 GPU / CPU 單次延遲並比對機率）、run_local.py 的 native / letter 模式，以及從 run_full 複製出來的 run_e5_native / run_e5_letter / run_e5_smoke。
- [使用者提問] 部署能不能只用 CPU → E1–E4 本來就是在 CPU 上量的（單一行程每頁：整頁 OCR 約 35 秒 + 多軌約 17 秒 + 求解器 5 毫秒）；決策模型的 CPU 延遲等權重下載完實測（task_plan 步驟 16）。
- [進行中] 模型權重（約 3 MB/s）和 torch cu130 wheel（curl 續傳，約 0.9 MB/s；官方 sha256 0a09031e…）在背景下載。
- [done] 權重下載完成（3,898 秒，sha256 OK）；torch 2.14.1+cu130 wheel 跟官方 sha256 一致 → 已安裝，GPU 驗證通過（sm_120、bf16 matmul 誤差 0.14%）。
- [done] **第一次用真正的決策模型測試**：
  - CPU（bf16、AVX2、14 執行緒）每次推論約 36 秒（每題 3 種排列約 109 秒）。
  - GPU 每次推論 0.23 秒，顯示記憶體峰值 8.6GB。
  - 同一批題目，GPU 和 CPU 的機率一致（差距 < 0.011）。
- [發現] mass 只有約 0.007，一開始以為是 bug。重現模型卡範例後確認是模型本身的特性：receipt noul 0.894 和模型卡完全一樣、items 0.824 對 0.798、team 0.838 對 probe 0.838；模型卡範例的 mass 也只有 0.003–0.016，但機率最高的 token 仍是標籤 → 實作正確。Cell 7 的「mass < 0.5 警告」和方法說明已修正。
- [done] 8 題測試答對 7 題（錯的是 PO 單號把字母 O 選成數字 0）；答對的題目機率都約 0.90 / 0.05 / 0.05（信心上限約 0.9）。
- [done] 4 頁冒煙測試，E5 端到端可以跑通（這幾頁 E4 已全對，決策模型 0 次呼叫）。
- [done] 140 頁 E5（每種讀法約 1 分鐘）：
  - native：99.70%，相對 E4 修好 14、改壞 1，p = 9.8e-4。
  - letter：99.73%，14/0，p = 1.2e-4。
  - 壓力頁 109–139：7/0，+0.96 pp。
- [done] 結果複製到 phase5_results/（summary_E5_*.json、fig_*_E5.png、log、E4_vs_E5_paired_analysis.txt、decider_latency_gpu.json）；notebook 已依新版 cell 重新組裝；research_notes 和 findings 已更新。
- [更正] 驗證題的混淆矩陣一開始用 E4 的值算對錯，應該用被驗證的值 → 已修正（對錯誤值說 No 8/8）。
- [done] 大樣本測試 probe_decider.py（2,670 題，每種讀法 7,983 次推論）：
  - native 99.14% vs OCR 第一名 95.28%（107 比 4，p = 4.8e-27）。
  - letter 98.20%。
  - native vs letter：29 比 4，p = 1.1e-5。
  - 信心值 AUROC 0.934。
  - letter 跑到一半電腦進入睡眠約 10.5 小時，之後自動繼續，結果不受影響；但 letter 記錄的每次推論秒數包含睡眠時間，不採用。
- [更正] 「prompt 格式不重要」的結論被推翻（E5 只問 94 題太少）→ research_notes、findings 已改。

## 2026-11-21（Phase 6：完整實驗簡報）
- [done] 盤點素材：nb_dump（12 個 Cell 的程式與輸出）、Gemini 紀錄中各 Cell 的取捨理由、Phase 5 cell 原始碼、模型卡、phase5_results。
- [done] 文獻查證：
  - 已讀原文：PP-OCRv6 論文（arXiv 2606.13108）、Qwen3.5-4B config 與本機 transformers 原始碼、Drex 部落格。
  - 已查到出處：Gated Attention（arXiv 2505.06708）、Qwen3-VL（arXiv 2511.21631）。
  - 只有二手來源：HDM-4B；統編「可被 5 整除」。
  - 共 57 筆，見 presentation/src/refs.py。
- [done] 架構圖 17 張：
  - 引用 9 張：Drex、PP-OCRv6 det / rec、LCNetV4 block、CTC、H2O 總覽、GDN + GA、層外框、原生讀法。
  - 原創 8 張：Phase 1–2、Phase 4、Phase 5 系統、求解器、E5 政策、基準集產生器、評估流程、大樣本設計。
- [done] 資料圖：基準集範例頁、TTA 四軌、E5 修正實例、po_047 機制，以及用原程式重新產生的 Cell 5 / 9 / 11 測試單據。
- [done] presentation/OCR_零VLM決策模型_完整實驗簡報.pptx：96 頁、9.1 MB，每頁附講者備註。
  - 產生腳本在 presentation/src/（build_deck.py 等）。
  - QA：PowerPoint 匯出全部頁面逐頁檢查，修正 15 處；validate.py 通過。

## 2026-11-22（Phase 7：互動網頁）
- [done] webapp/：FastAPI 本機伺服器，提供兩個頁面。
  - `/`：互動報告，也發布成 Artifact。
  - `/demo`：上傳辨識，支援 jpg / png / pdf。
- [done] ocr_core.py：照抄 Phase 5 cell 的 E1–E5 與閘門，改動處標 [webapp]：一般文字欄位、沒有 ERP 主檔。
- [done] layout.py：自動版面分析，取代模板 ROI。
  - [修正] 格線改用 R 通道偵測：紅章在 R 通道會消失；直接抹紅色會讓章壓到的格線斷開。
  - [修正] 「PO-2026-31184」這類值會被誤認成「單號」標籤 → 有 4 位以上數字時，不比對短關鍵字。
  - [修正] 「標籤：值」同格時，在 CTC 時間軸上把冒號以前設成 blank，避免「Qty」被限定字元集轉成數字。
- [done] fit_gate.py：用 140 頁快取擬合閘門，重現簡報數字。α = 1% 時測試頁自動化率：E1b 57.5%、E4 99.2%、E5 99.8%。
- [done] 驗證（自動版面）：
  - po_047：GT 欄位對到 22/22；E1b 81.8% → E4 / E5 100%。
  - po_131：30/30；E1b 93.3% → E5 100%。
  - PDF 版 po_131：結果相同。
  - Cell 11 紅章 PO：總金額 $192,750.00 讀得到了（Phase 4 時偵測器根本沒框到）；被章蓋住的數量讀成 1,5007，閘門標為建議人工確認。
  - 每頁約 2 分鐘：CPU 上的 PaddleOCR 佔大部分；E5 在 GPU 上約 2 秒。
- [done] QA：headless Edge 截圖，檢查滑鼠 hover 連動、比較表、詳情抽屜、報告頁桌面與 400px 手機寬度。修正 [hidden] 被 display 覆蓋、明細表數字換行、圖表標籤重疊。
- [注意] py312 環境在 scratchpad（暫存），重開機可能被清除 → README 寫了重建步驟，並附 requirements.txt。

## 2026-11-22（Phase 8：真實文件 3INVOICE.jpg 失敗分析）
- [使用者回報] 三聯式統一發票填寫範例辨識很差：文字順序錯、漏框、漏字、辨識錯；使用者提供人工轉錄當 GT。
- [done] 重現並分類原因（findings §2h）。主要出在版面分析：E1 把三格表頭偵測成一行、統編 8 小格、標籤異體字、「銷售額合計」誤判為總計、沒有閱讀順序。
- [done] 修正 layout.py / runner.py（共 10 項，見 findings §2h）。GT 10 欄：修正前 0/10 → 修正後 E4 / E5 9/10。
- [發現] PaddleX rec 的批次補白會改變 CTC 機率 → 改成逐張辨識，結果固定、速度也比較快。先前「網頁上 po_131 E4 = 100%」是批次雜訊造成的；基準集上這一列本來就是 E4 錯、E5 修正。
- [done] 回歸（全部範例）：po_047 100%、po_131 E5 100%、Cell 11 數量 1,5007 → 1,500、po_105 / cell5 不變。網頁截圖確認統編合併框、數量框、滑鼠連動都正常。
- [仍未解決] 手寫買受人（rec 能力）、勾選框、刪除線、大寫金額與總計的一致性檢查、po_105 被章蓋住的表頭。

## 2026-11-22（Phase 9：同步更新簡報）
- [done] Phase 8 的數據存到專案內的 phase8_results/：影像、GT、修正前後的 job JSON、回歸結果、batch_effect.txt、評估腳本。簡報不再依賴暫存區。
- [done] 新圖：O9（網頁 / 自動版面分析架構圖，原創）、S6（3INVOICE 修正前後的欄位框）。
- [done] 簡報 96 → 109 頁：
  - 新增第 10 節「Phase 7–8」13 頁：架構、規則與參數、網頁畫面、3INVOICE 與 GT、失敗分析、10 項修正、前後對照、逐欄結果（含統編檢核計算）、批次效應與 po_131 更正、回歸、決策模型在真實文件上的行為、小結。
  - 總結改為第 11 節。
  - 同步更新封面、時間線、摘要、取捨總表、預期 vs 實際（+2 列）、結論（+第 5 點）、限制、下一步。
- [done] QA：PowerPoint 匯出 30 頁逐頁檢查，修正 6 處；validate.py 通過。
- [注意] 互動報告網頁（webapp/static/index.html 與 Artifact）尚未同步 Phase 7–8。

## 2026-11-23（Phase 10：簡體字、99.9% 的說法、欄位被省略；7 頁核銷範例 PDF）
- [發現] 簡體字：PP-OCRv6 字典同時有繁簡字，原本完全沒處理 → trad.py。CTC 機率併到繁體字，字串逐字轉換（OpenCC STCharacters 中只屬於簡體的 3,810 字）。
- [發現] 99.9% / 99.7%：都是合成基準集上 5 類數字欄位、模板 ROI 的數字，報告網頁的大標題誇大了 → 改標題、數字卡片加「合成」、補上真實文件數字。
  - 3INVOICE 全文字元準確率（score_text.py）：最初 73.3% → Phase 8 88.9%。
- [發現] 7 頁 PDF 的欄位省略原因，修正內容見 findings §2i：
  - PDF 上限 5 頁 → 20 頁。
  - 紅字一律丟掉 → 改放「章 / 紅字」組。
  - 一頁多張單據 → split_documents。
  - 鮮紅印刷表格 → detect_cells_all 用最暗通道補格線。
  - 手寫超出格子導致 E4 改錯（678 → 08）→ ROI 擴大。
  - 說明長句被當成標籤 → 長度限制，並去掉括號內的說明。
  - 依內容判斷統編 / 發票號碼 / 大寫金額；加入摘要、總價等關鍵字。
  - 一般文字只跑 1 條軌道 → 每頁 4–6 分鐘降到約 2.5 分鐘。
- [回歸] 先前抓到 Cell 5 的「Tax Rate (8.5%)」退步 → 已修正。
- [done] 伺服器跑 PDF 四輪（每輪約 20 分鐘），每輪都修正新發現的問題（詳見 findings §2i）：
  - 鮮紅印刷的第三聯 → detect_cells_all。
  - 收據表格中斷 → 跳過對不上的列。
  - 斜線造成的假明細列 → 空白列判斷改看合法數字。
  - 品名裡的數字被當成統編 → 明細表內不套用內容規則。
  - NO. 前綴的統編。
  - E5 把正確值改壞、閘門仍自動接受 → ROI 門檻調整，加上閘門硬規則。
- [done] 回歸（最終版）：3INVOICE 9/10（E1b 8/10）、po_047 100%、po_131 30/30（E4 93.33%、E5 100%）、po_105 96.15%、Cell 11 數量 1,500、Cell 5 不變。
- [done] 結果存在 phase10_results/（最終 job JSON、E5 改壞那一版、基準第 1–2 頁、截圖、腳本）。
- 網頁 job：http://127.0.0.1:8000/demo?job=061c62d7456b（存在伺服器記憶體，重啟後要重新上傳）。

## 2026-11-27（Phase 11：外部文件解析模型評估 + 師大 10 張 ≥ 95%）
- [done] 步驟 44–45：讀完 OCRia-1 技術報告（37 頁）、OCRia-nano-1、兩個 HF 模型卡、Nemotron 3.5 Parse 模型卡 + NIM 文件 → findings §2j（比較表、授權、可借鏡的 5 個想法）。
  - NIM 頁的 3 個 dataset（ParseBench、IndicVisionBench、MOSCAR）是評測集，不是訓練資料，也沒有台灣發票 → 不適用於訓練，只能拿 ParseBench 抽樣當國外表單的回歸。
- [done] 下載：Nemotron 3.5 Parse 2.4 GB（sha256 OK）；OCRia-1 約 10 GB 下載中（HF cache）。
- [done] 步驟 46：師大 10 張 GT（phase11_results/gt_ntnu.json）：逐張看圖 + 放大裁切轉錄；統編用檢查碼驗證；看不清楚的標 u（不計主分數）。
  - 評分腳本 phase11_results/score_ntnu.py（與系統無關）：exact（主分數，同值出現 k 次要找到 k 次）、cover（不漏抓）、char（1 − CER）。
- [進行中] 基準：我們的管線（E4）、Nemotron single / double 在 10 張上跑。
- [done] 基準（確定欄位 182）：
  - 我們 E4：69.2%。
  - OCRia-1 整頁：77.5%。
  - Nemotron：double 54.9% / single 47.3%。
  - 聯集上限（我們 ∪ OCRia-1）：88.5%。
  - 詳見 findings §2k。
- [發現] OCRia-1 逐欄位裁切重讀：手寫日期、印章店名讀得好。問題有三：
  - 小裁切常輸出英文描述圖片。
  - 裁切邊界帶到鄰行。
  - 手寫金額會多讀筆畫（6780 → 61780）。
  - 離線模擬：融合 72.0%；加整頁補漏 79.1%（用的是舊管線輸出）。
- [事故] scratchpad（%TEMP%）被系統清理刪掉部分檔案：base Python 的 Lib\os.py、numpy / pydantic_core / PIL 等的檔案 → venv 壞掉。
  - 已在 C:\Users\gilbe\AppData\Local\ocr-experiment\py312 重建：同一組版本，--no-deps 精確安裝；base Python 改用 uv 預設位置。
  - 網頁伺服器以後用這個 venv。
  - uv 另外在 C:\Users\gilbe\.local\bin 放了 python3.12.exe（不在 PATH）。
- [done] 48a–48g 程式修改（細節見 findings §2l）：
  - 直書文字旋轉。
  - 統編舊制優先。
  - 「8.000」→ 8000。
  - 大寫 = 總計（推導）。
  - 課稅別勾選（幾何）。
  - 收銀機算術（receipt.py）。
  - E6 雙讀者融合（vlm_reader.py、fusion.py、runner.fuse_page）。
  - 每個欄位的信心度。
  - 網頁：E6 分頁、右上角信心度、VLM 補抓組。
- [進行中] 10 張重跑（E4 規則版 + E6）→ 評分。之後跑回歸（phase11_results/regression/regress_all.py）。
- [done] 最終結果（2026-11-28，phase11_results/ours_e6_v3，findings §2m）：
  - E6 雙讀者融合：exact 96.7%（176 / 182）、不漏抓 99.5%、字元 98.9%。
  - E4 規則版（不用 VLM）：80.2%。
  - 基準：70.3%。
  - 評分腳本修正（數字之間的空白是分隔）後，所有系統重算。
  - 剩 6 個錯：n01 手寫買受人 / 品名 / 印章店名、n02 期別、n04 品項金額、n06 印章店名。
- [done] OCRia-nano-1：經 LiteParse（另建 venv：%LOCALAPPDATA%\ocr-experiment\nano）部署，23.1%，每張 1–2 s。
- [done] 網頁：E6 分頁、每個欄位右上角信心度（列表與文件框）、VLM 補抓組、決定依據徽章 → 截圖 phase11_results/webapp_E6_n02.png。
- [試過、移除] flash-linear-attention + triton-windows：熱快取時整頁只快約 12%，第一次 JIT 數十秒 → 不值得。
- [進行中] 回歸（regression/regress_all.py）：po_047 / 105 / 131、cell5、cell11、3INVOICE，E4 與 E6。
- [done] 回歸（最終程式碼，phase11_results/regression/regress_all.log）：與 Phase 10 完全相同，沒有退步。
  - po_047：100%（22/22）。
  - po_131：93.33%（28/30）。
  - po_105：96.15%（25/26）。
  - 3INVOICE：關鍵欄位 9/10。
  - Cell 11：數量 1,500。
  - Cell 5：不變。
  - 3INVOICE 先前「不支援」的大寫金額現在讀出「壹萬零伍佰元整」（推導、信心 80%）；課稅別「應稅 [x]」由 E6 整頁轉錄補到。
- [修正] 補漏雜訊：
  - 版面認得的標籤字（「日期」「料號 Part No.」）先拿掉再比對。
  - 純數字比次數。
  - 長數字要一字不差。
  - 「缺字」規則只用於中文。
  - ROI 對應的 GT 評分不算 VLM 補抓欄。
  - 師大 10 張用存下的 OCRia-1 讀值離線重算仍是 96.7%（greedy 解碼，與實跑一致）。
- [done] 文件：findings §2k–§2m、research_notes Phase 11、README（E6、新 venv、OCRia-1 下載與授權）、start_server.bat（新 venv 路徑）、index.html 加 Phase 11 段落、requirements-lock.txt。

## 2026-11-28（Phase 12：簡報、start / stop、output/、不用 VLM 能否 ≥ 95%）
- [開始] task_plan 步驟 51–58。順序：51 start / stop → 52 output/ → 53–55 Q4（錯誤分析 + 非 VLM 實驗）→ 56–57 簡報（含 Q4 結果）→ 58 文件。
- [done] 51：專案根目錄 start.bat / stop.bat → webapp\server_ctl.ps1（start / stop / status）。
  - 背景執行（隱藏視窗）、輸出到 server.log / server.err.log、PID 檔；health 回應後開 /demo；已在執行就只開網頁；埠被別的程式佔用時不啟動。
  - stop：只關命令列含這個 app.py 完整路徑的程序（venv 啟動器 + 子程序），taskkill /T。
  - [發現] .bat 裡有中文時，cmd 在 chcp 65001 後會把多位元組行切壞（「'…完成後自動開啟' is not recognized」）→ .bat 只用 ASCII，中文訊息都放在 .ps1（PowerShell 5.1 需要 UTF-8 BOM）。
  - 驗證：start → health 200（PaddleOCR、決策模型就緒，VRAM 9.6 GB）→ 背景模式上傳 n06 正常（23 欄、66 s）→ stop → 埠釋放、VRAM 回到 0.8 GB、PID 檔刪除；再 stop 一次顯示「沒有在執行」。
- [done] 52：output/（phase12_results/make_output.py）：E1、E1b、E2、E3、E4、E5、E6、external_baselines 共 8 個資料夾。
  - 模型檔用 NTFS 硬連結：表面 21.7 GB、實際 20.9 GB（只有一份），362 個檔案全部連結成功；每個模型附 SHA256SUMS.txt，每個方法附 README。
  - 閘門參數拆成 E1b_gate.json / E4_gate.json / E5_gate.json；solver_params.json、fusion_params.json。
  - 驗證（verify_output.py）：PaddleOCR 用 output/ 的 det / rec 跑 n06，與預設快取輸出逐行相同（29 行）；決策模型（DECIDER_PATH）與 OCRia-1（VLM_PATH）都能從 output/ 載入並推論。
  - 說明：E1–E6 沒有類神經網路是本專案訓練的，README 寫明。
- [done] 53–54（Q4）：E4 的 36 個錯逐一歸因（findings §2n）→ 領域知識層 webapp/knowledge.py（K1–K8）。
  - 下載財政部全國營業（稅籍）登記資料集（66 MB zip / 323 MB csv）→ webapp/build_registry.py → data/registry.sqlite。
  - E5 在師大 10 張（Phase 11 程式）：83.0%。
  - 離線套用（eval_kb.py）：E4K 95.6%（零 VLM / 零 LLM）、E5K 95.1%、E6K 98.4%；逐欄退步 0。消融見 findings。
  - 已接進 runner._assemble（E4 / E5 之後、閘門 GT 比對與信心度之前）、fuse_page（推導欄位不重讀）、field_conf（kb_conf）、demo.html（徽章、詳情、「領域知識推導」組）。
- [done] 網頁管線實跑 E4K（ours_e4k）：95.6%，與離線逐欄位相同；知識層每頁 3–33 ms。
- [done] 回歸（regression_all.log）：其他範例不變；3INVOICE 9/10 → 10/10（K4 改寫買方名稱）。
- [修正] K4 的推導欄位原本一律標「賣方」→ 依位置判斷角色（買受人 / 營業人、專用章、負責人）；師大 10 張分數不變。
- [失敗 → 改做] 全欄位換辨識模型實驗：ch_SVTRv2_rec 下載失敗（非 HF 來源連不到）使整支程式中斷，結果只在最後寫檔 → 遺失（約 40 分鐘）。
  改做 8 個難例的人工裁切（exp_rec_hard.py，逐模型寫檔、失敗跳過）：單一模型最多 2/8、聯集 3/8；印章管線（exp_seal.py）只讀到 n02 章內地址。
- [done] 網頁截圖（n03，E4 ＋ 知識層）：phase12_results/webapp_kb.png、webapp_kb_detail.png。
- [done] output/：E4 資料夾加入 knowledge/（registry.sqlite、known_parties.json，硬連結）。
- [done] 簡報 QA 第一輪（57 頁）：修正標題過長換行、↔ 在微軟正黑體顯示成方框、表格與文字重疊、K3 消融說明（直接 4 ＋ 大寫 3）、
  聯集上限重算（89.6% / 96.2%）、舊評分的數字（refuse_v3 91.8 → 92.9）。

## 2026-11-28（Phase 13：使用者追加的資料集與文獻）
- [done] 盤點 6 個資料集（格式、規模、標註、授權）與 3 篇論文 ＋ Gemini 報告 → findings §2o。
- [查證] 財政部電子發票證明聯二維條碼規格 1.9 版：左方 QR Code 含總計額與買賣方統編（Gemini 報告漏了）。
- [done] eval_datasets.py：E4 ＋ 知識層跑各資料集 8 張（SROIE、CORD、WildReceipt、FATURA 未見版型、增值稅發票）→ phase12_results/datasets、datasets_v2。
  - 第一輪：cover 全部 100%；exact SROIE 90.6%、CORD 94.2%、WildReceipt 84.9%、FATURA 75.8%、增值稅發票 69.6%。
  - [發現 → 修正] 英文月份日期被數字字元集刪掉月份（08-Jan-1999 → 08--1999）；日期的「年月日」被刪；金額欄歐洲小數逗號（12,00）被當千分位；
    CORD 評分把同一行的標籤字（TOTAL）算進值。
  - 修正後重跑（datasets_v2）：CORD 98.1%、WildReceipt 84.9%（12,001 是 OCR 把稅別代碼併進價格，未處理）、FATURA 100%、增值稅發票 79.7%（char 98.6%；標註本身有錯字）。
- [done] 簡報第 14 節（資料集一覽、實測、能怎麼用、三篇論文、Gemini 報告對照、下一步）＋ 符號表；162 頁。QA：匯出 137、142、143 頁檢查。
- [驗證] 修正後重跑師大 10 張（ours_e4k_v2）：exact 95.6%、cover 96.7%、char 97.5%；與 ours_e4k 逐欄比對退步 0、進步 0。
  回歸（regression_v2，--no-vlm）：po_047 100%、po_131 93.33%、po_105 96.15%、cell11 / cell5 角色欄位、3INVOICE 10/10 → 與 regression_all.log 相同。
- [驗證] SROIE 用修正後的程式重跑（datasets_v2）：90.6% / cover 100% / char 99.9%，與修正前相同 → 5 個資料集都是修正後的數字。
- [done] 簡報重建 162 頁；第 137 頁（資料集實測表）匯出檢查；validate.py：All validations PASSED。

## 2026-11-28（Phase 14：E6 加速、核銷固定欄位、自主實驗）
- [開始] task_plan 步驟 64–70。順序：64 量測瓶頸 → 65 加速實驗 → 66–68 固定欄位（清單、實作、評測）→ 69 文獻 / 開源 → 70 同步與回報。
- [追加需求] 零 VLM / LLM 仍是主目標（VLM 只當對照 / 備用）；國內外發票、收據、PO 都要準確、不漏抓 → 計畫改為 64–71。
- [done] 64 瓶頸：PaddlePaddle 3.3.1 是 CPU 版（GPU：RTX 5060 Ti 16 GB 沒用到），且 enable_mkldnn=False；n01 E1 46.6 s、版面 21.1 s、TTA 23.2 s。
  E6（ours_e6_v3）：E1–E5 平均 73 s ＋ E6 平均 105 s ≈ 178 s / 頁。server.err.log：transformers 缺 flash-linear-attention / causal_conv1d → 參考實作（「much slower」）。
  使用者的網頁伺服器閒置中（5 秒 0.05 CPU 秒）→ 用 server_ctl.ps1 stop 關閉以釋放 GPU（實驗完會用新程式重新啟動）。
- [失敗] CPU oneDNN（OCR_MKLDNN=1）：paddle 3.3.1 對 PP-OCRv6 報錯 ConvertPirAttribute2RuntimeAttribute not support（之前關閉的原因）。
- [done] 65 PaddleOCR GPU：paddlepaddle-gpu 3.3.1（cu129，官方 Windows wheel 支援 RTX 50 / sm_120）裝在另一個 venv（py312gpu，不動原環境）。
  - [發現] 同一程序裡 paddle（CUDA 12.9 / cuDNN 9.9）與 torch（cu130）的 cuDNN DLL 同名衝突（WinError 127，誰先載入另一個就失敗）；
    torch 是 modelscope 載入的（logger 用 find_spec('torch') 判斷）→ py312gpu 移除 torch → 零 VLM 管線在 GPU 程序、VLM 另開程序。
  - 速度（bench_paddle.py）：整頁 OCR n06 19.1 → 0.24 s、n01 31.6 → 0.45 s、n04 21.8 → 0.40 s；rec 每張 273–320 → 18–20 ms。
    輸出：整頁 124/125 行相同（1 行雜訊註腳）、rec 124/125 相同（税 / 稅 異體字）、分數差平均 0.0005。
  - 師大 10 張 E4K（GPU）：每頁 1.2–4.5 s（第一頁 14.2 s 含初始化），exact 95.6% / cover 96.7% / char 97.5%，與 CPU 逐欄比對退步 0、進步 0。
- [done] 66 E6 加速：
  - flash-linear-attention 0.6.0 ＋ triton-windows 3.9（裝進 py312，不動 torch）：n01 整頁 52.3 → 30.0 s、裁切 1.04 → 0.69 s / 張；解碼仍約 13 token/s（Windows kernel 啟動開銷）。
  - 靜態 KV cache ＋ 編譯（CUDA graphs）：第一次 130 s 編譯，之後 24.8 token/s（約 1.8×）；cache 長度固定 8,448 → 每個程序只編譯一次（worker 啟動時 warmup）。
  - 離線模擬（sim_e6.py，Phase 11 存下的 OCRia-1 讀值）：不用整頁當第三讀者 98.4%；不補抓 96.2%；兩者都不用 95.6%（= E4K）；
    **只用整頁轉錄、不做 349 次裁切重讀：98.4%（退步 0）** → E6 預設改成只讀整頁（E6_CROPS=none；weak / all 可選）。
  - 架構：網頁伺服器 = GPU 版 PaddleOCR（py312gpu，沒有 torch）；OCRia-1 = 另一個程序 vlm_worker.py（py312，HTTP 127.0.0.1:8001），vlm_client.py 介面同 VLMReader。
  - 師大 10 張 E6（新架構）：每頁 12.9–38.7 s（平均約 26 s；舊版平均約 178 s），exact 98.4% / cover 99.5% / char 99.3%，與 E6K 逐欄退步 0、進步 1。
  - 決策模型（E5）在 GPU 環境不啟用（沒有 torch；E5K 95.1% < E4K 95.6%）。
  - 回歸（regression_gpu）：po_047 100 / 100、po_131 93.33 / 93.33、po_105 96.15 / 96.15、cell11 / cell5 相同、3INVOICE 10/10；E1–E4 1–4 s、E6 4–29 s。
- [done] 67–68 固定欄位：webapp/schema.py（只挑選與檢查，不產生新字）；依文件類型（統一發票 / 收據 / 採購單 / 國外發票 / 國外收據）輸出固定欄位、
  品項、審核檢查（統編檢查碼、財政部登記、本公司、銷售額 ＋ 稅額 ＝ 總計、5%、大寫、Σ 品項、期別）與「欄位: 值」文字；runner 每頁附 res["schema"]。
- [done] 69（國內）eval_schema.py：師大 10 張 160 個 GT 值「值對且放對欄位」：第一版 60.5% → 修正規則後 E4 84.4%、E6 86.9%。
  修正：同列合併字軌（UK + 28307695）、期別不需分隔、未加標籤的電話需分隔（03735202 是統編不是電話）、本公司統編優先當買方、
  收銀機 / 二聯式的統編 = 賣方、窄長紙卷 = 收銀機、證明單先於說明文字的「統一發票」、付款列（收錢 / 找零 / 現金）不當金額、
  頁面印的名稱優先於登記名稱（改名）、相鄰片段合併（金 + 旺興實業社）、無表格的品項（同列或兩列的 數量 × 單價 = 金額）。
  剩下的錯 = 手寫辨識（日期 4、品名 5）、OCR 個別字（渭 / 潤、9 / 8）。
- [done] 網頁整合：server_ctl.ps1 自動選 GPU 模式（py312gpu ＋ VLM worker 背景預載；-Cpu / -NoVLM）；stop 一起關 worker；demo.html 核銷固定欄位卡片。
  [修正] 健康檢查 import paddle 讓 PaddleX 初始化失敗（「paddle is unexpectedly loaded」）→ 改用 OCR_DEVICE ＋ nvidia-smi。
  網頁 API 實測：零 VLM n04 1.5 s、n09 3.8 s、n03 4.5 s；E6 n06 13.1 s、n03 30.2 s、n09 35.7 s；兩個程序合計 GPU 13.5 GB。
- [done] 國外固定欄位（run_foreign.py 各 50 張、eval_foreign.py）：第一版 SROIE 37.5%、CORD 53.3%、WildReceipt 32.7%、FATURA 63.2%
  → 規則修正後 72.0%（soft 92.9%）、68.6%、53.0%（59.4%）、68.3%（70.8%）；頁面上讀得到 95.6–100%。師大不受影響（84.4% / 86.9%）。
- [done] 電子發票 QR Code（einvoice_qr.py；財政部規格 1.9 逐欄核對）：規格書範例與編成 QR 圖讀回都正確；合成證明聯跑網頁管線，
  QR 0.08 s，所有欄位與品目正確，交叉檢查抓到 OCR 期別被當日期（已修正 R_PERIOD）。
- [done] 偵測參數掃描（sweep_det.ps1）：box 0.5 → exact 95.1%（−1）、cover 98.4%；box 0.4 ＋ thresh 0.2 → 86.8%；unclip 2.0 → 91.8%；長邊 2400 → 相同 → 維持預設。
- [done] 文件：findings §2p、research_notes（Phase 14，含解碼時間模型與算術三元組公式）、webapp/README（兩種模式、固定欄位、QR、GPU 環境）、
  requirements-gpu.txt、output/README（Phase 14 變更）；簡報第 16 節 10 頁 ＋ 總結更新（173 頁，validate PASSED，匯出逐頁檢查）。

## 2026-11-30（Phase 15：依「下一步」做實驗 ＋ 13 篇新文獻）
- [開始] task_plan 步驟 72–78。「下一步」表在第 163 頁（164 頁是附錄分隔頁）；1、5 項需要新的師大單據、8 項的 two-way 需要 Linux → 先做其餘。
- [done] 72 讀 13 篇（pypdfium2 抽文字 → scratchpad/papers）：適用 = P05 ExTTNet（工程特徵 ＋ 分類器）、P09 LayoutLMv3 ＋ 規則（學到的分類器 0.956、
  加規則 0.98、單靠規則 0.55）、P13 版型分群、P06 評測指標；部分 = P03 字元分類 / 領域適應、P12 SVTRv2（HF 有 ch_SVTRv2_rec）、P10 PARSeq（英文）；
  不適用 = P01 ConRTF（沒有權重）、P02 DeepSolo++、P04 OCR-free 生成、P07 PILOT（生成式）、P11 STNet（生成式）；P08 DBNet++ = 已在用（PP-OCRv6 det）。
- [done] 73（下一步 #6）國外規則：OCR 容錯標籤（SUB_T8TAL）、PB1 / PAJAK、小計可以等於總計（含稅價）、國外稅號標籤（GSTIN / GST / SST / VAT / NPWP / EIN…）
  → CORD 68.6% → 75.2%（小計 40 → 60%）；師大不變（84.4% / 86.9%）。FATURA GT 加 GSTIN（新欄位 5/10）。
- [done] P12 辨識器：8 個難例（人工框）PP-OCRv6 2/8、ch_SVTRv2_rec 0/8、ch_RepSVTR_rec 1/8（讀對 n01 手寫日期）→ 第二辨識模型當日期欄的額外候選：
  同框沒用（讀值相同）；上下多留 20% 字高 → n01 日期救回：182 欄 95.6% → 96.2%（退步 0）、固定欄位 84.4% → 85.0%；預設開啟（OCR_REC2="" 關閉）。
- [done] P13 版型記憶（template_memory.py）：FATURA 10 個未見版型 × 5：簽名（版面佔用格 ＋ 標籤字詞）ARI 1.000、最近鄰 40/40；
  同版型相似度 ≥ 0.774、不同版型 ≤ 0.670 → 門檻 0.72；每版型記 1 張、測 4 張：規則 69.8% → 97.4%。網頁「記住此版型」按鈕 ＋ /api/jobs/{id}/remember/{p}。
- [done] 下一步 #3：供應商主檔（known_parties.json 的 sellers；統編 / 電話 / 名稱比對，查表不生成）；預設空白；範例檔 known_parties.example.json：
  n06 → 賣方名稱「阿溪水果專賣店」、地址（主檔）；統編 01434553 仍標 ✗（印的號碼不過檢查碼）。
- [done] 下一步 #4：update_registry.py（下載 → 重建 → 更新 output/ 硬連結）；登記資料 > 30 天時在檢查列出提醒。
- [done] 74（下一步 #7）學到的欄位角色排序器（kie_ranker.py，HistGradientBoosting；特徵參考 ExTTNet；stacking：規則的選擇當特徵）：
  訓練資料 = 各資料集訓練切分（SROIE 137、CORD 160、WildReceipt 160、FATURA 40 個訓練版型 × 4）。試跑（部分資料）：CORD 75.2% → 92.4%。
  最終（617 份訓練、評測集不重疊）：5 折 top-1 總計 93.4%、小計 92.9%、稅 94.3%、日期 99.5%、單號 99.3%、店名 91.6%；
  國外 4 資料集固定欄位：規則 72.3%、hybrid 79.1%、排序器 81.7%（CORD 75.2 → 89.5%、FATURA 67.8 → 83.3%、SROIE 72.0 → 69.6%、WildReceipt 53.3 → 57.8%）；
  精確率 CORD 88.8 → 95.9%、FATURA 75.4 → 86.1%。只在國外文件啟用（台灣統一發票仍走規則 ＋ 知識層）；預設 KIE_MODE=ranker。
- [done] 版型記憶門檻改由 FATURA 40 個「訓練」版型決定（同版型 1 百分位 0.724、不同版型 99.9 百分位 0.679 → 0.70），不再看評測版型；評測仍 97.4%。
- [done] 最終驗證（Phase 15 程式，環狀章之前）：師大 E6 182 欄 98.4%、E4 96.2%、退步 0；固定欄位 E4 85.0%、E6 86.9%。
  E6 時間偏長（n09 50 秒）：同時有遊戲在用 GPU（閒置時 GPU 63%）；E6 工作量與 Phase 14 相同 → Phase 14 的 12.9–38.7 秒仍是參考值。
- [done] 76（下一步 #3 後半）環狀章展開（ring_stamp.py）：橢圓偵測（去長格線 → 閉運算 → 凸包擬合）→ 極座標展開 → det ＋ rec。
  失敗 → 修正：fitEllipse 鎖到內圈（外框碰到格線）→ RANSAC（太慢、格子輪廓佔一半）→ 凸包；66 px 開運算刪掉環線頂端 → 只刪 ≥ 150 px 的線；
  右側切點落在「賣 / 店」之間 → 取最靠近水平軸的空隙；淺色細字章漏偵測 → 彩度門檻 45、環內墨量下限 0.012；FATURA 實心圓形商標 → 墨量上限 0.45。
  合成 60 個章：偵測 98.3%、店名 63.3% → 90.0%、地址 0% → 78.3%；師大誤報 0（n08 郵戳是真的圓章）、國外 192 張誤報 0。
- [done] K9 街道表（build_streets.py → data/streets.json，28,017 條街道）＋ CTC 機率選候選：n06「觀泉街」→「龍泉街」；合成改對 1、改錯 0。
  師大：E4 182 欄 96.2%（退步 0）、固定欄位 85.0% → 85.6%；E6 98.4%（退步 0）、固定欄位 86.9% → 87.5%；回歸範例不變。
  update_registry.py 會一起重建街道表；output/E4_constraint_solver/knowledge/ 加 streets.json（硬連結）。
- [done] 78 同步：webapp/README（環狀章、K9）、output knowledge README、findings §2q、research_notes（橢圓參數式、文字帶、切點、K9 公式）、
  簡報第 17 節加「環狀章展開 ＋ 街道表」頁（n06 展開圖）＋ 總結 / 預期 vs 實際 / 下一步 / 封面更新 → 182 頁，validate PASSED，匯出逐頁檢查。
  網頁 API 煙霧測試（n06，GPU、不載 VLM）：4.3 秒，環狀章欄位與「賣方地址: 台北市龍泉街81號對面」正確；之後關閉伺服器
  （測試留下的 OCRia-1 worker 也關掉，GPU 記憶體回到 0.4 GB；本階段開始前伺服器就是關閉的）。

## 2026-12-01（使用者：「更新簡報」）
- [done] 79 全份簡報一致性檢查（抽出 182 頁文字逐項找舊數字）→ 更新：一頁摘要（96.2% / 98.4%）、時間線（加 Phase 13–14、15 兩格）、
  交付物（start.bat 的 GPU 模式與今天的驗證、output/ 的 Phase 15 檔案）、結論（第 2、5、7 點更新、加第 8 點）、限制（合成測試、弱標籤、K9 餘裕）、
  下一步備註、附錄加「符號與縮寫表（Phase 13–15）」、第 17 節加「網頁上的環狀章」頁（headless Edge 2× 截圖合成）→ 184 頁，validate PASSED，改過的頁逐頁目視檢查。
- [done] 截圖時發現 Phase 15 自己留下的缺口並修正：環狀章欄位在網頁顯示「幾何判斷」徽章（說明是勾選欄的墨水量，不對）、K9 在環狀章上的更正沒有留下原讀值與理由
  → 加「環狀章展開」徽章、KB_SHORT 加「街道表」、fix_street 回傳理由、_assemble 把原讀值 / kb_info 帶進欄位。師大 E4 重跑：182 欄 96.2%、固定欄位 85.6%（完全不變）。
- [done] 更正：n06 的 K9 機率以管線實際值為準（龍 0.0034、老 0.0005 → 6.8 倍）；先前文件寫的 0.0089 / 0.00026 是除錯腳本用軸對齊裁切重讀的值。
  findings、research_notes、knowledge.py、簡報備註都已改。
- [done] output/ 依 make_output.py 重建（硬連結、28 秒）：E2–E6 加 ch_RepSVTR_rec、E4 加 kie_ranker.pkl 與 knowledge/streets.json；README 併入 Phase 14 / 15 說明；
  表面 21.82 GB、實際 20.94 GB；從 output/ 載入 RepSVTR 的讀值與快取相同。

## 2026-12-01（Phase 16：部署包 ＋ GPU 自動判斷 ＋ 文獻應用狀態）
- [done] 80 盤點：兩個環境實際套件（py312 = lock ＋ torch cu130 ＋ fla / einops / triton-windows；py312gpu = requirements-gpu.txt）；uv 0.13.9 只在 scratchpad
  → 複製一份到 %LOCALAPPDATA%\ocr-experiment\uv；uv 快取 8.8 GB；Docker Desktop 有裝但沒開。
  發現：當天 nvidia-smi「insufficient permissions」、WMI 顯示卡只有 Intel Arc、Paddle / torch 都看不到 GPU（RTX 5060 Ti 不在）。
- [done] 81 model_paths.py（環境變數 → output\E*\ → 快取）；PaddleEngine / RepSVTR / 決策模型 / OCRia-1 都改用它；/api/health 加 device、models。
- [done] 82 OCR_DEVICE=auto（detect_paddle_device）；app._cuda() 在 Paddle 環境改看引擎實際裝置；網頁狀態列「裝置：…」、沒有 GPU 時停用 E6；
  server_ctl.ps1：WMI 或 nvidia-smi 判斷顯示卡、OCR_ENV_DIR、啟動後印出自動判斷的裝置；HOST / VLM_URL（Docker 用）；報告圖的掛載改成找得到才掛。
- [done] 83 deploy/（setup.bat、setup/setup.ps1、verify_env.py、requirements-vlm.txt、docker/、部署說明.md、make_bundle.py）→ output/ 部署包
  （webapp 快照 280 MB、uv.exe、torch cu130 wheel 硬連結）。
- [done] 84 setup.ps1 實測：全新環境資料夾 ＋ -Gpu，6 分鐘，兩個環境驗證全部通過。
- [done] 85 Docker：CPU 映像檔建置 6 分鐘、2.35 GB，容器跑 n06 33 秒、結果相同；GPU 映像檔未建置（當時沒有 GPU）。
  開 Docker Desktop 時使用者的 meetily 容器跟著自動啟動 → 測完 `docker desktop stop` 恢復原狀（映像檔保留）。
- [done] 86 從部署包啟動（新環境）：自動判斷 → CPU、31 秒就緒、n06 86 秒（與 GPU 版結果相同）、網頁 E6 停用；stop 後釋放。
- [done] 87 文獻應用狀態：7 篇判斷適用 / 部分適用 → 5 篇做了實驗、4 個是網頁預設功能；簡報加「13 篇文獻的應用狀態」與「部署包」兩頁、結論 8 寫出文獻名稱、
  下一步加 GPU 重測；186 頁、validate PASSED。
  簡報重建時原檔被使用者的 PowerPoint 開著 → 先另存、再改 export_slides.ps1（PowerPoint 原本就開著時不 Quit）；匯出時使用者的 PowerPoint 正常關閉
  （鎖定檔正常移除、沒有當機紀錄、原檔內容未變）→ 之後才覆蓋原檔。
- [done] CPU 回歸（新程式、自動判斷 → CPU、師大 10 張 E4）：182 欄 96.2%、退步 0、固定欄位 85.6%（與 GPU 完全相同）；每頁 75–451 秒（n09 最慢）。
- [done] 88 網頁「執行」：make_plan（方法 → upto E1 / E1b / E4 ＋ E5 / E6）＋ 模組開關（kb、ring、rec2、kie）；_lines_only（只跑 E1）；
  E1b 單軌；job_status 回傳部分結果、E6 先給零 VLM 結果（deepcopy，融合完再換）；網頁分頁依計畫停用、顯示「執行中」；
  順手修 Phase 15 的 R2 軌在詳情顯示「undefined」與破圖。實測（CPU、n06）：只有 E1 64 秒、E1 ＋ E1b 150 秒、E1–E4 模組全關 169 秒；
  兩頁 PDF 只有 E1 → 53 秒時已可看第 1 頁。踩到：FastAPI 把空字串表單欄位當「沒給」→ 全關改送 "none"。

## Phase 17（2026-12-02）：E5 決策模型、全資料集驗證、demolab skill、簡報 p.174 下一步
- [done] 89 盤點：GPU 在；評測集 師大 10 / 增值税发票 38 / CORD 100 / SROIE 517 / WildReceipt 472 / FATURA 2000（datasets17.py）。
- [done] demolab skill：GitHub zip 下載到暫存的空資料夾 → 逐檔檢查（只有 SKILL.md、LICENSE，沒有程式）→ 安裝 demolab-deep-research、demolab-gemini-frontend-design。
- [done] 90 decider_worker.py ＋ decider_client.py（port 8002）；runner：decider_in_worker / decider_available；app：GPU 模式預先載入決策模型、
  狀態即時查；網頁 E5 預設勾選（有 GPU）、換 localStorage key；E5 ＋ E6 同時勾的提示。VLMClient.unload 等程序結束再回傳。
  師大 10 張 GPU ＋ worker：13.9 s / 份，PaddleOCR ＋ 決策模型共 10.6 GB。
- [done] 91 diff_e4_e5.py：師大 Phase 11 版 E5 改了 30 個欄位（統編 53125182 → S3125182、稅額 450 → 7 是錯的）→ decider_kb.py（知識層優先、有把握才換、保護已驗證內容）；
  E5_MODE=kfirst（預設）/ classic；線上與離線結果逐欄相同。師大 182 欄：E4K 96.15%、classic 95.60%、kfirst 96.15%。
- [進行中] 92 全資料集（run_all.py → runs/，classic E5 ＋ E4K 同一次執行；apply_e5p.py 離線算 kfirst）：VAT、CORD 完成
  （CORD values E4K 94.82% → E5 95.30%（+4 / −0）、E5p 95.30%；VAT 三者相同）；SROIE / WildReceipt / FATURA 跑中。
- [done] 93 文獻研究（demolab-deep-research：3 個平行子代理）→ findings §2s。
- [done] 94 #2 手寫日期補框（date_complete.py；只補新框 ＋ 日期文法 ＋ 期別）：師大 E4K 96.15% → 97.80%（n02 / n03 / n07，退步 0），E5 kfirst 97.80%。
- [done] 94 #3 店章名稱查登記名稱（exp_stamp_name.py，FTS5 trigram 索引 171 萬筆）：n06 的店不在登記資料；n01 需要 2 個字的修正且有歧義 → 找不回；
  誤改 0 / 7,655 個文字欄位（加了「完全包含不改寫」）→ 沒有實裝。
- [done] 91b E5p v2（看過 SROIE 後只改數字串守門，凍結）；開發集：師大 96.15%（= E4K）、CORD +4 / −0、SROIE +15 / −1（p = 5e-4）、VAT 相同；
  測試集 WildReceipt：values 89.65% → 90.42%（+80 / −4，p = 2e-19）、slots 62.96% → 63.86%（+34 / −7，p = 2.5e-5）。
- [done] 回歸（Phase 17 程式，E4，regression_p17）：po_047 100%、po_131 93.33%、po_105 96.15%、cell11 / cell5 相同、3INVOICE 10/10（與以前相同）。
- [done] #6 校準試跑（exp_calib.py）：ECE 0.140 → 0.023（全部）；α = 5% 自動接受涵蓋 40%、實際錯誤 4.3%；α = 1% 找不到可保證的門檻。
  踩到：exp_calib / exp_ranker_more 的分折用了「含 .e5p.json 的檔案序號」→ CORD / WildReceipt 全部落在同一折 → 改成先排除再編號。
- [進行中] FATURA 2,000 份（約 25 份 / 分）；Docker GPU 映像檔建置中（下載 CUDA 套件）。
- [done] 簡報：build_phase17.py（第 18 節，16 頁）、總結改成第 19 節、時間線加 Phase 16–17、refs 107–117；試建 202 頁。
- [done] 92 全資料集（FATURA 2,000 份 86 分鐘完成）→ eval_final.json：E5p 在 6 個資料集都 ≥ E4K；測試集 WildReceipt +0.77 pp（p = 2e-19）、FATURA +1.02 pp（p = 6.5e-27）。
- [done] 師大 E1–E6（新程式，run_ntnu_e6.py）：E4K 97.80%、E5 97.80%、E6 98.35%；換模型 決策 → OCRia-1 90.9 s、反向 46.4 s → 網頁提示文字。
- [done] #4 FATURA：E4 83.6% → 新規則 93.0%（覆蓋 93.3%）；#5 排序器交叉配適 4 個資料集都進步（不實裝：額外標註來自測試集）；
  #6 ECE 0.137 → 0.022、α = 5% 實際 6.8%（跨版型 / 店家不同分布）。
- [done] #9 部署包 GPU：n06 E1–E6 102 s、n02 E1–E5 56 s、stop 釋放；Docker GPU：映像檔 11.1 / 7.32 GB，3 個容器 n06 E1–E6 254 s；
  compose down、Docker Desktop 關閉（恢復原狀）。server_ctl 狀態列印修正。
- [done] 95 簡報：build_phase17.py（第 18 節 16 頁）、總結改第 19 節（取捨總表加 Phase 16–17、預期 vs 實際分兩頁、結論 3 / 7、限制、新的下一步）、
  一頁摘要（97.8%、結論 4 由 eval_final.json 產生）、時間線 14 格、refs 107–117；203 頁、validate PASSED；新頁逐頁匯出檢查
  （修：p 值改上標避免表格換行、文獻頁標題過長、決策模型行為表改成「選了目前的值 / 規則擋下」、下一步表壓到頁碼）。
- [done] 部署包最終版（make_output.py 的 README 加 Phase 17、make_bundle）；部署說明：Docker 3 個容器、GPU 實測、疑難排解加 E5。
- [done] 網頁實測（專案伺服器、GPU）：E5 預設勾選、提示「每份文件多約 90 秒換成 OCRia-1、下一份 E5 換回約 45 秒」；伺服器保持執行中。

## Phase 18（2026-12-03）：部署包 v2（立即部署、純 cmd、區網、模型輪流使用、NPU）

- [done] 96 盤點：PaddleX 預測器呼叫 `self.runner(x=x)` 回傳 numpy 陣列清單 → 換掉 runner 就能接 OpenVINO，前後處理與 CTC 機率掛鉤不用動。
- [done] 97 OpenVINO / NPU：paddle2onnx 2.1.0 ＋ paddlepaddle 3.1.1 才轉得出 ONNX（其他組合 DLL 載入失敗或讀不了 PIR）；OVRunner、OCR_ACCEL。
  師大 182 欄：OpenVINO CPU 97.80% / 13.8 s（553 欄只有 1 個值不同）、內顯 97.80% / 64.6 s、NPU 93.96% / 22.9 s（det 在 NPU 編譯失敗、rec FP16 改變 CTC 結果）。
- [done] 98 模型輪流使用：工作分 3 階段（E1–E4 全部頁 → 放掉 PaddleOCR → E5 → 放掉 → E6 → 放掉）、LOW_MEM=auto（≤ 20 GB）、決策模型 LOW_MEM 時用 worker。
  GPU 可見時 n06 E1–E5 53 s、峰值 3.73 GB、工作完成後網頁剩約 1 GB、worker 關閉。
- [done] 99 區網：HOST=0.0.0.0、lan_urls（預設路由的 IP 排第一）、worker 只聽 127.0.0.1、/api/admin/shutdown 只接受本機、JOB_KEEP=30、上傳檔讀完就刪。
- [done] 100 runtime\（py312 4.48 GB、py312gpu 5.40 GB，python-build-standalone ＋ venv 套件，硬連結）；start / stop / status / setup / allow_lan.bat 全部純 cmd、只有 ASCII；
  中文訊息由 webapp\ctl.py 印。runtime py312 驗證通過（openvino、範例 11 行 4.3 s）。鏡像到「桌面\部署 測試\output」（84,584 個檔案）。
- [done] 102 模擬沒有 NVIDIA（CUDA_VISIBLE_DEVICES=-1）發現 3 個錯誤並修正：
  (a) FLA 的 Triton kernel 在 CPU 上報「0 active drivers」→ Decider 沒有 CUDA 時讓 import fla 失敗（transformers 改用 torch 實作）；
  (b) import paddle 把 OMP_NUM_THREADS 設成 1 → 決策模型 worker 繼承 → torch 只用 1 核（一題 > 7 分鐘）→ set_num_threads(實體核心數 14)；
  (c) worker 正在算時 unload 的 /shutdown 逾時、等 30 秒後放著不管 → 改成強制結束程序樹（taskkill /T）。
- [done] 部署說明.md 重寫（快速開始免安裝、cmd 指令表、區網與安全、OpenVINO / NPU 實測、模型輪流、疑難排解）；start.bat 加 npu / igpu 參數。
- [done] CPU 模式記憶體實驗重跑（mem_experiment.ps1，n06 E1–E5）：LOW_MEM=1 峰值 10.50 GB、完成後 0.97 GB；LOW_MEM=0 峰值 11.05 GB、完成後 10.9 GB。
  E5 每題 184 / 209 秒（worker）vs 366 / 415 秒（網頁程序內）→ 部署包 start.bat 設 DECIDER_MODE=worker。
- [done] OVRunner：建立時先查裝置；NPU 個別尺寸編譯失敗改用 CPU；npu / igpu 不能用 → 退回 OpenVINO CPU（test_accel_fallback.py 全部通過）。
- [done] .bat 改 CRLF（只有 LF 時 cmd 的 goto / call 可能找不到標籤）；make_bundle 一律寫 CRLF。start.bat 成功後 timeout /t 120（雙擊時看得到區網網址）。
- [done] 部署包從中文路徑（桌面\部署 測試）啟動 → PaddleOCR json parse error（Paddle C++ 讀不了中文路徑）→ model_paths.paddle_dir 複製到 %ProgramData%（test_nonascii.py 通過）。
- [done] T1 完整複本、預設參數（外接 GPU 沒接：登錄檔有 NVIDIA → py312gpu → 自動 CPU ＋ OpenVINO）：134 秒就緒；區網 IP 連得到、區網呼叫關閉 API → 403；
  po_047 E4 22/22（100%）；status / stop 正常，stop 後沒有程序、埠都釋放。
- [done] T2 第一次：發現決策模型 worker 用的是開發機 %LOCALAPPDATA% 的環境（start.bat 只在 GPU 分支設 VLM_PYTHON）→ 一律設；
  順便測「worker 計算中 stop.bat」→ 10.1 秒、沒有殘留。
- [done] T2 重跑（16 GB 最小複本、cpu、LOW_MEM=1、全新 LOCALAPPDATA）：44 秒就緒、po_047 E1–E5 105 秒（E4 / E5 22 / 22）、worker 用部署包的 Python、PaddleOCR 重新載入 7 秒。
- [done] T2b（LOW_MEM=0）：worker 只綁 127.0.0.1:8002。T3（npu）：accel=npu、E4 22 / 22；stop 太早回報 → ctl.py 等程序結束（19.6 秒、沒有殘留）。
- [done] 決策模型等第一題才載入（_LazyDecider；test_lazy_decider.py 通過）→ T4 po_047 E1–E5 41 秒。OpenVINO 遙測關閉。
- [done] 文件：部署說明（快速開始、大小、cmd 指令、加速、記憶體、區網與安全、疑難排解）、webapp/README、make_output 的 README 範本、findings §2t、research_notes Phase 18。
- [done] 最終部署包：make_output.py（README Phase 18）＋ make_bundle（runtime 已在前面重建）；.bat 全部 CRLF、只有 ASCII、沒有 powershell；測過的程式 = 最終程式。
- [done] 收尾：刪除測試用的複本（桌面「部署 測試」，硬連結）與 C:\ProgramData\ocr-experiment 的測試複本；server_ctl.ps1 的 CPU 速度說明更新；
  專案伺服器重新啟動（外接 GPU 沒接 → CPU ＋ OpenVINO）。簡報沒有更新（這次的需求沒有提到）；Docker 映像檔沒有重建。

## Phase 19（2026-12-04）：不同格式都對得上欄位、少漏框、精確度；零 VLM

- [done] 104 閱讀：Google 紀錄自己讀；LayoutXLM / LiLT / Qianfan-OCR 由 3 個子代理平行讀完 → findings §2u、research_notes Phase 19。
  LayoutXLM 授權非商業（不能用）；LiLT 零 VLM ＋ MIT（可以，但要標註與 GPU 微調）；Qianfan 是 VLM（只借想法）。
- [done] 105 盤點：本機沒有 XFUND / FUNSD；增值税发票是 XFUND 格式（question / answer ＋ linking）；WildReceipt 有 key / value 類別；
  GPU：torch / Paddle 都看得到 RTX 5060 Ti。
- [done] 106 基準（快取）：slot_errors.py → 錯誤幾乎都是指派（讀到但放錯 / 空白 34–82%，沒讀到 0–4%）；
  det_recall.py → 漏框 1.1–5.3%（短數字、直書 key），有框時辨識完全正確 87–95%。
- [done] 109 M4 通用 key → value 配對 webapp/kv_link.py（v1 → v5，每一版看錯誤例子修）＋ eval_kv.py（GT 框 / OCR 兩種模式）：
  OCR 模式值的區域對：增值税发票 49.2 → 95.4%、WildReceipt 50.0 → 81.8%、CORD 65.9 → 76.5%；保留驗證 WildReceipt train 78.4%、CORD dev 75.9%。
- [done] 107/108 部分：配對 → 固定欄位（schema._apply_kv，KV_MODE=conf；台灣單據只補空的、不補金額）：
  FATURA（測試）83.60 → 89.94%（+851 / −1）；增值税发票 18.1 → 97.7%；WildReceipt +3.2 pp；SROIE +0.5 pp；CORD +1.5 pp；師大不變。
  踩到：中文值的「黏字」檢查兩邊都是空字串 → 已知買受人被蓋掉；E1 的 $48 vs 欄位修正後的 40；SROIE 底下 GST 摘要表的 Total。
- [done] 時間欄位（國外發票、11.39AM）→ WildReceipt 時間 54 → 59%；FATURA GSTIN 的 GT 解析修正（評測程式）。
- [done] 店名行排序器 seller_rank.py ＋ train_seller.py：SROIE 41 → 56%、WildReceipt 63 → 72%、FATURA（測試）44 → 98.6%；接進 schema（國外單據）。
- [done] 110 M5 補框（det_complete.py，GPU）：WildReceipt 漏框 2.40 → 2.10%（補回 12、假框 6）、增值税发票 0 補回 / 98 假框 → 不啟用。
- [done] 整體的成對比較（KV ＋ 店名排序器 vs 原本）：FATURA（測試）83.60 → 97.29%（+1,836 / −1，版型 CI [+8.2, +18.4] pp）、
  增值税发票 18.14 → 97.67%、SROIE 65.38 → 69.54%、WildReceipt 63.52 → 67.75%、CORD 89.16 → 90.64%、師大 137 / 160 不變。
- [done] 112 部分：網頁固定欄位卡片加「文件上所有的 key → value」；make_output（README Phase 19）＋ make_bundle；專案伺服器重開（GPU）、API 實測。
- [done] 實測時發現：kv_link 去分隔符號時把「.74」的小數點去掉（已修）；但該張的 OCR 本身就把「.74」讀成「74」
  → 加「算術一致性」：小計 ＋ 稅 ≠ 總計時，稅 ÷ 100 成立就補小數點；配對改的金額破壞等式、原本成立 → 還原。
- [done] 算術一致性：補小數點 WildReceipt 稅 +2（0 錯）；「還原」那一條在 FATURA（測試）10 錯 0 對 → 拿掉（如實記錄）。
  最終：FATURA 83.60 → 97.29%、增值税发票 18.14 → 97.67%、SROIE 65.38 → 69.54%、WildReceipt 63.52 → 67.82%、CORD 89.16 → 90.64%、師大不變。
- [done] 部署包重建（--no-runtime）、專案伺服器重開（GPU，最終程式）。

## Phase 20（2026-12-05）：更新簡報 ＋ 下一步實驗 ＋ 台灣發票收據 15 張

- [進行中] 113 台灣 15 張：盤點完（大多是系統沒處理過的格式：高鐵 / 台鐵 / 捷運 / 客運 / 計程車 / 郵局 / 日本乘車證明）；
  管線（E1–E4，GPU）已跑完、快取在 phase20_results/tw_runs（每張 1 頁、1.3–35 s）。
  GT 子代理與簡報子代理都因 API 用量上限（5 小時，01:30 重置）中斷 → 重置後用 SendMessage 讓它們接續（不重開）。
- [done] 116 訓練切分的整頁 OCR（phase20_results/train_ocr：WildReceipt train、FATURA 40 個訓練版型 × 25 張）。
- [done] 115 / 116 train_lines.py（訓練文件：店名 SROIE 100 / WildReceipt 780 / FATURA 600；地址 108 / 792 / 609）：
  店名 v2（更多資料）：SROIE 56.1 → 54.0、WildReceipt 72.0 → 74.8、FATURA 98.6 → 98.4 → 平均打平，**維持 v1**（v2 檔刪掉）。
  地址排序器（完全相同 / 相似 ≥ 0.8）：SROIE schema 47.6% vs 排序器 43.3% / 99.8%；WildReceipt 22.9% vs 43.7% / 93.4%
  → 選對行幾乎都對，差在字串組合；規則找到的格式較準 → **只在規則沒找到時補**（schema._apply_addr_ranker）。
- [done] 119 明細（items_anchor.py：以金額為錨點）：CORD test 預測 31 → 237 項、品名找到 8.8 → 73.3%、品名 ＋ 金額 5.6 → 65.3%；
  接進 schema（國外單據、原本少於 2 項時）。
- [進行中] 全資料集評估（KV 分類器 ＋ 地址 ＋ 明細，TAGX=|P20）；GT 與簡報子代理在跑。
- [done] 117 key 分類器（train_keyclf.py：字元 1–4-gram ＋ 邏輯迴歸，WildReceipt / CORD train；data/kv_keys.pkl；KV_CLF=1 預設）：
  CORD dev（保留）key 類別對 94.4%、非 key 判對 97.3%；KV 配對 CORD test 76.5 → 80.6%、CORD dev（保留）75.9 → 79.1%、
  WildReceipt 81.8 → 82.6%、增值税发票不變（中文不用分類器）。

## Phase 20（續，2026-12-09）：新電腦（miniconda dev）＋ 營養標示 OCR 後處理論文

- [進行中] 122 dev 環境：D:\miniconda3\envs\dev（Python 3.12.16、torch 2.15.0+cu134 已在）；RTX 5060 Ti 在；
  上次對 kv_link.py 的修改（_ST、vehicle_left、國字金額、LEFT_SLOTS 不做內嵌 key 過濾）已在新電腦的副本裡。
  舊機器的背景工作沒有結果：回歸檢查 b5dpbv34v（要在 dev 重跑）、簡報子代理（每週用量上限中斷，要看 presentation/ 改到哪裡）。
- [done] 122 dev 環境：照 requirements-lock 安裝（--no-deps；Paddle CPU 3.3.1、numpy 2.3.5）；paddle 內附舊版 libiomp5md.dll 讓 torch 2.15 載入失敗
  （先 import paddle 再 import torch → WinError 127）→ 換成 torch 附的 2026 版（原檔 .2019bak）。台鐵車票整條管線重跑：41 行 OCR 與快取完全相同。
- [done] 123 讀論文（65 頁，pypdfium2 轉文字）→ findings §2v：方法 = 動態中心點行聚類（T = 0.4 × 平均字高，列平均 cy）＋ X 排序 ＋ 同義詞字典 ＋ 單位退避。
  我們已有類似的行分組（layout / items_anchor / kv_link 各一版）；新意是「列平均 ＋ α·平均字高」與「單位退避」→ 實驗設計見 findings。
- [進行中] 114 台灣 15 張（eval_tw 改成臺 = 台、(股) = 股份有限；基準用 Phase 19 程式重算 33/144、37/108）：
  v2（詞庫 ＋ 交通票證）61/144、51/108 → v3（雙語說明行、開立 / 發行只認行尾、日期時間拆開、表頭 → 第一格、手寫值在標籤右上方、
  單位退避：NT$ → 票價、X車Y號 → 座位、票號格式、站名；運輸業者 → 賣方；日期當統編擋掉；不合理總計可被換）83/144、81/108
  → v4（說明行可和 key 框重疊、「為 / 是 / 之」開頭是句子、發行的左邊是日期 → 日期）92/144 = 63.9%、84/108 = 77.8%。
- [進行中] 回歸（P20TW2）：eval_kv、CORD dev、師大、slot_errors 5 個資料集（背景）。
- [進行中] 118 LiLT ＋ XLM-R vs 梯度提升樹（店名行）：交給子代理（同樣的候選行 / 標籤 / 切分；phase20_results/lilt/）。
- [done] 回歸 P20TW2：5 個資料集固定欄位與 P20 完全相同（變壞 0、變好 0）；師大 137/160、CORD dev 79.1% 不變。
  eval_kv OCR 模式在新電腦跑不動：Phase 17 快取存舊電腦絕對路徑 → eval_kv.py 加 local() 換成本專案 dataset\…（舊結果備份 phase20_results/eval_kv_ocr_P20_before_tw.json）。
  VAT key→value 95.4% → 89.2%：24 個「价税合计(大写)」改配到國字大寫金額（GT 是 ¥3495.00）→ 國字金額分數 −0.3 只當備援 → VAT 95.4%、WR 82.6%、CORD 80.6%、CORDdev 79.1% 全回原值。
- [done] 台灣 15 張 v5：key → value 94/144 = 65.3%、固定欄位 84/108 = 77.8%（捷運「站名 ＋ 日期 ＋ 時間」組合 6/6）。
- [done] 台灣 15 張 v6–v8（只動 kv_link 詞庫 / 組合與 schema 統編）：
  v6 詞庫：「第 N 號」單號、「茲證明」→ 買受人、「本日確經購買」、中華民國後接 NNN 年時第 4 字可讀錯 → 101/144 = 70.1%（郵局 6 → 12/14）
  v7 時間 key 的「日期 ＋ 時間」組合（「上車(Start): 2022-04-10 12:27」）→ 104/144 = 72.2%
     ＊WildReceipt 的 time 文字對 74.6% → 69.5%（3/59）：WR 的 GT 把同一格的日期另標，台灣 GT 記「印出來的值」→ 慣例不同；區域對不變、固定欄位不受影響
  v8 「付款方式：現金」的現金是值、「手機電子票證」不是電話 key、「營利事業名稱」整個是 key、付款 / 購票 / 消費日期、「第…號函」不是單號 → 108/144 = 75.0%
  schema.find_taxid_roles 也擋「日期的 8 碼」（統編欄型別把 2019.12.03 正規化成 20191203；高鐵乘車證明的假賣方統編消失）
  VAT 95.4%、WR 82.6%、CORD 80.6%、CORDdev 79.1%（區域對）全不變。
- [done] 124 論文方法的實驗（exp_rows.py → exp_rows.json；kv_link.rows_dynamic、KV_ROWS / ITEMS_ROWS / TRANSPORT_ORDER 開關，預設不變）：
  A KV 同一列 α = 0.4 −92 / +12 → 不採用；B 明細分列 α = 0.4 +9 / −4（p = 0.27）→ 不採用；C 車票閱讀順序（直接排序 −5 / +0）→ 保留。rowloss.py 找出原因（歪斜 ＋ 固定 T）。
- [done] 119 明細接法 P3（國外或其他類別、錨點項數比表格多就用）：CORD 65.7 → 74.1%；WildReceipt test（保留）51.5 → 62.1%（+268 / −15）。
- [done] 118 LiLT（子代理）：店名行 86.20 → 88.13%（+71 / −17，p = 5.2 × 10⁻⁹）；成本 1.13 GB、CPU 每頁 0.1–0.25 s。
- [done] 118b LiLT 接進管線：seller_rank.LiltSellerRanker ＋ lilt_pick 快取 ＋ release_lilt；schema 先用 LiLT（SELLER_MODEL=lilt）、失敗 → 梯度提升樹。
  GPU fp32 實驗（|LILT）：SROIE +15 / −7、WildReceipt +29 / −8、FATURA +26 / −0，其他不變 → 預設開。
  fp16 權重（webapp/data/lilt_seller，0.57 GB）：2,789 份選行與 fp32 完全相同；預設 CPU；LOW_MEM 在 release_engine 一起放掉。
  最後回歸（|P20LILT，預設、CPU、fp16）：KV、師大、5 個資料集與 GPU fp32 完全相同；台灣 v9 108/144、85/108。
  背景指令結束碼 255（輸出都完整；單獨重現 paddle ＋ LiLT 載入的結束碼是 0）→ 只記錄。
  Phase 19 定案 → Phase 20 最終：FATURA 97.29 → 97.48%、SROIE 69.54 → 70.70%、WildReceipt 67.82 → 71.25%（compare_…DEC_vs_…P20LILT.json）。
- [done] 120 簡報：第 21 節 Phase 20（11 頁：要求 / 新環境、台灣 15 張、版本表、地址 / 店名 v2、key 分類器、明細、LiLT、論文方法、論文實驗、合計）；
  總結（22）：時間線加 Phase 20、取捨總表拆兩頁、預期 vs 實際（Phase 20）、結論拆兩頁（新增第 10 點）、限制、下一步重寫；參考文獻 122、123。
  逐頁匯出檢查修正：s187 公式位置、s202 / s204 / s205 / s206 / s208 / s210 版面、s210 p 值（存的 p = 0 → 改用 b、c 重算）、
  「IoU_y」改成 ov_y（程式是「重疊 ÷ 較矮的框高」，不是 IoU）、時間線 Phase 18 的 OpenVINO 斷行。
  封面改成 Phase 1–20、2026-11-19 → 12-09；一頁摘要加結論 7（Phase 19–20）。主簡報重建、validate 通過。
- [done] 121 文件：webapp/README 加 Phase 20 一節（開關與預設）、deploy/部署說明.md（大小、LiLT 記憶體、GPU 模式退回梯度提升樹、SELLER_MODEL=gbdt）。
- [done] 121 部署包（make_bundle --no-runtime）：data/lilt_seller、kv_keys.pkl、addr_ranker.pkl、items_anchor.py 都在。
  用部署包的 runtime\py312 實測發現 LiLT 載入失敗（先 paddle 後 torch → WinError 127，靜默退回梯度提升樹）
  → runner.torch_before_paddle()（載入 PaddleOCR 前先 import torch）→ 部署包 runtime 與 dev 的 E4 結果完全相同、店名來源是 LiLT。

## Phase 21（2026-12-09 起）：先更新簡報 → 下一步 5 項（測試集、key 讀錯、低解析度、勾選框、部署電腦量測）
- [start] 盤點：簡報 234 頁已含 Phase 20（第 21 節 201–211）；部署包實測的發現只在 208 的備忘稿；下一步頁（221）7 項。
  台灣 15 張剩下的錯：三聯式 / 二聯式是低解析度（574×348、596×335，字框高中位數 16–17 px），key 讀錯（早價、全、統一號、凱）且拉開的 key 拆成單字框；
  高鐵乘車證明的票種 / 起訖站是勾選；Commons 有數百張自由授權的台灣收據 / 發票 / 車票照片 → 可以當沒看過的測試集。
  本機：Core Ultra 5 125H（14 核 18 緒）、31.5 GB RAM；dev 環境是 CPU 版 Paddle。
- [done] 126 簡報先更新：211 部署包實測一行、217 預期 vs 實際加一列（LiLT 在部署 runtime 靜默退回）、221 下一步標 Phase 21 / 之後；validate 通過。
- [done] 127a 抽樣（commons_sample.py search）→ 下載 100 張：原檔被 429 擋 → 一律標準縮圖寬度（小圖會再縮，S1 / S2 中位數 500 px）；dup_dev 0。
- [done] 127b 2 個子代理建 GT（S1+S2 → gt_s1s2.json、S3+S4 → gt_s3s4.json），只看圖 → merge_gt.py → commons_test/gt.json：
  40 張（每層 10）、排除 24（S2 1、S3 1、S4 22）、pairs 389（評分 356）、fields 405。我沒有看圖 / GT 的值。
- [done] 128 key 讀錯的容錯：key_fuzzy.py（CTC 峰值機率的 LLR，τ = ln 10）＋ 拉開 key 合併 14 行高 ＋ 品項列規則。
  台灣 15 張 108 → 112/144（+4 / −0）。品項列規則第一版讓增值税发票 95.4 → 87.6 → 限制成「欄頭下第一列、排除總計類」→ 回歸全部不變
  （KV ocr / gt、固定欄位 5 個資料集 0 / 0、師大 137）；補候選字後增值税发票 0 個被換、師大 2 個（真的讀錯）、分數不變。
- [run] 129 低解析度：lowres_exp.py（開發集 SROIE / CORD / WildReceipt 各 30 份 ＋ 台灣 15，s = 1 / 0.5 / 0.35 × k = 1 / 2 / 3，E1 文字召回）背景執行中。
  開發集原生字高中位數：SROIE 34、CORD 43、增值税发票 46、台灣 15 張 23（p10 17）、WildReceipt 22（p10 14）px。
- [run] 132a 凍結 Phase 20 版：frozen/p20_webapp（output\webapp 複製，55 檔 822.5 MB，sha256 清單 frozen/p20_webapp.sha256）
  → run_test.py 在背景跑測試集（test_runs/p20；輸出在 Phase 21 版也跑完前不看）。
- [done] 130 ④ 勾選框 webapp/checkbox.py（純幾何、零 VLM）：暗度圖（閉運算背景 − 灰階）→ 方框（積分影像、四邊 ≥ 60%、0.45–1.0 字高）
  → 空框成組（union-find）→ 手畫證據（色度差 ≥ 12 或筆畫拉出框外、不在 OCR 行框裡；框左側筆色墨水）→ 選項文字（框後第一個 OCR 行、雙語下一行）
  → assign：組的第一個框左邊 / 正上方最近的 key，而且要是選項型（起程站、票種、付款方式、…別 / …種 / …類 / …方式）。
  方框搜尋先用上邊篩 ＋ 格子 NMS：每頁 5–6 s → 台灣 15 頁共 6 s（偵測結果不變）。
  schema：kv_pairs 套勾選（how = checkbox）、課稅別（layout 的幾何勾選）→「課稅別 → 應稅」、拿掉「稅率 → 免稅」這種選項名稱當值的配對、
  起訖站的雙語值 →中文站名。eval_tw21 加等價規則（GT「選項 → V」＝ 系統「群組標籤 → 選項」；測試集評分前加上）。
  台灣 15 張：112 → 114/144、85 → 86/108（+3 / −0：起程站 → 板橋 BAQ、應稅 V、from = 板橋）；CHECKBOX=0 與 tw15_kf5 完全相同。
  開發集誤報：台灣 15 有勾 3（1 對：板橋；2 錯：台師大「四邊」、三聯式「北市」章）、師大 1 錯（「銀貨兩訖」章）→ 選項型 key 的保護擋掉（配對不變）。
- [done] 129 ③ 低解析度：受控格點（s × k）→ 依字高分組 → 規則 runner.upscale_factor（h < 14 px → 放大 min(2, 3200 / 長邊)，k < 1.25 不做）；
  原生解析度回歸 reg_upscale.py（WildReceipt 131 → 138、p = 0.092；FATURA 195 → 189、p = 0.109；觸發頁慢 40–60 %）；
  正式規則驗證（s = 0.5：WildReceipt 71.5 → 76.8、台灣 15 59.6 → 61.7；s = 0.35：CORD 84.3 → 90.1）→ **預設開**（測試集之前決定，findings ③）。
- [done] 130 ④ 回歸補完：固定欄位 5 個資料集 P21CB vs P21KF 逐項相同（18,887 項）。
- [done] 132b 凍結 Phase 21 版：make_bundle（--no-runtime --no-torch-wheel）→ frozen/p21_webapp（202 檔 847.9 MB、sha256 清單 frozen/p21_webapp.sha256、.py 與 webapp/ 相同）。
- [run] 132c 測試集（預先登記）：test_runs/p21（預設）、test_runs/p21_noup（UPSCALE=0 消融）背景平行執行。
- [待] 使用者新要求（2026-12-10 收到，實驗結束後做）：專案名 AxiomOCR；簡報加「模型輸出格式」頁；.gitignore → git init（main）→ README / requirements
  → gh repo create wadePTCZ/AxiomOCR --private → push；HF 上傳 E1 / E1b / E2 / E3 / E4 / E5 / E6（private、排除 checkpoint-*、model card）→ 列出網址。
- [done] 136a 簡報：build_phase21.py（第 22 節 Phase 21，11 頁：協定、①–⑤、測試集結果、輸出格式、發佈、合計）＋ 總結（第 23 節）的
  預期 vs 實際（Phase 21）、結論（3 / 3）、限制（Phase 21）、新的下一步；封面 AxiomOCR、時間線加 Phase 21、一頁摘要加結論 8、取捨總表加 Phase 21 列。
  試建 248 頁（scratchpad），測試集的數字在評分前顯示「評分中」。
- [done] 137a git init -b main（core.quotepath false）；.gitignore 例外：webapp/samples 的合成範例（png / pdf，demo 與 README 用到）。
  候選 226 檔 2.86 MB（＋ 合成範例約 5.5 MB）、沒有 > 10 MB 的檔；參考資料 / 測試集 GT / output / .vscode 確認被忽略。
- [done] 132c 測試集（預先登記，2026-12-10 03:43 跑完、03:46 評分）：40 張、0 失敗。eval_test.json ＋ test_compare*.json：
  **主要 P20 → P21：配對 134 → 135 / 356（37.6 → 37.9%，+1 / −0，p = 1，Δ +0.3 點 [+0.0, +1.0]）、核銷欄位 178 → 178 / 306（58.2%）**；
  消融 P21 UPSCALE=0 與預設逐項相同。分層配對 S1 38 → 39 / 80、S2 59 / 133、S3 29 / 127、S4 8 / 16。
  → Phase 21 的方法在新單據上沒有效果；開發集 79.2% vs 測試集 37.9%（欄位 79.6% vs 58.2%）。
- [done] 132d 事後分析（看了輸出之後；不改結果）：放大 0 / 40 頁觸發（行高中位數 ≥ 18 px）；勾選框沒有產生配對；
  OCR 讀得到值 96.1%（開發 84.7%）、key 找到 46.1%（開發 89.6%）→ 瓶頸是新格式的 key → value 配對
  （電子發票「賣方：統編」值被清空 9 / 10 張、沒有分隔符號的 inline key、一行多個單字 key、收據的值在別行）。findings §2w ⑥。
- [done] 文件：findings ⑥、research_notes ⑥、README（注意事項 ＋ E4 列）、webapp/README（測試集一列）、HF E4 模型卡的結果。
- [run] 131 ⑤ 量測（機器空閒）：measure.bat 預設 → --cpus 4（scratchpad\run_measure.py，輸出寫檔不經管線）。
- [done] 131 ⑤ 量測（03:51 / 03:58，閒置）：18 核心 LiLT 每頁 9.05 s、高峰 5.12 GB；梯度提升樹 11.17 s、3.57 GB；--cpus 4：19.62 / 19.75 s、5.39 / 3.86 GB；
  LiLT 載入 4.5–6.6 s、+1.5 GB、每頁 115–237 ms → phase21_results/measure_ref*.json / .txt；部署說明 §6、findings ⑤、research_notes ⑤（續）。
- [fix] 136b 一致性檢查第一次（04:00）：(1) 檢查器的 slots 規則太嚴（「不適用」的欄位鍵比較少）→ 規則改成「核心鍵 ＋ na 或 src/conf」、加 --recheck；
  (2) **E6 在新電腦失敗：TritonMissing**（transformers 的靜態 cache 生成會 torch.compile，dev 環境沒有 Triton）→ vlm_reader.read_page 編譯失敗時
  改用不編譯的解碼（結果相同、較慢，印出紀錄；warmup 跳過）。不影響 E1–E5；部署包（CPU，沒有 E6）不受影響。requirements.txt 加註 triton。
- [done] 136c 一致性檢查第二次（04:05–04:16）：**9 / 9 通過**（3 張 × 3 計畫：只有 E1、到 E1b、E1–E6 全部；output_consistency.json）。
  E6 在 log 留下 TritonMissing → 不編譯的解碼後正常；E6 每頁 36–296 s（不編譯）。
  **已知問題（E6，沒有修）**：高鐵乘車證明的 OCRia-1 整頁轉錄陷入重複（「[ ] 主供搭乘證明填寫」350 次），融合把每一行當成補抓的欄位
  → 欄位 478 個（vlm 群組 357）、E6 295 s。格式一致；修法（重複截斷 ＋ 師大 10 張 E6 回歸）列為下一步 #7。findings ⑦、簡報限制 / 下一步、E6 模型卡。
- [fix] 139a HF 第一次上傳（04:09–04:10）：E1 / E2 / E3 成功；E1b / E4 / E5 / E6 被拒（模型卡 YAML 的 license_link 是相對路徑，HF 要 https）
  → make_hf_release.py 改成 https://huggingface.co/<repo>/blob/main/...，重新整理 release_hf → 重傳 E1b（6 s）、E4（210 s）、E5、E6（背景）。
  E6 模型卡加上已知問題（只重寫 README，不動其他檔案）。
- [done] 134 簡報最後建置：249 頁、validate 通過；匯出 2、219–223、230、233、235、236 逐頁檢查（沒有溢出）。限制頁加 E6 重複、下一步加第 7 項。
- [done] 138 GitHub：git add（234 檔、沒有 > 10 MB、密鑰 / email 掃描無）→ commit eb64447 → gh repo create wadePTCZ/AxiomOCR --private --source=. --remote=origin
  → push（Git Credential Manager 跳登入視窗卡住 → 停掉，改用 `git -c credential.helper= -c credential.https://github.com.helper="!gh auth git-credential" push`，
  只影響那一次）。gh api：遠端 main = eb64447、234 檔、private。README 改正：合成 PO 基準集是 Phase 1–5 筆記本產生的（筆記本不進版控）。
- [done] 139 HF 第二次上傳完成：E1b 6 s、E4 210 s、E5 3,166 s（Xet 去重的索引分片下載很慢，約 10 KB/s；實際傳 160 MB）、E6 123 s。
  驗證 7 個模型庫：private、檔案清單與大小和 release_hf 相同（＋ .gitattributes）、沒有 checkpoint-* / runs/、授權 YAML 正確；E6 模型卡有已知問題。
- [done] 140 文件定稿（findings ⑦、research_notes ⑦、task_plan）→ 第二個 commit 推送 → 完成回報。
- [done] 141–144 改為公開（使用者要求）：公開前掃描 → commit 的作者 email 是個人信箱、範例檔有水果店的真實手機 → git plumbing 重建兩個 commit
  （noreply 作者、假號碼 02-0000-0000、舊 SHA 改新）→ force-with-lease 推送（eb64447、7c2003f）；HF 文字檔沒有個資；OCRia-1 授權允許再散布（附授權檔 ＋ 用途限制）。
  gh repo edit --visibility public；HfApi.update_repo_settings(private=False) × 7；7 張模型卡拿掉「私人倉庫」再上傳（各 2–3 s）；
  README、簡報（213、222、223、233、235）的「私人」→「公開」，簡報重建 249 頁、validate 通過、5 頁看過。不帶 token：GitHub 200、HF 7 × 200、權重 302。
- [done] 145 email 洩漏檢查（使用者要求，2026-12-12）：GitHub 目前的歷史（eb64447、7c2003f、7930057）、分支 / tag / PR / release 都只有 noreply；
  **但改寫前的兩個舊 commit（b7c7c2d、31bc162）GitHub 仍用 SHA 對外提供（匿名 HTTP 200，內含個人 email）** → 立即把倉庫改回私人（匿名 404）。
  HF 7 個模型庫：commit 的 email 只有 HF noreply 與 system@huggingface.co；所有版本的文字檔都沒有該 email（含陽性對照）→ 維持公開。
  本倉庫的 git 身分改成 noreply（--local）。要徹底清掉 GitHub 上的舊物件：刪除倉庫後用乾淨的歷史重建（gh 缺 delete_repo 權限，需使用者授權），或請 GitHub Support 清除。
- [done] 146 GitHub 重建（使用者授權 delete_repo 後，2026-12-12）：gh repo delete → gh repo create WadePTCZ/AxiomOCR --public（同名、同描述）→ 推送乾淨的本機歷史
  （eb64447 → 7c2003f → 7930057 → f2b50d7，作者 / committer 全是 noreply，234 檔）。驗證：匿名存取倉庫 200；舊 commit b7c7c2d、31bc162 API 422、網頁 404（完整與短 SHA）；
  新的 4 個 commit 的 .patch 都沒有個人 email。

## Phase 22（2026-12-16 開始）：真實、未知單據上的可靠度
- [start] 使用者貼上 5 項要求（環境檢驗報告的錯誤追查與七類分類、最差樣本熱力圖、決策模型重評、下一步實驗、網頁、RSI 與計分稽核）。
  環境：專案已搬到 Desktop\Workspace\OCR experiment；dev env（Python 3.12.16）；RTX 5060 Ti 16 GB（使用者的伺服器 PID 3748 佔約 9 GB）；PowerPoint 沒開。
- [done] 148 文獻：4 個子代理平行（未見版型 KIE、評測陷阱、OCR 錯誤機制與熱力圖、VLM 仲裁 ＋ RSI），數字對照原文；整合進 findings ③ ④、research_notes Phase 22、簡報。
- [done] 149–150 環境檢驗報告：掃描 PDF（內嵌 200 dpi，管線 150 dpi）；使用者的伺服器 API 重現（E1–E6）＋ trace_page.py 逐段傾印；
  5 個錯的第一個出錯階段：電話 / 傳真 = 偵測（直排框「電傳」）、傳 → 傅 = 單字沒上下文 ＋ 解析度（擾動 648 次：單字 34%、整行 5.6%）、
  「至」= 日期字元集（後處理）、品項 = 金額錨點規則（結構化）、簽名 = 框分數門檻（0.5 時回來，讀成「程」）。E6 把簽名讀成「林◇◇」（編造）。
- [done] 151 計分稽核（strict_eval.py）：測試集 37.9 → 33.7%（嚴格）、精確率 41.8%、整份全對 5%；開發集 79.2 → 69.4%；師大 97.8%（值出現在輸出）vs 85.6%（值對且放對欄位）。
- [done] 152 熱力圖（heatmaps.py、occlusion.py）：環境檢驗報告、第一批 s3_004 / s2_008 / s2_006、開發集三聯式；遮蔽敏感度（傳 / 傅、綉 / 绣）。
- [done] 153a 決策模型（decider_eval.py 三階段、dec_eval.py）：師大 P +2 / −10（p = 0.039）、E5 ±0、E6 +2 / −1；第一批 P 欄位 +9 / −2（p = 0.065）；配對全部不變。
  中途：使用者的伺服器用 /api/admin/shutdown 停掉（GPU）；NTNU 檔名的 CJK 相容字 → NFC 比對。
- [done] 154a 根因修正（kv_link：印刷的整個 key、直排標籤拆開、傳真 key、長框合併；ocr_core：日期字元集加「至」；trad：签 → 簽；schema：非交易單據的品項過濾）
  → 報告 9.5 → 47.6%、第一批 +22 / −0、XFUND +25 / −0、台灣 15 +3 / −0、師大 85.6% 不變。
- [done] 154b 學習的連結器（kv_learned.py、train_kv_linker.py；XFUND-zh train）：XFUND val 9.3 → 27.8%；全面打開時發票精確率 68.7 → 55.7% → 只用在「其他」類，門檻 0.8（開發集選）。
- [done] 154c E6 重複截斷（vlm_reader.py）：高鐵證明補抓 357 → 9；師大 E6 98.4% 不變。
- [done] 155 網頁：首頁 = 上傳辨識、報告頁與 /figs 等移除；setup.bat ＋ deploy/setup_source.ps1：乾淨資料夾實測（uv、套件、torch、HF 下載 E4、po_047 E4 22 / 22）。
- [run] 154d 第二批測試集（PROTOCOL2.md，37 張；GT sha b26378a5…）：P22 凍結（p22_webapp.sha256，70 檔）→ P21 / P22 零 VLM 各一次 ＋ P22 的 E4 / E5 / E6 / E6w / P。
- [done] 154d 第二批測試集（預先登記，2026-12-17 05:46 跑完、評分）：37 張、0 失敗。嚴格配對 P21 35.3% → P22 41.4%（+23 / −0，p = 2.4e-7；Δ +6.1 點 [+2.9, +9.4]）、
  精確率 39.0 → 45.3%、核銷欄位 57.1% 不變、整份全對 5.4% 不變；四層都進步。決策模型（P22）：E5 ±0、E6 / E6w +1 / −2、P +2 / −0（p = 0.5）；配對五個系統相同。
  事後：錯的 221 組 = OCR 沒讀到 8%、讀到但 key 沒配上 70%、值不完全相同 23%。
- [done] 157 文件與簡報：findings §2x ①–⑤、research_notes Phase 22 ①–⑥、README（setup.bat、首頁、Phase 22 的計分與第二批）、webapp/README（Phase 22 表）、部署說明（網址）；
  簡報新增第 23 節 Phase 22（23 頁，含熱力圖、計分稽核、決策模型、第二批），總結改第 24 節（預期 vs 實際、結論、限制、下一步加 Phase 22），一頁摘要改成先放未知單據的嚴格數字；
  建置 274 頁、validate 通過、新頁與改過的頁逐頁看過。使用者的網頁伺服器用新程式重啟（首頁 = 上傳辨識；環境檢驗報告的電話 / 傳真 / 至 / 品項都已修正）。
- [done] 158 同步 GitHub 與 Hugging Face（使用者要求，2026-12-17）：公開前掃描（> 10 MB 0、電話 / 身分證 / email 0）；私人單據上的人名改成「姓 ＋ ○」
  （findings、research_notes、progress、task_plan、build_phase22.py、occlusion.py、schema.py 註解）；phase22_results/frozen/ 不進版控。
  GitHub：commit be60569（noreply）推送。HF：E4 加 webapp_data/kv_linker.pkl（XFUND 訓練 → 模型卡註明 CC BY-NC-SA 4.0、只限非商業）＋ 模型卡；
  E5 模型卡改成「合成 99.70%（欄位位置已知）；真實單據上沒有可量測的效果」；E6 模型卡：重複截斷已修正、第二批 56.8% vs E4 57.1%；E1–E3 沒有變更。
  驗證：7 個都公開、檔案與大小和 release_hf 相同、不登入也下載得到。

## Phase 23（2026-12-17 開始）：零 VLM、全部 key → value、未見版型
- [start] 使用者寫好 24 張的 GT JSON（巢狀語意欄位，210 種路徑、661 個值）；要求先派子代理查文獻、讀完評估可行再實驗；電 / 話 / 傳 的偵測合併不允許。
- [done] 158 文獻（5 個子代理）：偵測 / 成行、繁中辨識、未見版型 key → value、表格 / 品項、合成 / 弱監督 / 評估 → findings §2y ④、research_notes Phase 23。
  本機驗證：PaddleX 只要框高 / 寬 ≥ 1.5 就轉 90°（crop_image_regions.py:206）；OCR.yaml 把模型預設 0.2 / 0.45 / 1.4 蓋成 0.3 / 0.6 / 1.5。
- [done] 160–161 評分器 gt_eval.py（讀得到、字元召回、配對寬鬆 / 嚴格）＋ 成對比較 gt_paired.py；基準（runs/base）：讀得到 87.5%、CR 92.9%、配對 60.2%（嚴格 55.1%）。
  事後評分修正（任何系統改動前）：讀得到看全部輸出、「X (Y)」、NT 金額、期別語意、iso / 翻譯改推論值。
- [done] 「電傳」根因：DB 機率圖兩字之間沒有谷（0.97–1.0）→ 門檻拆不開；開發集 25 頁只有這 1 例，另有 4 個真的直書。
- [done] 162 D1 行重組（webapp/line_form.py ＋ runner.process_page）：環境檢驗報告的 E1 行直接是「電話：(03)5545022~7」「傳真：(03)5545028」；
  4 個直書不動、28 個字距標籤合併。第一次（d1）配對 −1（統一發票二聯式：「全」＋「額」先併成一行 → key_fuzzy 沒有候選字、不能換成「金額」）
  → key_fuzzy.annotate 也給「詞庫認得、但只是形近誤讀寫法」的 key 候選字 → d1b：24 份所有指標 +0 / −0。
  schema 的電話正規式保留號碼範圍 / 分機（「~7」「#12」「轉 123」）。
- [done] D2 偵測參數：box_thresh 0.5（d2_bt050，D1b 程式）配對寬鬆 +1 / −5、嚴格 +1 / −6（Δ −1.0 點 [−2.3, −0.2]）→ 不採用（維持 0.6）。
  （d2_bt045 / d2_model 在改程式時開跑、程式版本不一 → 刪掉，改在 D3 程式上重跑 d3_detmodel / d3_slow）
- [done] D3 一圖多張切分（webapp/doc_split.py ＋ Pipeline.process_image；app.py / run_dev.py 改用 process_image）：
  E1 行的空白溝 ＋ 兩邊相同文字的位移一致（＝ 兩段起點的距離）＋ 只有 2 種相同文字時兩邊都要有日期。
  103 頁（開發 26 ＋ Commons 第一批 40 ＋ 第二批 37）：切對 12、切錯 0、漏 1（s1_013）；規則是看過這些頁之後定的 → 這兩批對切分規則已是開發集。
  使用者 GT（事後 2 版評分器）：配對寬鬆 60.9 → 63.5%（+13 / −0，p = 0.00024）、嚴格 55.1 → 57.4%（+11 / −0，p = 0.001）；配對精確率 68.0 → 67.6%。
- [done] 評分器事後 2：中英並列（「台灣高鐵 Taiwan High Speed Rail」）中文段或英文段都算；新增配對精確率（值是這份 GT 的某個值，下界）。
- [done] D2 其餘偵測參數（D3 程式上）：模型自帶預設 0.2 / 0.45 / 1.4 → 配對 +2 / −24（p = 1e-5，Δ −4.5 點 [−8.2, −1.6]）、讀得到 87.7 → 85.7%；
  score_mode slow → +1 / −6（Δ −1.0 點 [−2.3, −0.2]）、CR +0.33（不顯著）→ 偵測參數全部維持 0.3 / 0.6 / 1.5 / fast（PaddleX 的覆寫在這些單據上比較好）。
- [done] K1 交通票證的內容判型（webapp/transit_kb.py ＋ schema._apply_transit_kb）：英文站名、到站時間、票種 / 旅客別、付款方式（含台鐵「刷 / 支{序號}」）、
  車廂、有效期限、發行日期、高鐵訂位代號；同一類 ≥ 3 種 = 勾選清單不補；高鐵票面沒有業者 → 台灣高鐵。
  開發集（D3 快取、只換 schema）：配對寬鬆 63.5 → 75.6%（+59 / −0，p = 3.5e-18）、嚴格 57.4 → 68.9%（+56 / −0）、配對精確率 67.6 → 72.1%。
  增益全在 4 份車票（規則是看著它們寫的）→ 要在沒看過的車票上驗證（第三批 S4）。
- [run] 163 未見測試：國外 = XFUND ja / fr / it / pt val（200 份、6,091 組；PROTOCOL3.md，GT sha256 已記）；國內 = Commons 第三批（PROTOCOL4.md，下載中）。
  回歸：第二批 37 張用目前的程式重跑（reg/b2_p23）。
- [done] 切分改為沿用整張影像的 E1 行（重新偵測會讓邊緣的字不同：第二批 s4_055「台灣高鐵」→「台灣高」）；買受人區塊的地址不當賣方地址（s2_016）。
  最後候選（runs/d4）：使用者 GT 配對 60.9 → 75.6%（+72 / −0）、嚴格 55.1 → 68.9%、讀得到 87.7 → 88.1%、CR 93.0 → 93.3%；第二批回歸 +0 / −0（配對、欄位）。
- [done] 凍結 P23（phase23_results/frozen/p23_webapp，63 檔，p23_webapp.sha256）；P22 = git HEAD 7d6754e（frozen/p22head）。
- [run] 163 國外未見（PROTOCOL3）：ja 50 份兩個系統各跑完（Paddle CPU 後端、各 10,9xx 秒）；fr 前 23 份同；
  §5 修訂（評分前）：其餘改用 OpenVINO（MODELS_DIR / OCR_ONNX_DIR；同樣權重；2 份 ja 檢查：文字、欄位讀值完全相同，框 ≤ 1 px）。
- [run] 163 國內未見（PROTOCOL4）：Commons 第三批下載 120 張（S1–S3 各 25、S4 45；dHash 重複 0）；獨立的標註子代理看圖建 GT
  （中途碰到使用量上限、03:20 之後續做，每完成一層就存檔）。
- [done] 164（部分）：webapp/README 的 Phase 23 表、research_notes 的實驗紀錄、findings §2y ⑤；簡報 build_phase23.py（第 24 節 12 頁；總結改第 25 節），
  試建 289 頁、新頁逐頁看過（修了 3 處）；未見測試的頁在結果出來後自動填入。
- [done] R1（文獻：解碼時處理簡體字）E1_MERGE=1（整頁 OCR 解碼前把簡體字的機率併到繁體字；E2–E4 本來就有）：開發集 E1 行 1,281 行中改了 5 行，
  逐一看過都是改對（准貨→進貨、被舉→檢舉、其迪→其進、社犯→社記、大迷10箱→大迷紙10箱），但都不是 GT 的值 → 使用者 GT 所有指標 +0 / −0。
  沒有放進凍結的 P23（未見測試不含它）→ 預設仍關；列為下一版的候選（只在開發集驗證過）。
- [done] 163 未見測試（凍結、只跑一次）：
  - 國內第三批（GT sha 9839aee2…，39 份：S1–S3 各 10、S4 9）：嚴格配對 38.9 → 38.9%（+0 / −0）、核銷欄位 55.8 → 55.8%、精確率 51.9 → 45.1%；各層都 +0 / −0。
    事後：多的 47 組全是車票判型、看圖 46 / 47 正確；切開 2 張（都對）。
  - 國外 XFUND 四語 200 份：嚴格配對 14.6 → 14.6%（+0 / −0；ja 6.6、fr 21.3、it 11.1、pt 18.6%）。事後：切分 8 / 200（重複子表單 / 兩頁並排）、行重組 1 處，配對都不變。
  - 結論：開發集的增益沒有轉移；Phase 23 = Phase 22 on 沒看過的單據。
- [done] 164 文件與簡報：findings §2y ⑥–⑧、research_notes、webapp/README；簡報 289 頁（第 24 節 Phase 23 12 頁、總結第 25 節），validate 通過，新頁 / 改過的頁逐頁看過（一頁摘要的溢出已修）。

## Phase 30R（2026-12-18 開始）：在本機復現 Phase 30（依指南重寫）＋ 新樣本評估
- [start] 讀完 Phase30_實驗紀錄與復現指南.md（888 行）與模型架構圖參考（IJCAI-24 能量式框架、Zhang 等的圖修正模組、極座標 vs 直角座標）。
- [done] 165 新樣本 19 份（＋ 出差報告 GT 沒有影像）；dHash：7 份與師大 / 台灣開發集同一張；GPU：RTX 5060 Ti 16 GB；torch 2.15 cu134、transformers 5.23.0；bitsandbytes 沒裝。
  使用者決定：先評估 Phase 22 / 23、再復現；程式依指南重寫（另一台電腦的程式與權重不複製）。
- [done] 166 第一部分：計分器重寫並校準（與 Phase 30 的現行數字相同），凍結後評 P23：E4full KV 29.0 → 29.0%（+0 / −0；新 10 份 25.2 → 25.2%）。
- [run] 167 第二部分：下載完成 LiLT、bert 詞表、XFUND（zh ＋ 6 語 train）、GeoLayoutLM 原始碼；GeoLayoutLM 權重 / Qwen3.5-4B 下載中。
  p30r_lilt.py ＋ re30r.py（方法 A / C）寫完、驗證：段落數 / 連結數 / dev 切分與指南完全相同；GPU 佇列 C1 → A1 → C2 → A2 → C3 開跑（每輪約 27 秒）。
- [done] 167 方法 B：p30r_geo.py ＋ geo30r.py（GeoLayoutLM 原始碼不改；transformers 5 相容層照指南 §6.6）。
  驗證：預訓練權重缺 0 / 多 0；FUNSD RE 權重缺 0 / 多 0 / 無效 0；B1 可訓練 126.2 M / 415.5 M（與指南相同）；XFUND-zh val 的 [UNK] 57.2%（與指南相同）。
  發現並修正：transformers 5 的 BertTokenizerFast(vocab_file=…) 會忽略詞表（只剩 5 個 token、全部 [UNK]）→ 改用 from_pretrained(資料夾) 並加檢查。
- [done] 167 gold 段落（XFUND-zh val，門檻 0.5；指南在括號）：
  C1 no_label 74.1 / 74.7 / 74.4（73.2 / 73.8 / 73.5）、pred 74.8（73.7）、gold 79.5（78.7）、SER 0.891（0.883）；
  B0 77.2 / 35.2 / 48.4（77.0 / 34.6 / 47.7）、pred 44.0（43.6）、gold 52.6、P 94.9（51.9、P 94.8）。都在 ±2 以內。
- [run] B1 與 LiLT 佇列同時在 GPU 上跑（B1 約 4 GB）：B1 第 6 輪 dev no_label 0.44 / gold 0.82（指南：0.40 / 0.85）。re30r.py eval 加存每份的機率（probs_<split>.pt，集成 D 用）。
- [done] 端到端與計分程式：ocr30r.py（XFUND val 的 E1 模式 OCR，凍結 P22、OpenVINO）、pages30r.py（方法 B 用的頁面影像；發票 23 頁、比例 1 或 2 倍、全部一致）、
  e2e30r.py（OCR 行 → kv_learned.segments → 閱讀順序 → 模型 → cand p ≥ 0.1 ＋ SER）、score30r.py（比對函式直接取自凍結的 score_inv.py，先核對 sha256；
  rules / rules+GBDT / E4full 與凍結計分器完全相同：KV 21.4 / 22.3 / 29.0%）、stats30r.py（bootstrap ＋ McNemar）、vlm30r.py。
  C1 在發票（事後、先看）：C1+ser KV 30.9%、E4full[rules+C1+ser] 38.2%（指南的 C2 / C3 是 35.8 / 37.7%）。
- [fix] 機率原本存 float16 → 飽和的機率（0.9996 與 0.9998）變成同分、argmax 換了 key（B0 F1 48.4 → 49.1）。改存 float32（e2e 的候選存完整精度），
  重跑 C1 / B0 eval 後統計與評估器完全相同；bootstrap：C1 74.4 [67.5, 80.6]（指南 73.5 [67.3, 79.2]）、C1 − B0 +26.0 [+19.1, +33.6]、p = 9.8e-139（指南 +25.8、p = 2.4e-135）。
- [done] B1（20 輪、932 s、峰值 4.2 GB；dev no_label 最好 0.558）val：no_label 51.5 / 74.8 / 61.0（指南 36.2 / 64.7 / 46.4）、pred 62.6（31.0）、gold 86.4（83.0，超出 ±2）、SER 0.754。
  比指南的 B1 強很多（尤其不給標籤時）；原本的 geo30.py 不在本機，原因無法查證 → 記為向上的偏差。
- [done] A1 val：no_label 50.0 / 53.4 / 51.6（指南 38.7 / 42.4 / 40.5，超出 ±2；雙仿射頭 40 輪還在爬升，dev 最好 0.433）。
- [done] XFUND val E1 OCR（凍結 P22、OpenVINO CPU，50 份 921 s；3 份被 P22 的切分切成 2 頁）。基準與指南**完全相同**：
  rules 嚴格 27.1 / 8.7 / 13.2、寬鬆 28.3、539 組；rules+GBDT 45.3 / 25.3 / 32.5、寬鬆 49.8、933 組；GT 1,672 組；OCR 上限 92.0%。
- [calib] 方法 B 的 word 切法（指南沒寫）用固定權重的 B0 校準（D / D′ 還沒算之前決定）：每個中日韓字一個 word → XFUND 24.3 / 744 組（指南 28.9 / 973）；
  整段一個 → 28.7 / 998；依空白切 → 28.9 / 992、發票 E4full[rules+B0] KV 37.4%（指南 37.7%）、不含大型 36.1%（36.1%）→ 之後 B0 / B1 / 集成一律依空白切。
- [run] LiLT 佇列拆成兩條平行（A2 → C3；A1 結束後 C2）。平行時每輪秒數不能和指南比。
- [done] 167 復現（非 VLM 部分）完成。gold 段落（val、門檻 0.5；括號 = 指南）：C2 80.2 / 77.5 / 78.9（79.4 / 76.7 / 78.0）、A2 72.2（73.7）、C3 74.9（74.4）、
  D(C2) 87.1 / 78.5 / 82.6 [76.4, 87.9]（86.2 / 78.0 / 81.9 [76.1, 86.8]）；C2 − C1 +4.5 [+2.3, +6.7]（+4.5）、C2 − A2 +6.6 [+3.5, +10.0]（+4.3）、
  C2 − C3 +3.9（+3.6）、D(C2) − C2 +3.7 [+2.0, +5.5]（+3.8）。例外：A1 51.6（40.5）、B1 61.0 / gold 86.4（46.4 / 83.0）→ C1 − A1、C1 − B1 的差距較小。
  端到端 XFUND 嚴格 F1：D 53.3（52.5）、D′ 51.6（50.3）、C2+ser 52.2（51.2）、A2+ser 48.4（48.1）、rules+D 40.9（39.1）；D − 現行 +20.8 [+16.5, +25.7]（+20.1）、
  D − C2+ser +1.1 [−0.1, +2.2]（+1.3 [−0.4, +3.2]）、C2+ser − A2+ser +3.9（+3.2）、D − D′ +1.7（+2.3）。
  發票 E4full KV：rules+D′ 41.4%（41.1%）、rules+D 39.3%（37.9%）、rules+C3+ser 38.5%（37.7%）、rules+C2+ser 37.1%（35.8%）、rules+A2+ser 37.1%（36.1%）；
  E4full[rules+D′] − 現行 +12.5 [+5.1, +16.3]、10 / 0（+12.1 [+3.6, +16.7]、10 / 0）；D′ − D +2.1 [−0.5, +3.6]（指南 +3.2 [+0.3, +4.9]：這裡區間含 0）。
  → 指南 §13.10 的 9 項容許範圍：非 VLM 的 7 項中 6 項符合（B1 gold_label 86.4 超出 ±2，向上）；VLM 2 項見下（都超出 ±3）。檔案：phase30r_results/score_all.json、e2e_stats.json、gold_stats.json。
- [fix] Qwen3.5-4B 下載：Xet 網路錯誤中斷、--include 被當成檔名 → 改 snapshot_download（HF_HUB_DISABLE_XET=1、明確的檔案樣式、重試 6 次）。
- [prereg] 168 延伸：PROTOCOL6.md（訓練前寫定；sha256 c62b2483…，§5 FUNSD 驗證追加後 f4a0d116…）：C2nc（不裁切）、B2（GeoLayoutLM 全模型 ＋ 影像，382.5 M 可訓練）、
  C4（多語、不裁切、24 輪）、VLM16（bf16、XFUND 50 份）；主要比較 C2nc − C2、B2 − B1、D2 − D、E4full[rules+D4] − E4full[rules+D′]、D / D′ − VLM。
  記憶體實測：B2 8.8 GB、LiLT 不裁切最長的文件 9.1 GB（不開 checkpointing）→ LiLT 延伸開 checkpointing，與 B2 平行。佇列 queue_ext.sh（g：B2；l：C2nc → C4）。
- [done] bitsandbytes 0.51.0（--no-deps，不動 torch）：NF4 量化 / Linear4bit 在 5060 Ti 可用 → 指南的 4-bit VLM 也能照原樣跑。
- [done] **GeoLayoutLM 移植驗證**（指南 §12 第 8 點、指南本身沒做）：官方 FUNSD RE 權重在 FUNSD test 50 份，照原版前處理與 linking 評分（funsd30r.py、CPU fp32）
  → P 89.4 / R 89.1 / **F1 89.23**（932 / 1,043 / 1,046），與 checkpoint 檔名的 0.8923 相同 → 相容層、資料轉換、評分都正確。
- [done] Qwen3.5-4B 下載：HF 一直斷線 → 剩下的位元組改從 ModelScope 鏡像分段平行抓（Range），兩個權重檔的 sha256 與 Hugging Face 的 LFS 值相同才改名。
- [done] 168 延伸（PROTOCOL6）已完成的部分：
  - B2（GeoLayoutLM 24 層 ＋ 影像，382.5 M 可訓練；1,390 s、9.2 GB）val no_label 80.6 / 81.8 / **81.2**（B1 61.0、C2 78.9）、gold_label 89.3；
    B2 − B1（gold_label）+2.9 [+1.2, +4.5]、p = 0.002（主要比較 1b：有差）。
  - C2nc（不裁切；3,441 s、3.4 GB）val no_label 82.5 / 78.8 / 80.6；C2nc − C2 +1.8 [+0.3, +3.2]（主要比較 1a：有差）。
  - D2 = ENS(C2nc+B2)：gold 85.8 [80.5, 90.3]；D2 − D +3.2 [+1.5, +5.0]、p = 3.3e-05（1c：有差）；端到端 XFUND 嚴格 54.6 vs D 53.3：+1.2 [+0.0, +2.4]（2：下界接近 0）。
  - C4（多語、不裁切、24 輪）與 4-bit VLM 平行訓練中；bf16 VLM 排在 C4 之後（記憶體）。
- [done] 4-bit VLM（指南的設定；bitsandbytes 0.51、GPU 3.08 GB = 指南的 3.07 GiB）發票：V 48.4 / KV 29.8 / macro 28.1 / 不含大型 28.2 / 557 組 / 精確率 67.3
  （指南 43.0 / 26.5 / 23.5 / 23.2 / 532 / 62.6；KV +3.3，略超過指南的 ±3）；每頁中位數 40 s（線性注意力用 PyTorch 參考實作、與 C4 平行）。
- [done] 169（進行中）簡報：build_phase30r.py（第 25 節 11 頁 ＋ 總結第 26 節 3 頁；總結原本的第 25 節改 26），一頁摘要 / 時間線 / 取捨表加 Phase 30R；
  試建 303 頁，新頁逐頁看過（修：標題太長、方法圖加箭頭、比較表標籤、一頁摘要與時間線的溢出）。數字從 summary30r.json 讀，VLM / C4 結果出來後重建。
- [done] C4（多語、不裁切、24 輪；6,257 s、9.3 GB）val no_label 82.3 / 83.9 / 83.1、gold 87.8、SER 0.918；D4 = ENS(C4+B2) gold 86.9。
  主要比較 3（發票）E4full[rules+D4] − [rules+D′] −0.2 [−1.6, +2.6]、3 / 3 → 沒有差別。發票上各集成 39.6–42.4%。
- [fix] 4-bit VLM 與 C4 同時跑：GPU 16 GB 用滿 → Windows 溢到系統記憶體，兩邊都慢 4 倍以上（C4 一輪 944 s、VLM 一份 XFUND 5–9 分鐘）
  → 停 VLM（每份存檔、可續跑），C4 單獨跑完再接著跑 VLM（queue_vlm3.sh）。單獨時 4-bit VLM 一份 XFUND 45–107 s。
- [done] 4-bit VLM XFUND 前 20 份（檔名排序，同指南）：嚴格 51.2 / 41.1 / **45.6**、寬鬆 51.7、553 組（指南 61.3 / 44.6 / 51.6、58.2）→ −6.0，超出 ±3。
  同 20 份的其他系統都與指南相符：現行 28.1（28.1）、C2+ser 50.4（49.8）、D 52.5（52.7）、D′ 49.7（49.7）。
  D − VLM 4-bit +6.9 [−6.3, +22.7]（指南 +1.1 [−10.4, +14.6]）→ 結論相同：沒有可分辨的差別；現行 − VLM −17.4 [−29.2, −4.8]（−23.5）。
  檢查：不是解析的問題（沒有截斷；寬鬆解析 553 組、嚴格 542 組，3 頁不是合法 JSON 也救回）→ VLM 本身的輸出不同（量化 kernel、硬體、線性注意力的參考實作）。
- [done] bf16 VLM（Qwen3.5-4B，GPU 8.46 GB）：發票 KV 31.9%（精確率 75.0%）、XFUND 50 份嚴格 50.9%（P 61.6 / R 43.4）。
  主要比較 4：XFUND D − VLM bf16 +2.4 [−3.7, +8.7]（沒有差別）；發票 rules+D′ − VLM bf16 +9.5 [+3.2, +20.0]、13 / 4（有差）。
- [done] 最後計分：score_all.json（10 個模型、10 組集成、2 個 VLM）、gold_stats.json、e2e_stats.json、summary30r.json（table30r.py）。
- [done] 169 簡報重建 303 頁（第 25 節 Phase 30R 11 頁、總結第 26 節）、validate 通過；新頁逐頁看過（VLM 50 份那欄 4-bit 只跑 20 份 → 不填；逐份圖只放 3 個系統；
  「預期 vs 實際」改成 9 項中 6 項符合）。README 加 Phase 30R 一段；research_notes、findings §2z ②③。

## 2026-12-19 Phase 32（使用者：PaddleOCR 更新與評估、部署最好的組合、全部資料集訓練）
- [plan] task_plan.md 170–181；findings §3a。GPU 在（RTX 5060 Ti，0 MiB 使用中）、18 個邏輯 CPU、RAM 31.5 GB、D: 920 GB 可用。
- [done] 套件現況：paddleocr / paddlex 3.8.0 有新版；逐檔比對 → 傳統 OCR 的程式沒變（新增 PaddleOCR-VL-1.8、PP-DocLayoutV4）。PP-OCRv6 medium 已是最大。
- [done] 「最好的組合」= E4full[rules+D4]（發票與 D′ 相同、XFUND +3.0）→ 部署 D4。
- [done] 170 升級：dev 環境、部署包 py312 / py312gpu（uv、--no-deps；不降 opencv 5.1）、四個需求檔 → paddleocr / paddlex 3.8.0。
  回歸 13 頁（發票、師大、CORD、WildReceipt、SROIE、XFUND）：3.7.2 vs 3.8.0 的 OCR 行（框 ＋ 文字 ＋ 分數）**逐字相同**；部署包 py312 = 開發環境（13 / 13）；
  py312gpu（Paddle GPU）文字 13 / 13 相同、框或順序 4 / 13 有小差、快 4.6 倍（17 s vs 79 s）。
- [done] 172 部署 D4：output/E4_constraint_solver/kv_neural_D4（C4 / B2 fp32 safetensors、逐位元同 30R 的 best.pt、manifest ＋ 模型卡、非商業）；
  webapp/kv_neural.py（推論 ＋ 集成 ＋ rules+D4 補配對）、kv_neural_worker.py（沒有 torch 的程序用）、third_party/geolayoutlm（Apache-2.0，與上游逐字相同）；
  runner：每頁算一次（E1 / E4 路徑；release_engine 一起放掉；torch_before_paddle 也涵蓋 D4）；schema：kv_out 的梯度提升樹配對換成 D4 補的配對（固定欄位不動）；
  網頁的配對方式標籤加 neural / learned / checkbox / type。
- [done] 173a 移植等價（verify_d4_port.py，30R 的 19 份發票 23 頁、同一份 OCR 與 PNG）：GPU bf16 → 段落 23 / 23、B2 候選逐位元相同、
  C4 候選最大差 0.004、**解碼後的配對 628 / 628 完全相同（23 / 23 頁）**。CPU fp32 → 593 / 628 相同（RFE 只精修 ≥ 0.5 的配對，數值差會跨門檻）
  → 加 KV_NEURAL_CPU_BF16 選項（待測）。
- [done] 174 manifest32：13 個資料集 / 語言，train 4,699 / val 481 / test 1,630；去重 185 張（dHash 候選 ＋ 寬 512 px 筆畫差 < 1%；
  第一版的 64 位元 dHash 把同版型的不同文件也當重複 → 改）；CORD 三個切分各自從 00000 編號 → id 加切分前綴。XFUND 其他 6 語的影像下載（gh release）。
- [run] 175 OCR：train / val 5,180 張（py312gpu、約 1.4 s / 張）；test 1,630 張（CPU、e1 模式，先停、之後續跑）。
- [done] 176（部分）gt32.py（統一的實體 / 欄位表 29 類 / 連結 / 品項列）、align32.py（GT → OCR 段落；一頁多張切開的頁面重算範圍；
  OCR 框比 GT 緊框大的情況）。XFUND val 的覆蓋率：實體 89–97%、連結 84–96%、段落有標籤 93–99%。
- [prereg] 177 PROTOCOL7.md（sha256 04c405c3…）：M1（LiLT 多工）、M2（GeoLayoutLM）、NEW = ENS(M1+M2)+ser、NEW+typed；主要比較 3 個；部署規則。
- [done] 173 系統層級（score_sys_inv.py）：開發環境 KV_NEURAL 0 → 1：E4full KV 29.0 → 40.9%（+12.0 [+4.2, +16.4]、75 / 1、9 / 0 份）、
  與 30R 離線的 41.3% 逐項 616 / 618 相同；固定欄位 23 / 23 頁不變；GPU 每頁 0.18 s。部署包 GPU 模式（py312gpu ＋ worker py312）：29.0 → 40.9%（同）、
  每頁 0.21 s。deploy/make_bundle.py --no-runtime；webapp/README、output/README（＋ make_output.py 的範本）加 Phase 32；output/README 的「沒有任何類神經網路
  是本專案訓練的」改成列出例外（LiLT 店名、D4）。CPU bf16（想更接近 GPU）太慢 → 拿掉這個選項，CPU 維持 fp32。
- [done] 171a 準備：PaddleOCR-VL-1.8 的管線要 paddlex[ocr] 的額外套件 → 裝在 D:\p32\vl18\site（不改部署包的 runtime）；
  Hugging Face 的 Xet 大檔下載又停住 → ModelScope 分段（sha256 與 HF 相同，dl_vl18.py）。VL 管線一跑就把 GPU 16 GB 佔滿 → 剩下兩組排到訓練之後。
- [fix] align32 的 FATURA 連結：同一區域裡每個 key 連到每個值（Tel: → 買方名字…，42,510 個連結）→ 改成「key → 自己那一行的值；
  區域的標籤 key → 下面沒有 key 的值行」；買方區域的 Tel / Email / Site → buyer.other。重新對齊 train / val。
- [done] 訓練前的覆蓋率（train ＋ val，修正前）：XFUND 實體 89–95% / 連結 84–93%、FUNSD 87 / 84%、CORD 85 / 89%、WildReceipt 85 / 84%、
  SROIE 行 95%、FATURA 區域 97%、增值税发票 86 / 85%。
- [run] queue3：（等 inv 的 VL ＋ 重新對齊）→ test OCR 續跑 → M1 → M2 → VL 剩下的兩組。
- [done] 171b 文件前處理 A/B（112 張照片、4,370 個 GT 值）：文件方向 −23、UVDoc +40 / −103、文字行方向 +1 / −86、全開 +37 / −135 → 都不加。
- [done] 173 沒有 GPU（CPU fp32）的 D4：19 份發票 E4full KV 40.6%（GPU 41.3%，614 / 618 項相同）。
- [fix] 部署：kv_neural_worker 的生命週期 —— run_unseen 結束時沒有關 worker → 留在 GPU（5 GB）；ctl.py stop 也清 8003、server_ctl.ps1 也關 kv_neural_worker；
  部署包重新同步。test OCR 本來用網頁的 E1（會載入 D4）→ 改 KV_NEURAL=0 重跑；之後改成只要行的模式（eval32 只用段落），快 3–5 倍。
- [run] M1 第 1 輪（4,195 份 / 輪，約 0.4 s / 份）；VL-1.8：管線的 VL 辨識批次預設 −1（整頁一起）→ 16 GB 佔滿 → 改 8、排到訓練之後；queue4 = test（只跑一次）。
- [note] 事後的診斷（val，不是主要比較）：部署中的 C4 在同一份 val（OCR 段落、遮罩內、不看角色）的連結 F1：XFUND 0.62–0.89（ja–pt 的 val 是 C4 訓練過的 XFUND train 文件 → 偏高；
  zh 的 val = 30R 的 dev、C4 沒訓練過 → 0.62）、FUNSD 0.66（沒看過）、CORD 0.40、FATURA 0.84、增值税发票 0.78、WildReceipt 0.31。
  M1 第 2 輪：XFUND 0.34–0.46、FUNSD 0.37、CORD 0.91、FATURA 0.99、增值税发票 0.91、WildReceipt 0.50 → 收據 / 發票遠勝、表單還落後（每輪 XFUND 只佔約 1 / 4）。
  主要比較 1 的 10 個資料集有 8 個是表單（XFUND 7 ＋ FUNSD）→ 結果取決於 M1 在表單上能不能追上。
- [done] 173（描述）台灣開發集（Phase 23 的 24 份，規則看過）：D4 關 → 開 key → value 對 369 → 369（+0 / −0）、配對 314 → 415、精確率 72.0 → 61.4%（−10.5 [−17.7, −4.0]）。
- [wip] 181 簡報：build_phase32.py（第 26 節 12 頁 ＋ 總結第 27 節的預期 / 結論 / 限制 / 下一步；第 26 節原本的總結改 27）、refs 126（PaddleOCR-VL-1.8）、
  時間線 22 格、取捨表加 Phase 32；試建 318 頁、套件 / 前處理 / 部署 / 資料 / PROTOCOL7 / 時間線 / 取捨表逐頁看過（修：CPU 分數讀錯層、標題）。訓練與 test 的頁等結果。
- [done] 178 M1（LiLT 多工，8 輪，10,058 s、峰值 4.71 GB）：val 選擇指標 0.382 → 0.642 → 0.690 → 0.721 → 0.743 → 0.775 → 0.782 → **0.788**（第 8 輪）；
  第 8 輪 val：XFUND 連結 0.51–0.70、FUNSD 0.56、CORD 0.96、FATURA 1.00、WildReceipt 0.77；欄位 CORD 0.97、FATURA 0.97 …（D:/p32/logs/M1_final_val.txt）。
  D4 的 C4 / B2 test 預測先做（D4 早就凍結；分數等 M1 / M2 都凍結才算）。M2 接著訓練（queue3），之後 queue5 做 test。
- [done] 178 M2（GeoLayoutLM-large，6 輪，5,466 s、峰值 4.94 GB）：val 選擇指標 0.401 → 0.490 → 0.507 → 0.537 → 0.551 → **0.574**（第 6 輪）；
  第 6 輪 val 連結：XFUND 0.35–0.50、FUNSD 0.48、CORD 0.91、FATURA 0.97、增值税发票 1.00、WildReceipt 0.52 → 表單上遠低於 M1（bert-base-uncased 詞表，非英文大多 [UNK]）。
- [done] 171d 印章文字辨識：台灣 24 份的章 / 簽名類 31 個值 15 → 15（預設、整頁兩種都沒有多讀到）→ 不加。表格辨識沒有做（要接進品項邏輯才能公平量）。
- [run] VL-1.8（批次 8）：台灣 24 份每份 6–16 s；接著 XFUND-zh 50 份 → queue5（M1 / M2 的 test 預測 → 計分 → VL 的發票 19 份）。
- [done] 179 test（只跑一次）：主要比較 1 NEW − D4 +3.5 [+2.7, +4.4]（CORD +39.8、表單 D4 稍好）；2 發票 +3.1 [−2.8, +6.6]；3 typed +0.5 [0.0, +1.7]。
  → 依 PROTOCOL7：部署 NEW（取代 D4），typed 不開。30R 的計分器交叉檢查：E4full[rules+NEW] 44.3%、XFUND-zh NEW 52.2 / D4 54.6（與 test 相同）。
- [done] 180 部署 NEW：export_new.py（kv_neural_NEW；D4 的 manifest 補 c_model / b_model）；kv_neural 依 manifest 載入、KV_NEURAL_MODEL=auto / NEW / D4；
  runner 的計時標籤、網頁的配對方式標籤改成不寫死 D4。驗證：GPU 641 / 641 配對相同；網頁 19 份發票 44.3%（關 29.0、D4 40.9），與離線逐項 618 / 618 相同；
  部署包 worker 634 / 641、每頁 0.29 s；部署包重新同步。
- [done] 171a VL-1.8：單獨讀得比 PP-OCRv6 少（發票 65.3 vs 81.7、台灣 64.9 vs 68.4、XFUND-zh 86.9 vs 90.0%）；聯集 +5–6 點；每份 15–27 s → 不放進預設管線。
- [run] 台灣開發集（Phase 23 的 24 份）用 NEW 跑一次（描述）。
- [done] 台灣開發集（描述）用 NEW：KV 不變、配對精確率 72.0 → 60.0%（D4 61.4%，NEW − D4 −1.5 [−3.9, +1.6]）。
- [done] 181 簡報重建 318 頁（第 26 節 Phase 32、總結第 27 節；一頁摘要改用 Phase 32 的數字：19 份發票 29.0 → 44.3%、連結 +3.5、CORD 69.2%、3.8.0）；
  validate 通過；改過的頁逐頁看過（修：分節頁的目錄超出頁面、部署流程圖寫死 D4、時間線的說明換行壓到頁碼、取捨表與預期表加 NEW）。
  webapp / output 的 README、make_output.py 範本、專案 README、findings §3a、research_notes 都更新；部署包重新同步。沒有 commit / push。
- [done] 修正 start.bat（2026-12-19）：原因是我先前用 Python 改 webapp/server_ctl.ps1（加停 kv_neural worker）時把 UTF-8 BOM 拿掉了，
  Windows PowerShell 5.1 把中文當 cp950 讀 → 第 81、117 行語法錯誤 → start.bat / stop.bat 都失敗。補回 BOM（解析 0 錯誤）。
  另外 start.bat / stop.bat 的 timeout 改用 %SystemRoot%\System32\timeout.exe 並以 exit /b 0 結尾（PATH 上的 Git timeout 參數不同、沒有主控台時 timeout.exe 會失敗）。
  驗證：start → health → 送一份工作（NEW on cuda，22 個 neural 配對）→ stop，兩支 exit 0，GPU 0 MiB。
- [done] Phase 32b（2026-12-19）：setup.bat 之後仍是 CPU 模式 → 根目錄 setup.bat 只建 webapp\.venv（CPU 版 PaddleOCR ＋ CUDA torch），
  server_ctl.ps1 只認 %LOCALAPPDATA%\ocr-experiment\py312gpu → 改成沒有時用 output\runtime\py312gpu ＋ webapp\.venv（torch worker）；黃字提示改正。
  連結器 worker 在 .venv 載入失敗（No module named 'timm'：requirements.txt 漏了 NEW 的 M2 需要的 timm）→ 根目錄與 webapp 的 requirements.txt 加 timm==1.0.31、.venv 補裝（--no-deps，torch 仍是 cu130）。
  E4 的連結器固定 NEW（KV_NEURAL_MODEL 預設 NEW，不再自動退回 D4）；runner 註解、README、findings、模型卡更新。
  使用者中途要求「固定核銷欄位全部移除、只用 key → value」，隨即改口「核銷固定欄位保留」→ 沒有改。
  驗證（GPU 模式、output\runtime\py312gpu ＋ .venv worker）：zh_val_0 → NEW on cuda 29 對、schema 30 對（22 neural，與 CPU 模式相同）；
  第一頁 42 s（含 worker 啟動與載入 18 s）、第二頁連結器 0.76 s（87 對）；部署包同步（make_bundle --no-runtime --no-torch-wheel）。
- [done] 187 同步（使用者要求「同步更新到 GitHub 和 Huggingface」，2026-12-19）：公開前掃描（新增行 ＋ 71 個新檔 ＋ HF 文字檔）：email / 手機 / 身分證 / 發票號碼 / 統編 / 帳號名稱 / 權杖 0；
  私人 GT（59 個檔、5,577 個值）逐字比對 → 只有通用詞、公開機構名稱，與 Phase 22 已公開的檢驗公司電話；使用者車票的日期 / 時刻 / 票價 / 刷卡序號（transit_kb.py、build_phase23.py 的例子）改成 hh:mm / NT$xxx / nnnn / YYYY/MM/DD。
  setup.bat（14:13）用 hf download 把 HF 的 E4 下載進 output/E4_constraint_solver → README.md 被模型卡覆蓋（從模型卡的「部署包說明」還原）、多了 .cache / webapp_data / .gitattributes
  → make_hf_release.py 跳過它們、排除 kv_neural_D4（固定 NEW）、E4 模型卡加 kv_neural_NEW 一節（CC BY-NC-SA 4.0、非商業、訓練資料、使用者單據只當測試）。
  HF 逐檔比對：E1 / E1b / E2 / E3 / E5 / E6 完全相同（不上傳）；E4 新增 kv_neural_NEW 11 檔（2.7 GB）＋ 模型卡。
  GitHub：commit f5b2b91（noreply 作者 / 提交者，98 檔）推送、倉庫公開。HF：E4 commit 92b76d1（349 s）；線上 47 檔與 release_hf 逐檔 hash 相同、仍公開、
  不登入取得 M1（1.09 GB）/ M2（1.55 GB）/ manifest 都成功；其他 6 個模型庫沒有變更。伺服器留在 GPU 模式執行（output\runtime\py312gpu ＋ .venv worker）。
- [start] Phase 33（2026-12-23）：目標 = 沒看過的國內 / 外單據 key → value 配對 ≥ 90%。專案已搬到 D:\Workspace\OCR experiment（HEAD 6177e97、工作樹乾淨），GPU 空閒。
  讀完 Phase 32 的 gt32 / align32 / train32 / eval32 與 kv_neural 的段落切法 → 先看到一個結構上的上限：一個 OCR 行 = 一段，
  多行的 key / 值與「同一行沒有冒號的 key ＋ 值」在嚴格比對下永遠是錯的。下一步：188 損失分解（只用 train / val）＋ 189 文獻（5 個 agent）。
- [done] 188 損失分解（decomp33.py / ocrerr33.py，train ＋ val）→ findings §3b ①。重點：「一行 = 一段」的結構讓表單的嚴格召回率上限只有 40–64%；
  OCR 逐字全對的配對只有 60–85% → 嚴格 90% 在表單上做不到（與配對模型無關）；容錯上限 87–96%。
- [done] 189 文獻（5 個 agent）→ findings §3b ④。沒有任何公開結果在沒看過的表單、自己讀字時達到 90%；最有希望的方向 = 行內切分 ＋ 多行合併 ＋ 連結聯合訓練（PEneo），骨幹用拿掉因果遮罩的 LLM。
- [done] 指標程式 metric33.py（嚴格 / 內容 / 配對）、eval33.py；NEW 的 val 起點：8 個表單 42.9 / 58.0 / 64.0。
- [done] 字元層級的標籤轉移 align33.py（14 個程序 37 秒）：兩端都對到的 GT 配對 96–100%（Phase 32：85–93%）。
- [done] 新模型 kvllm33.py：Qwen3-VL-4B 的文字模型當編碼器（雙向注意力 ＋ LoRA ＋ 版面嵌入）＋ 切分 / 角色 / 欄位 / 合併 / 連結五個頭；不生成文字，輸出一定是 OCR 行的字元區間。
- [run] L1 訓練（21:32 開始，5 輪，約 85 分鐘）；國內第四批 166 張下載完，兩個 agent 只看圖標註中（PROTOCOL8 §A 在下載前寫定）。
- [fix] SIBR 的 OCR 用 CPU 每張 25 秒（4 個程序還吃 16 GB 記憶體）→ 停掉，改用部署包的 GPU 版（py312gpu，單獨跑約 2 秒；與訓練同時跑約 4 秒）。
- [done] 轉換 KVP10k（2,682 頁、872 個網域、24,860 個連結；同網域不跨 train / val）與 NAF（803 份、17,020 個連結）→ extra33.py；align33.py 加 --items（自帶 GT、只有框的標註）。
- [done] 191 國內 test（第四批）標註完、凍結：60 份（每層 15）、642 組（39 組空欄位不計）；sha256 記在 PROTOCOL8 §A.5。§B–F（指標、資料切分、選模型規則、test 統計、部署規則）在第一個新模型有任何 val 分數之前寫定。
- [fix] L1 停掉（只跑了一輪的一半）：同時跑 GPU 版 OCR 會把 16 GB 顯示記憶體塞爆、兩邊都慢好幾倍 → 先把 OCR 跑完，改用全部資料重新開始（A1）。
- [done] SIBR：OCR ＋ 對齊（train 560 / val 40；兩端都對到 90.7%，醫療單據照片模糊、蓋章）；KVP10k 用資料集自帶的 OCR 字詞湊成行（不用 GPU），對齊 96.8%。
- [run] A1：Qwen3-VL-4B 前 28 層、LoRA r32、全部資料 8,082 頁，每輪約 3,500 份、4 輪，21:58 開始（每份約 0.37 秒，約 90 分鐘）。
  （不重算梯度的設定在 16 GB 放不下：每個 token 要約 4.5 MB。）
- [done] 對照組在新驗證集（同一份 OCR 行）：SIBR 內容 F1 46.7（連結器 NEW；加規則反而 35.6）、國內第三批 44.8（部署 = 規則 ＋ NEW；只有規則 47.5）。
- [done] 錯誤分類 err33.py：NEW 在表單上掉的分只有 2–8% 是 OCR 讀錯，其他都是切分 / 角色 / 連結 → 模型是主要的瓶頸；SIBR 有 17% 是 OCR。
- [found] 國內四批照片都是用 Commons 的標準縮圖寬度下載的（810 × 1440 → 500 × 889，字高剩六成）→ 先前「沒看過的台灣單據」的分數被低估；改抓原圖（伺服器限流很嚴，45 秒一張，背景跑）。
  PROTOCOL8 §A.5b 在任何系統讀第四批之前寫定修訂：主要結果用原圖，縮圖版本也報。
- [done] 合成台灣單據 synth33.py（3,000 份文字行 ＋ 標籤，不畫影像；電子發票、收銀機發票、手開發票 / 收據、車票、簽單、醫療收據、帳單、規費、一般表單）；擾動加「只留一段」「切行變化」（驗證：28,013 個實體的文字都沒變）。
- [fix] A1 停掉（22:22，跑了一輪）：第一輪 val 只有 24.8（部署中的 58.2）。原因是我設計的錯：版面嵌入直接加在文字嵌入上、學習率 1e-3，
  一輪後版面向量的長度 12.7、文字嵌入只有 1.08 → 文字內容被蓋掉，角色判斷學不起來（角色 loss 停在 1.5）。
  改成：版面向量先正規化成單位長度，乘上有上限的可學係數（≤ 文字嵌入長度的一半），學習率與 LoRA 相同。先用小規模的對照實驗（同一份資料、同樣份數）比較設計，再跑完整訓練。
- [done] 第二個辨識器（OpenOCRv2）與字典修 key 的上限分析 → findings §3b ⑤。
- [done] kvllm33.py 改版：每行前面加分隔 token（換列 = 換行、同列 = tab）並帶這一行的版面嵌入；版面 / 影像嵌入都正規化、有上限；
  影像改成「每個 token 在自己的位置取樣凍結視覺塔的特徵」（--vis roi，序列不變長；另有 --vis tok = 影像 token 接在前面）；影像跟著擾動一起平移 / 縮放 / 裁切（畫框檢查過 6 種來源）；--causal k = 前 k 層保留因果遮罩。
  驗證（小模型、CPU）：整批與單份輸出相同（差 < 2e-6）、影像切塊與官方處理器相同（差 6e-8）、三種模式的 loss 都是有限值。
- [done] imgcache33.py：8,652 頁影像縮成長邊 ≤ 1600 存 D:/p33/img（頁面比例全部相符）。
- [done] SIBR test 其餘 338 張 OCR（GPU，2 個分片 166 秒）、對齊（兩端都對到 90.6%）→ D:/p33/extra/sibr/aligned/test.jsonl（還沒有任何配對系統讀過）。
- [run] 小規模對照（各看 1,600 份：表單 ＋ SIBR ＋ CORD ＋ 國內 b1/b2）：P0 = 一維位置、P1 = 二維位置、P2 = 二維 ＋ 影像 1280 roi、P3 = 二維 ＋ 前 14 層因果。
- [run] P0（修正版面嵌入 ＋ 分隔 token、一維位置）：同樣看 400 份，角色 loss 1.58 → 1.03、連結 1.94 → 0.97；看 800 份時已低於 A1 跑完一輪（3,600 份）的 1.16 / 1.06 → 確認 A1 的問題就是版面嵌入。
- [done] 骨幹可換成 EuroBERT-2.1B（Apache-2.0，原本就是雙向、15 種語言含中日歐，9.2 GB）：kvllm33.py 加 is_enc / Rope3（三個軸相同時與原本的旋轉位置完全相同，差 0.0）；小模型測試通過。當集成的第二種骨幹。
- [run] human33.py：獨立標註者（agent）只看圖抄 10 份 val 文件的配對，和資料集的 GT 比 → 估「人」在這些 GT 上能拿幾分（文獻沒有）。
- [done] 檢查 SIBR 的 GT：31,426 個 key → 值連結，95.5% 的值有連結；偶爾有表格只連第一列（標註雜訊），不是轉換錯誤。
- [done] P0 的 val（只看 1,600 份 = 12 分鐘訓練）：11 組平均 **62.9**（部署中的 58.2）；8 個表單 45.4 / 62.2 / 67.6（部署 42.9 / 58.0 / 64.0）；SIBR 55.8（46.7）、國內 b3 55.1（44.8；規則 47.5）、CORD 83.3（85.0）。
  主要的錯：沒找到值（德 24%、葡 19%）、值切錯（日 20%、FUNSD 16%）；德文兩欄表單整排錯一格（key 與值差一列）→ 加「第幾近的左 / 右 / 上 / 下鄰」幾何特徵（--ranks 1，單元測試通過）。
- [done] 獨立標註者 vs GT（val 10 份）：內容 74.0 [59.9, 88.4]、嚴格 65.6 → findings §3b ⑥；PROTOCOL8 加 §E2 分歧裁決（test 之前寫定）。
- [fix] 原圖下載改順序：b3、b1、b2 先（val 與訓練要用），b4 最後（只有 test 要用；已下載 22 張）。
- [done] stats33.py（逐資料集 95% 信賴區間、成對差）；在 val 上：P0 − 部署 = +4.6 [+2.6, +6.6]（11 組平均，內容 F1）。合併規則 / NEW 到 P0 沒有幫助（國內 54.7、52.5 vs P0 單獨 55.1）→ 新模型單獨用。
- [done] align_tw33.py --other 1：國內訓練資料沒用到的文字標成 other（b1v3、b2v3；原本的 key / 值 / 連結標籤完全不變），「和沒對到的配對有點像」的不標。原因：P0 在國內單據有 22% 的配對是多抓的。
- [plan] 國內沒標註的照片池（commons_pool.py：S2 111 張、S4 288 張，排除與 test / 使用者樣本相近的）→ 等原圖下載完再抓，用最好的模型自己標弱標籤當額外訓練資料。
- [done] P1（二維位置）的 val：11 組平均 60.9、8 個表單 43.8 / 59.7 / 65.0，低於 P0（一維位置）的 62.9、45.4 / 62.2 / 67.6 → 之後都用一維位置。
  （同樣 1,205 份時角色 loss 0.639 對 0.571、連結 0.752 對 0.667。純文字的 LLM 沒看過「二維的文字位置」，版面資訊由版面嵌入與幾何特徵提供就夠。）
- [fix] 後面的對照改成都用一維位置、直接和 P0 比（pilots3.sh）：P2 = 影像 1280 roi、P4 = 鄰居名次 ＋ 過度切分 ＋ 國內「other」標籤、P3 = 前 14 層因果、P5 = EuroBERT-2.1B。
- [done] rules33.py：從影像抓格線（LSD 線段 ＋ 形態學，每頁約 0.15 秒 CPU，不用模型）→ 每兩段文字之間隔幾條水平 / 垂直線、每段離上下左右的線多近。
  訓練資料的鑑別力：真正的 key–值之間 ≤ 1 條線的佔 83–93%，和其他 key 只有 12–43%（8 個表單資料集）。單元測試：手畫 3 × 2 格子的線數全對；平移 / 縮放 / 裁切後特徵 100% 相同（130 頁 val）。
  全部頁面已預先算好（D:/p33/rules，22 MB）；kvllm33.py 加 --rules 1。
- [done] kvllm33.py 其他修改：外加資料（KVP10k、合成、照片池）開頭多一個「來源」標記 token（標註習慣不同，推論時沒有標記）；--caps 各外加資料集的上限；--init 從既有權重開始；驗證時存機率（調解碼用）。
- [done] ens33.py：支援不同分詞器的集成（切分機率對到字元位置）、測試時擾動（--aff）。
- [done] PROTOCOL8 加 §E3（有把握的配對：門檻只用 val 訂，test 報精確率 ＋ 覆蓋率；test 之前寫定）。
- [run] 對照順序改成 P2（影像 roi）→ P6（鄰居名次 ＋ 過度切分 ＋ 國內 other 標籤 ＋ 格線）→ P4（同 P6 但沒有格線）→ P5（EuroBERT ＋ 格線）。
- [user] 2026-12-23 23:04 使用者訂驗收標準：由我抓幾十～幾百張圖片、看圖做 key → value 的 GT，系統要嚴格抓對其中 9 成（OCR 不能漏框 / 讀錯，讀到的部分嚴格配對 ≥ 9 成）。
  → 新的主要判定寫在 phase33_results/PROTOCOL9.md（國內 = 第四批 60 份，用原圖複核 GT；國外 = Commons 4 層 × 15 份，新抓；嚴格比對；端到端 / 讀字 / 配對分開報）。公開資料集的 test 改成次要結果。
- [done] accept33.py（驗收的計分）。國內 val（第三批 39 份，397 組）的起點：讀字（key 與值都一字不差）縮圖 89.2%、原圖（22 份）88.0%；
  P0 端到端召回 58.9 [50.0, 69.3]、精確 48.3；讀得到時配對正確 66.1%（電子發票 79、統一發票 61、收據 71、車票 36）→ 差距主要在配對，其次是讀字。
- [found] 讀字的錯多半是常見標籤錯一個字（發票金額 → 登票金額、找零 → 找本、單價 → 單佰、收銀員 → 收銀鼻、檢舉貪瀆 → 檢舉貪潛）→ 標籤字典 ＋ CTC 候選字修正。
  多抓的配對（標準廂 → 1、現金 → 成人）= 第一版國內標籤沒教「哪些不是配對」（v3 標籤已補）；車票、收銀機發票的版型固定 → 需要更多國內標註。
- [done] P2（影像 1280 roi、一維位置）val：63.4（P0 62.9）、國內 58.8（55.1）、FUNSD 54.7（49.3）；訓練慢 1.5 倍 → 當集成的第二個模型，不放主力。
- [run] P6 = 鄰居名次 ＋ 過度切分 ＋ 國內 other 標籤 ＋ 格線；國內沒用過的照片（S4 130、S2 57）下載中 → 由 agent 看圖標註當訓練資料；國外候選清單搜尋中。
- [fix] 原圖下載（PID 24996）先停：它觸發的 429 會連縮圖一起拖慢；訓練 / 驗收照片下載完再接著跑（b3 已有 24 張、b4 22 張）。
- [done] P6（鄰居名次 ＋ 過度切分 0.03 ＋ 國內 other 標籤 ＋ 格線）的 val：11 組平均 62.4（P0 62.9、P2 63.4）；8 個表單 44.5 / 61.2 / 65.9；國內 57.6 / 59.9。
  驗收指標（國內第三批，端到端嚴格）：P0 召回 58.9 / 精確 48.3 / F1 53.1；P2 61.0 / 53.2 / 56.8；P6 54.2 / 65.2 / 59.1 → other 標籤讓多抓的變少；表單沒有變好（過度切分讓任務變難、1,600 份不夠）。
- [run] M1 = 主訓練 A（23:28 開始，約 2.5 小時）：11,082 份訓練資料，每輪約 4,000 份 × 6 輪；一維位置 ＋ 鄰居名次 ＋ 過度切分減到 0.01 ＋ 格線 ＋ 來源標記 ＋ 切行擾動；每輪驗證。
- [done] 國外單據照我們的規則重新標註（公開資料集 train 影像）：四份清單 96 張，兩份完成（45 張、900 組）、兩份中途停（21 張可用）→ 合計 66 張、1,120 組，95.4% 在 OCR 行裡對到（anno33.py → D:/p33/tw/intl_train.jsonl）。
- [stop] 標註 agent 被 API 的安全機制中斷（類別 reasoning_extraction，訊息說「看起來像在要求模型交代內部推理」）：國外清單 1、2（Sonnet）、車票 pool_s4_2、pool_s4_3（Opus），加上先前的 pool_s4_0（原因當時不明）。
  處理：中斷的部分不重派、也不自己補；同類的標註 agent 不再派。已轉告使用者（建議開新工作階段、檢查 CLAUDE.md / 技能有沒有類似的字句）。
- [done] align_tw33.py：建標籤的部分抽成 label()（b1–b3 的輸出與原本逐位元組相同）；anno33.py（標註 JSONL → 訓練格式 ＋ 驗收用 GT）。
- [fix] commons_intl.py：圖片資訊的查詢改成依編碼後長度分批（中日韓標題 50 個一批會 HTTP 414）；重新搜尋中。
- [done] PROTOCOL9 補充 a–c（23:30，下載任何一張國外驗收圖之前）：含 □ 的 key 不計、切成多頁時取面積最大的一頁、rank 1–60 保留給驗收而且上傳者不跨兩邊。
- [done] 讀字（22 份有原圖的國內 val，241 組）：縮圖 89.2 → 加標籤字典 91.3；原圖 88.0 → 加標籤字典 90.9（key 92.5、值 97.5）。剩下的錯一半是同一份發票的表頭「品名」沒讀到。
- [done] 國外驗證集（公開資料集 val 影像、照我們的規則）：兩個 agent 各 20 張 → 收 32 份、676 組（不收：個資 5、不是單據 2、套印錯位 1）。OCR 讀字（兩者一字不差）89.7%（key 94.8、值 94.1）。
- [found][fix] 我們規則資料的標籤轉移有三個錯（align_tw33.py），驗收是逐字比對，所以直接扣分：
  (1) 頭尾的標點 / 符號被去掉（$11,150.00 → 11,150.00、NO. → NO、合計(大寫) 少右括號）；(2) 「2021/11/27發行」的發行被連到票面最上方的乘車日期（值寫在標籤前面的情況沒處理）；
  (3) 標籤或值被 OCR 拆成好幾行的對不到（Amount /(RM)、機 / 號、RM / 86.00），只有符號的標籤（#、¥）直接被略過。
  修正後「用標籤解碼」的上限（讀得到時的嚴格配對）：國內第三批 92.1 → 98.3、國外 val 89.4 → 98.5；標籤與 GT 逐字相同：b1 63 → 78%、b2 71 → 81%（剩下的是 OCR 讀錯）。
  公開資料的對齊（align33）檢查過，沒有這個問題（內容相同但逐字不同的多半是 OCR 不輸出勾選框、破折號樣式）。
- [fix] M1 因此重啟兩次（各損失 15、4 分鐘）：23:5x 起用標籤 v6 ＋ 國外標註 66 份 ＋ 固定版型合成 1,500 份（synth33b.py：高鐵 / 台鐵 / 客運 / 收銀機 / ATM）；斷詞在括號處切開（(CO.NO. … ) 不會多帶括號）；5 輪、約 22,000 份。
- [done] kvllm33.py：--sel ours（照驗收指標選模型）、--val_only、--last、--caps 可以指定任何資料集；用舊預測驗證與 accept33 完全相同。ft.sh = 第二階段微調的腳本。
- [done] reread33.py：第二個讀者（Qwen3-VL-4B 原始權重重讀每一行，用 CTC 機率 ＋ 它自己的機率決定要不要換），小模型測試通過，等 GPU。
- [done] PROTOCOL9 補充 d–f：V 的 GT 改由我自己看圖做兩輪（agent 被中斷）；選好超參數後可以把驗證集加進最後的訓練；**系統先凍結我才看 V 的圖**。
- [run] 國外驗收候選：I1 – I4 搜尋完（合格 I3 95、I4 325），rank 1–60 下載中（不看）。
- [done] 2026-12-24 01:52 M1 主訓練完成（22,112 份、2 小時 5 分）：val 11 組平均內容 F1 73.1（部署中 58.2、P0 62.9）；驗收指標 國內第三批 F1 70.4、國外 val 71.8（讀得到時配對 76.6 / 72.7）。詳見 findings §3b ⑨。
- [done] 外文標籤字典（lexfix33.lat_fix）：國外 val 讀字 89.7 → 90.7；加三個限制（長句、只差頭尾數字、3 個字母的短詞不動）；數字修正沒有增益，已刪。
- [done] 國外驗收候選 rank 1–60 × 4 層下載完（240 張，不看）；原圖下載接著跑（b4 → b3 → b1 → b2）。
- [run] 05:35 PaddleOCR-VL-1.8（0.9B）當第二讀者，在 GPU 重讀訓練 / 驗證頁的每一行（reread33.py --model …VL-1.8）。
- [done] 第二讀者 VL-1.8 ＋ 仲裁（λ = 1、τ1 = 0，只用訓練頁選）：讀字率 國內第三批 89.2 → 92.2、國外 val 89.9 → 91.7。fixrec33.py 把修正套到訓練 / 驗證頁並重新對齊（*v6f.jsonl、intl_*f.jsonl）。
- [run] F1 = M1 接第二階段微調（只用照我們規則標註的資料 ＋ 合成，3,300 份）；CPU 比較四種偵測設定；下載 Qwen3.6-35B-A3B（Q4，22 GB，Apache-2.0）準備當第二套系統 / 老師（vlm33.py，本機 llama.cpp，不上傳任何資料）。
- [wait] Commons 原圖被限流（429、等 600 秒一輪）→ 自動重試；國內驗收原圖下載完才開始抓國外訓練照片（rank ≥ 61、上傳者不在驗收集）。
- [done] F1（M1 ＋ 第二階段微調 3,305 份）：國內第三批 F1 68.3、國外 val 72.6（M1 最後一次驗證 70.4 / 71.8）→ 沒有進步；照我們規則的資料只有 143 份，再訓練只是背下來。
  標籤在這 143 份裡看過 ≥ 3 次的抓對 77–78%，沒看過的 47–57% → 下一步的重點是「更多樣、照我們規則的標註」（老師模型）。
- [done] 偵測門檻放低（box_thresh 0.35、thresh 0.2）在驗證頁：國內原圖 88.0 → 89.6、國外 89.3 → 91.0；放大重跑沒有用。要在訓練頁確認後才改設定。
- [fix] CPU 的 OCR 每個程序會吃到 4–5 GB 記憶體 → 改成每 12 張一個程序、同時最多 2 個（ocr_var.sh、sys33.sh）。
- [pause] 2026-12-24 06:03 使用者要求暫停所有程式、釋放 GPU，直到 8 點或說「繼續」。已停、GPU 0 MiB。接續方式：
  1. 大模型下載（615 / 660 段，續傳檔完好）：重跑 scratchpad/dl/pget.py 同一個指令會從斷點接著下載。
  2. 訓練頁的偵測比較：ocr_var.sh low / low2 / lowu（清單 list_tr141.json、同時 2 個；已完成的跳過；low 資料夾目前 145 份、含 54 份驗證頁）。
  3. 國內驗收原圖 b4 已全部下載（60 份）→ 接著 commons_intl.py pool 120（國外訓練照片）；再補 commons_orig.py b3 b1 b2。
  4. GPU：tok_test.py M1（來源標記實驗，還沒有結果）→ vlm33（35B 大模型）在驗證頁的成績 → 決定老師。

### 2026-12-24 07:40 顯卡暫時不能用 → 只用 CPU 和網路繼續
- [info] 使用者：「繼續，但顯卡出問題暫時無法使用」。裝置管理員查不到 RTX 5060 Ti（CM_PROB_PHANTOM），只剩內顯。系統紀錄 nvlddmkm 153：12/23 22:22、23:11、23:43、23:47，12/24 05:30、06:03；後兩次和我強制停止 GPU 程式的時間相同（只是時間吻合，不是證明）。06:07 闔上螢幕待機、07:38 喚醒。
- [rule] 不動顯卡設定；以後 GPU 程式讓它自己結束（停止旗標），不強制中斷。
- [plan] CPU / 網路可以做的：
  1. 續傳 Qwen3.6-35B-A3B（615 / 660 段）→ 驗證：sha256 相同。
  2. 國外訓練照片池 commons_intl.py pool 120 → 驗證：上傳者不在驗收集、rank ≥ 61。
  3. 偵測設定在訓練頁比完（low、low2、lowu）→ 驗證：varread_tr.py，國內 ＋ 國外加總的讀字率要高於現在的設定才換。
  4. 解碼參數在 M1 的 val 機率上重調（驗收指標）。
  5. 量 35B 模型在 CPU 上的速度（llama.cpp，--device none）→ 決定不等顯卡能不能先做老師標註。
- [wait] 要顯卡的：tok_test、重訓、第二讀者大量重讀。
- [done] 07:46 Qwen3.6-35B-A3B Q4 下載完成，sha256 相符。
- [done] post33.py：五條通用規則（冒號、字典標籤、結尾數字、幣別、值換行），只補模型沒切開的段；驗證頁合計 F1 71.2 → 74.5（M1）、70.7 → 73.3（F1）。配對層級投票沒有增加召回。詳見 findings §3b ⑪。
- [done] cpuinfer33.py：kvllm33 在 CPU 上一層一層跑（記憶體約 2 GB）；和 GPU 存的機率對照（F1，權重相同）3/3 頁切分與配對相同、機率最大差 0.10。
  注意：M1 的 best.pt（17,691 份）和 M1_val.raw.pt（最後一步 22,112 份）不是同一組權重，不能互相對照。
- [done] 偵測門檻 low 在訓練頁：b1 85.0 → 84.1、b2 90.7 → 91.5、國外 91.3 → 92.2。low2、lowu 跑的中間。
- [run] M1（best.pt）在修正過文字的驗證頁（b3v6f、b3of、intl_valf）CPU 推論；國外訓練照片池下載中。
- [done] 偵測設定在訓練頁比完（讀字率：國內第一批 / 第二批 / 國外）：現在 85.0 / 90.7 / 91.3；box 0.35、thresh 0.2 → 84.1 / 91.5 / 92.2；**box 0.25、thresh 0.15 → 85.3 / 91.2 / 92.4（三組都不輸 → 選這個）**。第三種（unclip 1.7）沒跑完就停掉，把 CPU 讓給大模型測試。驗證頁確認中。
- [done] 舊系統的配對要不要補進來：部署中的系統在國內驗證頁端到端 45.1 / 41.6 / F1 43.3（新的 M1 ＋ 規則 72.5 / 73.7 / 73.1）；補進來 F1 降到 64.6–69.2 → 不合併。
- [done] vlm33 的提示補一條：「合計 2項」後面另有標籤「金額」→ 算兩組（訓練資料的寫法）。
- [done] kvllm33 訓練加「溫和停止」（<out>/STOP）與接續（state.pt）；小模型測試進行中。
- [done] kvllm33 的溫和停止 ／ 接續：小模型測試 停在第 16 份 → 接續 → 48 份完成（state.pt 用完即刪）。CPU 上自動改用 float32。
- [done] 國外訓練照片池 318 張（I1 65、I2 120、I3 17、I4 116；上傳者不在驗收候選裡）。表單類雜訊很多（風景畫、停車機），要靠「有沒有標籤」過濾。
- [find] **PP-OCRv6 的字表沒有韓文、西里爾、泰文、阿拉伯文、天城文**（18,708 字：漢字 15,906、假名 180、拉丁擴充 400、希臘 76）→ 韓文收據每一行都是空字串，俄文被讀成形狀相近的拉丁字母。國外驗收的搜尋詞有韓文 → 一定要補。
  作法 script33.py：官方 korean / cyrillic / th / arabic / devanagari_PP-OCRv5_mobile_rec（各約 8 MB）；先用信心最低的 16 行判斷整頁有沒有那種文字，有才逐行比信心換字。測試中。
- [run] 第一、二、三批國內照片的原圖下載中（commons_orig.py b3 b1 b2）。
- [done] 新偵測設定 ＋ 多語補讀 ＋ 字典修正，在驗證頁的讀字率（沒有第二讀者）：國內原圖 22 份 90.5 → **95.9**、國外 32 份 91.6 → 91.7。多語補讀在 54 頁驗證頁 0 次誤觸發。
- [done] join33.py：標籤被切在字中間（三聯式發票表頭「數量單｜價金｜額」、「電｜話(02)…」）→ 用標籤字典接回來；196 頁改了 8 頁、8 頁都對（訓練頁裡約 2.6% 的國內標籤有這個問題）。接進 page33.py lines。
- [done] post33 加兩條規則：句點算標籤的一部分（NO.）、「合計 2項 金額 $168」拆成兩組 → M1（舊偵測設定）合計 F1 76.3 → 76.6（國內 79.5、國外 75.4）。
- [done] 第三批（國內驗證）的原圖 39 份全部下載完 → 驗證集改用 39 份原圖。
- [plan] 國內頁面準備好 → 先量 35B 大模型在 CPU 上的速度與準確度（決定要不要另外下載小一點的量化版）→ 再跑 M1 在新設定頁面上的推論。
- [done] 35B 大模型在 CPU 上量速度：第一頁 400 秒（影像編碼約 195 秒、提示約 36 字/秒、輸出約 1.2 字/秒；22 GB 的模型放不進 31.5 GB 記憶體裡剩下的空間，一直從硬碟讀）→ 71 頁驗證頁要 7 小時以上，不可行，等顯示卡。已停掉伺服器，記憶體已釋放。
- [done] lex33.py：10 種語言的單據欄名字典（中日韓約 1,278、拉丁約 1,550；只憑一般常識寫，沒有看驗收影像）→ 給 join33、post33 用；不給 lexfix33（字元修正反而變差 89.6 → 89.3）。
- [fix] join33：兩段各自已經是完整標籤時不接（交易日期｜時間）；213 頁改 11 處、都對。
- [done] post33 加規則 9（整張表模型沒輸出 → 照欄位對齊配欄名，含兩層欄名）：舊偵測設定的驗證頁合計 F1 76.7 → 78.8；但增加的部分幾乎都來自同一頁（kvp10k 的一張表，漏 39 組 → 11 組），偏樂觀。
- [done] 新偵測設定的讀字率：國內原圖 22 份 95.9、另外 17 份 90.4（合計約 93.7）、國外 91.7。
- [done] synth33c.py：外文單據合成資料（收據、車票 / 登機證、請款單、表單；英德法西義葡日韓中，照我們的標註規則），3,000 份 5 秒；黏行比例 1.6%（真實外文訓練頁 2.3%）。重訓 M2 時用。
- [run] M1 在 71 頁驗證頁（新偵測設定）的 CPU 推論；第一、二批國內照片的原圖下載。
- [plan] 推論完成 → 端到端分數 → 開始 queue_ocr.sh（訓練來源全部用最終設定重讀，約 2.5 小時）→ 來源記號測試（CPU）。
- [done] M1 在 71 頁驗證頁（新讀字設定）：端到端召回 / 精確 / F1 = 國內 22 份 88.4 / 86.6 / 87.5；另外 17 份 67.9 / 69.7 / 68.8；國外 75.0 / 82.0 / 78.3；合計 77.2 / 81.2 / 79.1。
- [find] 沒看過錯誤的 17 份明顯比較低 → 規則有過度調整的成分，之後以這 17 份 ＋ 國外為準看進步。
- [done] post33 規則 10、11、12（連結把握很高但角色判錯的標籤、連鎖切開、雙語標籤）→ 合計 F1 79.4。
- [done] 訓練頁重讀：國內 77 份完成；國外 64 份進行中。佇列在這之後先停（/d/p33/w/STOPQ），照片池 / 公開資料頁等重訓前再讀。
- [run] CPU 第二讀者 second33.py（官方 PP-OCRv5_server_rec、latin / en_PP-OCRv5_mobile_rec 的 ONNX 版，OpenVINO；聯合 CTC 機率逐段裁決）；門檻只在訓練頁選。
- [run] 下載 Qwen3.6-35B-A3B 的 Q2_K_XL 版（12.3 GB，放得進記憶體）→ 在 CPU 上試第二套系統（看影像）。
- [done] ocr33.py：讀字步驟改成一次完成（文字與舊的 ocr32 逐行相同：110 / 110 行），順便存每一行的四角座標與「讀字當下」的字元機率。原因：以前用外接矩形重新裁切再讀一次，歪斜的行裁得比較差、同一個模型也會讀錯 → 字典修正與第二讀者的證據不可靠。sys33.sh 已改用它，少一個步驟。
- [find] CPU 上的第二讀者（PaddleOCR 官方上一代辨識模型）沒有用：拉丁 / 英文小模型在國外訓練頁 93.3 → 最好 92.5、國內 91.3 → 91.7；PP-OCRv5_server 在國內 91.3 → 最好 90.9（收銀機字型的 0 常讀成 8）。→ 不採用；第二讀者維持 PaddleOCR-VL-1.8（要顯卡，或再試 CPU 速度）。
- [done] 第一、二批國內照片的原圖 76 / 77 份下載完（長邊中位 889 → 1600 像素、長寬比全部相同）→ 訓練頁改用原圖。
- [run] queue_x.sh：訓練頁 141 份 ＋ 驗證頁 71 份用新的讀字步驟重讀（/d/p33/x/）。
- [find] 合成資料的一般文字（不是標籤也不是值）只有 20–32%，真實單據是 45%（國外）、61–66%（國內）→ mixin33.py 把真實訓練頁的一般文字整段插進去：外文 18% → 43%、國內固定格式 45% → 64%；配對標註 1500 / 1500 份不變。重訓 M2 用 synth_intl/train_n.jsonl（3,000 份）、synth_fmt/train_n.jsonl（1,500 份）。
- [done] 第二讀者（PaddleOCR-VL-1.8）改成只重讀「最不確定的字元 1 − p ≥ 0.05」的行（32% 的行）：訓練頁讀字率 國內 / 國外 = 沒有第二讀者 91.2 / 92.4、有門檻 92.3 / 94.6、全部重讀 92.3 / 95.2 → 採用門檻 0.05（CPU 上做得到，顯卡上快 3 倍）。
- [done] 國內訓練頁改用原圖後的讀字率（字典修正後）91.3 → 91.9（第一批 91.4、第二批 92.3）。
- [done] post33 加上「長得一樣的標點統一」（’‘→'、“”→"、–—→-、・•→·）：驗證集分數不變，只影響 2,996 組答案中的 4 組；驗收集的答案也要用同一種寫法（寫進 PROTOCOL9 補充）。
- [done] relabel33.py：把答案對到新的 OCR 行 → 訓練檔（國內 716 / 753 組、國外 1,075 / 1,115 組對得上）。m2.sh：顯卡恢復後的重訓指令。
- [done] Q2_K_XL 下載完（12.3 GB，sha256 相符）。
- [done] synth33c 加上「幣別自成一欄」的合計列（Total　RM　12.00；OCR 會讀成兩行、同一個值）→ 正式的合成檔要重做一次。
- [run] queue_x.sh 讀訓練 / 驗證頁 → chain_val2.sh（第二讀者 → M1）。
- [find] 讀得到卻沒配對的 145 組裡，標籤在訓練資料「完全沒看過」的佔 95 組。看過的標籤配對率 188/202、64/70、206/229（90–93%）；沒看過的 16/19、29/50、208/276（合計 73%）→ 要大量增加標籤種類。
- [done] labels33.py：公開來源的真實欄位名稱（政府資料開放平臺 52,962 個資料集的欄位 6.5 萬種；Odoo 17 社群版欄位翻譯 10 種語言各約 3,000 種），依值的型態分類。
- [done] synth33d.py：開放詞彙的合成單據 4,000 份、42,364 種標籤（欄位區、費用明細、表格、左右並排、雙語標籤）；mixin33.py 加一般文字後 train_n.jsonl（9% → 34%）。synth33c 也重做（幣別自成一欄）。
- [find] 用同一個標籤庫擴充改錯字字典：訓練頁逐份留一 90.59 → 90.73（只多 1 組）→ 不採用。
- [done] 訓練 / 驗證頁全部用新讀字步驟讀完；驗證頁讀字率（修字前）和舊步驟相同：92.9 / 90.4 / 91.4。
- [done] 內建顯示晶片（Intel Arc）可以算：獨立環境 D:/p33/venv_xpu（PyTorch 2.15 xpu），矩陣乘法 1.75 TFLOPS（CPU 0.36）。kvllm33 / cpuinfer33 / reread33 加上 KV_XPU / --dev xpu；kvllm33 加 --freeze（只訓練上面幾層）。
- [plan] M1b：從 M1 接著微調（上 14 層 ＋ 頭，約 4,000 份，新資料為主）→ 在驗證頁上要高於 M1 才採用；NVIDIA 顯卡回來就改跑完整的 M2。

### 10:35 內建顯示晶片（Intel Arc）能用到什麼程度
- 逐層推論（[[cpuinfer33]] `--dev xpu`，float32）：6/6 份與 CPU 結果完全相同，沒有驅動錯誤 → **可用**。
- 用遮罩或編號取元素（`a[mask]`、`a[ids]`）：驅動程式頁錯誤（`igdkmdn64.sys MTL_OCL_PAGEFAULT`），整個裝置失效；10:24、10:27、10:28、10:30 各一次，Windows 記錄 LiveKernelEvent 141。這就是第二讀字模型（VL-1.8）在內建晶片上失敗的原因，與記憶體無關（空 13 GB 也一樣）。
- 決定：內建晶片只跑逐層推論；VL 重讀留在 CPU（約 4.4 秒/行，三組驗證頁共 947 行 ≈ 70 分鐘）；訓練若要用，只能把「純矩陣運算的層」放上去，其餘留在 CPU。
- 順序調整：val_tw2 重讀完先停佇列，用 35B Q2 純文字在 val_tw2 上試一次（這是「沒看過的欄位名稱」最可能的解法），之後再續跑 val_tw、val_intl。

### 10:50 第二讀字模型、來源標記、微調程式
- 另外 17 份國內（156 組）用新的讀字流程（字典 ＋ 只重讀沒把握的行）：讀字率 90.4 → **94.9**；M1 ＋ 規則端到端召回 70.5 → 71.8、F1 70.1 → 70.9。多讀對的 7 組裡只有 2 組配到 → 現在卡在配對。
- 來源標記（無 / sibr / kvp10k / xfund_zh）：71 份合計 F1 79.4 / 79.3 / 79.5 / 79.5，補票、多數決都不比單獨好 → **不用**。內建晶片上 71 份 × 4 種跑了 610 秒，與 CPU 結果相同（切分 71/71，機率最大差 0.0005），沒有新的驅動錯誤。
- cachetrain33.py 小測試（16 份、上面 2 層）：訓練、存檔正常；匯出的 best.pt 經正常推論路徑結果相同（3/3，最大差 0.0005）。
- M1b 正式快取：驗證頁那一塊完成；記憶體不夠和語言模型同時跑 → 先停，語言模型測完再續。
- 35B Q2 純文字（CPU）：讀提示 60–70 token/秒、輸出 8–12 token/秒，一頁約 20–80 秒。

### 11:01 語言模型測試、漏抓原因、規則 13、M1b 開跑
- 35B Q2 純文字（17 份國內）：F1 56.6，比 M1（70.9）差；它單獨多抓的 77 組只有 6 組正確 → **不當第二套系統**。兩邊都有的 93 組有 86 組正確（92%）。複雜的雙語表單整頁輸出「無」。顯卡回來後再用 Q4 ＋ 影像試一次。
- 漏抓的組（讀得到的）：國內 17 份 30 組裡有 12 組、國外 94 組裡有 25 組，其實角色與連結都有把握，錯在同一行沒切開、多接或少接一段文字；其餘多半是標籤被判成一般文字（P(標籤) < 0.05：國內 47%、國外 31%）→ 調門檻沒有用。
- 假設「用讀字機率算出每個字的真實位置，大空白就切」：訓練頁 449 個行內邊界只有 13 個空白 ≥ 0.9 個字高 → **不成立，不採用**。
- 規則 13：序、機、員的值只取第一個空白前的號碼（訓練答案 35/35 沒有空白）→ 22 份國內 F1 87.5 → 88.7、合計 79.4 → 79.7。
- M1b：快取路徑重現 M1 的分數（77.8 / 81.1 / 79.4，完全相同）→ 開始訓練 4,000 份（合成開放詞彙 1,574、外文合成 630、固定格式合成 300、我們標的國內 385 ＋ 國外 322、公開資料集 789）。

### 11:43 微調改在內建顯示晶片上跑、規則 14、照單據類型的合成資料
- 純 CPU 微調 10.6 秒/份（4,000 份 ≈ 12 小時）太慢 → 上面 8 層的矩陣運算搬到內建晶片（梯度與 CPU 相差 ≤ 2.5e-6），頭、遮罩、參數更新留在 CPU → 2.06 秒/份。之後沒有新的驅動錯誤。先跑 2,400 份（快取約 5–6 分鐘 / 200 份，訓練約 82 分鐘）。
- 規則 14：key 是「數字 ＋ 一個中文字」（1車、2人）→ 不是標籤，丟掉（882 種訓練標籤裡沒有這種形式）。M1 ＋ 規則 1–14：國內 22 份 88.7、另外 17 份 70.5、國外 78.6、合計 79.8 → 之後所有比較的基準。
- 勾選框：驗證頁 71 份只有 3 份有；合成資料 synth_open 14%、synth_intl 11% 的單據有。
- 207 語言模型：不採用（見 11:01）。
- types33.py ＋ synth33e.py 寫完：5,000 份、每份 37.8 行 20.4 組、30,756 種標籤，超出頁面 0、重疊 0.13%，抽 8 份畫出來看版面合理。混入真實一般文字中（mixin33，目標五成）。
- 注意：types33 是看過驗證頁漏了哪些標籤之後才寫的 → 驗證分數會偏樂觀，只有凍結後才做答案的驗收集不受影響。

### 11:56 單據類型詞彙也給規則與讀字修正用
- 規則字典（post33.labels）加上 types33 的詞彙（4,418 → 9,700 多個）：驗證頁多對 3 組、沒有變錯、多 1 組錯的 → M1 ＋ 規則：國內 22 份 88.7、另外 17 份 70.9、國外 78.8、合計 **80.0**（召回 78.4 / 精確 81.7）→ 之後比較的新基準（M1b 開始訓練前改的，「微調前」那一列就是這個）。
- 讀字修正字典（lexfix33）加上同一批詞：國內訓練頁逐份留一 90.59 → 90.73，新增的 7 行更動 6 行正確；國外訓練頁 93.22 → 93.32。沒有變錯的配對。
- 接回被切開的標籤（join33）：213 頁只多改 2 處，「收入事項」對；「月日」容易把兩欄接在一起 → 從清單拿掉。
- 訓練頁與 val_tw2 重新修字、訓練頁重新對齊（國內 715 / 753、國外 1,075 / 1,115）。讀字率：國內訓練 92.0、國外訓練 93.4、val_tw2 94.9。
- m1c.sh 準備好：3,000 份（synth_type 為主），從 M1b 的權重接著訓練，下面 20 層的快取用 M1 算（那幾層沒動）。
- tta33（同一行 6 種裁切）：CPU 太擠，等第二讀字模型跑完再測。

### 12:00 使用者要求暫停（11:57）→ 說「繼續」後接續
- 暫停時停掉：M1b 快取（12 塊做完 8 塊，已存檔）、val_tw 第二讀字模型（讀到 168 / 303 行以上，當時的程式整批做完才存 → 要重跑）。確認沒有殘留程序。
- reread33.py 改成每批寫一次（`_part*.jsonl`），之後中途停掉可以接續。
- 重新啟動：chain_m1b.sh（第 9 塊起）、rr_val.sh（val_tw → val_intl，依序）。NVIDIA 顯卡仍不在裝置清單裡 → 繼續用 CPU ＋ Intel 內建晶片。
- 規則 15（保底）：整段是字典標籤、模型完全沒配，右邊最近的一段是沒用過的純金額 / 純數字（≤ 15 個字高）→ 配起來。訓練頁單獨用的精確率：國外 88%、國內 70%；接在 M1 後面：驗證頁多對 7 組、多錯 2 組。同樣的想法往下找（標籤在上、金額在下）：多對 0、多錯 1–4 → 不採用。
- 目前基準（M1 ＋ 規則 1–15 ＋ 類型詞彙）：國內 22 份 88.7、另外 17 份 72.6、國外 79.0、合計 **80.4**（召回 79.1 / 精確 81.7；讀得到時配對 85.4）。

### 12:20 合成資料字形修正、換標籤的真實版面
- 發現合成資料裡有簡體與日文新字體，但產線的文字一律是繁體 → synth33e 改成每種語言都轉，三份合成資料（含混入一般文字的版本）就地轉換，長度不變。M1b 的快取在轉換前就載入了舊文字（只影響幾十份日文，不重跑）。
- swap33.py：兩份成品（自己標的 1,918、公開 5,396）檢查過幾何與片段位置，抽 6 份畫出來看，版面是真的、標籤與數字已換 → 加進 m1c.sh。
- FieldSwap 的出處已查證（arXiv 2212.10047、ICDE 2024）。
- 試過不採用：同頁類推（上下已配好的列對齊 → 補中間沒配的）訓練頁上只補回 1–3%，放寬後補對補錯各半；字典補大小寫變體對驗證頁沒有任何影響。
- 需要更多真實版面（國內收據、車票最弱）：Openverse 匿名每天只能搜 10 次（已用完；更多要註冊帳號 → 不做）。改走 Commons 分類樹（commons_cat.py；台灣收據 1,076、台灣車票 1,762 張，扣掉驗收集的上傳者與既有清單）。
- 弱標籤 pseudo33 strong：驗證頁上配對機率 p ≥ 0.95 的 94% 結構正確 → 只監督這些；一般文字要模型很有把握、不在字典、沒有冒號才當反例（誤當反例的標籤 / 值 3–4%）。
- freeze33.py：凍結時自動找出產線的所有相依檔（47 個）＋ 權重 ＋ 字典，算 sha256。

### 12:40 新語言的合成單據（212）
- 國外照片池的國別（分類頁推得出來的）：德 22、美 16、義 14、中 10、印度 8、西 / 加 / 日各 7、法 / 波各 6、葡 5…；約 13% 是之前沒有合成資料的語言 → 新增 types33x（11 種語言）。辨識模型的字元表含這些語言的所有字母；越南文的組合字母不在表裡 → 不做。
- 試產 300 份時看圖發現兩個產生器的錯：費用明細同時印「USD」前綴和當地幣別後綴；雙語標籤表缺某些類型時給了空標籤（300 份中 6 份）。都修了（synth33d.lab、fees）。舊的合成資料空標籤 ≤ 0.02%，不用重產。
- 成品 1,200 份：7,655 種標籤、19.2 組配對 / 份、超出頁面 0、壓扁 0.22%、重疊 0.11%、空標籤 1；混入真實一般文字後一般文字占 38% → D:/p33/extra/synth_type2/train_n.jsonl，已加進 m1c.sh、m2.sh。
- 類型詞彙的涵蓋率（驗證頁中標籤在字典裡的比例；加上訓練標籤後）：國內 180 / 238、另外 17 份 117 / 159、國外拉丁字母 311 / 552。
- 台灣分類樹列完：可用 337 張（車票 318、收據 19，131 位上傳者）；國外還在列。
- 新語言的標籤只加進規則字典（驗證頁分數不變），不加進讀字修正（多兩個錯的更動）。
- 看了照片池（國外、搜尋詞抓的）48 張縮圖：約四分之三不是單據（售票機、街景、古文件、明信片）→ pool.sh 改成先讀分類樹的照片、這一池放最後；弱標籤的門檻（≥ 3 組有把握、≥ 6 行）會自動擋掉大部分。同一來源的驗收候選（每層 60 張）收得滿 15 份的機會不高 → 收不滿就照實報份數。
- 歪斜：量了 212 頁，國內幾乎全正、國外 13 / 64 頁 ≥ 1°。寫好 tilt33.py（歪 ≥ 2° 先轉正再讀），方向與幾何檢查過；還沒接進 sys33.sh（第二讀字模型正在用那支腳本，跑的時候不改）。
- 頁內歪斜不一致（透視、紙張彎曲）：國外照片約兩成頁面的殘差 ≥ 1°，但驗證頁裡歪或變形 ≥ 1° 的 8 份召回 85.1 / 精確 90.5，比正的 50 份（77.8 / 80.7）還好（多半是簡單的收據）→ 不做攤平，只留整頁 ≥ 2° 轉正（tilt33，已接進 sys33 的副本 D:/p33/sys33.new.sh，等第二讀字模型跑完再換上）。

### 13:40 照片清單、第二讀字模型的仲裁修正
- 分類樹清單完成：國外 4,106 張 / 2,231 位上傳者（已排除驗收集的上傳者）。保留兩成上傳者（770 張 / 433 人）不下載、不訓練，給以後可能需要的第二套驗收集；其餘照類型配額挑 700 張（偏重請款單 103、表單 87），下載中。台灣 331 張下載完成。
- M1b 在 800 份時：國內 22 份 88.4、另外 17 份 69.5、國外 78.2、合計 79.3（微調前 80.4；召回一樣，精確率掉 2.3 點）→ 等 1,600 與 2,400 份的分數。
- 國內 22 份驗證頁第二讀字完成 → 查落差時發現仲裁的錯（findings ⑱）→ 修好後 93.8 → 94.6、94.9 → 95.5。

### 14:30 M1b 不採用、換配方
- M1b（合成占 63%）79.5 < M1 80.4；權重內插也沒有進步 → 不採用。新的讀字流程下 M1 的基準 = 80.8（findings ⑳）。
- 國內照片池 57 張讀完；台灣分類樹 331 張讀字中；國外照片下載中（約 670 / 700）。
- 內建晶片依序：擾動平均 → 驗證頁影像特徵 → 共用快取 B1（拿掉 synth_type）→ R1。

### 16:05 影像分支
- 擾動平均 / 兩模型平均：沒有明顯進步 → 不採用。影像特徵探測有新資訊 → R1（純文字）停在 56 份，改跑 R1v（同一份資料 ＋ 影像分支）。
- vis33.py 改半精度、長邊 1024；cpuinfer33.Eye / look、cachetrain33 --vis；單元測試：起點與 M1 完全相同、5 步後損失 0.88 → 0.08、匯出後逐層推論一致。
- 背景：739 頁影像特徵（約 16:35 好）→ chain_r1v.sh 自動開始 R1v（1,900 份，約 80 分鐘）；cat_tw 331 張讀完、cat_intl 698 張讀字中（每張約 8 秒）。
- 驗證頁也走一次轉正 ＋ 修正後再接（在 D:/p33/y 的複本，不動 x/）。

### 16:15 字典提示、照片池流程
- gaz33.py ＋ Hint 接進 cachetrain33 / cpuinfer33 → 等待中的 R1v 換成 R1vg（影像 ＋ 字典）。chain_r1vg.sh 等 739 頁影像特徵（約 16:33）後自動開始。
- 驗證頁轉正 ＋ 修正後再接（D:/p33/y）：讀得到 943 → 944 / 978（國外 +1）；之後的最終比較用 y/ 的頁面。
- 照片池流程寫好（pool_label.sh）；台灣兩個來源 388 張留下 216 張像單據的。


### 16:20 規則的小改動
- 規則 9（表格後備）更耐用：只有幣別的段不算、欄名重複只跳過那一格、合計列改成「列名 → 金額」、觸發門檻 10% → 30%（375 份公開驗證頁仍然不會觸發；50% 會多 39 組錯的，所以停在 30%）。
- 規則 16（小數後面單獨一段的 0 接回去）、規則 17（地址類標籤下面緊接的行合併，最多 6 行）。
- 試過不採用：欄名往下傳得更遠（公開驗證頁補 24 組只對 3 組、驗證頁 −0.2）。
- 驗證頁（71 份、978 組）：M1 ＋ 規則 1–17 = 召回 82.0 / 精確 82.9 / F1 82.4，讀得到時的配對率 86.8、讀字率 94.4。這是看過錯誤之後的數字，偏樂觀。
- 四視角平均對 M1 是 +0.5 [95% −0.1, +1.1] → 凍結時打開。
- 進行中：739 頁影像特徵（內建晶片）→ R1vg 訓練；cat_intl 讀字（CPU）。顯示卡沒有用。

### 16:45 訓練進行中，準備驗收流程
- 影像特徵 739 頁完成 → R1vg 16:35 開始（約 2.2 秒 / 份，預計 17:50 完成）。
- 讀字修正：標籤字權重 γ 4 → 8、字典同時收「台 / 臺」兩種寫法（findings ㉔）→ 國內 22 份讀得到 228 → 232。
- 規則 2 不再切開街道用字 / 付款條件開頭的值；規則 18（同列接值）、大標籤清單試過不採用。M1 四視角在驗證頁：召回 82.6 / 精確 83.5 / F1 83.0、讀得到時配對 87.4。
- 新增 accept_run.sh（凍結檢查 → 讀字 → 第二讀字 → 影像特徵 → 四視角配對）、final33.py（三段分數、信賴區間、分層、對照系統的差、判定）；用驗證集演練過，和原本的計分一致。freeze33.py 的清單補到 53 個程式檔 ＋ 11 項模型 / 資料。
- 第二讀字模型的視覺特徵改成每批只算一次（輸出完全相同）。

### 21:05 電腦待命，進度延後 4 小時
- 16:59–20:56 電腦進入現代待命（螢幕關閉後自動進入），背景程式全部暫停 → 訓練與讀字的時間都往後延。之後用 /d/p33/awake.py：背景工作執行期間請 Windows 不要自動待命（不改電源設定，工作結束就失效）。
- R1vg 640 / 1,900 份：全部給 82.0（讀得到時 87.0）、不給影像與字典 82.4（87.8）；同樣規則下 M1 是 82.5（86.9）→ 還看不出進步，等 1,900 份的結果（約 21:45）。
- pool33.py 加排除條件：個人紀錄（登記卡、證件、病歷）與網頁截圖不拿來訓練。
### 21:15 驗收用的對照組腳本
- base_run.sh：目前部署的系統（PP-OCRv6 預設偵測門檻 ＋ 規則 ＋ 連結器 NEW）在同一批影像上跑一次 → <組>.base.json（final33.py 的第四欄）。行直接取 OCR 原始輸出（不接標籤、不修字），和部署的系統一致。先用兩張驗證頁試跑。
- 配對層級的接受／拒絕分類器試過，F1 最多 +0.4，不做（findings ㉔）。
- 21:25 規則 14 擴充、18（勾選框）、19（中文大寫金額）加進 post33.py（備份 /d/p33/post33_before18.py）：驗證 F1 83.0 → 83.9（精確 83.5 → 85.2，召回不變）。候選規則「費用名稱 → 金額」和標註規則矛盾，不採用。
- base_run.sh 用兩張驗證頁試跑成功，final33.py 的第四欄（部署中的系統）正常。
- 21:32 R1vg 1,280 / 1,900 份（規則 1–17 計分）：全部給 82.0（讀得到時 87.1）、不給影像與字典 82.8（88.0）；M1 = 82.5（86.9）→ 真實頁 ＋ 換標籤的訓練有幫助，影像與字典分支看起來沒有。等 1,900 份的分項結果再決定 R2 要不要拿掉分支（拿掉的話照片池就不用算影像特徵）。
- 不採用：和部署連結器混合（最多 +0.1）、單邊括號修正（公開資料對的變錯 19 組）、解碼門檻微調。
- 精確率–涵蓋率（驗證頁）：p ≥ 0.9 精確 87.3 / 召回 73.5；p ≥ 0.999 精確 91.0 / 召回 41.3。高信心的錯約三分之一是讀字、三分之一是答案的寫法差異或漏列 → V 的答案要逐字核對。
- 21:38 mkv33.py：V 的答案檔、影像清單、上傳者重疊名單（凍結後才跑；用假標註測過，流程正常）。accept_run.sh 預演中（兩張驗證頁）。

### 21:45 驗收流程預演成功、記憶體接近上限
- accept_run.sh 用兩張驗證頁從讀字 → 第二讀字 → 影像特徵 → 四視角配對跑完（21:32–21:40，訓練同時在跑；第二讀字 17 行 283 秒最慢）→ final33.py 三段分數與對照欄都正常，和先前分開算的結果相同（12 / 13 組）。
- 可認可記憶體只剩 2.5 GB（訓練 12.7 GB ＋ 讀字 7.1 GB）→ 21:44 先暫停（suspend）cat_intl 轉正重讀的程序（第 3 / 13 批），訓練完成後 resume。

### 22:02 R1vg 訓練完成（1,900 份）
- 驗證（訓練程式 16:35 載入的是規則 1–17；召回 / 精確 / F1，括號 = 讀得到時的配對率；同規則的 M1 = 82.5（86.9））：全部給 82.5 / 82.3 / 82.4（87.2）、都不給 83.1 / 82.3 / 82.7（88.0）、不給影像 83.5 / 82.0 / 82.8（88.4）、不給字典 83.0 / 83.1 / 83.1（87.8）。
- 規則 1–19 重新計分（一次視角）：M1 82.1 / 84.6 / 83.3（86.9）、R1vg 都不給 83.1 / 83.9 / 83.5（88.0）、兩者平均 82.8 / 85.2 / 84.0（87.6）。
- 結論：影像與字典分支沒有幫助 → 之後的 R2 只用文字（照片池也不用算影像特徵）；文字部分的配對率 +1.1，平均的 F1 +0.7。
- 恢復 cat_intl 轉正重讀（22:02），移除 STOPQ → 之後會接著讀 pool_intl。

### 22:15 權重混合、公開收據的弱標籤、規則 20
- 權重混合（M1 與 R1 各半，存成 S1，純文字）：83.3 / 84.7 / F1 84.0、讀得到時配對 88.2（M1 83.3 / 86.9；兩個模型機率平均 84.0 / 87.6）→ S1 是目前最好的單一模型，拿來標弱標籤，也當 R2 的起點。
- 規則 20：一行值跨過上一列好幾個欄名（Date｜Time｜Num ／「18/03/18 15:17 06051」）→ 用空白切開各配各的。訓練頁切對 4、誤切 0；公開訓練資料誤切 3。驗證 F1 +0.3（只影響一份）。
- 試過不做：括號裡的標籤（(GST Reg No. …)）——照片池 924 頁裡一次都沒有。
- cpuinfer33：下面 20 層相同的模型共用計算（S1、R 系列都從 M1 微調）→ 多模型平均的時間從 2 倍降到約 1.3 倍（還要驗證輸出相同）。
- 執行中：chain_pub.sh（顯示晶片：微歪測試 → 國內照片池 → 1,000 頁公開訓練資料標弱標籤，和公開答案矛盾的不監督）；CPU 讀 cat_intl、pool_intl。

### 12-25 04:50 接續：照片池讀完、微歪測試重跑
- 照片池全部讀完（00:07）：cat_intl 698、pool_intl 318、cat_tw 331、pool_tw 57 頁。
- 微歪測試 12-24 深夜中途停掉（推測：同時跑的兩個 CPU 比對測試各要 9 GB 以上，把可用記憶體額度用完；568 頁的隱藏狀態本身只有約 2 GB），後面的弱標籤一直在等它的輸出檔 → 04:50 改成 chain_am.sh：測試拆成 3 份（每份 ≤ 142 頁），之後依序做國內 / 國外照片池、1,000 頁公開收據的弱標籤、快取 B2a（換標籤頁 800 份）與 BV（71 份驗證頁 ＋ 換標籤版本，只給最後一版用）。每一步做過就跳過、失敗就停並留下訊息。
- 規則 21、22 加進 post33（備份 post33_before20.py）；cpuinfer33 多模型共用下面 20 層：和分開算的輸出相同（切分一樣、機率最大差 0.0005）。
- 預計：弱標籤與快取約 2.5 小時 → R2 約 2 小時 → 最後一版（加驗證頁）約 45 分鐘 → 凍結 → 做 V 的答案。
- 05:00 等待時做的小修正：直的數字框照列拆開（join33.unstack）、字母夾數字（lexfix33.unmix）、單字標籤（lexfix33.single：丙:1 → 頁:1、樓：003 → 機：003）、規則 23（findings ㉙）。驗證頁用完整流程重做成 x/val_*/pages_i.jsonl（之後比較都用這一份）。
- 05:02 微歪測試完成（findings ㉖）：加歪 1 列 F1 85.0 → 75.2，攤平後回到 85.0；原本的驗證頁不變 → 採用。先直後橫的讀取順序 78.3 → 不採用。chain_am.sh 接著標照片池的弱標籤。
- 05:02 TTA（同一行換 6 種裁切再讀，tta33.py）在國內訓練頁讀完 929 行（464 秒），國外訓練頁進行中；λ、τ 只在訓練頁上選。
- 05:09 TTA 國外訓練頁也是弊大於利 → 不採用（199 結案）；從原尺寸裁切也沒有好處。
- 05:20 讀字小修正：LaTeX 寫法、統編檢查碼、電話開頭的 0（findings ㉚）；驗證頁用完整流程重做成 pages_j.jsonl（之後比較都用這一份），讀字率 94.4 → 95.2。
- 05:20 PROTOCOL9 補充 g（沒看過任何 V 圖時寫的）：國外驗收也用原圖（commons_orig.py intl，每 45 秒一張，背景下載中）；分輪驗收，V2 的照片來源先定好、從現在起不讀不看不訓練（國內第四批剩下的 63 張 ＋ 車票照片池 130 張；國外 reserve 770 張）。
- 05:22 照片池弱標籤完成：國內 216 頁 → 89 頁有足夠把握的配對（751 組、315 種標籤），國外 411 頁 → 174 頁；換標籤版本 178 ＋ 348 份。
- 05:24 改流程（chain_v1.sh）：公開收據的弱標籤與 B2a 先不做；BV（71 份驗證頁的正確標註）＋ 照片池弱標籤 ＋ 舊資料合併成一次訓練 F1（從 S1 開始，設定同 R1：5e-5 / 1e-4、2,000 份），再和 S1 權重各半 → S2 = 第一輪驗收的模型。
  為什麼不先單獨驗證弱標籤：弱標籤是 S1 自己標的，新資訊有限；71 份驗證頁才是新的正確標註，加進去就不能再當驗證。設定全部沿用上一輪驗證過有效的（M1 → R1 → 各半混合 +0.7），不再調。弱標籤的效果等 V1 變成開發資料之後再用它比較。
  這樣第一輪大約早 3 小時開始；做答案的同時，顯示晶片可以繼續訓練下一版。預計 07:15 訓練完。
- 05:38 第二讀字模型加速 9 倍（生成快取被模型設定檔關掉）、門檻 0.05 → 0.005；驗證頁用新設定重跑（rr2）確認沒有副作用。驗收一次的時間估計從 4 小時降到約 1.5 小時。
- 05:37 BV 快取完成（634 份），B2b 進行中（563 份）；國外驗收原圖下載進行中。
- 05:45 發現 runs/F1 是 12-24 06:02 舊的第二階段實驗（findings §3b ⑪ 的 F1）；chain_v1.sh 有「best.pt 存在就跳過訓練」→ 會把舊模型混進 S2。舊資料夾改名 runs/F1_1224（在訓練步驟開始之前改的），新的 F1 會正常訓練。**以後看到 F1 = 第一輪驗收的模型（226），舊的叫 F1_1224。**
- 05:44 新增 soup33.py（權重平均；用 M1 ＋ R1t 重做 S1，每個張量完全相同）、公開驗證集抽樣 132 份（t20/pubval.jsonl，scratchpad/pubval.py）→ 用來檢查 S2 有沒有壞掉。
- 05:50 第二讀字重跑：舊版讀過的行（1 − p ≥ 0.05）直接沿用，只補 0.005–0.05 的行（第一組 val_tw2 全部重讀，拿來比對新舊是否相同）；每批 16 行（32 行時記憶體額度只剩 4.4 GB）。
- 05:49 第二輪 V2 的候選清單程式 commons_v2.py 寫好（順序寫死、不看圖）；下載等 V1 原圖抓完再開始（同一個網站，避免互相拖慢）。

- 05:52 訓練資料快取合成完（BF1：15 塊、9.7 GB），F1 開始訓練（2,000 份，約 07:10 結束）。val_tw2 用新的第二讀字設定：讀字率 95.5% = 舊版 95.5%（沒有副作用）；186 行新舊都讀過，180 行一字不差，6 行只是舊版被長度上限截斷。
- 05:53 凍結清單補上漏列的檔案（拉丁字母詞典 lat_words.json、國內標籤來源 b1 / b2 答案與合成單據、ch_RepSVTR、output/E1_fullpage_ocr）：17 項資料 ＋ 57 支程式。
- 06:01 第二讀字新設定驗證完：國內 96.5% 不變、國外 94.3 → 94.1%（差 1 組），訓練頁 +5 組 → 照規定只看訓練頁選，維持門檻 0.005。
- **06:02 系統凍結**（PROTOCOL9 §7；補充 h、i 已放入）。之後才開始看 V 圖。57 支程式在 V1 計分之前都不能改（accept_run.sh 會核對）。
- 06:03 國內 60 張背景讀字開始（一次一個程序：訓練佔 15 GB 記憶體額度）。輸出不開。
- 06:04 國外 240 張縮圖總覽看完：候選 62 張（含要放大才能決定的），其餘不是單據 / 2000 年以前 / 空白表單 / 俄文等不支援的文字 / 台灣的單據。原圖改成只抓候選（V/want.txt）。
- 06:05–06:20 國內答案完成：60 份、643 組，全部對著原圖逐字看過；和縮圖時的草稿比，7 份有改（s2_072、s2_084、s2_089、s3_074、s3_079、s4_117、s4_129）。
- 06:20–06:30 國外第一輪：240 張全部有紀錄，收 36 份（收據 11、票證 10、帳單 8、表單 7）。12 份先看大縮圖抄，等原圖下載再核對。
- 06:30–06:36 國外第二輪（放大原圖）：23 份有原圖的都看完，改 5 份 —— i2_003 補 CIV、i2_009 補 FOOT AREA、i2_012 補 Hinweise 整段、i2_029 補一格被馬賽克遮住的卡號（□，不計分）、i1_016 的 RUCKGELD 其實印 RÜCKGELD（點陣字的兩點和字身分開）。
- 06:33 大小門檻統一用多邊形面積量：i4_007（27%）、i4_055（30%）不收，依順序補 i4_058 → 國外剩 35 份（收據 11、票證 10、帳單 8、表單 6）。V1 = 60 ＋ 35 = 95 份，比原本計畫的 120 份少（國外候選裡合格的不夠），照規則不從別處補。
- 背景：F1 訓練 1,360 / 2,000（約 06:55 完）；國內讀字跑到第二讀字模型；國外原圖被伺服器限流（每 10 張等 10 分鐘）。
- 06:36–06:39 剩下 12 份國外原圖下載完並逐字核對：i4_058 補 Inrit ⇒ 1 R；i4_059 的 Goods Origin 最後一個字母被圖片邊緣切掉 → □（不計分）；其他 10 份不用改。
- 06:39 自我檢查（只看答案）：統編檢查碼、小計＋稅＝總計、標籤結尾符號、同類單據常見欄位 → 沒有矛盾。
- **06:39 答案凍結**（PROTOCOL9 §7 有 sha256）：國內 60 份 581 組、國外 35 份 449 組計分（□ 的不算）。國內 57 份的上傳者也出現在訓練照片裡（同一個來源）、國外 0 份 → 國外才是真正沒看過的來源。
- 06:38 國內 60 張背景讀字完成（沒有打開）；06:39 國外 35 張開始。06:40 第二輪備用照片（V2）開始下載，只下載不看。
- 下一步：F1 訓練完 → S2 → 用機械規則選 S1 / S2 → accept_run.sh → final33.py 計分一次 → 逐條回圖複核。
- 06:52 F1 訓練完成（2,000 份、3,701 秒）；06:54 混合成 S2；07:07 公開驗證集抽樣 S1 73.3 / S2 73.2 → 照規則用 S2（PROTOCOL9 §7 已記 sha256）。
- 07:05 第二輪備用照片（V2）下載完：328 張、可用 325 張，沒有看。
- **07:24 第一輪驗收 V1（95 份、976 組）→ 沒達標**：讀字 85.5、讀得到時配對 80.8、召回 70.6、精確 72.2、F1 71.4 [65.8, 76.8]；部署中的系統 F1 41.0（+30.4）。國內 77.1、國外 63.6；電子發票 96.3 是唯一過 90 的一類。
  - 比驗證頁（85.0）低很多 → 驗證頁的分數確實樂觀；V1 的讀字率（85.5 對 95.1）差最多。
- 07:24–07:45 V1 錯誤分析：新規則 24–30、讀字三項修正（0/8、小數點、波蘭文 / 捷克文字母）→ V1（現在是開發資料）國內 F1 80.8、國外 67.3；細節在 findings.md ㉛、㉜。V1 當時的程式整份備份在 D:/p33/frozen_V1（117 個檔案）。
- 07:33 開始快取 V1 的訓練資料（原頁 ×4 ＋ 換標籤 ×4 = 760 份；再來是 inline 改寫 640 份），用內建顯示晶片；背景同時下載 V2 原圖（220 張，伺服器限流，約 6 小時；不看）。
- 下一步：兩半交叉驗證（task_plan 235）。
- 07:50–08:15（規則與讀字，V1 = 開發資料）：
  - 標籤字典補官方縮寫（NIP、P.IVA、KVK、Bonnr.…）＋ 大寫 / 去句點的寫法；規則 31（公司名＋分公司、簽名欄的 X）、32（連結 ≥ 0.9 但被判成一般文字）、33（日期＋時間、金額後面還有一組標籤值）；表格備援規則要有一整欄數字。V1 國內 F1 80.8 → 81.7、國外 67.3 → 70.0；驗證頁不變。
  - 由右往左印的章（人責負｜林○○）→ 倒過來：手上 146,684 行只改 3 種、全對。
  - 墨色影像（ink33.py：max(R,G,B) 除以紙張亮度）再偵測一次、只補原本沒框到的行：V1 國外讀字 81.8 → 83.8（多 8 組、沒有改壞），國內不變。整張換成墨色影像反而比較差（國內 79.9%）→ 只補框。
  - 第三個讀字模型：下載 GLM-OCR（0.9B，MIT）、HunyuanOCR（騰訊社群授權），sha256 相符；用 llama.cpp 在 CPU 跑（只聽 127.0.0.1，資料不外傳）。GLM 在褪色點陣字上有自己的強項（「小計」「$190」只有它讀對）→ 寫了多讀者裁決 vote33.py，等 V1 讀完調權重。
- 08:02 起背景：兩折交叉驗證訓練（CVG：從 S2 接著訓練 1,200 份，含 V1 另一半與 inline 改寫）。
- 08:15–08:40（讀字，V1 = 開發資料）：
  - 沒標註的照片池 627 頁（國外 411、國內 216）做「漏網檢查」：列出像「標籤＋值」卻沒有輸出的行 → 沒有新的大宗漏洞。
  - 語言先驗（wordfreq 詞頻表，26 種語言）：小數點門檻（習慣用逗號的語言放寬到 −6，看沒標註的 108 頁的分布定的）、補重音符號、差一個字母的常用詞（標過的單據 Δ ≥ −7.5 的 14 個全對）；中文 2–3 個字「不是詞」的片段換成差一個字的標籤（Δ ≥ −6.5）。V1 國外讀字 81.8 → 86.7（多 20 組、沒有改壞）、國內 89.3 → 89.5；驗證頁不變。
  - 墨色影像補框重做：國外 86.7 → 88.9（多 9 組、沒有改壞）。
  - 不採用：多讀者投票（沒有 GLM 時 1,751 組，現在的仲裁 1,758 組）；墨色影像當裁判（1,739–1,759，沒有幫助：和第一讀者是同一個模型，意見一致不是獨立的證據）。
  - accept33.score：系統已經一字不差輸出的配對算「讀到」（中英兩行的標籤原本被算成沒讀到，V1 國內 16 組）。只影響 ①② 兩個分項，不影響召回與精確率；V1 正式成績不改，V2 起適用（PROTOCOL9 補充 j，要在 V2 打開之前寫進去）。
- 08:39 第 0 折訓練完、推論中；08:39 開始試「影像縮小一半再讀」（i1_016 的點陣字被切成 559 個碎框）。
- 08:45 第 0 折結果：新訓練的模型沒有比 S2 好（76.2 對 76.8）→ 08:47 停掉第 1 折（用 STOP 旗標存檔後停止），task_plan 235 結案。
- 08:47 縮小一半再讀：國外 265 → 288 / 346 組 → 寫 ocr33n.py（字高正規化 ＋ 碎框頁縮一半），08:48 起在 V1 95 頁上跑。GLM 的國外讀字停掉（底層的文字行要換了）。
- 08:52 縮小一半的測試跑完；08:57 字高正規化（> 40 → 約 32 像素）V1 95 頁跑完：國外 323 → 350 / 413 組、國內 474 → 474 / 563 組（都是還沒做任何修正的文字）。i1_016 沒吃到好處，原因是先被判成「字太小」而放大 → 改成先試縮小、信心變高就不放大。
- 08:58 補測目標行高 40（V1 縮小過的 46 頁）、驗證頁 71 頁用新 OCR 重讀（背景）。
- 09:01 規則 35–37：V1 國內 F1 82.2 → 84.4、國外 70.0 → 71.4、驗證頁 76.7 → 77.6（第二組），其他不變；沒有變錯的。舊版在 D:/p33/snap/r34。
- accept_run.sh 加上第二次偵測（ink）；freeze33.py 的清單加上 ink33.py、lang33.pkl。
- 09:08 OCR 換成新版（ocr33.py；舊版 D:/p33/snap/ocr33_before_shrink.py），sys33.sh 加 SHRINK_T=40 SHRINK_H=32；V1 用整套新流程重讀中（D:/p33/r2，r2run.sh）。
- 09:10 規則 38、39 加進 post33.py；用「沒標註的照片池改了幾頁」檢查規則的通用性 → 35–37 約 25 / 627 頁、38–39 只有 1 頁。目前規則在 V1 正式讀字結果上：合計 F1 79.2（國內 85.2、國外 71.1）。
- 09:17 分析國內統一發票讀不到的原因：16×16 點陣字、墨色褪掉 → 決定微調辨識模型（245）。
- 09:24 S1 在 V1 上推論完（78.0，S2 是 79.2）；F1 推論中。微調用的真實行 12,021 行已備好，合成行 4 × 7,000 產生中；09:29 起用 120 行合成字測試訓練流程。
- 09:32 標籤字典交叉測試（labtest2.py）→ 加 V1／驗證頁的標籤沒有幫助，不加（原本列在 238 的這一項取消）。
- 09:33 PROTOCOL9 補充 j 的草稿寫在 D:/p33/j_draft.md（凍結前定稿）。
- 09:35 微調流程測試通過（訓練、STOP 停止、存檔、寫回 ONNX、OpenVINO 載入）；期間記憶體只剩 0.7 GB → 訓練程式改成寬的行少放幾行、每 20 步清一次快取。
- 09:36 正式微調開始（合成 14,000 行＋真實 12,021 行、2,000 步、每批 12 行、學習率 6e-5；存 D:/p33/recft/F1/last.pt）。
- task_plan 247：公開收據 1,000 頁弱標籤 → F2 → S3，等顯示晶片空出來。
- 09:39 記憶體只剩 0.7 GB、一直換頁 → 停掉第一次微調（才 8 步）、第 3–4 份合成資料、前處理測試（dotexp，被微調取代）。
- 09:40 F1 在 V1 國外 70.4（S2 71.1）→ task_plan 246 結案。
- 09:43 微調改成固定 5 種形狀後重新開始（3,000 步，背景）；chain_s3.sh（247 的整條流程）寫好，等顯示晶片空出來。
- 10:00 第一輪辨識微調停在約 800 步（忘記原本的字）→ 配方改寫（recft33.py：三種資料同一步、學習率 2e-5、KL 權重 3）；第 300 步 w=0.3 在五組標過的資料讀字 1,701 → 1,744 / 1,948。
- 10:05 修字防護（lang33.own、lexfix33、types33 枱號）→ 標過的頁面沒有副作用。
- 10:15 V1 國外用新流程重讀完成（原辨識模型），模型推論中；接著 V1 國內。
- 10:24 V1 國外新流程的推論完成：讀字 81.1 → 91.3、F1 71.1 → 78.7（開發資料）。
- 10:30 recpub33.py：公開資料集訓練部分的真實文字行（人工標註的四個資料集，原模型讀錯 3,835 行＋讀對 5,000 行；自己標的 145 行）→ recft33.py flt 算標籤與影像的吻合分數；過濾（公開資料每改一個字 Δ ≥ −6、自己標的整行 ≥ −20）後「讀錯」剩 2,112 行（另留 200 行檢查用）。
- 10:34 辨識模型微調第二輪開始（recft_f2.sh：每步 合成×2＋褪色真實×1＋真實原樣 KL×2＋有答案×2，400 步，學習率 2e-5，背景）。
- V1 國內的第二讀者 656 / 1,042 行。r3run.sh（換新辨識模型從頭重讀 V1 ＋ 驗證頁）與 rrseed.py（框和文字沒變的行沿用第二讀者結果）寫好，等權重選定。
- 11:21 V2 的背景讀字腳本（v2_read.sh）與候選清單工具（vlist2.py）寫好；凍結前不執行、不看任何 V2 照片。辨識模型第二輪 225 / 400 步；40 張沒標註的統一發票由第二讀者重讀中（弱標籤用）。
- 11:26 規則 40（日期＋時間）加進 post33.py（舊版 D:/p33/snap/r39）；receval.py 可以測「兩個模型機率平均」。
- 11:33 rely33.py 寫好並用五組開發資料試跑；補充 j 的抄寫規則改正（國稅局專線與檢舉信箱照列）。
- 11:31 第三讀者測試（hy_test.sh）排在第二讀者之後自動開始。
- 11:38 S3 的照片池推論和辨識微調同時用顯示晶片 → 當掉（segmentation fault），微調沒受影響；S3 改成等顯示晶片空出來再接著跑（可以續跑）。
- 11:47 辨識模型第二輪練完（400 步）；11:47–12:15 評估各種混合比例。
- 11:52 起 35B 大模型（CPU）重讀 V1 兩個讀者不一致的 694 行；third33.py ＋ serve35.sh 寫好（正式流程用）。
- 11:59 照片池發票的弱標籤（ptw.npz）抽看：126 行裡很多是錯的（「合：1項 1件 → 一合：…」「TenRen'sTea → TenRensTEA」）→ 不用。F3 只加自己標的 79 行。
- 11:59 F3 開始（200 步，一步約 13 秒，預計 12:48 完）；同時 35B 在 CPU 上讀 V1（記憶體剩 0.5–2 GB，速度正常）。
- 12:04 edit35.py（大模型看圖檢查配對清單）與 editscore.py 寫好，等 35B 讀完有錯的頁就試。
- 12:17 使用者要求：記錄訓練曲線、把產出的圖收起來放進報告與簡報（256、257）。
- 12:20 辨識模型第三輪（F3）收尾（101 步）；12:22–12:47 receval3 比較五種組合。
- 12:33 curves33.py：9 次訓練的曲線圖＋CSV；cachetrain33.py、recft33.py 改成固定寫 curve.jsonl（還沒實際跑過，下一次訓練前先小量試跑）。
- 12:43 figs33.py：把系統輸出畫在單據上（對＝綠、錯＝紅）、三個讀者對照、Commons 作者與授權查詢；圖收在 phase33_results/figs（不進 git）。
- 12:52 使用者更正：不使用 VLM 是專案目標 → 第二讀者（PaddleOCR-VL）與第三讀者（35B）從主系統拿掉；S3 先停；配對模型能不能用語言模型已問使用者。13:00 V1 不用 VLM 的讀字率 89.4%（有 VLM 90.1%）。
- 13:04 vote33.py、page33.py、sys33.sh、accept_run.sh、v2_read.sh 改成零 VLM（多個 CTC 辨識模型投票：PP-OCRv6 微調版、墨色影像、OpenOCRv2）；沒有其他讀者時的輸出和舊程式逐位元相同。含 VLM 的舊版留在 D:/p33/snap/r40 只供對照。
- 13:09 訓練曲線記錄試跑通過（80 份）；S3 依 HOLD_S3 暫停，等使用者決定。
- 13:21 V1 國內（60 份、開發資料）不用 VLM 的配對分數：F1 83.1（讀字 90.9、配對 90.4、召回 82.2、精確 84.0）；同樣流程加 VLM 第二讀者是 85.0。電子發票證明聯 98.6／98.6（沒差）、統一發票 71.6／72.4、收據 78.7／84.1、車票 78.8／81.2。國外 35 份推論中。
- 13:22 三個 CTC 讀者投票（主讀者＝原辨識模型、K＝墨色影像、O＝OpenOCRv2；預設權重）在 V1 國內：讀得到的答案 490 → 500 / 563；拿掉 OpenOCRv2 只剩 492，拿掉 K 仍是 500。權重怎麼調都在 498–501 之間 → 預設值已經夠好，不用細調。
- 13:29 V1（開發資料，95 份 976 組）完全不用 VLM 的分數：合計 F1 **80.5**（讀字 91.3、配對 87.7、召回 80.0、精確 80.9）；國內 83.1、國外 76.9。同樣流程加 VLM 第二讀者是 82.2／85.0／78.7 → 拿掉 VLM 少 1.7 分。辨識模型還是原版，微調版與多讀者投票還沒加上去。
- 13:29 國外的三讀者投票：讀得到的答案 353 → 358–364 / 413（OpenOCRv2 有用、墨色影像沒用）；國內 490 → 500 / 563。
- 13:30 辨識模型最後版（F3v）剛開始就先停，改成先跑快速重讀（xread.py：微調版讀 V1 ＋ 驗證頁），再接 F3v。
- 13:42 微調版（F3 混合）快速重讀 V1＋驗證頁、三讀者投票＋字典修字：V1 讀得到 901 / 976（92.3%；有 VLM 時 879）、驗證頁 933 / 972（96.0%）。接著：S2 在新讀字上的 F1、小型編碼器測速。
- enc33.py（262）寫好、編譯過；EuroBERT-610m、210m 下載完（sha256 一致）。
- 13:57 S2 在新讀字上（零 VLM）：V1 合計 F1 **83.5**（國內 86.6、國外 79.4），超過有 VLM 的 82.2 → 259 完成（不用 B 讀者、權重用預設值）。
- V2 原圖下載完（325 張，沒看）。F3v 排在顯示晶片佇列；小型編碼器的訓練資料準備中（e_data.sh）。
- figs33.py 加 vote：零 VLM 多讀者投票對照圖（取代含 VLM 的三讀者圖）。
- 14:00 F3v（辨識模型最後版，加上 V1＋驗證頁讀錯的行）開始訓練，預計 14:45 完；小型編碼器的訓練資料準備好（e_data.sh）；字母符號規則加進 lexfix33.py（舊版在 D:/p33/snap/r41）。
- 14:05 分析 V1 剩下的 101 組配對錯誤 → 28 組是「標籤 值」黏在同一行沒切開 → 開始測切分門檻（264）。
- 14:10 小型編碼器的訓練程式加上「標籤與值併成一行」的擾動（--inline 0.3；S2 訓練時沒有用過）與半精度選項；第二階段（e2.sh）、權重平均（soupenc.py）、V1 評估（e_eval.sh）腳本寫好，等顯示晶片空出來。
- 14:17 recfto33.py（265）寫好、編譯過，還沒跑。圖冊加兩張：合成字行、合成版面。
- 14:22 決定：主系統的配對模型改成小型純編碼器（沒有 VLM、沒有語言模型），S2 只當對照；V2 兩個都只計分一次。簡報第 27 節草稿（presentation/src/build_phase33.py）與參考文獻 127–132 寫好，還沒接進整份簡報。
- 14:23 S2 特徵計算（CPU）在記憶體不足時當掉（segmentation fault）；排在後面的測速腳本一直等它的輸出檔 → 內建顯示晶片 14:37–15:24 閒置。之後的佇列腳本改成「一步失敗也繼續下一步」（xq5.sh）。
- 14:37 F3v 練完（200 步）：內建檢查 合成 0.906、褪色真實 0.883、原本讀對的行不變 0.974、原本讀錯 0.360（F3：0.912、0.903、0.981、0.340）→ 不能用 V1 比（練過 V1 的行），改用沒標註的照片池比（recpool.py）。
- 15:24 使用者「繼續」→ 重新開始：編碼器測速、S2 特徵改在顯示晶片上算；最後版辨識權重匯出到 D:/p33/recft/onnx_v。
- 15:32 切分門檻測完（264，不改）。E210（小型編碼器第一階段，28,176 份）開始在內建顯示晶片上訓練。

### 15:42 簡報第 27 節草稿看過一遍、照片池文字重修完
- 照片池四組的文字已經全部改成「字典修字」版（沒有 VLM）：x/cat_intl 698、x/cat_tw 331、x/pool_intl 318、x/pool_tw 57 頁 → 各組的 pages_e.jsonl。之後的弱標籤只用這一版。
- 簡報預覽（17 頁）：修掉第 7 頁公式壓到圖片出處；第一輪改成原生圖表（這一輪 對 部署中的系統）；實例改成「照片 ＋ 原生表格」（figs33.py pairs 另外輸出 照片_*.png／.json）；曲線圖例移到圖下面。
- E210 第一階段：800 / 28,176 份，每份約 0.57 s，預計 20:00 左右完成。

### 15:50 訓練之後的佇列（D:/p33/chain_e.sh，E210 第一階段一結束就跑）
1. e_eval.sh E210：V1（開發資料）四視角分數，單獨與和 S2 合併（S2 只是對照）。
2. e2.sh E210b E210 3000：第二階段（自己標的訓練單據 ＋ 換標籤頁為主）→ 3. 評分。
4–6. V1 對半拆：各加一半 V1 接著練（E210h0、E210h1），用另一半計分（foldcmp.py，單據為單位的配對 bootstrap）→ 有明顯變好，最後的版本才加 V1 與驗證頁一起練。
7. o1.sh：OpenOCRv2 微調（400 步、只用訓練頁讀錯的行）→ 加權平均 0.7 → V1 與驗證頁重新投票；讀得到的答案要超過 901/976 與 933/972 才採用。
- 修正 enc33.py join：一個中文字可能拆成好幾個 token（起點相同），原本後面的 token 會蓋掉第一個的切分機率 → 國內掉到 78.7；修好後 S2 和自己合併 = S2（83.9），確認無誤。
- 驗證頁、V1 剩下讀不到的答案：55 組左右真的讀錯（手寫、糊掉的點陣字、長段落裡一個標點）；配對的問題比較大（讀得到時 88.8%）。

### 15:52 辨識模型選 F3（249 / 255 結案）
- 沒標註、沒訓練過的照片池各 45 頁，兩版讀法不同的行拿獨立的 OpenOCRv2 比：國內同 F3 26、同 F3v 33；國外同 F3 16、同 F3v 12（合計 42 對 45，看不出差別）→ 照事先說好的規則用 F3（在 V1 與驗證頁驗證過：901/976、933/972）。D:/p33/recft/final 不用換。
- 開始演練：24 份 V1 單據從原圖跑整套零 VLM 讀字（低優先權，CPU）。

### 16:10 簡報第 27 節接進完整簡報（試做版 D:/p33/deck_test.pptx，337 頁；正式檔沒有動）
- build_deck.py：接上 build_phase33（一頁摘要、時間線、取捨總表、預期對實際、結論、限制、下一步）；總結節由 27 改成 28（各階段的模組一起改，原檔備份在 D:/p33/snap/deck_before33）；目錄字級改 8.5，28 節一頁放得下。第二輪的數字從 D:/p33/v2/final_V2.json 自動帶入。
- E210 第一次驗證（3,000 份、一個視角）：驗證頁 73.8 / 66.0、V1 71.7 / 61.8。
- 演練：國內 12 份讀得到 112 / 116（開發時 111）；國外 12 份進行中。

### 16:15 演練結束：從原圖整套重跑 = 開發時的讀字
- 24 份 V1 單據（國內 12、國外 12）：讀得到的答案 演練 302、開發 302、答案共 308；差的只有兩組（多讀到「負責人」、少讀到一個遮罩卡號的第一個 *）。時間：國內 12 份 6.6 分、國外 12 份 15 分（低優先權、訓練同時在跑）→ V2 約 100–120 份估 1.5 小時。

### 16:20 書面報告的產生程式（report33.py）與一個要講清楚的事實
- phase33_results/report33.py → Phase33_報告.docx（python-docx；數字、曲線、圖都從結果檔讀，第二輪沒有 → 寫「待跑」）。試做版 D:/p33/report_test.docx，14 頁、12 張圖、10 張表，用 Word 轉 PDF 看過版面。
- **要揭露**：兩輪驗收的答案、以及 141 份自己標的訓練單據，都是 AI 助理（Claude 與它派出的標註代理）看圖標的，沒有人工複核。系統執行時不用 VLM，但訓練標註來自 AI → 報告、簡報的「限制」都已寫明，不寫成「由我製作」。

### 16:20–16:50 使用者問「人看沒看過的單據大約幾 % 準」→ 量完、決定寫進協定
- human33.py agree：三組真人對同一批 199 份英文表單的答案兩兩互比 87.8／80.8／77.8（平均 82.1）；五種語言 250 份 70.5；V1 國內初稿對定稿 99.4（上限）。資料：FUNSD 原版、Vu 2020 修訂版（D:/p33/dl/funsd_vu，公開檔）、RFUND。
- PROTOCOL9 補充 j：目標維持 90%，人類參考線 82；凍結紀錄改叫補充 k（j_draft.md、mkv2_33.py 已改）。
- final33.py、figs33.py human、report33.py（2.1 節）、build_phase33.py（多一頁）、refs.py（133–137）同步；報告試做版 13 張圖、11 張表。
- 16:52 演練 accept_run 的配對與計分那一半：通過（CPU、E210 的 6,000 份權重）。enc33.py 加 LiLT 骨幹（EncL、tokenizer、build），kvllm33.encode_page 加分隔與來源標記的替代；CPU 測試通過，等晶片空出來測速度。
- 16:58 LiLT 與 EuroBERT 一起預測（詞表不同 → 對到字元位置再平均，enc33.fuse）在 CPU 上通過；join 改寫後對 S2 的結果逐項相同。晶片上的順序（自動接續）：E210 → 評估 → E210b → 評估 → OpenOCRv2 微調與重新投票 → night.sh（LiLT 測速、第一階段、第二階段 → 弱標籤 → 對半拆 → 最後的第二階段）。E610 不跑（14 小時，而且模型變大不是主要因素）。
- V2 在 22:30 之前不打開（答應使用者在那之前可以改及格線）。
- 20:46 E210 第一階段快練完（27,840 / 28,176 份；比預估的 20:15 晚約 35 分鐘）。驗證頁一種視角 F1：國內 82.7、國外 77.8；V1 77.4 / 64.6。接下來自動跑 chain_e.sh（評估 → E210b → 評估 → O1 → night.sh）。V2 仍未打開。
- 20:50 E210 第一階段跑完（28,176 份、19,066 秒 ≈ 5 小時 18 分，每份 0.68 秒）。最後（一種視角 F1）：驗證國內 82.3、國外 78.5；V1 國內 78.1、國外 64.9。curves/P33_E210.png 已重畫。chain_e.sh 自動接著評估。
- 20:49 report33.py：模型表、訓練資料表、「試過沒用」表改成讀 decide.json，最後決定用什麼就自動寫什麼（o1／lilt／pool／v1）。j_draft.md（凍結紀錄草稿）換成 night.sh 的做法。
- 20:51 curves33.py 修正：小型編碼器的紀錄把 F1 叫做 F，圖上原本漏畫 F1、還寫「沒有記錄」→ 一行改名；「合計」的標題也跟著改對（四組合計，不是兩組驗證頁）。P33_E210.png 重畫。
- 20:53 E210 第一階段在 V1 四視角 F1 73.1（國內 78.5、國外 65.9）；第二階段 E210b 開始（約 21:27 跑完，接著自動評估）。規則 41 查過證據，不採用。
- 21:27 E210b（第二階段）評估完：V1 F1 71.6，比第一階段的 73.1 還低；S2 是 83.8。照原計畫凍結，主系統會明顯偏弱 → **凍結延後**（V2 仍未打開；當初答應的是「22:30 之前不打開」，延後不影響）。
- 21:31 O1（OpenOCRv2 微調）才跑 4 / 400 步、估計要 107 分鐘 → 用 STOP 檔停下，晶片先讓給更重要的：S2 標照片池（teach.sh，約 70 分鐘）。night.sh 停在 HOLD_N。O1 之後有空檔再跑。
- 21:45 找到小編碼器漏答的主因：公開收據與合成資料的標籤教它「不要切開標籤和值」（數字在 findings.md 21:45）。規則 41、42 採用（E210 的 V1 國外 64.9 → 68.4，沒有弄壞任何一組）。接著清訓練標籤、改 label_page，等老師標完照片池就重練第二階段。
- 21:47 找到自己程式的錯：我們標註方式的單據，有冒號的「標籤：值」切點完全沒有監督（label_page）→ 修正，所有訓練檔重新檢查，現在 100% 有監督。
- 21:50 clean33.py：清標籤、公開收據照我們的規則重標（2,025 份）；swap33.py 加 --to（15 種語言的換標籤，2,154 份）。新腳本 e3.sh（第二階段）、e1c.sh（一次練完）、n3.sh（佇列）、dec3.py（自動決定，只看 V1）。舊的 night.sh／decide.py 不用了。
- 21:56 失誤：標照片的工作已接著跑下一組（pool_intl），我又啟動訓練 → 兩個工作同時用晶片約 1 分鐘；用 STOP 檔讓訓練停下、清掉重排（只練了 8 份，沒有留用）。
- 21:57 佇列（n3.sh，背景）：pool_intl 標完 → E210n（標籤修好；沒用到 S2；7,000 份）→ cat_intl → E210d（加老師的弱標籤）→ LiLT（L2，一次練完 26,000 份）。V2 仍未打開。
- 22:01 滿分測試（oracle.py）：配對全對時 V1 F1 約 90（召回 89.4、精確 90.9）→ 讀字也是瓶頸；規則 27 小修正；訓練頁漏標的兩個欄位補標；驗證頁併進訓練（選擇只看 V1）。E210n 等 pool_intl 標完就開始。
- 22:06 E210n 開始訓練（7,000 份、從 E210 接著練；標籤修好、沒有用到 S2），預計 23:25 練完並自動評估、自動決定（dec3.json 的 fix）。開始前在 CPU 用 16 份／8 份試跑兩種配方（e3.sh、e1c.sh），損失正常、評估跑得完。
- 22:08 檢查訓練答案的對齊（unal.py）：讀得到卻沒標到的答案，國內訓練 10 / 681、國外訓練 31 / 966、V1 15 / 514 與 15 / 387 → 標籤本身沒問題，不用再改。
- 22:11 簡報第 27 節單獨做成測試檔（/d/p33/deck27.py，5 秒）：新的兩頁（訓練標籤的錯、滿分測試）版面正常；長條圖等新分數補 dev33.json。
- 22:14 測試版 Word 報告 16 頁都看過，版面正常。佇列改成兩段：n3.sh 做完 E210n 的評估就停（HOLD_N3）→ n4.sh 自動接手（老師標照片池 698 張約 23 分鐘、公開資料的真實頁面 1,000 份約 48 分鐘 → E210d → LiLT）。標照片的這 70 分鐘用來分析 E210n 的錯。
- 22:26 等訓練時：① 規則試驗「有把握的值不再切」不採用（findings 22:22）② 凍結草稿改寫成新配方（j_draft.md）③ 新程式 check33.py：抽查答案的離線網頁，用第一輪資料測過（V2 計分後才產生正式版）。可用記憶體剩 3.4 GB（VS Code 約 11 GB、訓練 7 GB）→ 訓練期間不同時跑 OCR；V2 的背景讀字要排在兩次訓練之間。
- 22:32 凍結的準備：accept_run.sh 的 COMPARE 可以一次放好幾個對照模型（各算各的）；/d/p33/freeze_k.sh 試跑通過（115 項，全部檔案都在）；可靠度分數的重新擬合先用 E210 試過（資料夾 r2/rely，門檻 0.788 → 精確 90%、涵蓋 59%）。簡報與報告改成照 dec3.json、final_V2_*.json 自動寫（舊版在 snap/）。
- 22:32 教訓：上面兩件事（雜湊 15 GB、可靠度擬合）和訓練同時跑 → 晶片訓練從每 160 份 100 秒變成 300 秒。內建顯示晶片和 CPU 共用電力與記憶體頻寬，訓練期間不跑吃 CPU 的工作。E210n 預估改成 23:35。
- 22:33 E210n 看了 2,000 份時（一種視角）：V1 國內 75.8、國外 57.6（召回 64.4、精確 52.1；第一階段結束時是 78.1、64.9）。國外多輸出很多，但第一階段中途也有 56 → 66 的跳動，等 4,000 份再判斷。
- 22:38 記憶體不足（剩 1.3 GB：VS Code 13 GB、另一個專案在跑測試、訓練 7.6 GB）→ 停掉自己在 CPU 上的中途檢查，訓練沒有中斷。之後訓練期間只跑 1 GB 以內的小工作。規則 1 修正採用（findings 22:34）。
- 22:45 E210n 停在 2,296 份（不用）：公開收據弱標籤沒有反例，約三成訓練頁只教「是標籤／值」（findings 22:40）。n3、n4 佇列都已結束。晶片改跑 teach.sh（老師標國外照片池 698 張，約 23 分鐘），同時改 own() 補反例。
- 22:50 反例補好（findings 22:46）。佇列 n5.sh 排在照片標記（約 23:12 結束）後面：E210n 重練 7,000 份（約 80 分鐘）→ V1 評估 → 接 n4.sh（公開頁弱標籤 → E210d → LiLT → 合併）。舊的 E210n 移到 runs/_old/E210n_noneg（只留曲線）。
- 23:07 照片池弱標籤完成：355 份（台灣 113、國外 242），每份都有反例；換標籤頁 710 份。E210n 於 23:06:54 開始重練（補好反例的資料），第一次評估約 23:30。
- 23:42 補反例有效（一種視角，V1）：2,000 份時國內 79.9、國外 68.1、合計 74.9（沒補反例那次：75.8、57.6、67.5；第一階段結束：78.1、64.9）。4,000 份時 79.1、66.4、73.7，中途起伏，份數事先定好、不挑中間的模型，繼續練到 7,000。使用者又說了一次「繼續」，沒有提及格線 → 維持 90，人類參考線 82。
- 00:20 E210n 評估完（findings 00:14）：單獨 74.44，沒有比 E210 高；兩個平均 76.12。資料多樣性才是瓶頸 → 老師多標第二批公開頁 2,204 頁，新佇列 n6.sh 已排在第一批（約 01:00 結束）後面；n4.sh 由 HOLD_N4 停在標完之後。預估：第二批 02:20、E210d 03:45、LiLT 約 06:00。
- 00:20 enc33.py 多模型平均統一用 fuse（和開發時的 join 相同）；accept_run.sh 的 COMPARE 可以寫 A+B。接下來：定稿凍結說明 → 凍結 → 看 V2 照片。
- 00:22 **第二輪系統凍結（00:21:49，123 項；PROTOCOL9 §8 補充 k）**。凍結前檢查：驗收程式的多模型路徑和開發時的平均一致（4 頁，差 ≤ 0.0005）。從這時起不改任何凍結的檔案；開始看 V2 照片（sheet.py，照 rank 順序）。
- 00:48 **V2 答案第一遍抄完**（00:22 凍結之後才開始看圖，沒有跑過、沒有打開過任何系統對 V2 的輸出）：看過 321 張，收 66 份、有值 679 組（含 □）。國內 47 份 491 組（電子發票 15、統一發票 10、收據 14、車票 8），國外 19 份 188 組（收據 1、票證 12、帳單 5、表單 1）。檔案 D:/p33/anno/v2_{tw_a,tw_b,in_a,in_b,in_c}.txt → out/v2.jsonl（v2conv.py 檢查通過）。§1 沒寫清楚的六種情況的處理寫進 PROTOCOL9 §8 補充 l。下一步：第二遍逐字核對 → 凍結答案。
- 00:48 佇列：老師標第一批公開頁（1,000 頁）從 00:14 跑到現在，還沒結束；n6.sh（第二批 → E210d → LiLT → 選主系統）在後面等。
- 00:57 **V2 答案第二遍核對完、答案凍結（00:56:41）**。66 份全部放大逐字核對，改 2 處：s2_005 備註的標點看不清 → □；j3_028 合计列補「合计 → 1」（訓練頁有相同作法）。另外拿新答案的標籤和以前標過的 1,664 種標籤比對，沒有錯字。凍結：國內 47 份計分 471 組、國外 19 份計分 173 組，合計 644 組；沒見過的上傳者 15 份（都是國外）。sha256 寫進 PROTOCOL9 §8。
- 00:57 v2conv.py 修正：有幾張原圖是 .png，檔名改從 manifest 取（不然 mkv2_33.py 會以為那幾張還沒看）。
- 00:56 第一批公開頁（1,000 頁）老師標完：40 分鐘；弱標籤（照片池 ＋ 公開頁 ＋ 換標籤）共 1,320 份。n6.sh 00:56:36 接手：第二批 2,204 頁 → E210d → LiLT → 選主系統。
- 00:58 V2 讀字放到背景（v2_bg.sh，低優先權、一次一個 OCR 程序；當時可用記憶體 14 GB），最後 accept_run.sh 會跳過做過的影像。
- 01:15 讀圖與標註在背景跑的時候，把收尾的程式先準備好（都不碰凍結的檔案）：
  - 報告與簡報：主系統用了哪幾個模型、弱標籤有沒有用到，改成從 main33.json 讀（maindec.py）；「開發過程」的表加一欄「配對模型」，並補上小型純編碼器那一列（V1：讀字 93.5、讀得到時配對 80.8、召回 75.6、精確 76.6、F1 76.1）；加兩輪照片總覽與 161 張照片的作者、授權附錄。用假數字演練過，版面正常。
  - 第二輪計分腳本 v2_score.sh（prep → run → score）；score 只能跑一次，答案的 sha256 要和 PROTOCOL9 相同才跑。
  - **找到一個會讓對照分數變成 0 的問題**：凍結的 base_run.sh 會把國內 id 第一個底線前的字切掉，第二輪的 id（v2s1_001）會變成 001。不改凍結的程式，改用 id 前面加「b_」的清單（v2_base.sh，已排在讀字後面）。
  - 計分程式輸出的類別名稱在第二輪會是「國內／v2s1」→ 報告與簡報讀取時對應回 s1。
  - 抽查頁先做好：D:/p33/V2/check/index.html（32 份、407 組；只有照片和答案，沒有系統輸出），計分之後再交給使用者。
- 01:15 進度：老師標第二批 a 從 00:56 開始，速度和第一批差不多，約 01:45 做完；V2 讀字做到第 17 張（國內 47 張裡）。
- 01:21 記憶體只剩 0.8 GB（老師標註 ＋ 讀圖同時跑）。原因：老師那支程式把四層特徵都留在記憶體，標 1,100 頁到最後約要 17 GB。處理：停掉讀圖（已讀完的 34 張國內圖都完整、沒有失敗），改成輪流：第二批 a 標完（HOLD_N6）→ 全速讀 V2 → 對照組 → n6.sh 接著標 b、訓練（v2_full.sh 自動接）。主系統與答案都沒有動。預估 E210d 05:00、LiLT 08:00 左右。
- 01:43 老師標完公開頁第二批 a：1,100 頁留下 1,024 頁（45 分鐘）。和公開答案對得上的比例和第一批相近。n6.sh 照計畫在 HOLD_N6 停下；v2_full.sh 01:43:47 接手，凍結檢查後全速讀 V2。
- 02:09 **第二輪的 66 張照片讀完**（凍結檢查通過；國內 47 張、國外 19 張都有輸出，沒有任何失敗）。部署中的系統也在同樣的照片上跑完（國內 508 組、國外 148 組輸出，id 和答案檔一致）。兩邊都沒有計分、也沒有打開看內容。
- 02:09:23 n6.sh 接著跑：老師標公開頁第二批 b（1,104 頁，約 02:55 結束）→ 換標籤 → E210d（12,000 份）→ V1 評估 → LiLT → 選主系統。
- 02:52 老師標完公開頁第二批 b：1,104 頁留下 1,046 頁（43 分鐘）。弱標籤一共 3,390 份（照片池 355 ＋ 公開頁 965 ＋ 2,070）；換標籤的複本 2,070 份另計。
- 04:47 **E210d 練完**（從 E210n 接著練 12,000 份、加老師的弱標籤；1 小時 53 分）。V1（四種視角、不用 VLM 的讀字）：召回 78.6、精確 73.6、F1 **76.0**（國內 79.9、國外 70.8）。E210n 是 74.4、E210 是 75.2 → 加弱標籤有幫助，主要是召回變高，精確反而低一點。
- 04:48 pick33.py（只看 V1，規則事先寫定）：E210d 76.02 → ＋E210n 76.74 → ＋E210 **77.06** → 三個都用。還要等 LiLT（L2）。
- 04:49 LiLT 在內建顯示晶片上測速通過（每份平均 0.36 秒）→ L2 開始一次練完 26,000 份，預估 07:30 左右。
- 04:55–05:25 L2 在晶片上練（預估 08:30 左右），同時準備下一輪（不動凍結的檔案、不碰 V2）：
  - enc34.py（新檔）：① EuroBERT-2.1B 只練 LoRA 與頭 ② 另一個來源的純編碼器 mmBERT-base（MIT）③ 老師的軟標籤（KL）。做法是換掉 enc33 的四個函式，凍結的程式沒有改。檢查：軟標籤 = one-hot 時損失和硬標籤完全相同；mmBERT 每一層的輸出和官方實作相同（誤差 0）；LoRA 版只有附加層與頭有梯度、存檔再讀回相同；16 份的端到端演練通過。
  - 公開頁第二批的軟標籤做好（x/pubpl2a|b/soft.jsonl，2,070 份）：原本 27% 的段沒有監督，補上之後剩 2%。
  - 多語言真實單據：FinePDFs 的關鍵字搜尋服務一直沒載入；掃文字欄太花網路（每個檔約 4 GB、命中很少）→ 改成只讀網址欄（每個檔 80 MB），用檔名裡的 invoice、rechnung、facture、請求書等字找；捷克文 4 個檔就有 718 份。PDF 從 Common Crawl 取回，文字層直接轉成「行＋位置」。21 種語言在背景收集（web_all2.sh）。
  - 簡報兩個標題縮短、照片總覽的類別名稱放大（figs33.py、build_phase33.py）；演練檔 26 張都匯出看過這兩張，正常。
- 05:26–05:40 **補做第一輪答案的回圖複核**（計分後漏做的步驟）：552 個不一致全部分類比對，36 份文件裡看不準的地方放大回原圖看，沒有抄錯；i1_009 的小數點是逗號，答案正確。正式分數不變。程式在 D:/p33/rev（rev1.py、near.py、allmiss.py），第二輪計分後用同一套。
- 05:30–05:40 下一輪資料：第三批公開頁 2,000 頁抽好；網路頁的內容篩選（web_filter.py）完成並看過樣本；標註腳本 next1.sh 寫好（第二輪沒計分前會拒絕執行）；找到下一次驗收的新來源（掃描件，依網域切開，v3 那一半沒有下載）。
- 05:40 報告與簡報的程式加上「計分後的核對」（讀 D:/p33/rev/review.json；第二輪核對完補上 V2），演練版重新產生、句子正常。網路頁轉換遇到表情符號會當掉 → 修好、英文重轉（574 頁，篩選後 41 頁）。
- 05:42 背景：L2 訓練（約 08:30 完成）、其他語言的 PDF 收集、收完後接著列出國外掃描件的網址（web_surl2.sh；不下載 v3 那一半）。
- 06:30 網路 PDF 第一批收完：22 種語言、8,099 頁，內容篩選後 880 頁。
- 06:40 找到中文、日文頁被切碎的原因：有些內嵌字型的字框很寬，會和前一個字重疊 → 轉換程式改看字的中心；拉開印的單字標籤（姓　名）接成一行。篩選時年／月／日、數字這類本來就單獨印的字不算「切碎」。中文留下的頁從 103 變 206。
- 06:45 第二批：看每個關鍵字的命中率（法文 bon de commande 37%、斯洛伐克文 objednávka 約 50%、德文 angebot 11%），只抓命中率高的，再用修好的程式全部重轉（web_all3.sh，背景低優先權）。
- 06:45 第三輪驗收的草案寫好（phase33_results/PROTOCOL10.md）：照片改用網路上的掃描件 PDF，依網域切開，每個網域最多 1 份。寫的時候 v3 那一部分沒有下載、沒有看過。
- 06:40 弱標籤 3,390 份全部補上老師的軟標籤（x/pl_s2.jsonl；硬標籤逐份比對完全相同；沒有監督的段從 51,919 降到 2,853）。下一輪的訓練與評估腳本 e4.sh、e5.sh、e_eval4.sh（= 凍結的版本換成 enc34.py）。
- 06:40 國外掃描件的網址清單收完（17 種語言、約 4,200 份）。
- 06:47 下一輪的訓練程式 enc34.py 補上第三種軟標籤：老師說「這一段接在哪一段後面」的機率（原本只有角色和連結）。測試：把硬標籤寫成 0／1 的軟標籤時，切段、角色、合併、連結四種損失都和硬標籤版完全相同（4 頁）；LoRA 版凍結參數沒有梯度、存讀後輸出相同。
- 06:47 弱標籤 3,390 份重新產生（含合併），硬標籤的內容逐份相同（只有「沒有監督」的段換了編號）；軟標籤 49,066 段，其中 2,406 段老師認為要接在別段後面。每份多花約 0.01 秒。
- 06:47 L2 練到 13,440／26,000 份；第二輪仍沒有計分、沒有打開輸出。
- 07:00 多行的漏接：V1 裡標籤或值跨行的 76 筆，主系統漏 46 筆（61%），老師抓得到其中 28 筆；單行的 828 筆只漏 116 筆（14%）。訓練程式加上折行擾動 wrap（多行比例 3% → 8%），2,100 份測過：文字、角色、連結都不變；資料流 120 份沒有錯誤，每份多花不到 0.01 秒。
- 07:00 老師和小模型合併沒有比老師單獨好（S2 84.1；＋E210 80.7、＋E210n 81.7、＋E210d 82.2）→ 下一輪仍用老師單獨當標籤來源。
- 07:00 V3 候選清單的程式 web_cand.py（只有網址）與訓練頁合併 web_join.py（去掉候選網域）寫好並試跑；等第二批 PDF 與中文清單收完再產生正式版。
- 07:14 網路 PDF 第二批收完並全部重轉：22 種語言，篩選後 2,093 頁（原本 880）；中文 262 頁，其中約 229 頁是繁體。抽看：訂購單、請款單、收據、投標公告、費用表，也有少數公告類文字。
- 07:14 計分後要用的程式都先寫好、試跑過：核對圖（rev/page.py，一份一張：照片＋所有不一致）、第二輪答案轉訓練資料（v2own.sh）、下一輪佇列（n7.sh：老師標新頁 → E210s → mmBERT → 只看 V1 挑組合，寫 main34.json）。計分前執行會被擋下（試過）。
- 07:30 第三輪候選清單定案（1,168 個網域各一份，只有網址；sha256 記在 PROTOCOL10 草案），這些網域的頁面不進訓練資料；下載程式仍然擋住 v3 那一部分（試過）。訓練用的網路頁：1,906 頁（22 種語言，國內最多 450 頁的上限沒用滿）。
- 07:30 下一輪佇列改成「每階段一行」：L2s、E210s（現有軟標籤＋折行＋第二輪答案）→ 老師標 3,906 頁 → L2w、E210w → mmBERT。
- 07:29 L2 在 18,000 份時單視角 V1 F1 75.9（E210d 練完 75.1），國外 72.5（E210d 69.7）。
- 08:33 **L2（LiLT-InfoXLM）一次練完 26,000 份**（3 小時 44 分）。V1（四種視角）：召回 79.2、精確 75.9、F1 **77.5**（國內 79.5、國外 74.9；讀得到時配對 85.3）→ 單獨就比 EuroBERT 的三個模型高（76.0／75.2／74.4），國外最明顯（E210d 70.8）。國內車票只有 55.5（E210d 較高）。
- 08:36 pick33.py（規則事先寫死、只看 V1）：L2 77.53 → ＋E210d **78.60** → 再加 E210 78.54、E210n 77.83 都沒有變高 → **主系統定案 = L2 ＋ E210d**（main33.json）。
- 08:37 接著：① 確認正式執行的合併和挑選時相同 ② prep（可靠度分數重新擬合、sha256 寫進 PROTOCOL9）③ run（V2 四視角）④ score 一次。
- 08:50 **第二輪正式計分（只跑一次）：沒達標**。主系統（L2＋E210d，執行時沒有 VLM、沒有語言模型）召回 72.7、精確 72.0、**F1 72.3 [65.2, 78.6]**（國內 76.9、國外 59.3）；讀字 89.1、讀得到時配對 81.5。訓練也沒有語言模型的版本 71.5；對照 S2 74.6；部署中的系統 44.5。人類參考線 82：三個都低於。
  - 下一步：① 每個不一致回照片核對 ② 錯誤分析 ③ 下一輪訓練在晶片上接著跑 ④ 報告、簡報、抽查頁。
- 2026-12-26 08:53–09:06：
  - 決定：第二輪計分後，V2 不放進訓練，改當第二份開發集（V1＋V2 = 161 份、1,620 組），用來挑下一輪的模型；第三輪（V3）才是下一次沒偏差的驗收。
  - 下一輪訓練（n7.sh）08:5x 開始 → 發現連結損失 4.49（正常 0.15–0.2）。原因：軟標籤的連結目標有 376 個（279 份）指到自己，連結頭把對角線遮成 −1e4，損失變成幾百。修法：enc34.py 的 losses() 跳過指到自己的目標；22 個訓練檔都重新檢查過（pl_s2 0.34，其他正常）。壞掉的那次移到 D:/p33/_old/L2s_selflink，09:01 從 L2 重新開始，前 160 份的連結損失 0.22。
  - 複核第二輪答案（和主系統不一致的 358 處、47 張放大圖）：抄錯 2 處（印的是「NO.」，我寫成「NO」）。正式分數 72.3 不改；改正後 72.6（複核後）。
  - 錯誤分析（主系統，V1＋V2，字都讀對的 1,478 組漏 234 組）：同一行切段 82、連錯 53、值跨行 38、標籤跨行 33、角色 28；另外 134 組是沒讀到。
- 2026-12-26 09:06–09:25：
  - Word 報告（phase33_results/Phase33_報告.docx，30 頁）用正式數字產生，逐頁看過；改了表格對齊、短表格不跨頁、範例圖字放大、主系統的訓練曲線放大、其他曲線移到附錄 B、加「漏在哪一步」「可靠度分數」「下一步」。
  - 簡報第 27 節加 5 頁（漏在哪一步＋可靠度、第二輪實例 4 張），完整簡報已重建（352 頁）；舊檔備份在 D:/p33/_old/deck_1219.pptx。
  - 查到韓文罰單 19 組全部沒讀到的原因：程式錯誤，不是模型。原圖是正反兩面疊在一起，讀字時切成兩頁；script33.py 看到長寬比不同就跳過（本來是為了轉正過的頁），page33.py 又只留面積最大的一頁。161 份開發資料裡只有這一份受影響。
  - 修法（新檔，凍結的檔不動）：split34.py 在最前面把含多張單據的圖切成獨立的圖（id 加 #p0、#p1），後面每一步照舊；final33.py 本來就會合併同一份文件的多頁。
- 2026-12-26 09:15–09:30：
  - 韓文罰單修好之後重跑：讀到的答案 0 → 18／19；主系統配對 19 組對 5 組、輸出 21 組（對整體 F1 幾乎沒有影響，因為多輸出的也多）。
  - 印出 V1、V2 每一份漏掉與多輸出的配對（D:/p33/rev/e_*.txt）並分類 → 寫進 findings；第三輪改進項目 292–298 寫進 task_plan。
  - 開始補算 E210、E210n 各自在 V2 的輸出（cpu_old.sh，CPU 低優先權），給驗證器（294）用。
- 2026-12-26 09:30–09:46：
  - 294 驗證器：verify34.py 寫好。候選 = 平均模型＋四個小模型各自的解碼（2,384 組，召回上限 82.6）；梯度提升樹（82 個特徵），依文件 10 折交叉驗證、3 個種子：**F1 76.13 → 78.5**（精確 75.0 → 85.4、召回 77.3 → 72.8）。V2 國內 76.9 → 79.4、國外 59.3 → 61。只刪不加和「重新挑選」分數一樣。
  - 不同切分門檻的候選只多 11 組對的、分數沒變 → 不用。小修改產生的候選只多救 36 組 → 不做。學習曲線 19 份 77.5、127 份 78.4 → 驗證器已飽和，再進步要靠更好的底層模型。
  - 上限測試：把 S2（對照用、不進主系統）也當投票者 → F1 81.5。代表「更強而且不同」的模型很有價值 → 決定晶片空下來就測 EuroBERT-2.1B（純編碼器）。
  - 規則檢查：42 條後處理規則在 V1 值 +5.48 分，在 V2 只值 +0.25 分（幾乎全是看著 V1 調出來的）→ 之後不再加手調規則（295、296 不做）。
  - 可靠度：驗證器分數當可靠度，V2 上精確率 ≥ 95% 的輸出占 54%（原本 27.7%）、≥ 90% 的占 68%。
  - awake.py 只認得「33.py」→ 改成也認得 34.py，重開（bngmeiv0z）。
- 2026-12-26 09:46–10:12：
  - 報告（31 頁，新增第 9 節「第二輪之後的改進」）與完整簡報（353 頁，新增 1 頁）重建並看過；韓文罰單的原因改成程式錯誤；research_notes.md 補上第二輪與今天的結論。
  - 驗證器的來源測試：同家族的三個 EuroBERT 77.3、LiLT 單獨 77.2、LiLT＋EuroBERT 78.5、四個 78.5 → 同家族再多也沒用，不同架構才有用；S2 單獨 81.4（對照）→ 最強的單一模型最重要。每個視角分開投票 +0.3；第二層驗證沒有用。
  - 決定：晶片接下來練 EuroBERT-2.1B（enc34.py 加 HEADS=從小模型的頭開始；big.sh），不練 E210s。HOLD_N7 已放，L2s 評估完佇列就停。
  - 新流程 pair34.py（讀字工作夾 → 各模型 → 平均 → 驗證器）寫好，開發資料上重現 76.13 → 78.5。
  - 用新版讀字流程（sys34.sh）試跑 12 份開發用的 A4 掃描件（dev 那 1/4，不是 v3）。

### 2026-12-26 10:35：L2s 有用（單獨 77.0）；驗證器去掉數量特徵；A4 掃描件的兩個弱點
- 12 份開發用 A4 掃描件（捷、法、葡）看了 6 張：單純的「標籤：值」大多對、分數也高；弱點 = 明細表。① 空格千分位（2 500.00）133 處有 33 處被切開（切分機率 0.5–0.76；訓練資料裡這種寫法只有約 0.3%）② 對的配對被驗證器壓到 0.40–0.46（模型本身 0.97–0.99）。
- 驗證器換領域測試（只用國內練 → 國外）：70.6，比不用驗證器（71.0）差 → 去掉頁面幾行、同標籤幾個值、國內外等 6 個數量特徵 → 71.5；留一種類 78.3 ≈ 一般交叉驗證 78.4；門檻 0.4 → 0.3。舊組合 78.5 → 78.7。
- L2s（L2 接著練 8,000 份，軟標籤＋折行）：V1＋V2 77.01（L2 75.47；V1 79.0、V2 74.0）。直接平均沒有更好（L2s＋E210d 76.5），但加驗證器 79.3（三個種子 79.1／79.6／79.3）= 目前最好的零 VLM 組合（S2＋驗證器 81.4）。
- EuroBERT-2.1B 在內顯可以跑（輸出和 CPU 一致），每份約 4.3 秒。
- 10:50 國內開發用掃描件 12 份（保單、要保書、領據、存款單、訂購單、名冊、授權書）跑完，沒有出錯。看了 8 張：保單、名冊、領據大多對，分數也高。弱點：① 勾選方塊（塗黑的 ■ 沒讀出來 → 分不出選了哪個）② 整欄都是「匯款」被接成一長串 ③ 兩層欄名（支出憑證／字號）、疊兩行的標籤（申購人／姓名）④ 一格一個字的編號欄。②③ 由訓練增強與網路 PDF 標籤教，①影響小先不做。
- 新的計分程式 final34.py（吃 pair34 的配對 json，多報每份平均、有無品項表、q 門檻）寫好，用 V2 檢查過程式（那個分數是驗證器看過答案的，不能當成績）。

### 2026-12-26 11:20 勾選方塊
- box34.py（新）：從影像找方塊（面積比 ≥ 0.84、四邊完整度 ≥ 0.95），分成空的／裡面有筆畫／實心，照 CTC 機率換算的字位置補回「□」「☑」；整頁沒讀到方塊符號時，要有 3 個以上同樣大小、而且有空的才算。國內開發掃描件 12 份補 18 處；V1＋V2 的 161 份只改到 2 份 4 處，配對答對數不變。
- enc34.opts（訓練增強，環境變數 OPTS）：把一般的值改寫成選項題（同一行、往右排、上下疊；15% 一個都沒勾）；損失是有限值、位置與連結都檢查過。n8.sh 用 OPTS=0.15。
- verify34 apply 輸出前整理（box34.tidy）：標籤前面的項目符號拿掉；選項題只留有勾的。sys34.sh 多一步 box。
- 只補符號、不重練：配對模型還是不會挑有勾的選項（保單頁 性別／國籍／關係 都沒配出來）→ 要靠 L2w 學。

### 2026-12-26 11:40 第三輪的準備
- 讀字測試（webread.py）：52 頁有文字層的網路 PDF、19 種語言、4 種劣化，跑 sys34 的讀字流程（背景）。
- 自己的疏失：11:33 改 sys34.sh 時測試正在用它 → 停掉、接著跑（一頁一頁存，沒有重做）。
- turn34.py（橫躺、上下顛倒的頁面）接進 sys34.sh；box34 也接進去。
- 第三輪的程式：pick35.py（選模型的固定規則）、freeze35.py（凍結清單 79 支程式＋權重＋資料＋訓練腳本）、accept34.sh（讀字／配對／對照組／計分）、/d/p33/v3.py（看圖、答案檔轉換）。先寫好規則，晶片練 2.1B 的同時就能做答案。

### 2026-12-26 12:03
- 讀字測試做完（309）；找到 A4 誤切（311），改法寫好（ocr34.py），等預演跑完再換進 sys34.sh（正在跑的腳本不改）。
- final34.py：同一個符號的不同字形算相同；規則寫進 PROTOCOL10 §4（V3 還沒下載、沒看過）。
- 背景：老師標網路 PDF 第 3 份（共 4 份）；第三輪流程預演（國內部分讀字已完成、國外進行中）。

### 2026-12-26 12:13
- 誤切修好（311）：4 份 A4 重讀後都是完整一頁（57、43、73、47 行；之前只剩 21、35、57、25 行）。sys34.sh 已換成 ocr34.py。
- 讀字測試重新計分中；老師標最後一份網路 PDF（p_03，12:06 開始）。
- 新增 A4 配對的開發用比較（313）：60 頁不進訓練。
- 12:19 讀字測試重新計分：兩者都對 90.1%（+2.2）。圖：phase33_results/figs/讀字測試_A4.png；報告程式先加好第三輪的段落。

### 2026-12-26 12:41
- 第三輪預演：讀字、對照組、主系統與兩個對照的配對都跑通，剩語言模型對照與計分。訓練資料空跑 1,500 ＋ 1,500 份：沒有錯誤、損失都是有限值。
- 選模型的規則補上平手時看 A4（pick35.py）；52 頁與同一網站的頁不進訓練。
- 老師標籤的清理（party34.py）寫好，接進 n8.sh 的資料步驟；輸出端接進 verify34.py。
- 順序改變：先練 L2w、看 A4 有沒有進步，再凍結（315）。

### 2026-12-26 12:46
- 第三輪預演全部跑完（讀字、對照組、配對、計分）；第二次計分會被擋下，沒有凍結檔也不能開跑。預演的「答案」是系統自己的輸出，分數沒有意義。
- 訓練資料空跑：L2w、B21 兩種設定都沒有錯誤。
- 老師標籤全部完成（網路 PDF 4 檔，約 1,900 頁）。檢查表格裡的數字連到哪個標籤：99% 連到欄名，和我們的規則一致，不用改。
- 晶片接著跑：S2 在 52 頁 A4 上的分數（這個比較的上限）→ 清理標籤 → 練 L2w。
- 多抓 10 種語言各約 500 份網路 PDF，正在下載。

### 2026-12-26 13:02
- 選模型的程式（平手規則）用 L2s、E210d 測過：79.3、A4 一致率 67.0，和手算相同。
- 老師 S2 讀「我們的讀字結果」的 52 頁：一致率 80.4（召回 82.0、精確 79.0）→ 這個比較的上限；目前系統 67.0。
- 驗證器加 A4 頁的小實驗（316）：A4 一致率 67.1 → 68.7（加 47 頁）、只用 A4 練 70.0；模擬（標準 = 真答案）：國外 72.4 → 72.9、國內 81.7 → 82.1。→ 採用：verify34.py、pick35.py 改好，第二批網路 PDF 畫成掃描圖（a4set34.py）給驗證器練。
- 從第一批留 48 頁中文（.tw 36）不給編碼器訓練，改給驗證器。
- 13:01 L2w 開始練（9,000 份，約 1.5 小時）；92 頁 A4 正在讀字；另外 7 種語言的 PDF 還在下載。

### 2026-12-26 13:12
- 抓到自己的程式錯誤（319）：買賣方標籤的排除詞誤中捷克文的 Dodavatel、Odběratel、Objednatel → 地址區塊完全沒有接。修好、194 個區塊全部看過（約 97% 對），標籤檔結構檢查 0 個問題，L2w 重練（13:10 開始）。只損失約 7 分鐘的訓練。
- 老師的參考答案跟著重算：上限 80.0、系統 67.3、平均模型不加驗證器 67.2。
- 後面的晶片排程寫好（chip2.sh）：老師讀給驗證器的 A4 頁 → 三個編碼器的機率 → 第二批網路 PDF 的標籤 → mmBERT（318）。

### 2026-12-26 13:17
- 標籤檔結構檢查：弱標籤 5,136 份、換標籤頁 1,746 份，問題 0。L2w 每份約 0.9 秒，預計 15:25 練完。
- 重讀排程腳本，沒有錯。
- 320 開始：掃描件 PDF 的原始解析度中位數 200 dpi（10／25／50／75／90 分位 = 102／188／200／300／300）；四組圖已經做好，開始讀字（約 1 小時）。

### 2026-12-26 13:25
- 320、321 結束，三個想法都沒有好處，不改系統（150 vs 200 dpi、同一欄補漏、字距幫忙切格子）。
- web2.sh 改成每檔 300 頁（老師讀一檔的記憶體會一直長）；乾跑過。freeze35.py 的清單補齊（accent34、a4set34、L2w、MB 與 B21 的腳本和資料、第二批頁、驗證器的 A4 頁）。PROTOCOL10 的候選模型與「沒練完怎麼辦」寫好（仍是草案）。

### 2026-12-26 14:04
- 第二批網路 PDF 抓完（10 種語言約 12,400 份）→ 新的可用頁 637 頁（排除 V3 候選網域 68、同網域太多 61）。176 頁加上原本 92 頁 = 268 頁給驗證器（畫成掃描圖、讀字中），其他約 400 頁之後由老師標、給 MB 和 B21 練。
- pick35.py 新版試跑成功（20 頁中文 A4 ＋ L2s、E210d；輸出在 D:/p33/dry）：交叉驗證 77.89／76.73／合用 79.3，和舊版相同。只加 20 頁中文 A4 時，52 頁的一致率 66.5（不加是 67.3）→ 268 頁讀完、老師標完之後要再比一次「有沒有加 A4 頁」，確定有幫助才用。
- L2w 3,200／9,000 份，每份 0.95 秒，預計 15:35 練完。評估腳本 l2w_eval.sh 寫好。

### 2026-12-26 14:25（323 輸出端補強）
- 新檔 block34.py（A 接續、B 補組、C 截斷、D 切欄名）；改 pair34.py（whole：千分位空格的數字不切；單一模型的投票也用同一個規則，one_<模型>.pt）、pick35.py（投票來源改用 wmix_／ymix_ 單一模型檔）、verify34.py（apply 接上 repair；spans 移到 block34）、party34.py（cells：小寫／括號開頭的續行）、box34.py（tidy：連字號、斜線）、a4set34.py（參考答案也用同樣的續行規則）。舊版在 D:/p33/_old。
- 測試：blk_test.py、cells_test.py、eqtest.py、pdiff.py、mergehead.py；V1＋V2 79.30 → 79.75。
- 背景：pick35 試跑（dry_pick2）、17 張新的開發用掃描件讀字（scan3.sh）、L2w 4,480／9,000 份、A4 頁讀字。

### 2026-12-26 14:56（324 框線認格子）
- 新檔 grid34.py（Grid：masks、strike、same、split、apart、inside、rel、cross、wrap；cells：S、K、M）；verify34.py 加 stage（整個輸出端）、truth（標記）、3 個框線特徵（75 個）、cv 改用最後輸出計分；block34.grow 同一格放寬行距；box34.tidy 不輸出沒填的日期。
- 測試：grid_cache.py、grid_test.py、grid_n.py、gridfeat.py、cv35.py、crossv.py、blankval.py、reldbg.py（都在 D:/p33）。
- 背景：L2w 6,080／9,000（預計 15:45）、A4 頁讀字（預計 16:00）、17 張新掃描件讀完。

### 2026-12-26 15:15（325：凍結前的最後一輪）
- 改了：grid34.py（cross、inside）、verify34.py（page 裡先擋候選、3 個特徵、cv --plus、fit --photo）、block34.py（house、step、PAGE、一行地址）、party34.py（fold：不看重音比對詞表）、box34.py（只有幣別的值）、accent34.py（換重音）、pick35.py（驗證器加不加 A4 頁的固定規則）、report33.py（9.5–9.7）。舊版在 D:/p33/_old。
- 測試：crossv.py、cv35.py（四種組合）、blk2_test.py（固定選擇、比新舊規則）、acc_scan.py、a4dev34.py（A4 一致率 66.7–67.0）、17 張新掃描件前 14 張看過圖。三個對照系統的驗證器重練（base_ver.sh）。
- 背景：L2w 7,200／9,000（預計 15:45）、給驗證器的 A4 頁讀字（預計 16:00）。

### 2026-12-26 15:30
- 最後版本的程式：交叉驗證 80.13／80.52／80.10（v35_test3）；真掃描件的改動 6 處，看圖都對；三個對照系統的驗證器重練（E210＋E210n 76.7、L2＋E210d 79.9、S2 80.9）；pair 與 score 預演跑通（reh36.sh，V3u）。
- 加一個候選模型 E210w（ew.sh：E210d 用 L2w 的配方接著練 9,000 份，約 2 小時）→ chip2.sh、freeze35.py、PROTOCOL10 都改了。
- L2w 8,000／9,000 份時 V1 的 F1 77.4（L2s 練完時 78.7）→ 照片上沒有進步，要看 A4 的一致率。

### 2026-12-26 16:02
- L2w 練完、評估完（l2w_eval.sh）：照片 −1.0、A4 ＋2.1、行為測試全部變好。chip2.sh 15:44 開始（老師讀給驗證器的 A4 頁）。
- 平手範圍驗算（se35.py）、S2 一起投票的參考分數 81.7（s2mix.sh）。
- PROTOCOL10 補完；凍結腳本 _frz.py 準備好，等 A4 頁讀完（約 16:07）就凍結。

### 2026-12-26 16:17（第三輪系統凍結）
- 16:15:54 凍結：D:/p33/V3/freeze.json 180 項，sha256 fce2b0ee0a0a23876d36563429084d7f98d77a6393c2ffafd331b62c66d75c75；PROTOCOL10 定稿（備份 V3/PROTOCOL10_frozen.md）。
- 凍結前最後一個修正：驗證器的 A4 頁，讀不到的標籤、值加起來超過組數一半的不用（265 頁拿掉 14 頁；例如字型把小寫畫成大寫）。
- 16:17 開始下載 V3 候選（v3get.sh）。晶片：老師標第二批網路 PDF → A4 頁的機率 → E210w → MB（chip2.sh）。

### 2026-12-26 17:35（第三輪：答案凍結）
- 16:17～16:40 下載並照順序看 V3 候選：處理 671 份、6 份打不開、看過 665 份（先前寫 668 是數錯，17:38 重新數過）→ 收 69 份（國內 14、國外 55；英 3、德 5、法 4、義 5、西 5、葡 5、荷 5、波蘭 3、捷克 5、日 5、其他 5、港澳大陸 5）。收件補充說明 ①–⑨ 寫進 PROTOCOL10 §6。法文 fra_e585b757382f 收錯了（金額全是 xxx,00），抄答案時發現、拿掉。
- 16:40～17:15 第一遍答案；17:00～17:30 第二遍（69 份全部放大和影像逐字比）：沒有抄錯的字，改 47 筆、25 份（漏列 4 組、中性 14 行、旗標 15 個、一份羅馬尼亞文換成 cedilla 字形 …），紀錄 D:/p33/V3/second_pass.txt。
- **17:31:11 答案凍結**：69 份、計分 1,836 組（國內 361、國外 1,475），□ 186 組；sha256 在 PROTOCOL10 §6，備份 D:/p33/V3/ans_frozen。
- 讀字 16:32～17:26 在背景跑完（輸出沒有打開）；17:33 起背景跑部署中的系統（v3base.sh）。
- 晶片：E210w 訓練中（3,040／9,000 份，預計 18:46），之後 MB、B21。

### 2026-12-26 17:46（計分前的準備）
- review35.py（計分後的檢查）：重算要和正式結果一樣才往下；漏掉的答案分五類、多給的輸出分四類；「長得像的字當成相同」只用 PROTOCOL10 §6 寫的字；逐份清單。第二輪試跑：重算 72.3 一致；漏 176 組 = 字沒有讀對 40%、切的範圍不同 26%、連到別的 18%、沒有輸出 16%（23:05 改過分類：「1」碰巧是「10」的一部分不算切錯；先前寫 31%／13%）。存 D:/p33/V2/after35.json。
- 報告：第三輪改成第 10 章（10.1 來源、10.2 怎麼避免偏樂觀、10.3 成績、10.4 各種單據、10.5 錯在哪裡、10.6 只用有把握的輸出、10.7 換配對模型、10.8 計分後的核對），後面章號自動往後推；摘要、限制有第三輪時自動換寫法。圖：figs33.py rounds（三輪比較）、types（加第三輪的分組）。
- 簡報：part_v3（曲線、選模型、收件、成績、各組、錯在哪裡）；一頁摘要、時間軸、結論、限制看最後一輪。都用假數字測過版面（假數字只在暫存夾）。
- 收件份數重新數過：處理 671、打不開 6、看過 665、收 69、不收 596（之前寫 668 是數錯；PROTOCOL10 §6 補了更正）。
- L2s、L2w 的訓練曲線補畫；報告、簡報用現有結果重建（時間軸的 41.0 → 44.5）。

### 2026-12-26 18:00（對照組跑完，等模型）
- 部署中的系統在 V3 上跑完（17:35～17:59，國內 14 份、國外 55 份都有輸出；只看份數，沒有打開內容）。
- 「內容相同」（metric33 ②，忽略標點、大小寫、重音，≥ 80% 相同）在第二輪是 F1 75.1（嚴格 72.3）→ 差距主要不是標點。
- 晶片：E210w 4,960／9,000 份（預計 18:48）→ MB（mmBERT，約 4～5.5 小時）→ B21（b21q.sh 自動接，約 10 小時）；期限 2026-12-27 12:00。之後 pick35 → pair → score。

### 2026-12-26 23:00（E210w、MB 練完，B21 開始）
- E210w 18:42 練完：V1＋V2 單獨 F1 75.07（V1 77.2、V2 71.8）；接著練之前的 E210d 是 73.85 → 多 1.2，和 L2w 不同（L2s 77.01 → L2w 76.02，照片上少 1.0）。
- MB（mmBERT-base，22,000 份，14,139 秒）22:46 練完：V1＋V2 單獨 F1 **77.48**（V1 79.3、V2 74.7；國內 81.8／78.6、國外 75.8／63.1）→ 目前單一模型最高（L2s 77.01）。曲線約 15,000 份之後就平了；照協定用最後的權重，不挑中途最高點（V1 79.3 @ 15,000 → 78.5 @ 22,000）。
- 兩個模型在 A4 52 頁、A4 驗證器頁上的機率都算好了。訓練曲線已畫（P33_E210w、P33_MB）。
- B21 22:55:41 自動開始（b21q.sh）。記憶體只剩 3.5～4 GB（訓練 6.2 GB ＋ 內顯）→ 原本想先用五個候選預跑 pick35，為了保住訓練停掉了（沒有留下半成品）；memwatch.py 在看，< 1.5 GB 會通知。
- **B21 訓練時不要同時跑吃記憶體的工作**（pick35 的候選檔一個 200～790 MB）。
- rev/page3.py：計分後核對用的對照圖（左原圖、右邊每一個不一致），在開發掃描件上試過。

### 2026-12-27 05:50（B21 練完）
- 使用者 23:04 問「目前不靠 VLM 準確度能到多少」→ 已回答：第二輪正式 F1 72.3（國內 76.9、國外 59.3；電子發票 97.5），沒到 90；最新版在開發資料 80.3，偏樂觀；第三輪計分後才有真正的數字。
- B21（EuroBERT-2.1B，只訓練 LoRA 與輸出頭，8,000 份）05:47:56 練完，24,687 秒（6.9 小時）；訓練時的 V1 驗證 F1（單一視角、最後的權重）80.4（國內 82.7、國外 77.3）；同一種算法 L2s 78.7、MB 78.5（中途最高 79.3，不用）、L2w 77.6、E210w 77.0 → 單一模型最高。四個視角、V1＋V2 的分數等 e_eval5 算完。記憶體最低剩 2.6 GB，沒有出問題。比期限 12:00 早 6 小時 → B21 是候選。
- 05:49 起 prepick.sh（凍結的 pick35.py，五個候選、不含 B21，輸出放 D:/p33/dry）先把中間檔算好；正式選擇等 B21 的機率算完再跑，候選 = L2s,E210d,L2w,E210w,MB,B21。

### 2026-12-27 06:46（B21 評估完，正式選模型開始）
- B21 單獨（四個視角、沒有驗證器）：V1＋V2 **77.21**（V1 80.32、V2 72.38；國內 V1 82.2、國外 V1 77.8）→ 比 MB 的 77.48 略低：訓練時的 V1 單視角分數高，V2 沒有跟著高。
- 預跑（五個候選，輸出不採用）的交叉驗證 F1（含驗證器）：MB 79.4、L2s 79.0、L2w 78.1、E210w 77.9、E210d 77.0；MB＋L2s 80.4、MB＋L2w 80.3；MB＋L2s＋E210w 80.7、＋E210d 80.6、＋L2w 80.4。A4 一致率（平手時才看）：MB＋L2s 69.8、MB＋L2w 72.2（還在跑）。
- 正式的 pick35.py 06:46 開始（/d/p33/pickfinal.sh → main35.json、nb/ver_final.pkl）；權重 sha256 已補進 PROTOCOL10 §6。
- 抽查頁：第二輪、第三輪都重做（標籤欄加寬，抽到的單據不變）；第三輪 17 份、444 組，D:/p33/V3/check/index.html（可能有個資，只在本機看）。

### 2026-12-27 07:20（模型選好，第三輪配對開始）
- 正式的 pick35.py 07:17 結束（31 分鐘）→ **主系統 = MB＋B21，驗證器加 A4 頁**：開發交叉驗證 80.45（驗證器加 A4 頁 80.74）、A4 52 頁一致率 73.2（凍結時最好的 L2s＋E210d 是 67.2 → 多 6.0）。15 個組合的分數在 PROTOCOL10 §6、main35.json。
- 三個模型以上沒有明顯更好（80.82 比 80.45，差距小於誤差）；A4 上兩個和三個一樣。
- 07:20 起 accept34.sh pair（主系統＋三個對照）；輸出不打開，接著 score 只跑一次。

### 2026-12-27 08:06（第三輪正式計分，只跑一次）
- **主系統 MB＋B21（純編碼器）：F1 69.1 [63.0, 74.4]，召回 63.2、精確 76.2 → 沒達標；低於人類參考線 82。** 讀字 91.0、讀得到時配對 69.5。國內 14 份 61.8、國外 55 份 70.8。事先預期 62–75。
- 對照：L2＋E210d 67.6、S2（語言模型）67.0、完全沒用過語言模型的 E210＋E210n 64.4、部署中的系統 35.3（主系統多 33.8）。→ 純編碼器第一次贏過語言模型的對照。
- 分組：有品項表 66.2、沒有 73.3、手寫 66.4；捷克 83.1、英 86.3、日 79.8、西 77.2、法 74.0、義 73.3、荷 67.7、葡 66.9、波蘭 58.9、德 49.1、中文（港澳大陸）37.8、其他 32.4。
- 有把握的輸出：q ≥ 0.8 精確 91.5／召回 43.3；q ≥ 0.9 94.8／29.8。
- 正式結果與 sha256 在 PROTOCOL10 §7。接著：review35.py 列出每一個不一致 → 和影像核對 → 「複核後」另外報。
### 2026-12-27 08:25（第三輪逐筆核對完）
- 不一致的地方全部看過影像：沒有一字不差讀到的標籤或值 298 處裁出來放大看，另外看了 12 處放大與 5 份整頁。**沒有抄錯的字或數字。**
- 照自己訂的規則應該寫得不一樣的 3 處（只寫到 D:/p33/V3/rev/intl.gt.json，正式答案沒有動）：義 ita_052c3a334a0d 漏列「Le condizioni di spesa…」清單 4 組；荷 nld_0d8e2a1cf366 工項「Onderhoud volgens bijlage」兩條規則講法不同 → 不計分；德 deu_1ea7bed8b768 手寫日期看不出 10 還是 18 → 不計分。
- **複核後 F1 69.2**（召回 63.2、精確 76.4）；正式仍是 69.1，判定不變。對照複核後：L2＋E210d 67.6、S2 66.9、沒用過語言模型的 64.4。
- 漏掉的 675 組：字沒讀到 165、讀到了但兩個模型都沒有提出來 366、提出過但驗證器沒選上 144。
- **自己的程式問題**：輸出端 grid34.cells 的「同一格折行接起來」（M）在只有直線、沒有橫線（或橫線是虛線）的表格把整欄當成一格，3 份、21 組對的被黏成一串。拿掉 cells 整步 F1 70.05；整個輸出端都不用 69.83（計分之後的分析，正式分數不改）。
- 接著：三輪比較圖 → 報告第 10 章 → 簡報 → research_notes → 交給使用者。

### 2026-12-27 08:34（第三輪的報告、簡報、筆記都更新完）
- **Word 報告**（phase33_results/Phase33_報告.docx，45 頁、33 張圖、29 張表）：第 10 章第三輪驗收、第 12 章下一步；這次另外補了兩句（引號與橫線的不同寫法算同一個字；讀字 91.0% 是召回的上限），圖 24 縮小讓版面不空半頁，補上 Word 縮放設定少的屬性。格式檢查通過，改到的頁都看過。
- **簡報**（365 頁）：人類參考線加上第三輪、架構頁換成第三輪的模型（mmBERT-base ＋ EuroBERT-2.1B ＋ 驗證器）、三頁標題寫清楚是「第二輪的主系統」、預期對照表不再蓋到頁碼。格式檢查通過，改到的 6 頁都看過。
- research_notes.md：加上第三輪驗收與 Phase 33 整體結論。task_plan：330 結案，並寫清楚還沒打勾的項目最後的狀態。
- 凍結檢查（freeze35.py --check）：和凍結時相同；第三輪的答案檔雜湊值沒有變。
- 08:39 用詞更正：第 311 頁與筆記把看圖做的答案寫成「人工答案」，其實是 AI 助理（Claude）做的 → 改掉，PROTOCOL10 §8 也註明。封面與時間線改成 Phase 1–33。.gitignore 放行 PROTOCOL10.md（和前面的協議一樣）。簡報重建後檢查通過。
- 沒有 commit、沒有 push、沒有部署。接著等使用者決定下一步。

## Phase 34（2026-12-27 09:29 開始）
使用者：「先推送至github和huggingface，之後按照你的建議，先用有把握的輸出，其餘由人確認」
- [start] 計畫寫進 task_plan 331–335。先盤點、掃描，再推送。
- 09:50 遮掉 21 處（2 個姓名、電話、卡號、統編、流水號；3 支程式裡的使用者路徑改成 Path.home()）。程式用 AST 比對：4 支凍結的程式只有註解改變。凍結時的原始程式備份在 D:/p33/V3/frozen_src/（109 個檔）。
- 收進版控：phase33_results/*.sh（7 支）、phase33_results/run/（19 支原本放在 D:/p33 的訓練與收集腳本）。
- 流程裡寫死的 D:/p33 → 環境變數 P33（post33、lexfix33、lang33、rerec33、enc33、sys34.sh；預設值不變），公開的模型才能放在別的資料夾跑。
- 打包（deploy/make_kv33.py）：output/E4_constraint_solver/kv_phase33/，884 MB：兩個編碼器（safetensors，張量和驗收時逐位元相同）、驗證器、微調過的辨識模型、欄位名稱表與字典、manifest（sha256）、說明。
- **10:08 乾淨資料夾驗證通過**：另開一個資料夾只放打包的檔案＋原廠底模＋重新建的詞頻表（和原本相同），環境變數 P33 指過去。① 用打包的權重重做第三輪全部 69 份（70 頁）的配對：70 頁、1,575 組和正式輸出完全相同，可靠度 q 的差是 0（其中 1 頁是凍結前就標成不計分的）。② 從影像重新讀 6 份（國內、國外各 3 份）：文字、框、配對都和正式輸出相同。③ 遮掉註解、改成環境變數之後的公開版程式就是這次用的程式 → 公開版算出來的和計分時一樣。
- 掃描（要推的 153 個檔，含還沒要推的 3 個）：email、手機、身分證號、金鑰 0 筆；剩下的「電話」是假號碼範例，11 碼的是 sha256 的一部分。答案裡的字有 92 種出現在程式或筆記裡，全部是通用的欄位名稱、店名、地名。
- .gitignore 加上 webapp/review_data/（確認頁要存的單據，私人的，不可以進版控）。
- **10:10 GitHub 已推送**：007050e（150 個檔；作者用 noreply 信箱）。遠端 HEAD＝本機 HEAD、455 個檔的清單相同；沒有影像、答案、權重、簡報檔、私人文件。
- **10:17 Hugging Face 已上傳**：E4 模型庫 92b76d1 → 4f36771，README.md ＋ kv_phase33/ 13 個檔。57 個檔逐一比雜湊值全部相同；沒有登入也讀得到；其他 6 個庫沒有變動。原本的 xet 上傳只有 40 KB/s 而且會斷線，改用 HF_HUB_DISABLE_XET=1 之後 23 MB/s。
- 335b 建議清單（D:/p33/V34/sug.py，第三輪 69 頁）：可靠度 ≥ 0.15、沒選上的候選 → 每頁多 5.4 列，補得回漏掉的 677 組裡的 84 組（12%），每看 4.5 列補一組 → **放進網頁，但收合起來**。≥ 0.05 每頁 9.8 列、補 15%；≥ 0.2 每頁 3.3 列、補 8%。選錯的那一組旁邊有對的候選只有 20／307 組 → 不做「換成別的候選」的按鈕。
- 每頁要人做的事（第三輪的平均）：待確認 9.7 組（其中 4.4 組是錯的）、漏掉 9.8 組要補（1.2 組在建議清單裡）。
- 335a：webapp/kv33.py（不用 bash）、verify34.py／pair34.py 加 --more；網頁自己的環境變數不帶進流程。335c：webapp/review.py。335d：webapp/static/review.html（用公開照片在無頭瀏覽器測過：鍵盤確認、改字、點一下「標籤：值」就補一組、拖曳只選一部分、確認完自動換下一頁、匯出）。335e：phase33_results/confirm34.py（測試的 6 頁 67 組全部對得回原本的字，訓練程式讀得進去）。
- 安全檢查：別的網站送來的要求、Host 不是本機、壞檔案、不支援的副檔名、格式不對的存檔都會被擋。
- **335f 測試（真的網頁、CPU 模式、公開的 Commons 照片，10:20–10:45）**
  - 走完一遍：上傳 → 背景處理 → 鍵盤確認 → 匯出 CSV／JSON → confirm34.py → 訓練程式讀得進去。一批 5 頁 417 秒（每頁 83 秒）、4 頁 193 秒（其中 2 頁是空白），單獨一頁 177 秒。
  - 找到並修好 4 個問題：① 有空白頁時整批在「配對」失敗（驗證器去查編碼器沒有輸出的頁）→ verify34.apply 遇到沒有文字的頁直接輸出空的；第三輪 69 份的輸出仍和正式結果逐位元組相同。② PDF 超過 20 頁、③ 多頁的 tif，後面的頁會默默不見 → 頁數太多就不收並講明原因，多頁 tif 拆成一頁一頁（三個 Python 環境都測過）。④ webapp/review_data/ 不在部署包（make_bundle.py）與 Docker 的排除清單裡，之後打包會把確認過的私人單據一起包進去 → 已補上；目前沒有任何一包含有它。
  - EXIF 旋轉的照片、灰階 tif：配對和原圖相同，框有對齊；空白頁與太小的圖顯示「讀不到文字」，不影響同一批的其他頁。
  - 已推送到 GitHub 的版本還有問題 ①（只影響完全空白的頁）；修正在這批還沒推送的程式裡。
  - 10:43–10:49 最後一次完整測試：照 start.bat -Cpu 的 Python（webapp/.venv）與環境變數開網頁，從瀏覽器傳三頁的 tif → 3 頁都在，和用 jpg 單獨上傳的結果差 1 組；處理中網頁的回應時間中位數 42 毫秒。
  - 記憶體：配對時可用記憶體最多少 12.6 GB（這台從 18 剩 5.3 GB）。推送出去的模型說明寫「至少 16 GB」沒有根據 → 本機的說明已更正，要等下一次推送才會換掉線上的。
- **10:53 Phase 34 完成（335a–g）**：網頁多一頁「確認配對」。測試用的伺服器都關了、測試資料都刪了；webapp/review_data/ 還沒有任何資料。這批程式只在本機，沒有 commit、沒有推送 → 等使用者決定。推送時要一起更正線上的兩個錯（空白頁、記憶體需求）。

## Phase 34b（2026-12-27 11:24 開始）
使用者：「把確認頁和更正一起推送至github和huggingface。另外E4模型是有提高KV配對和辨識精準度嗎?」
- [start] 計畫寫進 task_plan 336–337。使用者的網頁伺服器正在跑（11:19 啟動、CPU 模式、確認頁 1 頁）→ 不重新啟動、不跑吃記憶體的測試。
- 11:31 推送前檢查：掃描 20 個檔（email、手機、身分證號、金鑰 0 筆；和答案相同的字串 3 個，都是一般用語）；沒有影像、權重、資料檔；webapp/review_data/（已有使用者的資料）會被忽略。
- 照說明實際走一遍時又找到兩個錯，已修：① `python -I webapp/kv33.py list.json work` 的工作資料夾寫相對路徑會找不到檔案 → 先轉成絕對路徑；② 說明裡的 `$P33` 沒有加引號，資料夾名稱有空格就壞。用「帶空格與中文的資料夾 ＋ 相對路徑」實測：讀字的每一步都真的跑過（23 行，和之前相同），配對的模型檔都讀得到（配對本身沒跑，使用者正在用電腦，那一步要約 13 GB 記憶體）。
- 說明統一改成：網頁的「確認配對」頁用 kv_phase33，首頁的 E4 沒有換（仍是 kv_neural_NEW）。
- **11:31 GitHub 已推送**：5c09121（17 個檔）。遠端 HEAD＝本機 HEAD；重新下載一份，459 個檔的內容和本機相同，確認頁用到的 73 支程式都在，網頁載得起來。
- **11:31 Hugging Face 已更新**：E4 模型庫 4f36771 → 7b6d389（README、kv_phase33/MODEL_CARD.md、manifest.json）。57 個檔的雜湊值全部和本機相同，沒登入也讀得到；其他 6 個庫沒有變動。
- 337：E4 有沒有變準 → 首頁的 E4 沒有變（Phase 32 之後沒動）；新系統（確認頁）在同一批沒看過的單據上 F1 35.3 → 69.1（讀字 86.5 → 91.0、讀得到時配對 39.5 → 69.5）。三輪的成對表寫進 research_notes.md。
## Phase 35（2026-12-27 15:28 開始）
使用者：「先用我的樣本量一次，比較好就把首頁E4換成新系統。另外把實驗產生的其餘檔案進行清理，未來有機會再用到的集中至"D:\Workspace\OCR experiment"，確定不會再次用到的直接刪除」
- [start] 計畫寫進 task_plan 338–341。先讀：樣本與答案、以前的量法、首頁 E4 的程式、實驗檔案的位置。
- 15:37 讀完程式：首頁 E4 的固定欄位與品項由規則產生，「文件上所有的 key → value」清單另外由規則 ＋ 連結器 NEW 產生 → 換系統只動這份清單（schema.py 加一個平常不作用的接點、kv33.merge）。
- 15:39 PROTOCOL11 寫定（新系統還沒看過這些樣本；檔案裡原本把時間寫錯成 15:50，15:48 更正，內容沒有其他改動）：43 份、清單 F1 確定變好而且整頁沒有確定變差才換。計分程式用舊快取測過。
- 首頁 E4（CPU 模式）在 43 份上重跑：兩個程序同時跑只剩 4.8 GB 記憶體（每個 7 GB）→ 改成一次一片。
- 15:58 首頁現在的 E4 跑完：43 份、56 頁、1,085 組配對，沒有缺頁或錯誤；每頁中位 16 秒。協定的時間更正後重算雜湊值，新系統開始前再核對過一次。
- 15:59 新系統開始跑同一批 56 頁（一批 8 頁，每 10 秒記一次可用記憶體；開始時剩 14.7 GB）。
- 清理的盤點（只看不動）：D:/p33 166 GB、D:/p32 12 GB、D:/p30r 26.5 GB 都是實驗產生的；暫存區裡屬於這個專案的只有這次工作階段的暫存夾（0.6 GB）與 python 的 tmp*（多數是報告的公式圖）；其他暫存夾是別的專案的，不動。
- 16:34 新系統跑完 56 頁（沒有失敗；可用記憶體開始 14.5 GB、最低 7.1 GB；第一批 8 頁 781 秒，之後每批 199–276 秒）。協定與程式的雜湊值跑完後再核對一次，沒有變。
- 16:35 計分（只計這一次）：清單 F1 發票 48.8 → 55.7、台灣單據 49.0 → 57.2，兩組平均多 7.5 [2.6, 14.7] → 條件一成立；整頁兩組都沒有確定變差 → 條件二成立 → **決定：換**。固定欄位與品項 56 頁都和原本一樣。
- 16:36 用打算上線的接法（不先跑舊連結器）離線重算 56 頁：固定欄位、品項、清單都和量測時一模一樣。
- 16:37 切換已套用到專案（webapp/kv33.py、runner.py、app.py、schema.py、static/demo.html）；和先前用假模型測過的複本逐字相同。
- 真的網頁伺服器（埠 8010，start.bat -Cpu 的設定）測第一份：固定欄位與品項和量測時相同，12 組配對也相同，但可靠度最多差 0.162。原因：配對時同一頁看四個視角，其中三個的抖動用「頁的編號」當亂數種子（enc33.py:219），量測時編號是 d20p0、網頁是 p0 → 不是接錯；之後用相同編號再驗證。
- 清理前的核對：準備刪除的 6 個訓練檢查點（Phase 32 的 M1、M2；Phase 30R 的 C4、B2；Phase 33 的 MB、B21）和部署中的 .safetensors 逐張量相同。
- 17:01 真的網頁伺服器跑完 4 份（單頁、放大過的、切成兩頁的、五頁的大型報告，共 9 頁）：固定欄位與品項全部和量測時相同；一般單據的配對也是同一組，五頁報告有少數低可靠度的組不同（抖動的種子不同）。時間：單頁 129、174 秒，兩頁 125 秒，五頁大型報告 666 秒；固定欄位 12–19 秒就先出來。
- 17:08 用相同編號驗證：網頁的輸出和離線執行、量測時（8 頁一批）和單獨跑，配對與可靠度都完全相同（差 0），讀出來的字也相同 → 上線的就是量過的那一套，結果不受同一批其他頁影響。
- 兩組樣本裡有 9 份是同一份單據（實際 34 份不同的單據）→ 決定之後補算「重複的單據一起重抽」的區間：＋7.5 [2.3, 15.1]，結論不變。說明文件與 findings 都已註明。
- 說明已更新：README、webapp/README、deploy/kv_phase33_card.md、deploy/make_hf_release.py；結論寫進 research_notes.md。
- 17:13 用無頭瀏覽器看首頁（合成的範例發票，不是使用者的單據）：19 秒先出固定欄位並標明「正在重新配對」，209 秒完成；6 組配對，5 組「有把握」、1 組「請確認」；暫存的頁面影像做完就刪掉。切換完成。
- 清理開始：先用原本的位置各做一份報告與簡報（放暫存區）當對照，搬完再做一次比較。
- 17:16 搬移完成：50,858 個檔、30.1 GB 搬進專案（逐檔核對大小，沒有缺、沒有不同）；要刪的 79,928 個檔、174.7 GB 先留在改了名字的舊資料夾（D:/p33_del、D:/p32_del、D:/p30r_del），確認新位置能用之後才刪。每個檔案的去處在 phase35_results/clean_plan.json。
- 搬移後的比對（舊資料夾已改名，只能讀到新位置）：報告 58 個部分全部相同；簡報 1,696 個部分只有 23 個內嵌 Excel 的建立時間不同；Phase 30R 的表格輸出相同；網頁的配對系統找得到全部檔案（底模在 output/E4_constraint_solver/kv_phase33、XPU 環境在 webapp/.venv_xpu）。
- 專案裡的舊快取（只看不動）：phase18 的 ov_cache 351 MB、phase17 的 reg_names.sqlite 144 MB（可重算）、phase20 lilt 底模 1.1 GB（公開下載）、phase12 的 BGMOPEN1.csv 308 MB（和旁邊的 zip 內容相同）；phase21–23 凍結版的重複權重改用硬連結可再省 3.1 GB。
- 17:17 開始用新位置重跑 8 頁，和量測時的輸出比。
- 17:25 新位置重跑 8 頁：配對、可靠度、讀出來的字和量測時完全相同（差 0），過程中沒有用到舊資料夾。
- 17:33 從新位置跑真的網頁伺服器：首頁一份（固定欄位、品項、12 組配對都相同；開機後第一次，266 秒）、確認頁上傳一張合成發票（128 秒、6 組；確認資料放測試夾，沒有動到 webapp/review_data）。
- 17:34 刪除：刪之前先比對，舊資料夾裡剩下的 79,928 個檔和刪除清單一對一相同、唯一的資料夾連結只指向自己的底模 → 刪掉 79,928 個檔、174.7 GB，D:/p33、D:/p32、D:/p30r 都不在了。第一次執行時腳本一開頭重算清單而停住（要留的檔案已經搬走，什麼都沒刪），改成只讀存好的清單後完成。
- 17:35 專案裡的舊快取：phase18 ov_cache、phase17 reg_names.sqlite、phase20 lilt 底模、phase12 的 csv（共 1.9 GB）刪掉；phase21–23 凍結版的重複權重改用硬連結（省 3.1 GB）；家目錄的 Paddle 快取只刪 Phase 32 比較用的 4 個模型（394 MB），各語言的辨識模型現在的流程要用，留著；210 個做報告的暫存夾刪掉。D 槽可用空間 588 → 746 GB。
- 要留的 50,858 個檔刪除後再核對一次：都在、大小相同；部署的 kv_phase33 12 個檔的 sha256 和 manifest 相同。
- 17:38 刪除後再跑一次首頁（合成發票）：156 秒完成，固定欄位正常，6 組配對，沒有錯誤。
- 論文與公開表單（57 個檔、87 MB）和 5 支檢查用的腳本從暫存區收進 phase33_results/p33/（lit/、scripts/）。清理紀錄：phase35_results/清理紀錄.md，每個檔案的去處在 clean_plan.json.gz。
- 說明文件：單頁的等待時間改成 2–4 分鐘（這次冷啟動實測 266 秒）。
- 沒有刪、要由使用者決定的：桌面的舊專案複本（106 GB）、output.7z（21 GB）、kv_neural_D4（2.7 GB）、output/external_baselines（2.4 GB）、webapp/uploads 的 40 個舊上傳檔（30 MB）、C 槽的 pip／uv 快取（9.4 GB，別的專案也在用）。Phase 35 還沒有提交、沒有推送（這次沒有要求）。
## Phase 36（2026-12-27 18:23 開始）
- 使用者：「推送至github和huggingface。都可以刪除。另外用樣本量一次的結果也寫進簡報內。」計畫寫在 task_plan.md 342–345。順序：刪除 → 簡報 → 推送（簡報的程式要一起進版控）。
- 18:25–18:28 刪除使用者同意的 6 項（刪之前逐項看過）：桌面舊複本 106.4 GB（只存在那裡的 291 個檔全是今天刻意刪掉的快取與底模；其他不同的都是舊版本；沒有未推送的 commit、沒有設定指到那裡；同一層的其他專案沒動）、output.7z 21.3 GB（12-03 的部署包）、kv_neural_D4 2.7 GB、external_baselines 2.4 GB、webapp/uploads 的 40 個檔、pip 與 uv 快取 9.2 GB。C 槽可用 228 → 315 GB、D 槽 745 → 772 GB；網頁與配對的 Python 環境都還能啟動。
- 因此過時的說明一起改：webapp/README、kv_neural.py、kv_neural_worker.py 的錯誤訊息、make_hf_release.py 的註解、deploy/部署說明.md（拿掉 external_baselines；加上 kv_phase33 11 GB「部署包不用、可省」）、make_output.py 與 output/README、MANIFEST。
- 18:40 簡報：第 27 節最後加兩頁（使用者自己的單據：清單 F1 平均 48.9 → 56.4；逐份的變化、只採用有把握的輸出、代價與限制），只放統計數字；封面、一頁摘要、時間線、目錄、分節頁、結論、下一步的相關句子一起改（「首頁沒有換」這類已經過時）。365 → 367 頁；檔案檢查通過，新頁與改過的頁逐頁看過，其他頁的文字、表格、圖表、圖片、備註和原本逐頁相同。看圖時修正：平均值重複四捨五入（56.5 → 56.4）、負的長條變成白色、時間線最後一行折行。
- 推送前的清理：webapp/requirements-lock.txt 的 torch 原本指到舊電腦的檔案路徑（含舊的使用者名稱）→ 改成 `torch==2.14.1+cu130`（PyTorch 的 cu130 index 上有這個檔）；phase35_results/score35.py 不寫出單據的檔名（大型報告改用「頁數最多的那一份」認），重算後和正式結果完全相同。
- 18:42 推送前掃描個資：信箱、電話、統編、發票號碼、使用者名稱、金鑰、單據答案的內容都沒有。GitHub 推上 231c0b7（33 個檔），遠端 HEAD = 本機 HEAD；重新下載一份測過：沒有模型時首頁自動用原本的連結器，合併配對清單的程式正常。
- 18:43 Hugging Face：只有 E4 庫的 3 個檔要更新（README.md、kv_phase33/MODEL_CARD.md、manifest.json）→ 推上 5ebcf59；不登入核對 7 個庫，檔案清單與大小都和本機相同、150 MB 以下的檔案內容也相同，另外 6 個庫沒有變動。模型說明把「首頁的 E4」改成「首頁原本的 E4」（35.3 那個比較），GitHub 的原稿一起改。
- 舊電腦的使用者名稱還留在 7 個舊檔（progress、task_plan、4 支早期腳本、webapp/data/gate.json）和 GitHub 的歷史裡；這次沒有要求，先不動，回報使用者。
