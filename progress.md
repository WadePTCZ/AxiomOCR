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
