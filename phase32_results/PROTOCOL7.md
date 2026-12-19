# Phase 32 PROTOCOL7：全部資料集、OCR 段落、多工訓練（2026-12-19；任何 Phase 32 模型訓練之前寫定）

## 1. 目的
使用者：「把 dataset 所有 dataset 全用上，拆分為 train / val / test 開始進行訓練，讓模型能讀懂國內 / 外單據而非一直看著我的樣本作微調」。
Phase 30R 的下一步：(1) 用 OCR 段落訓練（不是標註的實體）、(2) 表格欄名 → 格子、沒有印 key 的值對到標準欄位名稱。
→ 一個模型同時學「key → value 連結」「段落角色」「段落的欄位類型」，用 13 個資料集 / 切分的公開資料，看它在沒看過的 test 上是否勝過部署中的 D4。

## 2. 資料（manifest32.py；固定種子 20261219；跑模型之前產生）
| 資料集 | train | val | test | 監督 |
|---|---|---|---|---|
| XFUND zh / ja / es / fr / it / de / pt | 129 / 134 / 134 / 134 / 134 / 134 / 134 | 20 / 15 ×6 | 各 50（官方 val） | 角色、連結 |
| FUNSD | 134 | 15 | 50（官方 test） | 角色、連結 |
| CORD | 736 | 84（官方 dev） | 100（官方 test） | 角色、欄位、連結、品項列 |
| WildReceipt | 1,100 | 120 | 472（官方 test） | 欄位、連結（只有 12 個欄位的 key → 值）、品項列 |
| SROIE | 422 | 49 | 150（避開 Phase 15 排序器訓練過的文件） | 欄位（店名、地址、日期、總計） |
| FATURA | 1,348（35 個版型） | 99（5 個版型） | 500（官方策略二的 10 個測試版型，每版型 50） | 欄位、角色、連結（區域內） |
| 增值税发票 | 26 | 4 | 8（官方 val） | 角色、欄位、連結 |
- 去重：dHash 候選 → 寬 512 px 的筆畫差 < 1%：拿掉 185 張（CORD / FATURA / WildReceipt 的內部重複、與 test 重複的）。
- 使用者的樣本（師大、台灣 24 份、Phase 30 發票 19 份）、Commons 測試集：**不訓練、不選模型**。
- OCR：train / val 用部署包的 GPU 版 PaddleOCR（py312gpu）、test 用開發環境的 CPU（OpenVINO，同 30R）；同一份 PP-OCRv6 權重，
  13 頁回歸：文字逐字相同、框差 ≤ 幾個像素（4 / 13 頁的框或順序有差）。PaddleOCR 3.8.0（與 3.7 的 OCR 輸出逐字相同）。
- 標籤轉移（align32.py）：OCR 段落 = 推論時的同一種段落（kv_learned.segments ＋ 閱讀順序）；對應規則寫在 align32.py 檔頭（字 ≥ 50% ＋ 面積）；
  一頁多張被切開的頁面用同一個 split_documents 重算範圍。覆蓋率（align_stats.json）在訓練前記錄。

## 3. 模型（每個只訓練一次）
- **M1**（train32.py）：lilt-infoxlm-base（從預訓練開始）＋ 角色頭（4）＋ 欄位頭（29，gt32.FIELDS）＋ GeoLayoutLM 關係頭（CRP ＋ RFE）；
  8 輪；超參數同 Phase 30R 的 C；每輪取樣 FATURA 500、增值税发票 ×4、XFUND-zh ×2、其他 ×1；
  沒有的監督遮掉（連結遮罩見 train32.py 檔頭）；選 checkpoint：val 上「資料集 × {連結 F1、欄位 F1}」的平均。
- **M2**（geo32.py）：GeoLayoutLM-large（從預訓練開始，24 層 ＋ 影像，同 B2）；BIO 角色 ＋ 連結（同樣的遮罩）；6 輪；選 checkpoint：val 連結 F1 的平均。
- **NEW** = ENS(M1+M2)+ser@0.5（與 D4 同一個解碼：p ≥ 0.1 的候選平均、另一個沒列的當 0.05、角色用 M1 的、每個值取最大的 key、≥ 0.5）。
- **NEW+typed**：再加「有欄位的值」：M1 判成 value、欄位不是 none / *.other / doc.title / amount.paid / change / discount、欄位機率 ≥ 0.5、
  而且規則與 NEW 都沒有把它配給任何 key → 輸出（標準欄位名稱, 值），名稱用 webapp schema 的中文（賣方名稱、賣方地址、賣方電話、賣方統一編號、
  買受人名稱、買受人統一編號、單據號碼、開立日期、時間、付款期限、銷售額（未稅）、營業稅、總計、總計（中文大寫）、品名、數量、單價、金額）。
- 對照：**D4**（部署中的 ENS(C4+B2)+ser，Phase 30R）、M1 / M2 / C4 / B2 單獨、ENS(M1+B2)、ENS(C4+M2)（描述性）。

## 4. Test（模型凍結後只跑一次）
- 國外：XFUND ja / es / fr / it / de / pt val、FUNSD test、CORD test、WildReceipt test、SROIE test、FATURA test（未見版型）。
- 國內（中文）：XFUND-zh val（簡體表單）、增值税发票 test、**使用者的 Phase 30 發票 19 份**（規則看過其中 9 份；兩個模型都沒訓練過）。

## 5. 指標
- 連結（端到端、文字層級，同 30R 的 XFUND 嚴格 F1）：GT（資料集原本的 key 實體文字, 值實體文字）vs 系統的（key 段文字, 值段文字），
  NFKC ＋ 繁體 ＋ 去空白（key 再去冒號）後相同、一對一。用在連結標註完整的 10 個 test：XFUND 7 語、FUNSD、CORD、增值税发票。
  WildReceipt / FATURA 的連結只標了一部分 → 用段落層級、遮罩內的 F1（同 val），只當描述。
- 欄位：段落層級的欄位 micro F1（不含 none），CORD / WildReceipt / SROIE / FATURA / 增值税发票 test（只有 M1 有欄位頭 → 描述）。
- 發票：E4full KV（凍結的 score_inv.py；rules+X 的定義同 30R：規則配對先放、X 只補規則沒用到的；用 30R 的同一份 OCR 快取與頁面影像）。

## 6. 主要比較（事先定好；其他都是描述性）
1. **連結**：10 個完整標註 test 的嚴格 F1 平均：NEW − D4（各資料集內以文件為單位 bootstrap，再平均；10,000 次，種子 20261219）。
2. **使用者的發票**：E4full KV：rules+NEW − rules+D4（文件 bootstrap ＋ McNemar 精確）。
3. **沒有 key 的值**：E4full KV：rules+NEW+typed − rules+NEW（同上；另報配對精確率）。
- 判讀：區間不含 0 才說有差。
- **部署的規則**：比較 1 的區間 > 0、而且比較 2 不是明顯變差（區間不是整個 < 0）→ 用 NEW 取代 D4；
  typed 另外看比較 3：區間 > 0、精確率下降 ≤ 5 個百分點才開。都不符合 → 不部署，如實記錄。

## 7. 注意
- 發票 19 份已被 Phase 30 / 30R 看過很多次；國內唯一沒被規則看過的是 XFUND-zh val 與增值税发票 test（都是中國大陸的簡體文件）→ 國內的結論要保守。
- 結果出來之後的分析都標「事後」。訓練中途只看 val。
