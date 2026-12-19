# Phase 30R 延伸（task 168）：拿掉 8 GB 顯卡的妥協（2026-12-19，訓練任何變體之前寫定）

## 1. 背景
- 167 的復現（同一套程式、同一台電腦）：非 VLM 的數字都在 Phase 30 指南 §13.10 的容許範圍內
  （gold 段落 C2 78.9、D(C2) 82.6；端到端 XFUND D 53.3；發票 E4full[rules+D′] KV 41.4%）。例外：A1、B1 比指南強（向上的偏差，原因無法查證）。
- 指南 §3.3 / §11 列的 8 GB 顯卡妥協：訓練裁切（≤ 100 段、≤ 760 token）、gradient checkpointing、B1 只微調上 6 層（影像模組凍結）、
  VLM 4-bit、VLM 只跑 XFUND 前 20 份。這台是 RTX 5060 Ti 16 GB。

## 2. 變體（每個只訓練一次；種子 20261218；checkpoint 一律只用 dev 20 份的 no_label@0.5 F1 選）
| 代號 | 內容 | 與誰比 |
|---|---|---|
| C2nc | C2 的設定（geo 頭、100 輪、每 4 輪 dev），**不裁切**（`--nmax 1000 --tok_budget 100000`）；gradient checkpointing 開（只省記憶體、不改數學；讓 B2 能同時跑） | C2 |
| B2 | GeoLayoutLM **24 層全部 ＋ 影像模組** ＋ 跨模態 ＋ 頭（可訓練 382.5 M / 415.5 M；文字 embedding 仍凍結，同 B1 與 LiLT）；其餘同 B1（20 輪、lr 2e-5、累積 4 個視窗） | B1 |
| C4 | C3 的多語資料（zh 129 ＋ 6 語各 149）、**不裁切**、**24 輪**（C3 的 2 倍，每 3 輪 dev）；gradient checkpointing 開 | C3 |
| VLM16 | Qwen3.5-4B **bf16**（整個放 GPU；這台沒有 bitsandbytes，裝得起來才另外跑指南的 4-bit），發票 19 份 ＋ XFUND val **50 份**；提示、生成設定、影像處理同指南 §6.8 | 指南的 VLM（4-bit） |

集成（同 §6.7：機率平均、段落類型用第一個模型的預測）：D2 = ENS(C2nc+B2)+ser、D4 = ENS(C4+B2)+ser；
另外列 ENS(C2+B2)+ser、ENS(C3+B2)+ser，把 B2 的貢獻和 C 的改變分開。方法 B 的 word 切法沿用 167 的校準（依空白切）。

## 3. 主要比較（事先定好；其他都是描述性）
1. gold 段落（XFUND-zh val 50 份，門檻 0.5）：C2nc − C2（no_label F1）、B2 − B1（gold_label F1）、D2 − D（D 用 C 的類型；pred_label）。
2. 端到端 XFUND（50 份，嚴格 F1）：D2 − D。
3. 發票樣本（19 份，E4full KV micro）：E4full[rules+D4] − E4full[rules+D′]。
4. VLM：XFUND 50 份 D − VLM16（嚴格 F1）；發票 E4full[rules+D′] − VLM16（KV）。另報 XFUND 前 20 份（與指南 §9.3 同範圍）。
- 統計：文件層級 bootstrap 10,000 次（種子 20261218）取 2.5 / 97.5 百分位；gold 段落與發票另加 McNemar（精確、雙尾）。
- 判讀：區間不含 0 才說有差；含 0 就說「沒有可分辨的差別」。

## 4. 注意
- 發票樣本 19 份已經被 Phase 30 與本次復現看過很多次，不是沒看過的測試；變體的選擇只用 dev，不看 val 或發票的結果。
- 平行訓練時每輪秒數不能和指南比；只報峰值記憶體與總時間。
- 結果出來之後的任何分析都標「事後」。

## 5. 追加（2026-12-19，跑之前寫定）：驗證 GeoLayoutLM 的移植（指南 §12 第 8 點）
- 官方 FUNSD RE 權重（B0 用的那一個）在 FUNSD testing_data（50 份）上，照原版的前處理（preprocess/funsd_el：空白實體 / 空白 word 略過、block 依標註順序、
  截斷在 512 token、最多 150 個 block）與原版的 linking 評分（geolayoutlm_vie_module：機率 ≥ 0.5、每個 son 取最大機率的 father（差 1e-3 以內都算）、
  兩端的 gold 類別都不是 O 才計）。fp32。
- 預期 ≈ 89.23（checkpoint 檔名的 f1_linking）。這是驗證相容層與資料轉換，不是比較；差很多就表示移植有問題，B0 / B1 的結論要重看。
