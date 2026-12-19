# Phase 23 未見單據測試（國外）：建立規則（2026-12-17，跑任何系統之前寫定）

目的：Phase 23 的改動（行重組、一圖多張切分、交通票證的內容判型…）是看著開發集（使用者 GT 24 份、環境檢驗報告、
Commons 第一 / 二批）做的；那些數字不能當「沒看過的版型也讀得對」的證據。這裡用從來沒用過的國外表單量一次。

## 1. 資料（下載後沒有看過任何影像的內容，也沒有跑過任何系統）
- XFUND v1.0 的 val：日文 ja、法文 fr、義大利文 it、葡萄牙文 pt，各 50 份表單，共 200 份（CC BY-NC-SA 4.0：只在本機做研究評測，不散布）。
- 之前的 Phase 只用過 XFUND-zh（train 訓練連結器、val 評測）；這四種語言的表單版型與 zh 不同，任何一個 Phase 都沒用過。
- 選這四種、不選 de / es：在看任何結果之前依下載大小決定（de 70 MB、es 83 MB；其餘 29–32 MB），ja 是唯一的 CJK。
- GT：每一個 question → answer 連結 = 一組配對；key = question 文字去掉結尾冒號、value = answer 文字（phase23_results/xfund_gt.py，
  與 Phase 22 的 XFUND-zh val 相同的轉法）。ja 1,280 組、fr 1,281、it 1,597、pt 1,933。
- sha256：
  - dataset/xfund_ja/ja.val.json `fd92f2482abbd3987ea56a944768e457da70ae909dee1e4121698ed76f5bd01f`
  - unseen/xfund_ja_gt.json `1c72eb87b10d720b6fe17fdbe04fcdb25ba9d3015b215049c65c67ec625472e8`
  - dataset/xfund_fr/fr.val.json `67f031aff9be4df9563dd3ef820e95ef9e62a25b8a6b1a22b4f247c60ea2356c`
  - unseen/xfund_fr_gt.json `ec45ac3cfb676c3eede926041d0a5b3b685dc8e6c74edeca1b966ad7d32a1ccc`
  - dataset/xfund_it/it.val.json `3a3d505790607b7cf3e2c581c29ba317abec9a4059f04f378cbb8c3fba47bb7a`
  - unseen/xfund_it_gt.json `9e3a6b76684132183684374832e7b8232f22afa54bebc97c02f8bb05f2b95e78`
  - dataset/xfund_pt/pt.val.json `10fd07ef1d9f66b0d72e55cb329a0172eee408d62e6f1dd271e1ff1a95a06c7b`
  - unseen/xfund_pt_gt.json `8aba54f2ae7cba33d788936d5d2b8d75097aef054187ed1474373693c60cd135`

## 2. 系統（都是零 VLM：E1–E4 ＋ 知識層，不用 E5 決策模型、不用 E6 OCRia-1）
- P22 = git HEAD 7d6754e 的 webapp（Phase 22 發布的版本）→ phase23_results/frozen/p22head/webapp（git archive ＋ webapp/data）。
- P23 = Phase 23 最後的版本 → 跑之前複製到 phase23_results/frozen/p23_webapp，記下每個檔的 sha256（p23_webapp.sha256）。
- 執行：phase23_results/run_unseen.py（每張影像 → load_document → P23 用 process_image（一圖多張切分）、P22 用 process_page）。
- 每個系統只跑一次；跑完之後不改程式、不改 GT、不改評分。

## 3. 評分（phase22_results/strict_eval.py，與 Phase 22 相同）
- 主要指標：嚴格配對召回（key：NFKC、去空白與冒號後完全相同；值：NFKC、去空白後完全相同）。
- 次要：寬鬆配對召回（原本的規則）、配對精確率（一對一；GT 沒列出的合理配對也算錯 → 下界）、文件層級。
- 成對比較（同一組 GT 配對在 P22 / P23 的對錯）：McNemar 精確檢定；Δ 的 95% 信賴區間以文件為單位重抽 10,000 次（種子 20261217）。
- 每種語言分開報，也報四種合計。

## 4. 解讀
- 檢定是雙尾：P23 可能比 P22 好、一樣、或差，照實報告。
- 這是表單（不是收據 / 發票）：量的是「沒看過的版型上，印出來的 key → value 配得到嗎」。國內的收據 / 發票的未見測試另外做。
- 跑完之後的任何分析都標「事後」。

## 5. 修訂（2026-12-18 03:58，還沒有評分、沒有看任何一份的結果）
- 執行太慢：凍結的程式放在 phase23_results/frozen/ 底下，model_paths 找不到專案的 output/ 與 onnx/ → 用 PaddleX 快取的模型（權重與 output/ 的
  sha256 相同）、Paddle CPU 後端，兩個系統同時跑時每份約 220 秒（ja 50 份各 10,934 / 10,923 秒；Phase 22 的 XFUND-zh 用 OpenVINO 每份約 24 秒）。
- 改法：fr 已完成的 23 份（兩個系統是同樣的 23 份）與 ja 全部保留；其餘（fr 剩下的 27 份、it、pt）設定 MODELS_DIR = 專案的 output/、
  OCR_ONNX_DIR = 專案的 onnx/ → 同樣的權重、OpenVINO 後端。兩個系統在同一份單據上一定用同一種後端（成對比較不受影響）。
- 等價檢查（改之前做）：P23 在 ja_val_0、ja_val_1 上用 OpenVINO 重跑，與 Paddle 後端的結果比：頁數、每一行的文字、每個欄位的 E4 讀值完全相同；
  框的座標最多差 1 px（中位數 0，201 行）。
