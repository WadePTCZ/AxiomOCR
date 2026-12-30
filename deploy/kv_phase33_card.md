# kv_phase33：標籤 → 值配對系統（執行時不用 VLM、不用生成式語言模型；2026-12-30 更新）

*Key→value pairing for unseen invoices, receipts and forms: a fine-tuned PP-OCRv6 recogniser with two extra CTC readings, two text-and-layout encoders
(mmBERT-base and EuroBERT-2.1B with LoRA) and a gradient-boosted verifier that gives every pair a confidence q. Since 2026-12-30 two more CTC recognisers re-read the
output lines and a gradient-boosted chooser swaps the characters when another reading is more likely. No VLM and no generative language model at run time.
Non-commercial (CC BY-NC-SA 4.0). The 90% goal was **not** reached: strict F1 is 69.5 on 35 unseen documents (measured once, before the 2026-12-30 update; the weights before 2026-12-29 scored 65.5 on the same documents).*

## 先看這裡

- **2026-12-30 加了七個檔（約 208 MB）：先配對、後換字。** 配對照舊；最後把輸出用到的行，再用兩個再練過的讀字模型讀一次，由梯度提升樹決定要不要換成別的讀法（只從各模型讀出來的候選裡挑，不生成文字）。
  哪個標籤配哪個值不會變，只會改字。新增的檔案：`nb/pick44.pkl`、`tw/lm44.pkl`、`recft/second/`、`recft/o2/`。
  要搭配 GitHub 2026-12-30 之後的程式；缺任何一個檔就自動略過這一步，舊的程式也照常能用。只用處理器時每頁大約多 4 秒。
  - 開發用的 228 份（依單據交叉驗證）：F1 79.1 → 80.0（+0.8 [+0.3, +1.3]）。
  - 使用者自己的 43 份（只量一次）：清單 F1 平均 +0.6 [+0.2, +1.4]，6 份變好、沒有變差。量的是公開前的版本；公開版把字元統計表裡少見的長片段刪掉後重練，開發單據上的成績相同（差 0.01）。
  - 第四輪的 35 份：69.6 → 71.4。這一輪之前已經看過，所以只能參考；沒看過的單據的正式成績仍是下面的 69.5。
- **2026-12-29 換了兩個檔**：`runs/B21/model.safetensors`（用同樣的資料再練 24,000 份）與 `nb/ver_final.pkl`（多看折行的其他接法；有完整框線的表格與項次欄改由程式照格線配）。其他檔案不變，已經下載過的人重新執行下載只會抓約 227 MB。
  **要搭配 GitHub 2026-12-29 之後的程式**（`phase33_results/` 裡有 `tab40.py`、`index40.py`）；舊的程式會停在配對那一步，請改用 `--revision 56f884e` 下載舊版權重。
- **還沒達到目標。** 目標是沒看過的單據召回與精確都 ≥ 90%。第四輪驗收（35 份、615 組，全部是國外單據；系統凍結後才收集、只計分一次）：
  **F1 69.5 [61.5, 75.9]，召回 61.8%、精確 79.3%**；同一批單據上，更新前的版本是 65.5（差 +3.9 [−0.3, +9.6]，區間包含 0）。發票收據 82.4、採購單 78.0、票證 56.1、報價單 55.7。
  更新前的版本在第三輪（69 份、1,835 組）是 69.1，國內 14 份 61.8；那一輪網頁首頁原本的 E4（`kv_neural_NEW/`）是 35.3。**這一版在沒看過的國內單據上還沒有成績。**
- **適合的用法是「有把握的先用，其餘由人確認」。** 每一組都有可靠度 q。第四輪的單據上：q ≥ 0.8 的輸出精確 90.8%、拿得到 45.2% 的答案；q ≥ 0.9 是 95.5%、34.8%。
- **網頁的「確認配對」頁（`/review`）與首頁的「文件上所有的 key → value」清單用的就是它**（首頁從 Phase 35 起；核銷固定欄位不變）。沒有下載它時，首頁用 `kv_neural_NEW/`。要另外下載底模，照下面的步驟執行。
- 使用者自己的兩組單據（19 ＋ 24 份，其中 9 份重複；只測試、只計分一次；規則見 GitHub 的 `phase35_results/PROTOCOL11.md`）：更新前的版本清單 F1 比 `kv_neural_NEW/` 平均多 7.5 [2.6, 14.7]；這一版再多 4.2 [0.3, 6.5]（發票 55.7 → 63.4、台灣單據 57.2 → 57.8）。
- 驗收的答案由 AI 助理（Claude）看圖抄寫，沒有人工複核。計分規則見 GitHub 的 `phase33_results/PROTOCOL10.md`。

## 檔案

| 檔案 | 內容 | 授權 |
|---|---|---|
| `runs/MB/` | mmBERT-base ＋ 版面嵌入 ＋ 四個輸出頭；全部的層都微調（詞向量沒有改，所以不在檔案裡） | CC BY-NC-SA 4.0；底模 [jhu-clsp/mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base)（MIT） |
| `runs/B21/` | EuroBERT-2.1B 的 LoRA（秩 32）＋ 版面嵌入 ＋ 四個輸出頭 | CC BY-NC-SA 4.0；底模 [EuroBERT/EuroBERT-2.1B](https://huggingface.co/EuroBERT/EuroBERT-2.1B)（Apache-2.0） |
| `nb/ver_final.pkl` | 驗證器：scikit-learn 1.9.1 的 HistGradientBoosting，77 個特徵 → q。pickle 檔，只載入你信任的檔案 | CC BY-NC-SA 4.0 |
| `recft/final/PP-OCRv6_medium_rec.onnx` | **微調過的** PP-OCRv6 辨識模型（褪色點陣字、熱感紙） | CC BY-NC-SA 4.0；原模型 PaddlePaddle（Apache-2.0） |
| `recft/final/PP-OCRv6_medium_det.onnx`、`ch_RepSVTR_rec.onnx` | 官方模型轉成 ONNX，權重沒有改 | Apache-2.0 |
| `recft/second/` | **再練過的** PP-OCRv6_medium（印刷 ＋ 手寫），ONNX；挑讀法用 | CC BY-NC-SA 4.0；原模型 PaddlePaddle（Apache-2.0） |
| `recft/o2/` | **再練過的** OpenOCRv2（CTC），safetensors；挑讀法用 | CC BY-NC-SA 4.0；原模型 [Yesianrohn/OpenOCRv2](https://huggingface.co/Yesianrohn/OpenOCRv2)（Apache-2.0） |
| `nb/pick44.pkl` | 挑讀法：scikit-learn 1.9.1 的 HistGradientBoosting。pickle 檔，只載入你信任的檔案 | CC BY-NC-SA 4.0 |
| `tw/lm44.pkl` | 字元 6-gram 的次數表與常用詞（由下面的公開訓練文字統計），只用來比較候選。4 個字以上的片段裡，只出現一次的前文、含「@」的、連續 4 個以上數字的都已刪掉。pickle 檔 | CC BY-NC-SA 4.0 |
| `tw/*.json` | 欄位名稱表、中文與外文的標籤用字（修正標籤的錯字用） | CC BY-NC-SA 4.0 |
| `manifest.json` | 每個檔案的 sha256、底模的來源 | — |

`runs/MB/` 與 `runs/B21/` 的張量和驗收時用的權重逐位元相同，只是從 `.pt` 換成 `.safetensors`。

## 執行

在 Windows 的 Git Bash 裡、GitHub 程式碼的資料夾下執行。測過的版本：Python 3.12、torch 2.15、transformers 5.23、scikit-learn 1.9.1、OpenVINO 2026.5、PaddleOCR 3.8.0。

```bash
export P33="$PWD/output/E4_constraint_solver/kv_phase33"
# 1. 底模與第二個讀字模型（從原廠下載，約 11 GB）
hf download jhu-clsp/mmBERT-base --local-dir "$P33/models/mmBERT-base"
hf download EuroBERT/EuroBERT-2.1B --include "config.json" --include "model.safetensors" --include "tokenizer*" --include "special_tokens_map.json" --local-dir "$P33/models/EuroBERT-2.1B"
hf download Yesianrohn/OpenOCRv2 --include "rec_ctc/*" --include "modeling_openocrv2_rec_ctc.py" --local-dir "$P33/models/openocrv2"
# 2. 詞頻表（wordfreq，資料是 CC BY-SA 4.0，所以不放在這裡）
pip install wordfreq==3.1.1 && python -I phase33_results/lang33.py
# 3. 網頁：start.bat 開啟之後點「確認配對」，會自動找到這個資料夾。
#    或用命令列：清單是 [{"id": "a", "image": "絕對路徑"}]
python -I webapp/kv33.py list.json work
# → work/pairs.json：{頁 id: [{key, value, kb, vb, page, p, q}]}；kb、vb 是標籤與值的框（流程轉正、縮放之後的頁面座標；網頁的 API 會換回原圖），q 是可靠度
```

驗收時用的是 `phase33_results/sys34.sh`（讀字）與 `pair34.py`（配對），結果相同；用法見檔案開頭，路徑都要寫絕對路徑，並先設 `CUDA_VISIBLE_DEVICES=-1`（要用 NVIDIA 顯示卡時加 `--dev cuda`，會用 `KV33_GPU` 指定的那一張，預設 0）。

記憶體建議 32 GB：實測配對那一步會讓可用記憶體最多少 12.6 GB（大編碼器的權重就有 8.4 GB）；16 GB 的電腦沒有測過，很可能要靠分頁檔而變慢。

速度（權重沒有變，只改執行方式；要用 GitHub 2026-12-30 晚上之後的程式）：網頁用一個常駐程式執行所有步驟，模型只載入一次；有 NVIDIA 顯示卡時讀字也用它。RTX 5060 Ti 上，合成範例一頁的配對 165 秒 → 10～13 秒；公開單據 7 頁一批，平均每頁 38 秒 → 9 秒；35 頁、480 組配對的輸出與原本完全相同。常駐程式約用 5～8 GB 記憶體，顯示記憶體平常約 4.5 GB、字多的頁最多 8.5 GB。8 GB 的顯示卡還沒有實測；放不下時自動改回原本的方式。`KV33_RESIDENT=0` 可以關掉。

配對的兩個編碼器自動選裝置：NVIDIA 顯示卡（torch 是 CUDA 版、有 5 GB 可用的顯示記憶體）→ Intel 內建顯示晶片 → CPU；環境變數 `KV33_DEV`（`cuda`、`xpu`、`cpu`）指定從哪一種開始試。只用 CPU 時估計一頁要 5 分鐘以上（只實測過大編碼器的一個視角：95 秒，一頁要算四個）。內建顯示晶片（裝了 torch XPU 版的虛擬環境，放在 `webapp/.venv_xpu`，會自動使用）：一批 5 頁平均每頁 83 秒，單獨一頁約 3 分鐘。

## 訓練資料

- **公開資料集**：XFUND（7 種語言）、FUNSD、CORD、SROIE、WildReceipt、FATURA、增值税发票、SIBR、KVP10k。
- **自己標的照片**：Wikimedia Commons 的單據照片，由 AI 助理（Claude）看圖標註。
- **合成單據**：程式產生的版面、把真實頁面的標籤換成同義詞的頁面。
- **驗證器**：前三輪驗收的單據與答案（228 份，計分之後才拿來練；第四輪的單據沒有用過）。
- **弱標籤**：公開資料集、Commons 照片與網路 PDF（FinePDFs 的清單）裡沒有標註的頁，由 Qwen3-VL-4B 的文字層標出標籤與值。**語言模型只在訓練時用過，執行時不需要。**
- **再練過的兩個讀字模型**：網路 PDF 的文字行（FinePDFs 的清單）、上面公開資料集的真實行、程式產生的行，以及手寫資料——RIMES（CC BY-NC 4.0）、Belfort、NorHand v3、POPP（CC BY 4.0）、
  german_handwriting（AFL-3.0）、繁體中文手寫單字（CC BY-NC-SA 4.0）、NAF（CDLA-Permissive 1.0）。
- **挑讀法**：前三輪驗收的單據（228 份）與公開的訓練頁。
- 使用者的私人單據沒有用來訓練；只在決定要不要換上新版時，各版量過一次。

## 授權

**只限非商業使用。** 訓練資料含 XFUND（CC BY-NC-SA 4.0），以及只限研究或非商業用途的 FUNSD、SROIE、增值税发票，所以本專案訓練的檔案依 CC BY-NC-SA 4.0 散布。兩個再練過的讀字模型另外用了非商業授權的手寫資料（RIMES 是 CC BY-NC 4.0、繁體中文手寫單字是 CC BY-NC-SA 4.0）。
KVP10k 的標註是 CDLA-Permissive-2.0，影像沒有標示授權；這裡不散布任何資料集的影像或標註。底模與官方模型依各自的授權。

## 已知的限制

- 漏掉的答案有一半以上（第四輪 130／235 組）是字讀對了、但兩個編碼器都沒有把它當成一組。標籤後面沒有冒號的比較容易漏（抓對 61%，有冒號的 87%）。
- 報價單與票證最弱（第四輪 F1 約 56）。更新前的版本在中文（港澳、大陸的 A4 掃描件）與德文最差，F1 分別約 38 與 49（各只有幾份，誤差很大）。
- 沒有完整框線的表格，整欄有時會被接成一個值；有框線、但欄名是「No.」「M2」這類短字的表格，程式會放掉不收。
