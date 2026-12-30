# PO / 發票辨識網頁（PaddleOCR ＋ 可選 VLM 雙讀者融合）

由本機的 `app.py` 提供（[Phase 22] 實驗報告頁移除，首頁就是上傳辨識；舊網址 `/demo` 是同一頁）：

| 網址 | 內容 |
|---|---|
| http://127.0.0.1:8000/ | 上傳 jpg / png / pdf → 右側最上面是 **核銷固定欄位**（「欄位: 值」＋ 檢查 ✓ / ✗，可一鍵複製）；下面「全部欄位」是版面分析找到的每一格（除錯用）。E1–E4（零 VLM）預設；勾選 E6 加上 OCRia-1 整頁轉錄 |

## 啟動 / 關閉

- **啟動**：雙擊專案根目錄的 `start.bat`。伺服器在背景執行（沒有視窗），回應後自動開啟 http://127.0.0.1:8000/。
  - 已經在執行時只會開網頁，不會重複啟動。
  - 埠 8000 被別的程式佔用、或啟動失敗時，會停下來顯示原因與錯誤紀錄的最後幾行。
- **關閉**：雙擊 `stop.bat`。只關掉這個 `app.py` 的程序（連同 venv 啟動的子程序），GPU 記憶體會一起釋放。
- 紀錄：`webapp\server.log`、`webapp\server.err.log`；PID 記在 `webapp\server.pid`。
- 實際步驟在 `webapp\server_ctl.ps1`（`start` / `stop` / `status`，可加 `-NoBrowser`、`-Cpu`、`-NoVLM`）。
- 想看即時輸出時，也可以雙擊 `webapp\start_server.bat`（前景視窗，關掉視窗就停止），或執行 `python app.py`。

**兩種模式（Phase 14，2026-11-28）**

| 模式 | 什麼時候 | PaddleOCR | 每頁時間（師大範例） | E5 決策模型 | E6（OCRia-1） |
|---|---|---|---|---|---|
| GPU（預設） | 有 NVIDIA GPU 且有 `%LOCALAPPDATA%\ocr-experiment\py312gpu` | GPU（paddlepaddle-gpu 3.3.1 cu129） | 零 VLM 1.2–4.5 s；E6 13–39 s | 不啟用（知識層之後沒有幫助） | 另一個程序 `vlm_worker.py`（自動啟動、常駐） |
| CPU（`start.bat -Cpu`） | 沒有 GPU 環境時自動 | CPU | 零 VLM 約 1–3 分鐘 | 可用（有 GPU 時） | 同一程序、與決策模型輪流載入 |

- GPU 模式為什麼要兩個程序：GPU 版 PaddleOCR（CUDA 12.9 / cuDNN 9.9）與 torch（cu130）的 cuDNN DLL 同名，在同一個程序裡誰先載入另一個就失敗。
- 啟動：PaddleOCR 約 15 秒，接著在背景載入 E4 配對的模型（約 1 分鐘）。PaddleOCR 的燈號變綠就可以上傳。
  [Phase 44] E5、E6 預設不勾，決策模型和 OCRia-1 等勾選時才載入（OCRia-1 載入 ＋ 編譯解碼第一次約 3 分鐘，之後有快取約 40 秒）；`-NoVLM` 沒有作用了，只為了相容而保留。stop.bat 會一起關掉 worker。
- GPU 記憶體：PaddleOCR 約 1–2 GB ＋ OCRia-1 約 10–11 GB（16 GB 的顯示卡夠用）。

## E4 領域知識層（2026-11-28 新增，零 VLM / 零 LLM）

`knowledge.py`：在 E4（與 E5）之後、閘門與信心度之前執行。只在既有的讀值候選（整頁 OCR、各軌讀值、CTC N-best）中**選擇**，
或由約束 / 查表**推導**，不會產生新字。師大 10 張：E4 80.2% → 95.6%（零 VLM、零 LLM；逐欄位退步 0；每頁 3–33 ms）。

| 規則 | 做什麼 |
|---|---|
| K1 固定字詞 | 「發票(X聯式)」補成「統一發票(X聯式)」；只讀到「第二聯」時依發票種類補聯別（統一發票使用辦法） |
| K2 日期文法 | 候選中挑完整、合理的民國 / 西元日期；「00 年」→「100 年」；國字期別「〇〇年」→「一〇〇年」 |
| K3 算術 | 銷售額 + round(5%) = 總計、Σ 明細、「總價 / 合計」、收銀機 ($單價)*數量 → 在候選中選符合的 |
| K4 營業登記 | 統編（檢核碼 ＋ 登記資料 ＋ 佐證）→ 名稱（差 ≤ 20% 才改寫，否則另加「登記名稱」欄）、地址（只在候選中選） |
| K5 已知買受人 | `data/known_parties.json`（預設：03735202 → 國立臺灣師範大學）；換單位使用時改這個檔案，`{}` = 不啟用 |
| K6 大寫 = 總計 | 大寫讀不出來時由頁面總計推導；沒有大寫欄但頁面有「大寫」字樣時加推導欄 |
| K7 統編標籤 | 「統一編號」後的手寫數字，( l \| O 依字形換成 1 1 1 0 |
| K8 複寫聯 | 被截斷的字軌號碼由另一聯補齊 |

網頁上：知識層改過的欄位有綠色徽章（統編查登記、已知買受人…），詳情抽屜列出原讀值、規則與信心；推導出的欄位在「領域知識推導」組。

**營業登記資料**（`data/registry.sqlite`，約 250 MB，不附在專案裡時 K4 自動停用）：

```
curl -o BGMOPEN1.zip https://eip.fia.gov.tw/data/BGMOPEN1.zip      （財政部財政資訊中心，每日更新；政府資料開放授權條款－第 1 版）
（解壓縮得到 BGMOPEN1.csv）
python build_registry.py BGMOPEN1.csv
```

只收營業中的營業人；已歇業、改名的對不上（例：師大範例的金旺興實業社查不到、福華的登記名稱已改）。

## 核銷固定欄位（2026-11-28 新增，`schema.py`）

只輸出核銷 / 審核要用的欄位，格式如「統一編號: 03735202」「總計: 9,450 元 ✓」；只從讀到的內容**挑選與檢查**，不產生新字。

| 文件類型 | 固定欄位 |
|---|---|
| 統一發票（三聯式 / 二聯式 / 收銀機 / 電子計算機 / 電子發票證明聯） | 發票號碼、隨機碼、開立日期、時間、期別、賣方名稱 / 統編 / 地址 / 電話、買受人名稱 / 統編、品項、銷售額、營業稅、總計、中文大寫、課稅別、聯別 |
| 收據（免用統一發票收據、證明單） | 單據號碼、日期、賣方名稱 / 統編 / 地址 / 電話、買受人、品項、總計、中文大寫 |
| 採購單 | 採購單號、日期、交貨日期、供應商名稱 / 統編、買方 / 統編、品項、小計、稅、總計、幣別 |
| 國外發票 / 收據 | 單號、日期、到期日 / 時間、店名、地址、電話、稅號、品項、小計、稅、總計、幣別 |

- 檢查（✓ / ✗）：發票號碼格式、統編檢查碼、賣方在財政部登記、買受人是本公司（`data/known_parties.json`）、銷售額 ＋ 稅額 ＝ 總計、
  稅額 ＝ 5%、中文大寫 ＝ 總計、品項加總、數量 × 單價、日期在期別內；缺必要欄位或檢查不通過 →「待確認」。
- 評測：師大 10 張 160 個值（值對且放對欄位）零 VLM 84.4%、E6 86.9%；國外 SROIE 72.0%（地址等用相似度 92.9%）、CORD 68.6%、
  WildReceipt 53.0%、FATURA 未見版型 68.3%（`phase14_results/eval_schema.py`、`eval_foreign.py`）。

## Phase 15（2026-11-30）新增：零 VLM 的準確度

| 功能 | 檔案 | 做什麼 | 開關 / 預設 |
|---|---|---|---|
| 欄位角色排序器（國外單據） | `kie_ranker.py`、`data/kie_ranker.pkl` | 每個欄位（總計、小計、稅、日期、單號、店名）的候選算特徵 → 梯度提升樹打分（只選、不生成；CPU）。用 SROIE / CORD / WildReceipt / FATURA 的訓練切分 617 份訓練（`phase15_results/train_ranker.py`）；規則的選擇也是特徵（stacking） | `KIE_MODE=ranker`（預設）/ `hybrid` / `rules`；只用在國外單據 |
| 版型記憶 | `template_memory.py`、`data/template_memory.json` | 網頁固定欄位卡片的「記住此版型」：記下版型簽名與各欄位位置；之後相似度 ≥ 0.70 的單據依同位置取值（FATURA 未見版型：69.8% → 97.4%） | 記憶是空的時候不做任何事；`TEMPLATE_MEMORY` 可指定檔案 |
| 第二辨識模型 | `ocr_core.py`（`OCR_REC2`） | 日期欄上下多留 20% 讓 `ch_RepSVTR_rec` 再讀一次，讀值當額外候選，由日期文法挑選（師大 182 欄 95.6% → 96.2%，退步 0） | 預設開啟；`OCR_REC2=` 空字串關閉；模型第一次會從 Hugging Face 下載 |
| 供應商主檔 | `data/known_parties.json` 的 `sellers` | 頁面上出現主檔的統編 / 電話 / 名稱 → 賣方名稱、統編、地址、電話用主檔的值（查表） | 預設沒有 sellers；範例 `data/known_parties.example.json` |
| 登記資料更新 | `update_registry.py` | 下載最新 BGMOPEN1 → 重建 `data/registry.sqlite`（與 `data/streets.json`）→ 更新 `output/` 的硬連結；資料 > 30 天時檢查列出提醒 | 手動執行 `python update_registry.py` |
| 環狀章展開 | `ring_stamp.py` | 圓 / 橢圓章沿弧排的店名（上弧）與地址（下弧）：去掉長格線 → 連通區塊的凸包擬合橢圓 → 極座標展開成直條 → 一般 OCR。合成 60 個章：店名完整正確 63% → 90%、地址 0% → 78%；師大 n06 地址讀對；約 0.2 秒 / 頁。網頁上是「章 / 紅字」組的「環狀章（上弧 / 下弧）」欄位（徽章「環狀章展開」），K9 更正時欄位詳情列出原讀值與理由 | 預設開啟；`OCR_RING=0` 關閉 |
| 街道表（知識層 K9） | `knowledge.py`、`build_streets.py`、`data/streets.json` | 營業登記 170 萬筆地址整理的「縣市 → 街道」（28,017 條）：地址的街道不在表上、只差一字的街道只有一條 → 更正；有好幾條時用辨識模型在那個字的機率選（≥ 第二名 5 倍才改）。n06「觀泉街」→「龍泉街」 | 有 `streets.json` 就啟用 |

## Phase 16（2026-12-01）：部署與 GPU 自動判斷

| 項目 | 做法 | 開關 |
|---|---|---|
| GPU 自動判斷 | `OCR_DEVICE=auto`（預設）：import paddleocr 之後問 Paddle 是不是 CUDA 版、看不看得到 GPU → `gpu:0`，否則 `cpu`。`nvidia-smi` 不可靠（權限 / 遠端桌面 / 外接 GPU 沒接時會失敗或與 CUDA 不一致）。網頁顯示「裝置：…」，沒有可用的 GPU 時停用 E6 | `OCR_DEVICE=cpu` / `gpu:0` 可強制 |
| 啟動腳本 | `server_ctl.ps1` 用 WMI 顯示卡清單或 `nvidia-smi` 判斷有沒有 NVIDIA 顯示卡 → 選 `py312gpu` 或 `py312`；啟動後印出程式自動判斷的裝置 | `OCR_ENV_DIR`：環境資料夾（預設 `%LOCALAPPDATA%\ocr-experiment`） |
| 模型路徑 | `model_paths.py`：環境變數 → 部署包 / 專案的 `output\E*\<模型>\` → 預設快取。`/api/health` 的 `models` 列出每個模型實際從哪裡載入 | `OCR_DET_DIR`、`OCR_REC_DIR`、`OCR_REC2_DIR`、`DECIDER_PATH`、`VLM_PATH`、`MODELS_DIR` |
| Docker 用 | `HOST`（預設 127.0.0.1；容器裡 0.0.0.0）；`VLM_URL`：OCRia-1 worker 在別的容器時只連線、不自己啟動 | — |
| 部署包 | `deploy\make_bundle.py` 把程式、腳本、說明、Docker 檔放進 `output\`；說明在 `deploy\部署說明.md`（會複製成 `output\部署說明.md`） | — |
| 網頁：選要跑哪些方法 / 模組 | 上方「執行」勾選 E1…E6 ＋「模組」（知識層、環狀章、第二辨識模型、國外排序器），伺服器只跑需要的部分（`app.make_plan` → `runner.process_page(plan=…)`）：<br>只勾 E1 → 只有整頁 OCR，固定欄位從整頁文字抽；最高到 E1b → 版面 ＋ 每欄讀一次；E2–E4 成本相同；E5 / E6 自動包含 E4。<br>已完成的頁先顯示；勾了 E6 時先顯示零 VLM 的結果，E6 完成後自動更新。勾選記在瀏覽器 | API：`methods=E1,E4,E6`、`modules=kb,ring,rec2,kie`（全關傳 `none`）；沒給 = 以前的行為 |

## Phase 17（2026-12-02）：E5 決策模型在 GPU 模式、知識層優先、手寫日期補框

| 項目 | 做法 | 開關 / 預設 |
|---|---|---|
| E5 在 GPU 模式 | 決策模型在 torch 環境的另一個程序（`decider_worker.py`，127.0.0.1:8002），網頁透過 `decider_client.py`（介面同 `Decider`）呼叫。PaddleOCR GPU ＋ 決策模型共約 10.6 GB；16 GB 放不下再加 OCRia-1 → 勾 E6 的文件先跑完所有頁的 E5，再換 OCRia-1 | E5 預設不勾（Phase 44 起）；`DECIDER_MODE=worker / inproc / auto`、`DECIDER_PORT`、`DECIDER_URL`（Docker）、`DECIDER_PRELOAD=1` 啟動時先載入（預設 0） |
| 知識層優先的 E5 | `decider_kb.py`：E4 → 知識層 → 決策模型只處理剩下的歧義。有獨立證據（知識層、算術成立 / 推導）不問；機率 ≥ 0.5 且高 0.2（或與整頁 OCR 一致）才換；不破壞檢查碼正確的統編、合理日期、數字串。6 個資料集 3,137 份：每個資料集都不比 E4K 差；兩個測試集 WildReceipt +0.77 pp（p = 2 × 10⁻¹⁹）、FATURA +1.02 pp（p = 6 × 10⁻²⁷）；師大持平（Phase 11 版少 1 欄） | `E5_MODE=kfirst`（預設）/ `classic`（Phase 11 版：E4 → 決策 → 知識層） |
| 手寫日期偵測補框 | `date_complete.py`：E4K 沒有完整年月日、頁面上有中文日期印刷字時，低門檻偵測只補新框（不改既有的框）→ 分開讀再串接 → 日期文法 ＋ 期別。師大 182 欄 96.15% → 97.80%（n02 / n03 / n07，退步 0） | `OCR_DATE_FIX=0` 關閉；知識層模組關掉時也不做 |
| 版型記憶（修正） | 真實收據（SROIE 同一家店）上覆蓋式的位置轉移讓同店測試 65.3% → 52.1% → 金額、地址、電話只補空的（`template_memory.FILL_ONLY`），日期 / 號碼 / 名稱 / 統編照舊覆蓋。新規則：SROIE 65.3%（與不用記憶相同）、FATURA 2,000 份 83.6% → 93.0%（全部覆蓋 93.3%） | — |
| Docker 的模型輪流 | `vlm_worker` / `decider_worker` 的 `LAZY_LOAD=1`：啟動時不載入，網頁送 `/load`、`/unload` 輪流使用 GPU；compose 多一個 `decider` 容器（與 vlm 同一個映像檔） | — |

## Phase 18（2026-12-03）：立即部署、區網、模型輪流使用、OpenVINO / NPU

| 項目 | 做法 | 開關 / 預設 |
|---|---|---|
| OpenVINO 加速（沒有 NVIDIA GPU 時） | `ocr_core.OVRunner`：PaddleX 預測器的 `runner` 換成 OpenVINO（`onnx\` 的 PP-OCRv6 det / rec、RepSVTR；轉換見 `phase18_results/convert_onnx.md`），前後處理與 CTC 機率不變。師大 182 欄：OpenVINO CPU 97.80%、13.8 s / 份（Paddle CPU 每頁 75–451 s）；Intel 內顯 97.80%、64.6 s；NPU（det 編譯失敗，只有 rec 上 NPU，FP16）93.96%、22.9 s | `OCR_ACCEL=auto`（GPU → paddle；CPU → openvino）/ `paddle` / `openvino` / `igpu` / `npu`；`OCR_ONNX_DIR`；編譯快取 `%LOCALAPPDATA%\ocr-experiment\ov_cache` |
| 模型輪流使用 | `app.worker` 分 3 階段：全部頁 E1–E4 → 放掉 PaddleOCR（`Pipeline.release_engine`）→ E5（`Pipeline.decide_page`）→ 放掉 → E6 → 放掉。決策模型用 worker 程序：關掉程序記憶體才真的還給系統。E1–E4 共用同一組 PaddleOCR 模型，所以輪流的單位是模型。分段執行時決策模型等第一個選擇題才載入（`runner._LazyDecider`；po_047 沒有選擇題 → 不載入，CPU 上 E1–E5 105 → 41 秒） | `LOW_MEM=auto`（實體記憶體 ≤ 20 GB 時開）/ `1` / `0` |
| 區網 | `HOST=0.0.0.0`（部署包 start.bat 的預設；`local` = 127.0.0.1）；`/api/health` 的 `lan_urls`（預設路由的 IP 排第一）；worker 只聽 127.0.0.1；`/api/admin/shutdown` 只接受本機；記憶體只留最近 `JOB_KEEP` 份工作；上傳檔讀完就刪 | `HOST`、`PORT`、`JOB_KEEP=30` |
| 部署包的啟動 / 關閉 | 純 cmd 的 `start.bat` / `stop.bat` / `status.bat` / `setup.bat` / `allow_lan.bat`（`deploy\bundle\`，只有 ASCII：cmd 會讀錯 UTF-8 中文行）；中文訊息、等待就緒、關閉由 `ctl.py` 處理；`output\runtime\` 是可攜的 Python（python-build-standalone ＋ 套件），不用安裝 | `start.bat [local] [cpu] [npu] [igpu] [nobrowser] [port N]` |
| 中文路徑 | `model_paths.paddle_dir`：模型路徑有中文等非 ASCII 字元時，把 Paddle 模型複製到 `%ProgramData%\ocr-experiment\models`（det ＋ rec ＋ RepSVTR 約 160 MB，一次）。Paddle 的 C++ 在 Windows 用 ANSI API 開檔，中文路徑會報 `json.exception.parse_error.101`。OpenVINO、pypdfium2、cv2（imdecode）沒有這個問題 | `OCR_ASCII_DIR` 改複本的位置 |
| 決策模型一律用 worker（部署包） | 部署包的 start.bat 設 `DECIDER_MODE=worker`：CPU 上決策模型放在網頁程序內慢一倍（每題 366–415 秒 vs 184–209 秒，核心數相同） | `DECIDER_MODE` |
| CPU 模式的修正 | 沒有 CUDA 時：(1) 讓 `import fla` 失敗（FLA 的 Triton kernel 只能在 GPU 上跑，CPU 上報「0 active drivers」）；(2) torch 執行緒數改回實體核心數（`import paddle` 把 `OMP_NUM_THREADS` 設成 1，worker 繼承後只用 1 核）；(3) worker 正在算、不回應 `/shutdown` 時強制結束程序樹（以前會留下佔 9 GB 的孤兒程序） | — |

## Phase 19（2026-12-04）：不同格式的單據欄位都對得上（零 VLM）

| 項目 | 做法 | 開關 / 預設 |
|---|---|---|
| 通用 key → value 配對 | `kv_link.py`：多語 key 詞庫（中簡繁 ＋ OCR 形近誤讀、英德法西義荷、印尼馬來、日；黏字 SALESTAX 也認）→ 同一行拆「key：值」→ 同一列右邊（容許歪斜）/ 正下方 / 欄頭往下同一欄找值 → 型別檢查（金額要像錢、表單印好的字不是值）→ 全域一對一。OCR 模式值的區域對：增值税发票 95.4%、WildReceipt 81.8%、CORD 76.5%（保留驗證 WildReceipt train 78.4%、CORD dev 75.9%） | 網頁固定欄位卡片下方「文件上所有的 key → value」（沒找到值的 key 標紅）；`schema["pairs"]` |
| 配對 → 固定欄位 | `schema._apply_kv`：國外單據配對信心高於現有的值才換；台灣單據只補空的、不補金額；現有的值沒通過格式檢查（字軌、黏字、8 碼 vs 18 碼稅號）時可換；多個「總計」先看 key 多明確、再取最大金額；配對互相矛盾 → 信心打折 | `KV_MODE=conf`（預設）/ `fill` / `override` / `off` |
| 店名行排序器 | `seller_rank.py` ＋ `data/seller_ranker.pkl`：每一行的位置、字高、公司字尾、通用字、地址 / 登記號碼線索、上下文、配對角色 → 梯度提升樹（phase19_results/train_seller.py）。只用在國外單據 | `SELLER_MODE=ranker`（預設）/ `off` |
| 時間欄位 | 「國外發票」也有時間（收據常被分成發票）；「11.39AM」（要有 AM / PM） | — |
| 結果（零 VLM 的 E4，固定欄位，成對比較） | FATURA（測試）83.6% → **97.3%**（+1,836 / −1）；增值税发票 18.1% → 97.7%；WildReceipt 63.5% → 67.8%；SROIE 65.4% → 69.5%；CORD 89.2% → 90.6%；師大固定欄位 137 / 160 不變 | — |

## Phase 20（2026-12-05 ～ 12-09）：台灣車票 / 收據、明細、key 分類器、LiLT 店名（零 VLM）

| 項目 | 做法 | 開關 / 預設 |
|---|---|---|
| 台灣單據的 key 詞庫 | `kv_link.py`：起訖站、乘車日期、車次、座位、票價、票號、「第 N 號」、「茲證明」→ 買受人、付款方式、雙語說明行（「上車(Start)」）；時間 key 的值可帶同一行的日期；國字大寫金額只當備援（同一個 key 旁邊有阿拉伯數字時用數字） | — |
| 交通票證 | `schema._apply_transport`：沒有 key 的值依值本身的單位推欄位（NT$ → 票價、X車Y號 → 座位、N次 → 車次）；站名依閱讀順序（行聚類：與目前這一列的平均中心差 ≤ 0.4 × 平均字高，再由左到右）→ 起站、到站 | `TRANSPORT_ORDER`（預設行聚類；`naive` = 直接依框排序，只供實驗）、`TRANSPORT_ALPHA=0.4` |
| key 分類器 | `kv_link._clf_span` ＋ `data/kv_keys.pkl`：詞庫找不到 key 時，一行開頭的英文字交給字元 1–4-gram TF-IDF ＋ 邏輯迴歸（WildReceipt / CORD 訓練切分），機率 ≥ 0.6 才當 key | `KV_CLF=1`（預設）/ `0` |
| 地址行排序器 | `schema._apply_addr_ranker` ＋ `data/addr_ranker.pkl`：規則沒找到賣方地址時才用排序器選的行 | `ADDR_MODE=ranker`（預設）/ `off` |
| 明細（沒有格線） | `items_anchor.py`：以「金額」為錨點組出品項（品名 = 金額左邊的字；數量 × 單價 ＝ 金額檢查）；國外或「其他」類別、錨點組出的項數比表格多時才用 | `ITEMS_ANCHOR=1`（預設）/ `0` |
| 店名：LiLT | `seller_rank.LiltSellerRanker` ＋ `data/lilt_seller/`（LiLT ＋ XLM-R base 微調的 token 分類器，MIT；只吃 OCR 的字與框，不看影像；fp16 權重 0.57 GB，載入時轉 fp32）。每個候選行取 token 機率平均、選最高的一行；沒有模型檔或載入失敗 → 梯度提升樹 `seller_ranker.pkl`。`LOW_MEM` 時與 PaddleOCR 一起放掉；選過的行留在快取，E5 / E6 之後不再載入 | `SELLER_MODEL=lilt`（預設）/ `gbdt`；`LILT_DEVICE=cpu`（預設，`cuda` 用 GPU）；`LILT_DIR`（模型資料夾） |
| 只供實驗的開關（預設不變） | 營養標示論文的行聚類取代「同一列」判斷 / 明細分列：都沒有改善，預設不開 | `KV_ROWS=pair`（預設）/ `paper` / `or` / `and`、`KV_ALPHA`；`ITEMS_ROWS=paper`、`ITEMS_ALPHA` |
| 結果（零 VLM 的 E4，固定欄位，成對比較） | Phase 19 → Phase 20：FATURA（測試）97.29% → **97.48%**（+26 / −0）；SROIE 69.54% → 70.70%（+31 / −7）；WildReceipt 67.82% → 71.25%（+112 / −9）；CORD、增值税发票、師大不變；台灣 15 張（開發集）key → value 22.9% → 75.0%、固定欄位 34.3% → 78.7% | — |

## Phase 21（2026-12-09 ～ 12-10）：key 讀錯、低解析度、勾選框、部署量測（零 VLM）

| 項目 | 做法 | 開關 / 預設 |
|---|---|---|
| key 本身讀錯 | `key_fuzzy.py`：詞庫不認得的 1–8 字中文短行裁切重讀，存每個字在 CTC 峰值時間步的前 8 名候選（`line["alts"]`）；`kv_link` 用對數概似比 LLR(c) = Σ ln(pᵢ(cᵢ) / pᵢ(rᵢ))（只加總不同的字）≥ −ln 10 才把讀到的 r 當成詞庫的 key c（早價 → 單價、全額 → 金額、統一編就 → 統一編號）；兩個欄位都通過時第一名要多 ln 2。另外：拉開的 key（「總　　計」）兩個單字框之間沒有別的框時合併距離放寬到 14 個字高；明細品名欄頭下第一列的品項不當 key | `KEY_FUZZY=1`（預設）/ `0` |
| 低解析度 | `runner.upscale_factor`：E1 之後算橫向行高的中位數 h；h < 14 px → 整頁放大 k = min(2, 3200 / 長邊)（k < 1.25 不做）、重跑 E1，之後 E2–E6 都用放大的頁面（`res["upscale"] = k`，座標以放大後為準；網頁疊框用 SVG viewBox，原圖照常顯示） | `UPSCALE=1`（預設）/ `0`；`UPSCALE_T=14`、`UPSCALE_K=2` |
| 勾選框 | `checkbox.py`（純幾何）：暗度圖 → 方框（積分影像、四邊 ≥ 60%、0.45–1.0 字高、≥ 2 個空框成組）→ 手畫的勾（色度差 ≥ 12，或筆畫拉出框外）→ 選項文字 → 左邊 / 正上方最近的「選項型」key（起程站、票種、付款方式、課稅別…）；`res["checkboxes"]`，配對 `how = "checkbox"` | `CHECKBOX=1`（預設）/ `0` |
| 部署電腦量測 | `measure.py`（部署包 `measure.bat [影像…] [--cpus N]`）：LiLT 開 / 關各一個新程序，每份文件 2 輪；每頁秒數、各階段秒數、記憶體高峰、LiLT 載入與每頁成本 → `measure_report.txt` / `.json` | — |
| 結果（開發集：台灣 15 張） | key → value 配對 108 → 112（key 讀錯）→ 114 / 144（勾選框）、核銷欄位 85 → 86 / 108；KV、師大、5 個資料集的固定欄位與關閉時逐項相同；低解析度（降到一半）WildReceipt 文字召回 71.5 → 76.8%、台灣 15 張 59.6 → 61.7% | — |
| 結果（測試集：沒看過的台灣單據 40 張，預先登記、兩版凍結各跑一次） | Phase 20 版 → Phase 21 版：key → value 配對 134 → 135 / 356（37.6 → 37.9%，+1 / −0，p = 1）、核銷欄位 178 → 178 / 306（58.2%）；放大在測試集 0 / 40 頁觸發。**開發集 79.2% 沒有轉移**：事後分析顯示 OCR 讀得到值 96%，錯的是新格式的 key → value 配對（電子發票證明聯「賣方：統編」、沒有分隔符號的 key、一行多個 key）→ 見 findings §2w ⑥ | — |

## Phase 22（2026-12-16 ～ 12-17）：未知單據的可靠度

| 項目 | 做法 | 開關 / 預設 |
|---|---|---|
| 首頁 | `/` = 上傳辨識（`/demo` 是同一頁）；實驗報告頁（`index.html`、`/figs`、`/results`、`/images`）移除 | — |
| 印出來的整個 key | `kv_link.segment`：行首「前綴 ＋ 詞庫 key ＋ 冒號」保留整個標籤（「受驗單位」不再變成「單位」） | — |
| 字距拉開的標籤 | `kv_link.merge_spaced`：直排的多字框（上下兩列的第一個字被連成「電傳」）切成每列一個字，再與同一列的「話：…」合併；`傳真` 加進詞庫（fax） | — |
| 日期期間 | `ocr_core.CHARSETS["date"]` 加「至 到 ~ ～」（限定字元集不再刪掉「至」） | — |
| 簡 → 繁 | `trad.py`：签 → 簽（OpenCC 的第一個是「籤」） | — |
| 品項 | `schema.py`：「其他」類（不是交易單據）、沒有品名 / 數量 / 單價 / 金額表頭時，只留 數量 × 單價 = 金額 驗證過的列 | — |
| 學習的連結器 | `kv_learned.py` ＋ `data/kv_linker.pkl`（XFUND-zh train 訓練；key 文字分類 ＋ 幾何的梯度提升樹）：只用在「其他」類（表單、報告），規則沒用到的 key / 值才補（`how = "learned"`） | `KV_LEARNED=1`（預設）/ `0`；`KV_LEARNED_TL` 覆寫門檻（0.8） |
| E6 重複截斷 | `vlm_reader.py`：整頁轉錄尾端同一組 1–3 行重複 ≥ 8 次就停，重複 ≥ 4 次只留一組 | `VLM_REPEAT_MIN=4`（預設）/ `0` |
| 結果 | 第二批測試集（37 張，凍結、只跑一次）：配對（嚴格）35.3% → 41.4%（+23 / −0，p = 2.4e-7）、核銷欄位 57.1% 不變；XFUND val 9.3 → 27.8%；決策模型（E5 / E6 / 使用者的設計）沒有可量測的效果 | — |

## Phase 23（2026-12-17 ～ 12-18）：零 VLM、全部 key → value、沒看過的版型

| 項目 | 做法 | 開關 / 預設 |
|---|---|---|
| 行重組 | `line_form.py`（E1 之後、所有階段之前）：橫書頁面上，直框的**每一個**字列右邊都有同列、同字高的橫行，而且「字 ＋ 那一行開頭的漢字」是詞庫的 key → 拆開、各自併到自己那一列（「電傳」＋「話：…」「真：…」→「電話：…」「傳真：…」）；1–3 個漢字的短框與右邊最近的框合起來是詞庫的 key 才併（「地」＋「址：」）。真的直書（邊註、章、窄格）不動 | `LINE_FORM=1`（預設）/ `0` |
| key 候選字 | `key_fuzzy.annotate`：詞庫認得、但只是形近誤讀寫法的 key（「全額」）也存候選字 → 換成標準寫法 | — |
| 一圖多張 | `doc_split.py` ＋ `Pipeline.process_image`：E1 行的空白溝（遞迴 XY-cut）＋ 兩邊相同的非數字文字、位移一致且等於兩段起點的距離（＋ 只有 2 種時兩邊都要有日期）→ 切成好幾份，每一份沿用整張的 E1 行、各自跑版面 / 配對 / 固定欄位；網頁與 `run_dev.py` 改用 `process_image`（一份 = 網頁上的一頁） | `DOC_SPLIT=1`（預設）/ `0` |
| 交通票證 | `transit_kb.py`（`schema._apply_transit_kb`）：沒有印 key 的值依內容判型 → 配對（`how = "type"`）：英文站名（高鐵 / 台鐵官方拼法、在中文站名下方）、到站時間、票種 / 旅客別、付款方式（台鐵「刷 / 支{序號}」）、車廂、有效期限、發行日期、高鐵訂位代號；同一類 ≥ 3 種 = 勾選清單不補；高鐵票面沒有業者 → 台灣高鐵 | `TRANSIT_KB=1`（預設）/ `0` |
| 電話 / 地址 | `schema.py`：電話保留號碼範圍 / 分機（「~7」「#12」「轉 123」）；「地址」標籤上方 4.5 字高內、水平 3 字高內有「買受人」→ 不當賣方地址 | — |
| 偵測參數（量過、不改）| box_thresh 0.5（−5 組）、模型自帶 0.2 / 0.45 / 1.4（−24 組）、score_mode slow（−6 組）都比 0.3 / 0.6 / 1.5 / fast 差 | `OCR_DET_SCORE_MODE`（實驗用） |
| 結果（開發集，看著它改的）| 使用者 GT 24 份：配對（寬鬆）60.9 → 75.6%（+72 / −0）、嚴格 55.1 → 68.9%、讀得到 87.7 → 88.1%、字元召回 93.0 → 93.3%；Commons 第二批回歸 +0 / −0 | — |
| 結果（沒看過的單據，凍結後只跑一次）| XFUND 日 / 法 / 義 / 葡 val 200 份：嚴格配對 14.6% → 14.6%（+0 / −0）；Commons 第三批 39 份：38.9% → 38.9%、核銷欄位 55.8% 不變（+0 / −0）→ **開發集的增益沒有轉移**（車票判型在沒看過的車票上 47 組中 46 組正確，但這兩批的 GT 不算沒有 key 的值） | — |

## Phase 32（2026-12-19）：學習的 key → value 連結器（固定用 NEW）、PaddleOCR 3.8.0

| 項目 | 做法 | 開關 / 預設 |
|---|---|---|
| key → value 連結器 | `kv_neural.py`：每頁的 OCR 段落 → 兩個模型的配對機率平均 → 只留判成 key → 值的配對 → 每個值取最可能的 key（≥ 0.5）→ **規則的配對都保留、模型只補規則沒用到的 key / 值**（`how = "neural"`）；取代 Phase 22 的梯度提升樹（原本只在「其他」類）。固定欄位不動。**非商業**（訓練資料的授權） | `KV_NEURAL=1`（預設）/ `0`（退回梯度提升樹）；`KV_NEURAL_MODEL=NEW`（預設，固定；沒有 NEW 就不開連結器）；`KV_NEURAL_DEVICE=auto`（GPU 空的記憶體 ≥ 3.5 GB 才用 GPU）/ `cpu` / `cuda`；`KV_NEURAL_MODE=auto`（有 torch 就同程序，否則 worker）/ `inproc` / `worker`；`KV_NEURAL_PORT=8003`；`KV_NEURAL_DIR`（模型資料夾） |
| NEW（固定） | `output/E4_constraint_solver/kv_neural_NEW/`：ENS(M1+M2)+ser —— M1 = LiLT 多工、M2 = GeoLayoutLM-large，用 13 個資料集的 OCR 段落訓練（PROTOCOL7，phase32_results/）。test：10 個完整標註資料集的連結平均 +3.5 [+2.7, +4.4]（vs D4；收據 / 發票大幅較好、XFUND 表單稍差） | — |
| D4（已被 NEW 取代） | Phase 30R 的 ENS(C4+B2)+ser（XFUND 訓練）；權重 2026-12-27 已刪除，要用得以 `phase30r_results/` 的程式重新訓練 | — |
| worker | `kv_neural_worker.py`：部署包在 GPU 模式時網頁程序是 `runtime/py312gpu`（沒有 torch）→ 模型在另一個程序（`runtime/py312`，`VLM_PYTHON`），第一次用到才啟動；`release_engine` 與 stop 時關掉 | — |
| 結果（使用者的 19 份發票，E4full KV） | 關 29.0% → D4 40.9% → **NEW 44.3%**（NEW − 關 +15.4 [+4.6, +21.4]、97 項變好 / 2 項變差）；固定欄位不變；GPU 上與評估過的模型逐對相同；每頁 GPU 約 0.2–0.3 s | — |
| PaddleOCR | paddleocr / paddlex 3.7 → **3.8.0**（傳統 OCR 的程式沒變；13 頁回歸逐字相同）。PaddleOCR-VL-1.8、文件前處理、印章辨識評估過，都沒有放進管線（findings §3a） | — |

## Phase 34–35（2026-12-27）：Phase 33 的配對系統（`kv33.py`）

| 項目 | 做法 | 開關 / 預設 |
|---|---|---|
| `kv33.py` | 一批影像 → 每頁的配對與可靠度 q：讀字（微調過的 PP-OCRv6 ＋ 兩種 CTC 讀法投票）→ mmBERT-base ＋ EuroBERT-2.1B（LoRA）→ 驗證器。不用 VLM、不用語言模型；讀字用 NVIDIA 顯示卡（沒有 → CPU），兩個編碼器依序試 NVIDIA 顯示卡（`phase33_results/enc39.py`，要 5 GB 可用的顯示記憶體，實測最多用 3.8 GB）→ Intel 內建顯示晶片 → CPU；每一步都是 `phase33_results/` 的程式（和驗收時相同），由常駐程式執行（見下面 Phase 44「E4 的執行方式」）。一次只跑一批（首頁和確認頁共用一把鎖） | `KV33_DIR`、`KV33_PY`、`KV33_DEV=cuda`（預設）/ `xpu` / `cpu` = 從哪一個開始試 |
| 確認配對頁 | `/review`（`review.py`）：可靠度 ≥ 0.8 直接採用，其餘由人確認 | `REVIEW_LAN=0` |
| 首頁的清單 | `schema["pairs"]`（「文件上所有的 key → value」）= `kv33.merge`：新系統的配對（`how = "kv33"`、`score` = q）＋ 規則的「依內容判型」與「勾選框」（值已經有的不重複）＋ 規則認得但找不到值的標籤（`value = null`）；格式和連結器 NEW 的清單相同：`slot`（固定欄位名稱或 `other`）、`key_box` / `value_box`（`kv33.origin` 把攤平、縮放、轉正、轉 90 度倒著還原，換回原圖的座標）。所有頁的 E1–E4 跑完先顯示，再放掉 PaddleOCR、8 頁一批配對、更新清單 → 之後才是 E5 / E6 | `KV33=1`（預設）/ `0`；缺 `phase33_results/`、模型或 Python → 連結器 NEW（`kv_neural.py`）；配對失敗 → 那一批退回 NEW，`summary["kv33_error"]` 寫原因 |
| 不變的部分 | 核銷固定欄位（`slots`）、品項（`items`）都由規則產生，和換之前逐頁相同（56 頁） | — |
| 同一頁每次的可靠度 | 配對時同一頁看四次再平均，其中三次把整頁平移、縮放一點並抖動每個框，種子是頁的編號（`enc33.predict`）：首頁固定用 p0、p1…→ 同一份檔案每次結果相同；確認頁的編號是亂數 → 會差一點 | — |
| 結果（使用者的兩組單據，19 ＋ 24 份、其中 9 份重複；PROTOCOL11，只計分一次） | 清單 F1：發票 48.8 → 55.7、台灣單據 49.0 → 57.2，兩組平均 +7.5 [2.6, 14.7]；精確 65.2 → 87.7、60.6 → 85.9；召回 39.0 → 40.8、41.2 → 42.8（差的區間包含 0） | — |
| 2026-12-29 更新（Phase 42；讀字模型、API 格式、固定欄位都不變） | 換了 `runs/B21/` 與驗證器；`verify34.py` 多了折行變體、有框線的表格（`tab40.py`）與項次欄（`index40.py`）：驗證器檔裡有 `out = "TI"` 才走這條路，搭配舊權重時照舊。`turn34.py` 多一個檢查：整頁轉正之後，讀得好的字變少就不轉。同樣兩組單據、只計分一次：清單 F1 發票 55.7 → 63.4、台灣單據 57.2 → 57.8，兩組平均 +4.2 [+0.3, +6.5]；沒看過的公開單據 35 份 65.5 → 69.5（+3.9 [−0.3, +9.6]） | 舊程式不能搭配新權重（特徵數不同，會停在配對那一步） |
| 速度（Phase 35 的做法，開發機的 CPU ＋ Intel 內建顯示晶片；現在的速度見下面 Phase 44） | 一頁的文件：固定欄位約 15 秒，配對再 2–4 分鐘（開機後的第一次最久）；8 頁一批平均每頁約 40 秒，字很多的報表約 100 秒；可用記憶體最多少約 13 GB | — |

## Phase 44（2026-12-30）：E4 的執行方式

只改怎麼執行，方法、權重、門檻都不變。

| 項目 | 做法 | 開關 / 預設 |
|---|---|---|
| 常駐程式 `kv33_worker.py` | 原本配對的每一步都開一個新程式、重新載入模型（一頁約 15 次）；現在由一個常駐程式執行同樣的步驟，模型只載入一次。有 NVIDIA 顯示卡時，網頁啟動就先跑一次合成範例把模型載入。記憶體約 5～8 GB；顯示記憶體平常約 4.5 GB，字多的頁做的時候最多 8.5 GB（8 GB 的顯示卡還沒有實測） | `KV33_RESIDENT=0` → 照原本的方式 |
| 讀字用顯示卡 `onnx_torch.py` | 用 torch 直接執行同一組 ONNX 讀字模型（不需要 onnxruntime 或 GPU 版 PaddleOCR） | `KV33_READ=cpu` → 讀字用 CPU |
| 做不到的時候 | 某一步失敗、程式被關掉、顯示記憶體不夠 → 結束常駐程式，這一批剩下的步驟照原本的方式，下一批再重新啟動。編碼器用 CPU 算的時候一律另開程序，做完就把記憶體還回去 | — |
| 和其他模型輪流 | 勾了 E5／E6、或電腦記憶體 ≤ 20 GB：配對完就結束常駐程式。只跑 E4 時 PaddleOCR 不再放掉，下一份文件不用重新載入 | `LOW_MEM=0` → 記憶體小也留著 |
| 速度（RTX 5060 Ti） | 單獨一頁（合成範例）：配對 165 秒 → 10～13 秒，上傳到全部完成約 5～24 秒（看字多不多）。7 頁一批（公開單據）：平均每頁 38 秒 → 9 秒 | — |
| 輸出 | 公開單據 35 頁、480 組配對，新舊做法完全相同（標籤、值、框、可靠度） | — |
| 狀態列的「E4 配對」 | 載入中 → 就緒（NVIDIA 顯示卡／處理器） | `/api/health` 的 `pair` |

## Phase 44（2026-12-30）：E5 的配對由決策模型確認

| 項目 | 做法 | 開關 / 預設 |
|---|---|---|
| 確認沒把握的配對 | 勾了 E5、有 NVIDIA 顯示卡：`kv33.run` 配對之後，可靠度 0.03～0.97 的候選各裁一塊圖（標籤藍框、值紅框），`phase33_results/judge34.py` 只讀 H2O-Lightning-4B（4 位元 ＋ LoRA）回答「對」的機率，第二個驗證器（`verify34.py judged`）決定留不留 → E5／E6 的清單（`res["kv33_e5"]`）。不生成文字、不會多出新的配對；E4 的清單不變。決策模型沒有跑成功 → 和 E4 相同（`summary.kv33_judge = false`） | `KV33_JUDGE=1`（預設）/ `0` |
| 結果 | 沒拿來訓練的公開單據 35 份：F1 70.1 → 73.4（+3.3 [+1.1, +6.1]）；開發 228 份 79.0 → 80.7 | — |
| 時間 | 一批（最多 8 頁）多載入一次模型；RTX 5060 Ti 上一頁的文件多約 1 分鐘，大部分是載入 | — |
| 比較舊、8 GB 的顯示卡（GTX 10 系列） | 固定欄位的決策模型在顯示記憶體 < 10 GB 時改用 4 位元（`ocr_core.Decider`）；不用 flash-linear-attention（Triton 要 7.0 以上的架構）；GPU 版 PaddleOCR 沒有這一代的核心 → 自動改 CPU（OpenVINO；ONNX 模型在 Hugging Face 的 E4 模型庫 `onnx/`，`model_paths.onnx_path` 會找到）；torch 要 CUDA 12.6 版（`setup.bat` 會自動選） | — |

## 電子發票 QR Code（2026-11-28 新增，`einvoice_qr.py`）

電子發票證明聯左方 QR Code（財政部規格 1.9 版）有字軌號碼、開立日期、隨機碼、銷售額、總計額（16 進位）、買方 / 賣方統編與品目。
解得到時這些欄位直接用 QR 的值（不經 OCR，沒有辨識錯誤），OCR 讀值只拿來交叉檢查（不一致的列在「待確認」）。加密驗證資訊需要賣方金鑰，只讀出不驗證。
自我測試：`python einvoice_qr.py`（規格書範例 ＋ 編成 QR 圖再讀回）。

## E6：VLM 備用讀者（2026-11 新增；Phase 14 改版）

- 第二讀者：[OCRia-1](https://huggingface.co/llamaindex/OCRia-1)（LlamaIndex，Qwen3.5-4B 微調的文件轉錄 VLM）。
  - 整頁轉錄：PaddleOCR 沒偵測到的內容補成「VLM 補抓」；也當第三讀者。
  - 逐欄位裁切重讀：預設關閉（`E6_CROPS=none`；`weak` 只重讀沒把握的欄位、`all` 舊版）。師大 10 張上逐欄重讀 349 次對準確率的貢獻是 0。
- 融合規則見 `fusion.py` 開頭的說明。
- 速度（Phase 14）：flash-linear-attention ＋ triton-windows（Gated DeltaNet 的 Triton kernel）＋ 靜態 KV cache 編譯（CUDA graphs），
  解碼約 25 token/s；每頁 13–39 s（舊版約 3 分鐘）。關閉編譯：`VLM_COMPILE=0`。
- 授權：OCRia-1 是修改版 OpenRAIL-M。研究、評估、個人使用免費；年營收或募資超過 200 萬美元的組織商用要另外取得授權。
- 下載（只需要推論用的檔案）：
  ```
  set HF_HUB_OFFLINE=0
  python -c "from huggingface_hub import snapshot_download; snapshot_download('llamaindex/OCRia-1', allow_patterns=['*.json','*.txt','*.jinja','model.safetensors'])"
  ```
- 也可以把 `VLM_PATH` 環境變數設成已下載的模型資料夾。

## 安裝（新電腦或暫存環境被清掉時）

目前的環境在 `%LOCALAPPDATA%\ocr-experiment\py312`（`start_server.bat` 會自動找到）。

重建方式：用 `requirements-lock.txt`（實際可用的完整版本清單）＋ `--no-deps`。
不能讓 pip 重新解析相依：paddlex 要求 opencv 4.10，實際用的是 5.1。

```
py -3.12 -m venv .venv
.venv\Scripts\pip install --no-deps -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

- torch、torchvision 是 CUDA 13.0 版（`+cu130`），從上面的 index 下載。
- `requirements.txt` 是精簡版的直接相依清單。

決策模型權重第一次會從 Hugging Face 下載 `h2oai/h2o-lightning-4b`（約 9 GB）。`app.py` 預設離線（`HF_HUB_OFFLINE=1`），所以第一次下載前要先執行：

```
set HF_HUB_OFFLINE=0
python -c "from huggingface_hub import snapshot_download; snapshot_download('h2oai/h2o-lightning-4b', ignore_patterns=['assets/*','*.mp4'])"
```

也可以把 `DECIDER_PATH` 環境變數設成已下載的模型資料夾。

**GPU 環境（Phase 14）**：另建一個沒有 torch 的環境放 GPU 版 PaddleOCR（與 torch 的 cuDNN DLL 衝突）：

```
uv venv %LOCALAPPDATA%\ocr-experiment\py312gpu --python 3.12
（把 requirements-lock.txt 的 paddlepaddle==3.3.1 換成 paddlepaddle-gpu==3.3.1，刪掉 torch / torchvision 兩行，
  再加上 nvidia-cublas-cu12==12.9.0.13、nvidia-cuda-runtime-cu12==12.9.37、nvidia-cudnn-cu12==9.9.0.52、nvidia-cufft-cu12==11.4.0.6、
  nvidia-curand-cu12==10.3.10.19、nvidia-cusolver-cu12==11.7.4.40、nvidia-cusparse-cu12==12.5.9.5、nvidia-nvjitlink-cu12==12.9.86）
uv pip install --python %LOCALAPPDATA%\ocr-experiment\py312gpu\Scripts\python.exe --no-deps -r requirements-gpu.txt ^
   --index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/ --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
```

原本的 torch 環境（py312）加裝 OCRia-1 的加速 kernel（不會動到 torch）：`uv pip install flash-linear-attention triton-windows`。
（paddlepaddle-gpu 3.3 支援 RTX 50 系列 / sm_120；`python -c "import paddle; paddle.utils.run_check()"` 應顯示 works well on 1 GPU。）

## 和論文實驗（140 頁基準集）的差異

| | 基準集（研究筆記中的數字） | 網頁上傳 |
|---|---|---|
| 欄位位置 | 版面模板給的 ROI | 自動版面分析：格線 → 儲存格 → 表頭 / 標籤關鍵字指派角色；沒有格線時用文字行 |
| 料號主檔 | 80 筆 ERP 主檔 | 沒有主檔，料號只檢查非空 |
| 欄位型別 | 只有數字、金額、日期、統編、料號 | 多了一般文字欄位（不限定字元集） |
| 閘門 | 偶數頁擬合、奇數頁回報 | 用基準集擬合的 θ（`data/gate.json`）；真實文件分佈不同，只作參考。文字欄位一律建議人工確認；違反格式、列算術或合計的值不自動接受 |
| 文字 | — | PP-OCRv6 常輸出簡體字 → 轉成繁體（`trad.py`） |
| 頁面 | 一頁一張 PO | PDF 最多 20 頁；一頁有好幾張單據時（發票第二 / 三聯、兩張收據）自動切開，各自檢查約束 |
| 紅字 | — | 章、紅字註記、紅色印刷的文字歸在「章 / 紅字」組，不丟掉 |

E1–E5 的程式碼照抄自 Phase 5 的 cell（`ocr_core.py`），改動處都標了 `[webapp]`。

## 檔案

- `server_ctl.ps1`：start.bat / stop.bat 呼叫的啟動 / 關閉 / 狀態腳本
- `kv_link.py`：通用 key → value 配對（多語 key 詞庫 ＋ 幾何 ＋ 型別；零 VLM，Phase 19）
- `seller_rank.py`：國外單據店名的行排序器（梯度提升樹；`data/seller_ranker.pkl`，Phase 19）；LiLT 店名行（`data/lilt_seller/`，Phase 20 預設）
- `items_anchor.py`：沒有格線的明細，以金額為錨點組出品項（Phase 20）
- `line_form.py`：E1 之後的行重組（跨列直框拆開、字距拆開的標籤併成一行；Phase 23）
- `doc_split.py`：一張影像裡有好幾份同類單據 → 依 E1 行切開（Phase 23；`runner.Pipeline.process_image`）
- `transit_kb.py`：交通票證沒有印 key 的值依內容判型（站名英文、票種、付款方式…；Phase 23）
- `ctl.py`：部署包純 cmd 的 .bat 呼叫的輔助程式（只用標準函式庫）：`running` / `wait` / `status` / `stop`，印出中文狀態與區網網址（Phase 18）
- `app.py`：FastAPI 伺服器、背景工作佇列（E6 時兩階段：全部頁面 E1–E5，再載入 OCRia-1 全部融合）
- `runner.py`：一頁影像 → E1 → 版面分析 → E1b–E3 → E4（＋大寫 = 總計、收銀機算術、日期合理性）→ 知識層 → 手寫日期補框 → E5 → 閘門 → 信心度；`fuse_page` = E6
- `knowledge.py`：E4 的領域知識層 K1–K8（零 VLM）；`build_registry.py`：財政部營業登記 CSV → `data/registry.sqlite`；`data/known_parties.json`：已知買受人
- `fusion.py`：E6 的決定規則、補漏、兩讀者信心合成
- `vlm_reader.py`：OCRia-1 讀取（批次裁切重讀、整頁轉錄〔靜態 KV cache 編譯〕、內容 token 機率當信心度）
- `vlm_worker.py` / `vlm_client.py`：GPU 模式下 OCRia-1 的獨立程序（HTTP 127.0.0.1:8001）與網頁伺服器端的用戶端（介面同 VLMReader）；
  Docker 用 `LAZY_LOAD=1` ＋ `/load`、`/unload`（Phase 17：與決策模型輪流使用 GPU）
- `schema.py`：核銷固定欄位（文件類型、欄位角色、審核檢查、「欄位: 值」文字）
- `einvoice_qr.py`：電子發票證明聯 QR Code 解碼與解析（財政部規格 1.9 版）
- `kie_ranker.py`：國外單據的欄位角色排序器（特徵 ＋ 梯度提升樹；`data/kie_ranker.pkl`）
- `template_memory.py`：版型簽名、比對、欄位轉移、記憶檔（`data/template_memory.json`）
- `update_registry.py`：財政部營業登記資料更新
- `ring_stamp.py`：環狀章偵測（橢圓）與極座標展開、弧形文字讀取
- `build_streets.py`：由營業登記地址建立街道表 `data/streets.json`（K9）
- `model_paths.py`：模型從哪裡載入（部署包 / 專案的 `output\E*\` 優先，Phase 16）
- `decider_worker.py` / `decider_client.py`：E5 決策模型的獨立程序（HTTP 127.0.0.1:8002，torch 環境）與用戶端（介面同 `ocr_core.Decider`），GPU 版 PaddleOCR 也能用 E5（Phase 17）
- `decider_kb.py`：知識層優先的 E5（`E5_MODE=kfirst`，預設）：有獨立證據的值不問決策模型、有把握才換、不破壞已驗證的內容（Phase 17）
- `date_complete.py`：手寫日期偵測補框（低門檻偵測只補新框 ＋ 日期文法 ＋ 期別，Phase 17）
- `receipt.py`：收銀機發票 / 收據的算術約束（N-best 候選）
- `layout.py`：自動版面分析（格線 → 儲存格、紅色印刷表格、一頁多張單據切割、角色指派）
- `trad.py`：簡體 → 繁體；字典 `data/opencc_STCharacters.txt` 取自 OpenCC（Apache License 2.0）
- `ocr_core.py`：Phase 5 的方法本體
- `fit_gate.py`：從 140 頁快取擬合閘門（`python fit_gate.py <run_dir>`）
- `static/demo.html`：上傳辨識頁（首頁）；[Phase 22] 實驗報告頁 `index.html` 已移除
- `samples/`：範例文件（po_047、po_131、po_105 有 GT，可以對照準確率）
- `test_pipeline.py`、`test_misc.py`、`debug_layout.py`：離線測試與版面除錯
