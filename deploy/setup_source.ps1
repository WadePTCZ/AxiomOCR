# [Phase 22] 原始碼資料夾（GitHub 的 AxiomOCR）的一次性環境建置：專案根目錄的 setup.bat 會呼叫這個檔案。
# （部署包 output\ 有自己的 setup.bat ＋ setup\setup.ps1，那是給可攜的 runtime 用的）
# 1) uv（沒有就下載到 %LOCALAPPDATA%\ocr-experiment\uv，不改 PATH）→ Python 3.12 → webapp\.venv（start.bat 會優先用它）
# 2) requirements.txt（PaddleOCR CPU 版、OpenVINO、transformers…）＋ torch（有 NVIDIA 顯示卡：CUDA 13.0 版，GTX 10 系列：CUDA 12.6 版；沒有或給 cpu：CPU 版）
# 3) Hugging Face 公開模型庫：E4（PaddleOCR det / rec ＋ RepSVTR ＋ OpenVINO 用的 onnx ＋ 知識層 ＋ 排序器 ＋ LiLT）一定下載；e5 / e6 另外加
#    [Phase 44] kv33：新的配對系統（首頁的 key → value 清單、確認配對頁）＝ kv_phase33 ＋ 兩個底模與第二個讀字模型（從原廠下載，約 11 GB）＋ 詞頻表；e5 自動包含（E5 確認的是它的配對）
#    → output\E*_…\（webapp\model_paths.py 會找到）；registry.sqlite、kie_ranker.pkl、webapp_data\* 複製到 webapp\data\
# 4) 檢查：匯入 paddleocr / openvino / torch，印出模型位置
# 用法：setup.bat [cpu] [kv33] [e5] [e6] [nomodels]
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Opt)
$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent
$o = @($Opt | Where-Object { $_ } | ForEach-Object { $_.ToLower().TrimStart('-') })
$Cpu = $o -contains 'cpu'; $WantE5 = $o -contains 'e5'; $WantE6 = $o -contains 'e6'; $NoModels = $o -contains 'nomodels'; $WantKv33 = $WantE5 -or $o -contains 'kv33'
$EnvDir = $(if ($env:OCR_ENV_DIR) { $env:OCR_ENV_DIR } else { Join-Path $env:LOCALAPPDATA 'ocr-experiment' })
$Venv = Join-Path $Root 'webapp\.venv'
$Py = Join-Path $Venv 'Scripts\python.exe'

function Step($t) { Write-Host ""; Write-Host "== $t" -ForegroundColor Cyan }
function Run($exe, [string[]]$a) {
    & $exe @a
    if ($LASTEXITCODE -ne 0) { throw "失敗（代碼 $LASTEXITCODE）：$exe $($a -join ' ')" }
}

Step "1/4 uv 與 Python 3.12（環境：$Venv）"
$uv = $null
$c = Join-Path $EnvDir 'uv\uv.exe'
if (Test-Path $c) { $uv = $c }
if (-not $uv) { $g = Get-Command uv -ErrorAction SilentlyContinue; if ($g) { $uv = $g.Source } }
if (-not $uv) {
    Write-Host "找不到 uv → 用官方安裝程式下載到 $EnvDir\uv（不改 PATH）"
    New-Item -ItemType Directory -Force $EnvDir | Out-Null
    $env:UV_INSTALL_DIR = Join-Path $EnvDir 'uv'; $env:UV_NO_MODIFY_PATH = '1'
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $uv = Join-Path $EnvDir 'uv\uv.exe'
}
Write-Host "uv：$uv（$(& $uv --version)）"
Run $uv @('python', 'install', '3.12')
if (-not (Test-Path $Py)) { Run $uv @('venv', $Venv, '--python', '3.12') }

Step "2/4 套件（第一次約 2–4 GB 下載）"
Run $uv @('pip', 'install', '--python', $Py, '-r', (Join-Path $Root 'requirements.txt'))
$nvidia = $false
if (-not $Cpu) {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) { & $smi.Source *> $null; $nvidia = ($LASTEXITCODE -eq 0) }
}
$cu = $(if ($nvidia) { 'cu130' } else { 'cpu' })
if ($nvidia -and "$(& $smi.Source '--query-gpu=compute_cap' '--format=csv,noheader' | Select-Object -First 1)" -match '^\s*([56]\.|7\.0)') {
    $cu = 'cu126'                                       # [Phase 44] GTX 10 系列（例如 1070 Ti = 6.1）：cu130 版只有 7.5 以上的核心；torch 2.14 是最後一個有 cu126 的版本
    Write-Host "這張顯示卡比較舊（GTX 10 系列）→ torch 用 CUDA 12.6 版；讀字用 CPU；E5 用 4 位元載入；E6 要約 10.5 GB 顯示記憶體" -ForegroundColor Yellow
}
Write-Host $(if ($nvidia) { "有 NVIDIA 顯示卡 → torch CUDA 版（LiLT、E5、E6 用 GPU）" } else { "沒有 NVIDIA 顯示卡（或指定 cpu）→ torch CPU 版（E5 很慢、E6 不能用）" })
Run $uv @('pip', 'install', '--python', $Py, "torch==2.14.1+$cu", "torchvision==0.29.1+$cu", '--index-url', "https://download.pytorch.org/whl/$cu")
if ($WantE5 -and $nvidia) { Run $uv @('pip', 'install', '--python', $Py, '--no-deps', 'bitsandbytes==0.51.0', 'peft==0.22.0') }      # [Phase 44] E5 確認配對：4 位元 ＋ LoRA

if (-not $NoModels) {
    Step "3/4 模型（Hugging Face 公開模型庫 WadePTCZ/AxiomOCR-*）"
    $hf = Join-Path $Venv 'Scripts\hf.exe'
    $repos = @(, @('AxiomOCR-E4-constraint-solver', 'E4_constraint_solver'))
    if ($WantE5) { $repos += , @('AxiomOCR-E5-decider-h2o-lightning-4b', 'E5_decider_h2o_lightning_4b') }
    if ($WantE6) { $repos += , @('AxiomOCR-E6-dual-reader-ocria1', 'E6_dual_reader_ocria1') }
    foreach ($r in $repos) {
        Write-Host "下載 WadePTCZ/$($r[0])"
        # [Phase 34] kv_phase33/（約 0.9 GB）另外下載（下面的 kv33）
        Run $hf @('download', "WadePTCZ/$($r[0])", '--exclude', 'kv_phase33/*', '--local-dir', (Join-Path $Root "output\$($r[1])"))
    }
    $E4 = Join-Path $Root 'output\E4_constraint_solver'
    $data = Join-Path $Root 'webapp\data'
    Copy-Item (Join-Path $E4 'knowledge\registry.sqlite') $data -Force
    Copy-Item (Join-Path $E4 'kie_ranker.pkl') $data -Force
    Copy-Item (Join-Path $E4 'webapp_data\*') $data -Recurse -Force
    Write-Host "知識層資料（營業登記、排序器、LiLT 店名模型）已複製到 $data"
    if ($WantKv33) {
        Write-Host "下載新的配對系統（kv_phase33，0.9 GB）與底模（約 11 GB）"      # 和 MODEL_CARD.md 的步驟 1、2 相同
        $env:P33 = Join-Path $E4 'kv_phase33'; $m = Join-Path $env:P33 'models'
        Run $hf @('download', 'WadePTCZ/AxiomOCR-E4-constraint-solver', '--include', 'kv_phase33/*', '--local-dir', $E4)
        Run $hf @('download', 'jhu-clsp/mmBERT-base', '--local-dir', "$m\mmBERT-base")
        Run $hf @('download', 'EuroBERT/EuroBERT-2.1B', '--include', 'config.json', '--include', 'model.safetensors', '--include', 'tokenizer*', '--include', 'special_tokens_map.json', '--local-dir', "$m\EuroBERT-2.1B")      # 每個樣式都要自己的 --include，否則 hf 會當成檔名、忽略前面的樣式
        Run $hf @('download', 'Yesianrohn/OpenOCRv2', '--include', 'rec_ctc/*', '--include', 'modeling_openocrv2_rec_ctc.py', '--local-dir', "$m\openocrv2")
        Run $uv @('pip', 'install', '--python', $Py, 'wordfreq==3.1.1')
        Run $Py @('-I', '-X', 'utf8', (Join-Path $Root 'phase33_results\lang33.py'))
    }
} else {
    Write-Host "略過模型下載（nomodels）"
}

Step "4/4 檢查"
$chk = "import sys; sys.path.insert(0, r'$Root\webapp'); import torch; import paddleocr, openvino; from model_paths import paddle_dir, model_dir; " +
       "print('torch', torch.__version__, 'CUDA', torch.cuda.is_available()); print('PaddleOCR det:', paddle_dir('PP-OCRv6_medium_det')); " +
       "print('E5 決策模型:', model_dir('H2O-Lightning-4B')); print('E6 OCRia-1:', model_dir('OCRia-1'))"
if ($WantKv33 -and -not $NoModels) { $chk += "; import kv33; print('新的配對系統:', kv33.missing() or '完整')" }
if ($WantE5 -and -not $NoModels) { $chk += "; print('E5 確認配對:', '可以用' if kv33.judge() else '不能用（要 NVIDIA 顯示卡）→ E5 的清單和 E4 相同')" }
Run $Py @('-X', 'utf8', '-c', $chk)
Write-Host ""
Write-Host "完成。啟動網頁：start.bat（首頁就是上傳辨識）" -ForegroundColor Green
