# [Phase 22] 原始碼資料夾（GitHub 的 AxiomOCR）的一次性環境建置：專案根目錄的 setup.bat 會呼叫這個檔案。
# （部署包 output\ 有自己的 setup.bat ＋ setup\setup.ps1，那是給可攜的 runtime 用的）
# 1) uv（沒有就下載到 %LOCALAPPDATA%\ocr-experiment\uv，不改 PATH）→ Python 3.12 → webapp\.venv（start.bat 會優先用它）
# 2) requirements.txt（PaddleOCR CPU 版、OpenVINO、transformers…）＋ torch（有 NVIDIA 顯示卡：CUDA 13.0 版；沒有或給 cpu：CPU 版）
# 3) Hugging Face 公開模型庫：E4（PaddleOCR det / rec ＋ RepSVTR ＋ 知識層 ＋ 排序器 ＋ LiLT）一定下載；e5 / e6 另外加
#    → output\E*_…\（webapp\model_paths.py 會找到）；registry.sqlite、kie_ranker.pkl、webapp_data\* 複製到 webapp\data\
# 4) 檢查：匯入 paddleocr / openvino / torch，印出模型位置
# 用法：setup.bat [cpu] [e5] [e6] [nomodels]
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$Opt)
$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent
$o = @($Opt | Where-Object { $_ } | ForEach-Object { $_.ToLower().TrimStart('-') })
$Cpu = $o -contains 'cpu'; $WantE5 = $o -contains 'e5'; $WantE6 = $o -contains 'e6'; $NoModels = $o -contains 'nomodels'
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
$idx = $(if ($nvidia) { 'https://download.pytorch.org/whl/cu130' } else { 'https://download.pytorch.org/whl/cpu' })
Write-Host $(if ($nvidia) { "有 NVIDIA 顯示卡 → torch CUDA 版（LiLT、E5、E6 用 GPU）" } else { "沒有 NVIDIA 顯示卡（或指定 cpu）→ torch CPU 版（E5 很慢、E6 不能用）" })
Run $uv @('pip', 'install', '--python', $Py, 'torch==2.14.1', 'torchvision==0.29.1', '--index-url', $idx)

if (-not $NoModels) {
    Step "3/4 模型（Hugging Face 公開模型庫 WadePTCZ/AxiomOCR-*）"
    $hf = Join-Path $Venv 'Scripts\hf.exe'
    $repos = @(, @('AxiomOCR-E4-constraint-solver', 'E4_constraint_solver'))
    if ($WantE5) { $repos += , @('AxiomOCR-E5-decider-h2o-lightning-4b', 'E5_decider_h2o_lightning_4b') }
    if ($WantE6) { $repos += , @('AxiomOCR-E6-dual-reader-ocria1', 'E6_dual_reader_ocria1') }
    foreach ($r in $repos) {
        Write-Host "下載 WadePTCZ/$($r[0])"
        # [Phase 34] kv_phase33/（約 0.9 GB）網頁預設不用，先不下載；要用的人看那裡的 MODEL_CARD.md
        Run $hf @('download', "WadePTCZ/$($r[0])", '--exclude', 'kv_phase33/*', '--local-dir', (Join-Path $Root "output\$($r[1])"))
    }
    $E4 = Join-Path $Root 'output\E4_constraint_solver'
    $data = Join-Path $Root 'webapp\data'
    Copy-Item (Join-Path $E4 'knowledge\registry.sqlite') $data -Force
    Copy-Item (Join-Path $E4 'kie_ranker.pkl') $data -Force
    Copy-Item (Join-Path $E4 'webapp_data\*') $data -Recurse -Force
    Write-Host "知識層資料（營業登記、排序器、LiLT 店名模型）已複製到 $data"
} else {
    Write-Host "略過模型下載（nomodels）"
}

Step "4/4 檢查"
$chk = "import sys; sys.path.insert(0, r'$Root\webapp'); import torch; import paddleocr, openvino; from model_paths import paddle_dir, model_dir; " +
       "print('torch', torch.__version__, 'CUDA', torch.cuda.is_available()); print('PaddleOCR det:', paddle_dir('PP-OCRv6_medium_det')); " +
       "print('E5 決策模型:', model_dir('H2O-Lightning-4B')); print('E6 OCRia-1:', model_dir('OCRia-1'))"
Run $Py @('-X', 'utf8', '-c', $chk)
Write-Host ""
Write-Host "完成。啟動網頁：start.bat（首頁就是上傳辨識）" -ForegroundColor Green
