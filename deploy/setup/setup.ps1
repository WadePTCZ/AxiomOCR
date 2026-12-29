# 新電腦的一次性環境建置（部署包 output\ 的 setup.bat 會呼叫這個檔案）。詳細說明：output\部署說明.md
# 建立兩個 Python 3.12 環境（uv 管理，版本全部鎖定、--no-deps 安裝，與開發機相同）：
#   py312    ：PaddleOCR（CPU 版）＋ torch ＋ transformers … → CPU 模式的網頁；GPU 模式時是 OCRia-1 worker 的環境
#              有 NVIDIA 顯示卡：torch 2.14.1 CUDA 13.0 版 ＋ OCRia-1 加速套件（flash-linear-attention、triton-windows）；沒有：torch CPU 版
#              [Phase 44] GTX 10 系列（compute capability < 7.5，例如 1070 Ti）：torch 用 CUDA 12.6 版，不建 py312gpu（GPU 版 PaddleOCR 只有 7.5 以上的核心）
#   py312gpu ：PaddleOCR GPU 版（paddlepaddle-gpu 3.3.1，CUDA 12.9），沒有 torch（與 torch 的 cuDNN DLL 衝突）→ GPU 模式的網頁
# 用法：setup.bat [-Cpu] [-Gpu] [-EnvDir D:\ocr-envs] [-SkipVerify] [-Recreate]
#   -Cpu：不管有沒有 GPU 都只建 CPU 環境；-Gpu：沒偵測到 GPU 也建 GPU 環境（例如外接顯示卡還沒接上）
#   -EnvDir：環境放哪裡（預設 %LOCALAPPDATA%\ocr-experiment；改了的話啟動前要設環境變數 OCR_ENV_DIR 為同一個資料夾）
#   -Recreate：刪掉已存在的環境重建（預設：已存在就只補裝套件）
param([switch]$Cpu, [switch]$Gpu, [string]$EnvDir, [switch]$SkipVerify, [switch]$Recreate)
$ErrorActionPreference = 'Stop'
$Setup = $PSScriptRoot
$Root = Split-Path $Setup -Parent
if (-not $EnvDir) { $EnvDir = $(if ($env:OCR_ENV_DIR) { $env:OCR_ENV_DIR } else { Join-Path $env:LOCALAPPDATA 'ocr-experiment' }) }
New-Item -ItemType Directory -Force $EnvDir | Out-Null
$PADDLE_GPU_INDEX = 'https://www.paddlepaddle.org.cn/packages/stable/cu129/'
$CU = 'cu130'
$TORCH_CPU_INDEX = 'https://download.pytorch.org/whl/cpu'
$TORCH_VER = '2.14.1'; $TV_VER = '0.29.1'

function Step($t) { Write-Host ""; Write-Host "== $t" -ForegroundColor Cyan }
function Run($exe, [string[]]$a) {
    & $exe @a
    if ($LASTEXITCODE -ne 0) { throw "失敗（代碼 $LASTEXITCODE）：$exe $($a -join ' ')" }
}

# ------------------------------------------------------------------ 1. uv（Python 與套件管理工具）
Step "1/5 uv"
$uv = $null
foreach ($c in @((Join-Path $Setup 'bin\uv.exe'), (Join-Path $EnvDir 'uv\uv.exe'))) { if (Test-Path $c) { $uv = $c; break } }
if (-not $uv) { $g = Get-Command uv -ErrorAction SilentlyContinue; if ($g) { $uv = $g.Source } }
if (-not $uv) {
    Write-Host "部署包裡沒有 uv.exe → 用官方安裝程式下載到 $EnvDir\uv（不改 PATH）"
    $env:UV_INSTALL_DIR = Join-Path $EnvDir 'uv'; $env:UV_NO_MODIFY_PATH = '1'
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
    $uv = Join-Path $EnvDir 'uv\uv.exe'
}
Write-Host "uv：$uv（$(& $uv --version)）"

# ------------------------------------------------------------------ 2. 有沒有 NVIDIA 顯示卡
Step "2/5 偵測 GPU"
$hw = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
Write-Host "顯示卡：$($hw -join '、')"
$nvidia = [bool]($hw | Where-Object { $_ -match 'NVIDIA' })
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) {
    $out = & $smi.Source 2>$null
    if ($LASTEXITCODE -eq 0) {
        $nvidia = $true
        $drv = ($out | Select-String 'Driver Version:\s*([\d.]+)').Matches.Groups[1].Value
        $cuda = ($out | Select-String 'CUDA Version:\s*([\d.]+)').Matches.Groups[1].Value
        Write-Host "NVIDIA 驅動 $drv（支援 CUDA $cuda）"
        if ("$(& $smi.Source '--query-gpu=compute_cap' '--format=csv,noheader' | Select-Object -First 1)" -match '^\s*([56]\.|7\.0)') { $CU = 'cu126' }
        if ($CU -eq 'cu130' -and $cuda -and [version]$cuda -lt [version]'13.0') {
            Write-Host "注意：torch 2.14.1 cu130 需要支援 CUDA 13.0 的驅動（約 580 版以後）；請先更新 NVIDIA 驅動" -ForegroundColor Yellow
        }
    }
}
$useGpu = ($nvidia -or $Gpu) -and -not $Cpu
if ($CU -eq 'cu126') { Write-Host "這張顯示卡比較舊（GTX 10 系列）→ torch 用 CUDA 12.6 版；讀字用 CPU（GPU 版 PaddleOCR 不支援）" -ForegroundColor Yellow }
Write-Host $(if ($useGpu) { "→ 建立 CPU ＋ GPU 兩個環境" } else { "→ 只建立 CPU 環境（之後要 GPU：接上顯示卡後重新執行 setup.bat）" })

# ------------------------------------------------------------------ 3. Python 3.12
Step "3/5 Python 3.12"
Run $uv @('python', 'install', '3.12')

function New-Env($name) {
    $d = Join-Path $EnvDir $name
    if ((Test-Path $d) -and $Recreate) { Remove-Item -Recurse -Force $d }
    if (-not (Test-Path (Join-Path $d 'Scripts\python.exe'))) { Run $uv @('venv', $d, '--python', '3.12') }
    return (Join-Path $d 'Scripts\python.exe')
}

# ------------------------------------------------------------------ 4. 套件（版本鎖定；--no-deps：paddlex 要求 opencv 4.10，實際用 5.1，不能讓解析器改版本）
Step "4/5 安裝套件（第一次約 3–6 GB 下載；uv 有快取，重裝很快）"
$py = New-Env 'py312'
Run $uv @('pip', 'install', '--python', $py, '--no-deps', '-r', (Join-Path $Setup 'requirements-base.txt'))
$whl = Get-ChildItem (Join-Path $Setup 'wheels') -Filter "torch-$TORCH_VER+$CU-*.whl" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($useGpu) {
    $torchSpec = $(if ($whl) { $whl.FullName } else { "torch==$TORCH_VER+$CU" })      # 部署包附的 wheel（1.9 GB）可以省下最大的下載
    Run $uv @('pip', 'install', '--python', $py, '--no-deps', $torchSpec, "torchvision==$TV_VER+$CU",
              '--index-url', "https://download.pytorch.org/whl/$CU", '--extra-index-url', 'https://pypi.org/simple', '--index-strategy', 'unsafe-best-match')
    Run $uv @('pip', 'install', '--python', $py, '--no-deps', '-r', (Join-Path $Setup 'requirements-vlm.txt'))
    if ($CU -eq 'cu130') {
        $pyg = New-Env 'py312gpu'
        Run $uv @('pip', 'install', '--python', $pyg, '--no-deps', '-r', (Join-Path $Setup 'requirements-paddle-gpu.txt'),
                  '--index-url', $PADDLE_GPU_INDEX, '--extra-index-url', 'https://pypi.org/simple', '--index-strategy', 'unsafe-best-match')
    }
} else {
    Run $uv @('pip', 'install', '--python', $py, '--no-deps', "torch==$TORCH_VER+cpu", "torchvision==$TV_VER+cpu",
              '--index-url', $TORCH_CPU_INDEX, '--extra-index-url', 'https://pypi.org/simple', '--index-strategy', 'unsafe-best-match')
}

# ------------------------------------------------------------------ 5. 驗證
Step "5/5 驗證"
if ($SkipVerify) { Write-Host "略過（-SkipVerify）" }
else {
    $verify = Join-Path $Setup 'verify_env.py'
    Run $py @('-X', 'utf8', $verify, '--env', 'py312')
    if ($useGpu -and $CU -eq 'cu130') { Run (Join-Path $EnvDir 'py312gpu\Scripts\python.exe') @('-X', 'utf8', $verify, '--env', 'py312gpu') }
}
Write-Host ""
Write-Host "完成。環境在 $EnvDir" -ForegroundColor Green
if ($EnvDir -ne (Join-Path $env:LOCALAPPDATA 'ocr-experiment')) {
    Write-Host "環境不在預設位置：啟動前先設定 OCR_ENV_DIR=$EnvDir（例：setx OCR_ENV_DIR `"$EnvDir`"，重開命令列視窗）" -ForegroundColor Yellow
}
Write-Host "下一步：雙擊 $Root\start.bat（會自動判斷 GPU）"
