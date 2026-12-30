# 網頁伺服器的啟動 / 關閉 / 狀態（由專案根目錄 / 部署包 output\ 的 start.bat / stop.bat 呼叫）
# 用法：powershell -NoProfile -ExecutionPolicy Bypass -File server_ctl.ps1 start|stop|status [-NoBrowser] [-Cpu] [-NoVLM]
# 伺服器在背景執行（沒有視窗），輸出寫到 webapp\server.log / server.err.log，PID 記在 webapp\server.pid
# [Phase 14] 有 NVIDIA GPU 且有 GPU 環境（py312gpu）時：PaddleOCR 跑 GPU（每頁約 2–5 秒），
#   OCRia-1（E6）在另一個程序 vlm_worker.py（torch 環境 py312；GPU 版 PaddleOCR 與 torch 的 cuDNN 不能在同一程序）。
#   -Cpu：改用單一程序（PaddleOCR CPU，可用決策模型 E5）；-NoVLM：[Phase 44] 現在一律等勾選 E6 時才載入 OCRia-1（約 3 分鐘），這個選項沒有作用，只為了相容而保留。
# [Phase 17] GPU 模式也能用 E5：決策模型在另一個程序 decider_worker.py（torch 環境 py312，約 8.7 GB），[Phase 44] 勾選 E5 時才載入；
#   16 GB GPU 放不下決策模型 ＋ OCRia-1 → 勾 E6 的文件先跑完 E5、再換 OCRia-1。stop 會一併關掉兩個 worker。
# [Phase 16] GPU 自動判斷：這裡只看「有沒有 NVIDIA 顯示卡」（WMI 或 nvidia-smi）來選環境；真正能不能用由網頁程式判斷
#   （OCR_DEVICE=auto：Paddle 看得到 GPU 才用，否則自動改 CPU、E6 不提供）。環境資料夾：OCR_ENV_DIR（預設 %LOCALAPPDATA%\ocr-experiment）。
param(
    [ValidateSet('start', 'stop', 'status')][string]$Action = 'start',
    [int]$Port = 8000,
    [switch]$NoBrowser,
    [switch]$Cpu,
    [switch]$NoVLM
)

$Web = $PSScriptRoot
$App = Join-Path $Web 'app.py'
$Worker = Join-Path $Web 'vlm_worker.py'
$DecWorker = Join-Path $Web 'decider_worker.py'       # [Phase 17] E5 決策模型的獨立程序（torch 環境 py312）
$EnvDir = $(if ($env:OCR_ENV_DIR) { $env:OCR_ENV_DIR } else { Join-Path $env:LOCALAPPDATA 'ocr-experiment' })
$PyCpu = Join-Path $EnvDir 'py312\Scripts\python.exe'
$PyGpu = Join-Path $EnvDir 'py312gpu\Scripts\python.exe'
# [Phase 32] 環境資料夾沒有時：GPU 版 PaddleOCR 改用部署包 output\runtime\py312gpu；torch worker 改用 setup.bat 建的 webapp\.venv（或 output\runtime\py312）
$Runtime = Join-Path (Split-Path $Web -Parent) 'output\runtime'
if (-not (Test-Path $PyGpu)) { $c = Join-Path $Runtime 'py312gpu\python.exe'; if (Test-Path $c) { $PyGpu = $c } }
if (-not (Test-Path $PyCpu)) {
    foreach ($c in @((Join-Path $Web '.venv\Scripts\python.exe'), (Join-Path $Runtime 'py312\python.exe'))) { if (Test-Path $c) { $PyCpu = $c; break } }
}
$PidFile = Join-Path $Web 'server.pid'
$LogOut = Join-Path $Web 'server.log'
$LogErr = Join-Path $Web 'server.err.log'
$Url = "http://127.0.0.1:$Port"

function Get-Health {
    try {
        $r = Invoke-WebRequest -Uri "$Url/api/health" -UseBasicParsing -TimeoutSec 3
        return ([Text.Encoding]::UTF8.GetString($r.RawContentStream.ToArray()) | ConvertFrom-Json)
    } catch { return $null }
}

function Get-CommandLine([int]$Id) {
    $p = Get-CimInstance Win32_Process -Filter "ProcessId = $Id" -ErrorAction SilentlyContinue
    if ($p) { return [string]$p.CommandLine }
    return ''
}

function Test-OurProcess([int]$Id) {
    # 只認命令列裡有這個 app.py 完整路徑的程序，避免關到別的程式
    return (Get-CommandLine $Id) -match [regex]::Escape($App)
}

function Get-PortOwnerId {
    $c = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c) { return [int]$c.OwningProcess }
    return 0
}

function Find-Python {
    # 與 start_server.bat 相同的順序：OCR_PYTHON → webapp\.venv → miniconda 的 dev 環境（2026-12-09 新電腦）→ 環境資料夾的 py312 → PATH 上的 python
    $cands = @($env:OCR_PYTHON, (Join-Path $Web '.venv\Scripts\python.exe'), 'D:\miniconda3\envs\dev\python.exe',
               (Join-Path $env:USERPROFILE 'miniconda3\envs\dev\python.exe'), $PyCpu)
    foreach ($p in $cands) {
        if ($p -and (Test-Path $p)) { return $p }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

function Test-Gpu {
    # [Phase 16] 有沒有 NVIDIA 顯示卡：nvidia-smi 可能因為權限 / 遠端桌面失敗，所以也看 WMI 的顯示卡清單
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($smi) {
        & $smi.Source -L 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { return $true }
    }
    $v = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object { $_.Name -match 'NVIDIA' }
    return [bool]$v
}

function Show-Status($h) {
    if ($h.device) {
        $dev = $(if ("$($h.device)".StartsWith('gpu')) { "GPU（$($h.gpu)）" } else { 'CPU（沒有可用的 GPU）' })
        Write-Host "  裝置（自動判斷）：$dev"
    }
    Write-Host "  PaddleOCR：$($h.engine)"
    Write-Host "  E4 配對：$($h.pair)"
    Write-Host "  決策模型（E5）：$($h.decider)"
    Write-Host "  OCRia-1（E6）：$($h.vlm)"
}

function Start-Server {
    $h = Get-Health
    if ($h) {
        Write-Host "伺服器已經在執行：$Url/" -ForegroundColor Green
        Show-Status $h
        if (-not $NoBrowser) { Start-Process "$Url/" }
        return 0
    }
    $owner = Get-PortOwnerId
    if ($owner) {
        $name = (Get-Process -Id $owner -ErrorAction SilentlyContinue).ProcessName
        Write-Host "埠 $Port 已被其他程式佔用：$name（PID $owner）。請先關閉它，或執行 stop.bat。" -ForegroundColor Red
        return 1
    }
    $py = Find-Python
    $hasGpu = Test-Gpu
    $env:OCR_DEVICE = 'auto'                           # [Phase 16] 網頁程式自己判斷 GPU 能不能用（不能用就 CPU）
    if ((-not $Cpu) -and (Test-Path $PyGpu) -and $hasGpu) {
        $py = $PyGpu                                   # GPU 版 PaddleOCR（沒有 torch）
        $env:VLM_MODE = 'worker'
        $env:VLM_PYTHON = $PyCpu                       # OCRia-1 / 決策模型 worker 用 torch 環境
        $env:VLM_PRELOAD = '0'                         # [Phase 44] E5、E6 預設不勾 → 兩個模型都等勾選時才載入；顯示卡留給 E4 的配對
        $env:DECIDER_PRELOAD = '0'
        Write-Host "偵測到 NVIDIA 顯示卡 → GPU 環境（PaddleOCR GPU ＋ 決策模型 / OCRia-1 獨立程序，輪流使用 GPU；GPU 不能用時自動改 CPU）"
    } else {
        Remove-Item Env:VLM_MODE -ErrorAction SilentlyContinue
        if ($Cpu) { Write-Host "模式：CPU（-Cpu；單一程序，可用決策模型 E5）" }
        elseif ($hasGpu) { Write-Host "偵測到 NVIDIA 顯示卡，但沒有 GPU 環境（$PyGpu）→ CPU 模式（根目錄的 setup.bat 只裝 CPU 版 PaddleOCR；GPU 版要部署包的 output\runtime\py312gpu）" -ForegroundColor Yellow }
        else { Write-Host "沒有偵測到 NVIDIA 顯示卡 → CPU 模式（OpenVINO 加速，零 VLM 每頁約 10–40 秒；E6 不提供）" }
    }
    if (-not $py) {
        Write-Host "找不到 Python 環境，請看 webapp\README.md 的「環境」一節。" -ForegroundColor Red
        return 1
    }
    Write-Host "Python：$py"
    $env:PYTHONIOENCODING = 'utf-8'      # 輸出導到檔案時用 UTF-8，避免中文字元在 cp950 下出錯
    $env:PYTHONUNBUFFERED = '1'
    $env:PORT = "$Port"
    $env:PADDLE_PDX_MODEL_SOURCE = 'huggingface'
    $p = Start-Process -FilePath $py -ArgumentList "`"$App`"" -WorkingDirectory $Web -WindowStyle Hidden `
        -RedirectStandardOutput $LogOut -RedirectStandardError $LogErr -PassThru
    Set-Content -Path $PidFile -Value $p.Id -Encoding ascii
    Write-Host "啟動中（PID $($p.Id)），載入 PaddleOCR 需要 10–60 秒 " -NoNewline
    $t0 = Get-Date
    while (-not (Get-Health)) {
        if ($p.HasExited) {
            Write-Host ""
            Write-Host "伺服器啟動失敗（結束碼 $($p.ExitCode)）。錯誤紀錄的最後幾行：" -ForegroundColor Red
            Get-Content $LogErr -Tail 25 -Encoding UTF8 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host "  $_" }
            Remove-Item $PidFile -ErrorAction SilentlyContinue
            return 1
        }
        if (((Get-Date) - $t0).TotalSeconds -gt 300) {
            Write-Host ""
            Write-Host "等了 5 分鐘仍沒有回應，請看 $LogErr" -ForegroundColor Red
            return 1
        }
        Write-Host "." -NoNewline
        Start-Sleep -Seconds 2
    }
    Write-Host ""
    Write-Host "伺服器已啟動：$Url/ （上傳辨識）" -ForegroundColor Green
    # [Phase 16] 等 PaddleOCR 載入完（最多 2 分鐘），印出自動判斷的裝置
    $h = Get-Health; $t1 = Get-Date
    # [Phase 17] 載入 PaddleOCR 時 health 偶爾超過 3 秒沒回應 → 沒拿到也繼續等（原本拿不到就直接印出空白狀態）
    while ((-not $h -or -not $h.device) -and ((Get-Date) - $t1).TotalSeconds -lt 120 -and -not $p.HasExited) {
        Start-Sleep -Seconds 2; $h = Get-Health
    }
    Show-Status $h
    Write-Host "  模型在背景載入，網頁右上角的燈號變綠就可以上傳。"
    Write-Host "  伺服器在背景執行；要關閉請執行 stop.bat。紀錄：webapp\server.log、webapp\server.err.log"
    if (-not $NoBrowser) { Start-Process "$Url/" }
    return 0
}

function Stop-Server {
    $ids = @()
    if (Test-Path $PidFile) {
        $id = [int](Get-Content $PidFile -TotalCount 1)
        if ($id -and (Test-OurProcess $id)) { $ids += $id }
    }
    $pat = [regex]::Escape($App)
    $ids += @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue |
              Where-Object { $_.CommandLine -match $pat } | ForEach-Object { [int]$_.ProcessId })
    # [Phase 14] OCRia-1 worker（另一個程序，命令列含 webapp\vlm_worker.py）
    $wpat = [regex]::Escape($Worker)
    $wids = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue |
              Where-Object { $_.CommandLine -match $wpat } | ForEach-Object { [int]$_.ProcessId })
    foreach ($i in $wids) { & taskkill.exe /PID $i /T /F 2>$null | Out-Null }
    if ($wids.Count -gt 0) { Write-Host "OCRia-1 worker 已關閉（PID $($wids -join ', ')）。" }
    # [Phase 17] 決策模型 worker（命令列含 webapp\decider_worker.py）
    $dpat = [regex]::Escape($DecWorker)
    $dids = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue |
              Where-Object { $_.CommandLine -match $dpat } | ForEach-Object { [int]$_.ProcessId })
    foreach ($i in $dids) { & taskkill.exe /PID $i /T /F 2>$null | Out-Null }
    if ($dids.Count -gt 0) { Write-Host "決策模型 worker 已關閉（PID $($dids -join ', ')）。" }
    # [Phase 32] key → value 連結器（NEW / D4）的 worker（命令列含 webapp\kv_neural_worker.py；只有網頁程序沒有 torch 時才會有）
    $kpat = [regex]::Escape((Join-Path $Web 'kv_neural_worker.py'))
    $kids = @(Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue |
              Where-Object { $_.CommandLine -match $kpat } | ForEach-Object { [int]$_.ProcessId })
    foreach ($i in $kids) { & taskkill.exe /PID $i /T /F 2>$null | Out-Null }
    if ($kids.Count -gt 0) { Write-Host "key → value 連結器 worker 已關閉（PID $($kids -join ', ')）。" }
    $owner = Get-PortOwnerId
    if ($owner -and -not (Test-OurProcess $owner)) {
        $name = (Get-Process -Id $owner -ErrorAction SilentlyContinue).ProcessName
        Write-Host "埠 $Port 上的是其他程式（$name，PID $owner），不會關掉它。"
    }
    $ids = @($ids | Sort-Object -Unique)
    if ($ids.Count -eq 0) {
        Write-Host "伺服器沒有在執行。"
        Remove-Item $PidFile -ErrorAction SilentlyContinue
        return 0
    }
    foreach ($i in $ids) { & taskkill.exe /PID $i /T /F 2>$null | Out-Null }   # /T：連同子程序（venv 的 python.exe 會再啟動一個）
    for ($k = 0; $k -lt 20; $k++) {
        $o = Get-PortOwnerId
        if (-not $o -or -not (Test-OurProcess $o)) { break }
        Start-Sleep -Milliseconds 500
    }
    Remove-Item $PidFile -ErrorAction SilentlyContinue
    $o = Get-PortOwnerId
    if ($o -and (Test-OurProcess $o)) {
        Write-Host "關閉失敗：PID $o 仍在佔用埠 $Port。" -ForegroundColor Red
        return 1
    }
    Write-Host "伺服器已關閉（PID $($ids -join ', ')），GPU / 記憶體已釋放。" -ForegroundColor Green
    return 0
}

switch ($Action) {
    'start' { exit (Start-Server) }
    'stop' { exit (Stop-Server) }
    'status' {
        $h = Get-Health
        if ($h) { Write-Host "伺服器執行中：$Url/" -ForegroundColor Green; Show-Status $h; exit 0 }
        Write-Host "伺服器沒有在執行。"; exit 1
    }
}
