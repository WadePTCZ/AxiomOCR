# 用 PowerPoint COM 把指定頁匯出成 PNG（QA 用）。用法：powershell -File export_slides.ps1 <pptx> <out_dir> <頁碼,頁碼,a-b,...> [寬 px]
param([string]$Pptx, [string]$Out, [string]$Pages, [int]$Width = 1333)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $Out | Out-Null
$list = @()
foreach ($part in $Pages.Split(',')) {
    if ($part -match '^(\d+)-(\d+)$') { $list += [int]$Matches[1]..[int]$Matches[2] } else { $list += [int]$part }
}
# 使用者自己的 PowerPoint 已經開著時，COM 會接到同一個程序：只關自己開的簡報，不能 Quit（會關掉使用者正在用的 PowerPoint）
$wasRunning = [bool](Get-Process POWERPNT -ErrorAction SilentlyContinue)
$app = New-Object -ComObject PowerPoint.Application
try {
    $pres = $app.Presentations.Open($Pptx, $true, $false, $false)
    $n = $pres.Slides.Count
    foreach ($i in $list) {
        if ($i -ge 1 -and $i -le $n) {
            $pres.Slides.Item($i).Export((Join-Path $Out ("s{0:D3}.png" -f $i)), 'PNG', $Width, [int]($Width * 7.5 / 13.333))
        }
    }
    "exported $($list.Count) of $n slides"
    $pres.Close()
} finally {
    if (-not $wasRunning) { $app.Quit() }
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null
}
