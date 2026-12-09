@echo off
rem One-time environment setup for this deployment folder (Python 3.12 via uv, pinned packages, GPU auto-detect).
rem Options: -Cpu  -Gpu  -EnvDir D:\ocr-envs  -SkipVerify  -Recreate   (details: the deployment guide .md and setup\setup.ps1)
rem (this file is kept ASCII-only: cmd mis-parses multibyte UTF-8 lines in .bat files)
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\setup.ps1" %*
if errorlevel 1 (
    echo.
    echo Setup failed. See the messages above.
    pause
    exit /b 1
)
pause
