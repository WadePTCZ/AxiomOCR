@echo off
rem Start the OCR web server in the background, then open http://127.0.0.1:8000/
rem Use stop.bat to shut it down. The real work is in webapp\server_ctl.ps1
rem (this file is kept ASCII-only: cmd mis-parses multibyte UTF-8 lines in .bat files)
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0webapp\server_ctl.ps1" start %*
if errorlevel 1 (
    pause
    exit /b 1
)
rem System32 path: a Git/MSYS "timeout" on PATH takes different arguments
"%SystemRoot%\System32\timeout.exe" /t 8 >nul 2>&1
exit /b 0
