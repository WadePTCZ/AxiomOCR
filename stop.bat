@echo off
rem Stop the OCR web server started by start.bat (frees the GPU memory held by the models)
rem (this file is kept ASCII-only: cmd mis-parses multibyte UTF-8 lines in .bat files)
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0webapp\server_ctl.ps1" stop %*
rem System32 path: a Git/MSYS "timeout" on PATH takes different arguments
"%SystemRoot%\System32\timeout.exe" /t 5 >nul 2>&1
exit /b 0
