@echo off
rem Stop the OCR web server started by start.bat (frees the GPU memory held by the models)
rem (this file is kept ASCII-only: cmd mis-parses multibyte UTF-8 lines in .bat files)
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0webapp\server_ctl.ps1" stop %*
timeout /t 5 >nul
