@echo off
rem OCR web server - show status, device, model state and LAN address  (pure cmd)
setlocal EnableExtensions
chcp 65001 >nul
set "ROOT=%~dp0"
set "PORT=8000"
if /i "%~1"=="port" set "PORT=%~2"
set "PY=%ROOT%runtime\py312\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\ocr-experiment\py312\Scripts\python.exe"
"%PY%" -I "%ROOT%webapp\ctl.py" status --port %PORT%
echo.
pause
endlocal
