@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem 優先用本資料夾的 .venv；其次是 %LOCALAPPDATA%\ocr-experiment\py312（2026-11-28 重建的環境，不在 Temp 底下，
rem 不會被系統清理暫存檔時刪掉）；都沒有的話用 PATH 上的 python
set PY=python
if exist "%LOCALAPPDATA%\ocr-experiment\py312\Scripts\python.exe" set PY=%LOCALAPPDATA%\ocr-experiment\py312\Scripts\python.exe
rem 2026-12-09 new PC: miniconda dev env
if exist "D:\miniconda3\envs\dev\python.exe" set PY=D:\miniconda3\envs\dev\python.exe
if exist ".venv\Scripts\python.exe" set PY=.venv\Scripts\python.exe
echo 使用 %PY%
echo 啟動後開啟 http://127.0.0.1:8000/   （上傳辨識：http://127.0.0.1:8000/demo）
start "" http://127.0.0.1:8000/demo
"%PY%" app.py
pause
