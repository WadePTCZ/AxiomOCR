@echo off
rem ======================================================================
rem  Speed / memory measurement on this PC  (pure cmd, Phase 21)
rem  usage:  measure.bat [image folder or files ...] [--cpus N]
rem    (no argument)  uses the sample documents in webapp\samples
rem    --cpus N       use only the first N logical processors (weaker PC)
rem  Runs E1-E4 + knowledge layer (no VLM) twice per document, in a new
rem  process per setting: A = LiLT seller model, B = gradient boosting only.
rem  Writes webapp\measure_report.txt and webapp\measure_report.json
rem  (send these two files back). Close the web server first (stop.bat)
rem  so that the memory numbers are not mixed with it.
rem ======================================================================
setlocal EnableExtensions
chcp 65001 >nul
set "ROOT=%~dp0"
set "WEB=%ROOT%webapp"
set "PY=%ROOT%runtime\py312\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\ocr-experiment\py312\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] Python not found: the folder runtime\py312 is missing.
    goto fail
)
rem same settings as start.bat in CPU mode (PaddleOCR with OpenVINO)
set "OCR_DEVICE=cpu"
set "DECIDER_MODE=worker"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "PADDLE_PDX_MODEL_SOURCE=huggingface"
pushd "%WEB%"
"%PY%" -I "%WEB%\measure.py" %*
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" goto fail
echo.
echo Done: %WEB%\measure_report.txt
timeout /t 120
endlocal
exit /b 0

:fail
echo.
pause
endlocal
exit /b 1
