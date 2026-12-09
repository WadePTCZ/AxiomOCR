@echo off
rem ======================================================================
rem  OCR web server - stop  (pure cmd)
rem  usage:  stop.bat [port N]
rem  Asks the server to shut down (frees the memory / GPU used by the models).
rem  If it does not answer, ends it with taskkill (webapp\server.pid).
rem ======================================================================
setlocal EnableExtensions
chcp 65001 >nul
set "ROOT=%~dp0"
set "PORT=8000"
if /i "%~1"=="port" set "PORT=%~2"
set "PY=%ROOT%runtime\py312\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\ocr-experiment\py312\Scripts\python.exe"
if exist "%PY%" (
    "%PY%" -I "%ROOT%webapp\ctl.py" stop --port %PORT%
    goto done
)
rem no Python at all: end the server by its PID file
if exist "%ROOT%webapp\server.pid" (
    set /p SPID=<"%ROOT%webapp\server.pid"
    call taskkill /PID %%SPID%% /T /F
    del "%ROOT%webapp\server.pid"
) else (
    echo The server is not running.
)
:done
timeout /t 3 >nul 2>&1
endlocal
