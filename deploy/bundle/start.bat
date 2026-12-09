@echo off
rem ======================================================================
rem  OCR web server - start  (pure cmd)
rem  usage:  start.bat [local] [cpu] [npu] [igpu] [nobrowser] [port N]
rem    (default)  other PCs on the same LAN can connect (http://<this-PC-IP>:8000/demo)
rem    local      only this PC can connect
rem    cpu        PaddleOCR on the CPU (OpenVINO) even if there is an NVIDIA GPU
rem    npu        text recognition on the Intel NPU (OpenVINO; implies cpu)
rem    igpu       OCR on the Intel integrated GPU (OpenVINO; implies cpu)
rem    nobrowser  do not open the browser
rem  Uses the bundled Python in runtime\ (nothing to install). Messages in Chinese
rem  are printed by webapp\ctl.py (this file is ASCII-only on purpose).
rem ======================================================================
setlocal EnableExtensions
chcp 65001 >nul
set "ROOT=%~dp0"
set "WEB=%ROOT%webapp"
set "PORT=8000"
set "HOST=0.0.0.0"
set "FORCECPU=0"
set "BROWSER=--browser"

:args
if "%~1"=="" goto args_done
if /i "%~1"=="local" set "HOST=127.0.0.1"
if /i "%~1"=="cpu" set "FORCECPU=1"
if /i "%~1"=="npu" (
    set "OCR_ACCEL=npu"
    set "FORCECPU=1"
)
if /i "%~1"=="igpu" (
    set "OCR_ACCEL=igpu"
    set "FORCECPU=1"
)
if /i "%~1"=="nobrowser" set "BROWSER="
if /i "%~1"=="port" (
    set "PORT=%~2"
    shift
)
shift
goto args
:args_done

rem ---- Python: bundled runtime\ first, then the environments made by setup.bat
set "PYCPU=%ROOT%runtime\py312\python.exe"
set "PYGPU=%ROOT%runtime\py312gpu\python.exe"
if not exist "%PYCPU%" set "PYCPU=%LOCALAPPDATA%\ocr-experiment\py312\Scripts\python.exe"
if not exist "%PYGPU%" set "PYGPU=%LOCALAPPDATA%\ocr-experiment\py312gpu\Scripts\python.exe"
if not exist "%PYCPU%" (
    echo [ERROR] Python not found: the folder runtime\py312 is missing.
    echo         Copy the whole output folder again, or run setup.bat.
    goto fail
)

rem ---- already running?
"%PYCPU%" -I "%WEB%\ctl.py" running --port %PORT% >nul 2>&1
if not errorlevel 1 (
    "%PYCPU%" -I "%WEB%\ctl.py" status --port %PORT%
    if defined BROWSER start "" "http://127.0.0.1:%PORT%/demo"
    goto ok
)
netstat -ano | find "LISTENING" | find ":%PORT% " >nul
if not errorlevel 1 (
    echo [ERROR] Port %PORT% is used by another program. Close it, or use: start.bat port 8080
    goto fail
)

rem ---- NVIDIA GPU?  nvidia-smi, or the display adapter list in the registry
set "HASGPU=0"
if "%FORCECPU%"=="1" goto gpu_done
nvidia-smi -L >nul 2>&1
if not errorlevel 1 set "HASGPU=1"
if "%HASGPU%"=="1" goto gpu_done
reg query "HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}" /s /v DriverDesc 2>nul | find /i "NVIDIA" >nul
if not errorlevel 1 set "HASGPU=1"
:gpu_done

set "PY=%PYCPU%"
rem the E5 / E6 worker processes use the bundled Python too (never an older one left in %LOCALAPPDATA%)
set "VLM_PYTHON=%PYCPU%"
rem E5 decider always in its own process: on the CPU it ran 2x slower inside the web server process
rem (next to PaddleOCR / OpenVINO), and closing the process is the only sure way to give its memory back
set "DECIDER_MODE=worker"
set "OCR_DEVICE=auto"
if "%FORCECPU%"=="1" set "OCR_DEVICE=cpu"
if "%HASGPU%"=="1" if exist "%PYGPU%" (
    set "PY=%PYGPU%"
    set "VLM_MODE=worker"
)
if "%PY%"=="%PYGPU%" (
    echo NVIDIA GPU found: PaddleOCR on the GPU; E5 / E6 models in separate processes.
) else if defined OCR_ACCEL (
    echo CPU mode; OCR accelerator: %OCR_ACCEL%
) else (
    echo CPU mode with OpenVINO acceleration.
)

rem ---- start the server in the background (pythonw = no window); it writes webapp\server.log
for %%I in ("%PY%") do set "PYW=%%~dpIpythonw.exe"
if not exist "%PYW%" set "PYW=%PY%"
set "SERVER_LOG=%WEB%\server.log"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "PADDLE_PDX_MODEL_SOURCE=huggingface"
pushd "%WEB%"
start "" /B "%PYW%" "%WEB%\app.py"
popd
"%PYCPU%" -I "%WEB%\ctl.py" wait --port %PORT% %BROWSER%
if errorlevel 1 goto fail

:ok
rem keep the window open so the LAN address can be read (any key closes it; returns at once when stdin is not a console)
timeout /t 120
endlocal
exit /b 0

:fail
echo.
pause
endlocal
exit /b 1
