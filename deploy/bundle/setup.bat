@echo off
rem ======================================================================
rem  OCR web server - check (or rebuild) the Python environments  (pure cmd)
rem  The bundle already has ready-to-run Python in runtime\  -> nothing to install,
rem  start.bat works right away. This script only CHECKS runtime\ (imports, GPU,
rem  OpenVINO, models, and one OCR test page).
rem  If runtime\ is missing (or "rebuild" is given) it builds the environments in
rem  %LOCALAPPDATA%\ocr-experiment with the bundled uv  (needs internet, 3-6 GB).
rem  usage:  setup.bat [cpu] [rebuild]
rem ======================================================================
setlocal EnableExtensions
chcp 65001 >nul
set "ROOT=%~dp0"
set "SETUP=%ROOT%setup"
set "FORCECPU=0"
set "REBUILD=0"
:args
if "%~1"=="" goto args_done
if /i "%~1"=="cpu" set "FORCECPU=1"
if /i "%~1"=="rebuild" set "REBUILD=1"
shift
goto args
:args_done

set "HASGPU=0"
if "%FORCECPU%"=="1" goto gpu_done
nvidia-smi -L >nul 2>&1
if not errorlevel 1 set "HASGPU=1"
:gpu_done

if "%REBUILD%"=="1" goto build
if not exist "%ROOT%runtime\py312\python.exe" goto build

rem ---------------------------------------------------------------- check runtime\
echo Bundled Python found (runtime\). Checking it ...
"%ROOT%runtime\py312\python.exe" -I -X utf8 "%SETUP%\verify_env.py" --env py312 --ocr
if errorlevel 1 goto err
if "%HASGPU%"=="0" goto done
if not exist "%ROOT%runtime\py312gpu\python.exe" goto done
"%ROOT%runtime\py312gpu\python.exe" -I -X utf8 "%SETUP%\verify_env.py" --env py312gpu
if errorlevel 1 goto err
goto done

rem ---------------------------------------------------------------- rebuild with uv
:build
set "ENVS=%LOCALAPPDATA%\ocr-experiment"
if defined OCR_ENV_DIR set "ENVS=%OCR_ENV_DIR%"
set "UV=%SETUP%\bin\uv.exe"
if not exist "%UV%" (
    echo [ERROR] setup\bin\uv.exe is missing.
    goto err
)
set "PYCPU=%ENVS%\py312\Scripts\python.exe"
set "PYGPU=%ENVS%\py312gpu\Scripts\python.exe"
set "IDX=--extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match"
echo [1/4] Python 3.12
"%UV%" python install 3.12
if errorlevel 1 goto err
echo [2/4] environment py312  (PaddleOCR CPU, torch, transformers, OpenVINO)  in %ENVS%
if not exist "%PYCPU%" "%UV%" venv "%ENVS%\py312" --python 3.12
"%UV%" pip install --python "%PYCPU%" --no-deps -r "%SETUP%\requirements-base.txt"
if errorlevel 1 goto err
if "%HASGPU%"=="1" goto torch_cuda
"%UV%" pip install --python "%PYCPU%" --no-deps torch==2.14.1+cpu torchvision==0.29.1+cpu --index-url https://download.pytorch.org/whl/cpu %IDX%
if errorlevel 1 goto err
goto envgpu
:torch_cuda
set "TORCHSPEC=torch==2.14.1+cu130"
for %%w in ("%SETUP%\wheels\torch-2.14.1+cu130-*.whl") do set "TORCHSPEC=%%~fw"
"%UV%" pip install --python "%PYCPU%" --no-deps "%TORCHSPEC%" torchvision==0.29.1+cu130 --index-url https://download.pytorch.org/whl/cu130 %IDX%
if errorlevel 1 goto err
"%UV%" pip install --python "%PYCPU%" --no-deps -r "%SETUP%\requirements-vlm.txt"
if errorlevel 1 goto err
:envgpu
echo [3/4] environment py312gpu  (PaddleOCR GPU; only with an NVIDIA GPU)
if "%HASGPU%"=="0" goto verify_built
if not exist "%PYGPU%" "%UV%" venv "%ENVS%\py312gpu" --python 3.12
"%UV%" pip install --python "%PYGPU%" --no-deps -r "%SETUP%\requirements-paddle-gpu.txt" --index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/ %IDX%
if errorlevel 1 goto err
:verify_built
echo [4/4] check
"%PYCPU%" -I -X utf8 "%SETUP%\verify_env.py" --env py312 --ocr
if errorlevel 1 goto err
if "%HASGPU%"=="1" "%PYGPU%" -I -X utf8 "%SETUP%\verify_env.py" --env py312gpu
goto done

:err
echo.
echo [ERROR] Something failed - see the messages above.
echo.
pause
endlocal
exit /b 1

:done
echo.
echo Done. Start the web page with start.bat
echo.
pause
endlocal
exit /b 0
