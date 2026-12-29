@echo off
rem One-time setup for a source checkout of AxiomOCR (this folder = the GitHub repo):
rem   1) Python 3.12 in webapp\.venv (installed with uv; packages from requirements.txt)
rem   2) torch (CUDA build when an NVIDIA GPU is found, otherwise the CPU build; GTX 10 series: CUDA 12.6 build)
rem   3) model weights from Hugging Face (public repos WadePTCZ/AxiomOCR-*): E4 always; add e5 / e6 for those;
rem      kv33 = the new key-value pairing models (about 12 GB more; included in e5)
rem usage:   setup.bat [cpu] [kv33] [e5] [e6] [nomodels]
rem then:    start.bat
rem The deployment bundle (output\) has its own setup.bat; this one is for the source folder.
rem (this file is kept ASCII-only: cmd mis-parses multibyte UTF-8 lines in .bat files)
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0deploy\setup_source.ps1" %*
if errorlevel 1 (
    echo.
    echo Setup failed. See the messages above.
    pause
    exit /b 1
)
pause
