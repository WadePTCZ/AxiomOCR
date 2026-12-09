@echo off
rem ======================================================================
rem  Let other PCs on the same LAN connect to the OCR web page.
rem  Adds a Windows Firewall rule for TCP port 8000 (private and domain networks only).
rem  Needs administrator rights: right-click -> "Run as administrator".
rem  usage:  allow_lan.bat [port]        remove:  allow_lan.bat remove [port]
rem ======================================================================
setlocal EnableExtensions
set "PORT=8000"
set "ACTION=add"
if /i "%~1"=="remove" (
    set "ACTION=remove"
    if not "%~2"=="" set "PORT=%~2"
) else (
    if not "%~1"=="" set "PORT=%~1"
)
net session >nul 2>&1
if errorlevel 1 (
    echo This needs administrator rights.
    echo Right-click allow_lan.bat and choose "Run as administrator".
    goto end
)
netsh advfirewall firewall delete rule name="OCR web %PORT%" >nul 2>&1
if "%ACTION%"=="remove" (
    echo Firewall rule "OCR web %PORT%" removed.
    goto end
)
netsh advfirewall firewall add rule name="OCR web %PORT%" dir=in action=allow protocol=TCP localport=%PORT% profile=private,domain
if errorlevel 1 (
    echo [ERROR] netsh failed.
    goto end
)
echo OK: other PCs can now connect to TCP port %PORT% (private / domain networks).
echo If they still cannot connect, set this PC's network to "Private" in Windows Settings.
:end
echo.
pause
endlocal
