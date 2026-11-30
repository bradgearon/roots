@echo off
setlocal
set "ROOTS_EXE=%~dp0src\Wds.Roots.Launcher\bin\Release\net9.0-windows\Roots.exe"
if not exist "%ROOTS_EXE%" (
    if /i "%~1"=="--quit" exit /b 0
    call "%~dp0install-desktop.cmd" -NoLaunch
    if errorlevel 1 exit /b 1
)
start "" /wait "%ROOTS_EXE%" %*
exit /b %errorlevel%
