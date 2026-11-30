@echo off
setlocal
set "ROOTS_EXE=%~dp0src\Wds.Roots.Launcher\bin\Release\net9.0-windows\Roots.exe"
if not exist "%ROOTS_EXE%" (
    echo Run install-desktop.cmd first to build and register Roots.
    exit /b 1
)
start "" /wait "%ROOTS_EXE%" %*
exit /b %errorlevel%
