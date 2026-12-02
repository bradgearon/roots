@echo off
setlocal
set "EXE=%~dp0build\windows-bluetooth-telephone\roots-bt-telephone.exe"
if not exist "%EXE%" (
    echo Run build-bluetooth-telephone.cmd from a WDK-enabled x64 developer shell first.
    exit /b 1
)
"%EXE%" %*
exit /b %errorlevel%
