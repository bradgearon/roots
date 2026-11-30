@echo off
setlocal
if "%~1"=="" goto desktop
if /i "%~1"=="--voice-forge" if "%~2"=="" goto desktop
rem Explicit developer host profiles remain foreground.
call "%~dp0launch-host.cmd" %*
exit /b %errorlevel%
:desktop
if not exist "%~dp0src\Wds.Roots.Launcher\bin\Release\net9.0-windows\Roots.exe" (
    call "%~dp0install-desktop.cmd" -NoLaunch
    if errorlevel 1 exit /b 1
)
call "%~dp0launch-desktop.cmd"
exit /b %errorlevel%
