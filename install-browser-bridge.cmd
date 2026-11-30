@echo off
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Install-BrowserBridge.ps1 %*
exit /b %ERRORLEVEL%
