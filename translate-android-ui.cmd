@echo off
setlocal
cd /d "%~dp0"
python scripts\translate-android-ui.py %*
exit /b %errorlevel%
