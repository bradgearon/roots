@echo off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Build-PoeticQuest.ps1" %*
exit /b %errorlevel%
