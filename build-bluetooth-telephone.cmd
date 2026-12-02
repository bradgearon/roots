@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Build-BluetoothTelephone.ps1" -Build %*
exit /b %errorlevel%
