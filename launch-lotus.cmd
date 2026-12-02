@echo off
setlocal
cd /d "%~dp0"
dotnet build src\Wds.Roots.Lotus -c Release
if errorlevel 1 exit /b %ERRORLEVEL%
start "" "%CD%\src\Wds.Roots.Lotus\bin\Release\net9.0-windows\Wds.Roots.Lotus.exe" %*
