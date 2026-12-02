@echo off
setlocal
cd /d "%~dp0"
rem Load the private Qwen provider only. The regular Roots host owns all Axon ingress.
dotnet run --project src\Wds.Roots.Host -c Release -p:RunWorkingDirectory="%CD%" -- --intelligence --local-only %*
exit /b %ERRORLEVEL%
