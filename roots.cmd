@echo off
setlocal
set "ROOTS_PROGRESS_EXE=%~dp0build\rct\Release\roots-progress.exe"
if exist "%ROOTS_PROGRESS_EXE%" (
    "%ROOTS_PROGRESS_EXE%" "%~dp0scripts\roots-model.py" %*
) else (
    python "%~dp0scripts\roots-model.py" %*
)
exit /b %errorlevel%
