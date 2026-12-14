@echo off
setlocal
if exist "%~dp0build\rct\Release\roots.exe" (
    "%~dp0build\rct\Release\roots.exe" %*
    exit /b
)
if /i "%~1"=="runtime" goto runtime
set "ROOTS_PROGRESS_EXE=%~dp0build\rct\Release\roots-progress.exe"
if exist "%ROOTS_PROGRESS_EXE%" (
    "%ROOTS_PROGRESS_EXE%" "%~dp0scripts\roots-model.py" %*
) else (
    python "%~dp0scripts\roots-model.py" %*
)
exit /b %errorlevel%

:runtime
set "ROOTS_RUNTIME_EXE=%~dp0build\roots-runtime\Release\roots-runtime-cli.exe"
if not exist "%ROOTS_RUNTIME_EXE%" set "ROOTS_RUNTIME_EXE=%~dp0build\roots-runtime\roots-runtime-cli.exe"
if not exist "%ROOTS_RUNTIME_EXE%" (
    echo roots runtime: build roots-runtime-cli first. 1>&2
    echo cmake -S native/roots-runtime -B build/roots-runtime -A x64 1>&2
    echo cmake --build build/roots-runtime --config Release --target roots-runtime-cli 1>&2
    exit /b 1
)
"%ROOTS_RUNTIME_EXE%" %*
exit /b %errorlevel%
