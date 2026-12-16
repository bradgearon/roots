@echo off
setlocal
rem All commands enter the native C++ Roots executable. No Python fallback.
if /i "%~1"=="run" goto live
if exist "%~dp0build\rct\Release\roots.exe" goto rct
:live
if exist "%~dp0build\rax-live\Release\roots.exe" (
    "%~dp0build\rax-live\Release\roots.exe" %*
    exit /b
)
if exist "%~dp0build\rax-live\roots.exe" (
    "%~dp0build\rax-live\roots.exe" %*
    exit /b
)
:rct
if exist "%~dp0build\rct\Release\roots.exe" (
    "%~dp0build\rct\Release\roots.exe" %*
    exit /b
)
if exist "%~dp0build\rct\roots.exe" (
    "%~dp0build\rct\roots.exe" %*
    exit /b
)
echo roots.exe missing. Build: cmake --build build/rax-live --config Release --target roots --parallel 1>&2
exit /b 1
