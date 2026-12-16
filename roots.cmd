@echo off
setlocal
rem Canonical Roots shortcut: always launch the current native CLI.
if exist "%~dp0build\rax-live\Release\roots.exe" (
    "%~dp0build\rax-live\Release\roots.exe" %*
    exit /b
)
if exist "%~dp0build\rax-live\roots.exe" (
    "%~dp0build\rax-live\roots.exe" %*
    exit /b
)
echo roots.exe missing. Build: cmake --build build/rax-live --config Release --target roots roots-rax-host --parallel 1>&2
exit /b 1
