@echo off
setlocal
rem Prefer the packaged SDK; preserve the old development build when no package exists.
if exist "%~dp0dist\roots-windows-x64-cuda\bin\roots.exe" (
    "%~dp0dist\roots-windows-x64-cuda\bin\roots.exe" %*
    exit /b
)
if exist "%~dp0dist\roots-windows-x64\bin\roots.exe" (
    "%~dp0dist\roots-windows-x64\bin\roots.exe" %*
    exit /b
)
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
