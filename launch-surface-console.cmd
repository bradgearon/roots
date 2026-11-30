@echo off
setlocal
pushd "%~dp0"
if not defined ROOTS_TREE_LIBRARY set "ROOTS_TREE_LIBRARY=%~dp0build\desktop-tree\Release\roots_tree.dll"
set "ROOTS_SURFACE_AGENT=%~dp0build\desktop-surface\Release\roots-surface.exe"
set "EXPERIENCE=%~dp0src\Wds.Roots.Experience\bin\Release\net9.0\Wds.Roots.Experience.dll"
if not exist "%EXPERIENCE%" set "EXPERIENCE=%~dp0src\Wds.Roots.Experience\bin\x64\Release\net9.0\Wds.Roots.Experience.dll"
if not exist "%ROOTS_SURFACE_AGENT%" (
    echo Missing native Surface agent: "%ROOTS_SURFACE_AGENT%"
    goto missing
)
if not exist "%ROOTS_TREE_LIBRARY%" (
    echo Missing native Tree library: "%ROOTS_TREE_LIBRARY%"
    goto missing
)
if not exist "%EXPERIENCE%" (
    echo Missing managed Experience DLL in bin\x64\Release\net9.0 or bin\Release\net9.0.
    goto missing
)
rem Query commands never install anything. Explicit --no-ocr also skips provisioning.
if /i "%~1"=="--status" goto run
if /i "%~1"=="--pause" goto run
if /i "%~1"=="--resume" goto run
if /i "%~1"=="--backup" goto run
if /i "%~1"=="--search" goto run
rem Foreground diagnostics still require the resident Forge host.
call "%~dp0launch-desktop.cmd" --ensure
if errorlevel 1 goto missing
rem Live replacement defaults to bilingual Japanese/English for game UI.
rem An explicit OCR source profile or environment setting takes precedence.
set "ROOTS_LIVE_OCR="
rem Scan only the launcher options; SHIFT does not change %*.
:scanocr
if "%~1"=="" goto provisionocr
if /i "%~1"=="--no-ocr" goto run
if /i "%~1"=="--translate" set "ROOTS_LIVE_OCR=1"
if /i "%~1"=="--ocr-lang" (
    if /i "%~2"=="ja" set "ROOTS_OCR_LANG=jpn+eng"
    if /i "%~2"=="en" set "ROOTS_OCR_LANG=eng"
    shift /1
)
shift /1
goto scanocr
:provisionocr
if defined ROOTS_LIVE_OCR if not defined ROOTS_OCR_LANG set "ROOTS_OCR_LANG=jpn+eng"
if defined ROOTS_OCR_LANG echo Roots OCR: source profile %ROOTS_OCR_LANG%
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Ensure-DesktopOcr.ps1"
if errorlevel 1 echo Roots OCR provisioning unavailable. Continuing with installed OCR or UI Automation.
:run
dotnet "%EXPERIENCE%" %*
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
:missing
echo Run build-surface.cmd first.
popd
exit /b 1
