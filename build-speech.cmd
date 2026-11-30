@echo off
setlocal
pushd "%~dp0"
if /i "%~1"=="--speaker" set "ROOTS_SPEAKER_BUILD=1"
if /i "%~1"=="--raw-only" set "ROOTS_INWORLD_SKIP_BUILD=1"
if not exist "%~dp0build\desktop-surface\CMakeCache.txt" (
  echo Run build-surface.cmd first to configure the native Windows project.
  goto fail
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Build-DesktopSpeech.ps1"
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
:fail
popd
exit /b 1
