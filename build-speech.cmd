@echo off
setlocal
pushd "%~dp0"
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
