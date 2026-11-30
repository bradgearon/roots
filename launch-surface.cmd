@echo off
setlocal
if /i "%~1"=="--status" goto query
if /i "%~1"=="--search" goto query
if /i "%~1"=="--backup" goto query
if /i "%~1"=="--pause" goto pause
if /i "%~1"=="--resume" goto resume
if /i "%~1"=="--capture" if "%~2"=="" goto resume
rem Preserve advanced diagnostic and explicit observation-only console modes.
for %%A in (%*) do (
    if /i "%%~A"=="--debug" goto query
    if /i "%%~A"=="--overlay-debug" goto query
    if /i "%%~A"=="--diagnostics" goto query
    if /i "%%~A"=="--exclude" goto query
    if /i "%%~A"=="--no-ocr" goto query
    if /i "%%~A"=="--ocr" goto query
)
call "%~dp0launch-desktop.cmd" --surface %*
exit /b %errorlevel%
:pause
call "%~dp0launch-desktop.cmd" --experience-off
exit /b %errorlevel%
:resume
call "%~dp0launch-desktop.cmd" --experience-on
exit /b %errorlevel%
:query
call "%~dp0launch-surface-console.cmd" %*
exit /b %errorlevel%
