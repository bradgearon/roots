@echo off
setlocal
if /i "%~1"=="--status" goto query
if /i "%~1"=="--search" goto query
if /i "%~1"=="--backup" goto query
if /i "%~1"=="--pause" (
    call "%~dp0launch-desktop.cmd" --experience-off
    exit /b %errorlevel%
)
if /i "%~1"=="--resume" (
    call "%~dp0launch-desktop.cmd" --experience-on
    exit /b %errorlevel%
)
if /i "%~1"=="--capture" if "%~2"=="" (
    call "%~dp0launch-desktop.cmd" --experience-on
    exit /b %errorlevel%
)
call "%~dp0launch-desktop.cmd" --surface %*
exit /b %errorlevel%
:query
call "%~dp0launch-surface-console.cmd" %*
exit /b %errorlevel%
