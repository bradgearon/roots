@echo off
setlocal
cd /d "%~dp0"
rem Keep the same pinned PLaMo installation. Reserve context per batch slot.
if not defined ROOTS_PLAMO_PARALLEL set "ROOTS_PLAMO_PARALLEL=4"
if not defined ROOTS_PLAMO_CONTEXT_PER_SLOT set "ROOTS_PLAMO_CONTEXT_PER_SLOT=8192"
call launch-host.cmd %*
exit /b %errorlevel%
