@echo off
rem One desktop pairing key for the shared compute Axon.
call "%~dp0get-key.cmd" %*
exit /b %ERRORLEVEL%
