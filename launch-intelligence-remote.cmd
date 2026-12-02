@echo off
rem The regular Roots host now owns the shared LAN/Iroh Axon route.
call "%~dp0launch-intelligence.cmd" %*
exit /b %ERRORLEVEL%
