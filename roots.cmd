@echo off
setlocal
python "%~dp0scripts\roots-model.py" %*
exit /b %errorlevel%
