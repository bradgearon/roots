@echo off
setlocal
if /i "%~1"=="--help" goto console
if /i "%~1"=="--self-test" goto console
rem Preserve explicit private console tracing/recording and advanced profiles.
for %%A in (%*) do (
    if /i "%%~A"=="--trace-speech" goto console
    if /i "%%~A"=="--record" goto console
    if /i "%%~A"=="--pid" goto console
    if /i "%%~A"=="--raw" goto console
    if /i "%%~A"=="--remember-fictional-voices" goto console
    if /i "%%~A"=="--asr" goto console
    if /i "%%~A"=="--tts" goto console
    if /i "%%~A"=="--voice-reference" goto console
    if /i "%%~A"=="--reference-text" goto console
)
call "%~dp0launch-desktop.cmd" --speech %*
exit /b %errorlevel%
:console
call "%~dp0launch-speech-console.cmd" %*
exit /b %errorlevel%
