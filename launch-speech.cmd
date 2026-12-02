@echo off
setlocal
pushd "%~dp0"
if not defined ROOTS_TREE_LIBRARY set "ROOTS_TREE_LIBRARY=%~dp0build\desktop-tree\Release\roots_tree.dll"
set "SPEECH=%~dp0src\Wds.Roots.Speech\bin\Release\net9.0-windows\Wds.Roots.Speech.dll"
if not exist "%SPEECH%" set "SPEECH=%~dp0src\Wds.Roots.Speech\bin\x64\Release\net9.0-windows\Wds.Roots.Speech.dll"
if not exist "%SPEECH%" (
  echo Run build-speech.cmd first.
  popd
  exit /b 1
)
set "ROOTS_NEURAL_DISCOVERY="
rem Interpretation automatically enables voice discovery unless explicitly disabled.
for %%A in (%*) do if /i "%%~A"=="--interpret" set "ROOTS_NEURAL_DISCOVERY=1"
for %%A in (%*) do if /i "%%~A"=="--remember-fictional-voices" set "ROOTS_NEURAL_DISCOVERY=1"
for %%A in (%*) do if /i "%%~A"=="--raw" set "ROOTS_NEURAL_DISCOVERY="
for %%A in (%*) do if /i "%%~A"=="--no-discover-voices" set "ROOTS_NEURAL_DISCOVERY="
if "%ROOTS_VOICE_FORGE_ENABLED%"=="0" set "ROOTS_NEURAL_DISCOVERY="
if defined ROOTS_NEURAL_DISCOVERY (
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Ensure-VoiceReadingModel.ps1"
  if errorlevel 1 echo Optional voice neural reading model unavailable. Continuing speech normally.
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\Ensure-VoiceReadingRuntime.ps1"
  if errorlevel 1 echo Optional voice neural reading runtime unavailable. Continuing speech normally.
)
dotnet "%SPEECH%" %*
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
