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
dotnet "%SPEECH%" %*
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
