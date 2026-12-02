@echo off
setlocal
pushd "%~dp0"
where msbuild >nul 2>&1 || (echo Use an x64 Visual Studio Developer Command Prompt with the Windows WDK installed.& popd & exit /b 1)
where cl >nul 2>&1 || (echo Use an x64 Visual Studio Developer Command Prompt.& popd & exit /b 1)
set "OUT=%CD%\build\windows-bluetooth-telephone"
if not exist "%OUT%" mkdir "%OUT%"
msbuild native\windows-bluetooth-telephone\driver\RootsBluetooth.vcxproj /m /p:Configuration=Release /p:Platform=x64 /nologo
if errorlevel 1 goto fail
cl /nologo /EHsc /std:c++20 /W4 /DUNICODE /D_UNICODE /Fo"%OUT%\probe.obj" /Fe"%OUT%\roots-bt-probe.exe" native\windows-bluetooth-telephone\probe.cpp /link Bthprops.lib Setupapi.lib Advapi32.lib
if errorlevel 1 goto fail
echo Built experimental qualification module. Driver is unsigned; no installation performed.
popd
exit /b 0
:fail
popd
exit /b 1
