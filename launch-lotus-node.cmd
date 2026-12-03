@echo off
setlocal
cd /d "%~dp0"
set "SLOT=%~1"
if "%SLOT%"=="" set "SLOT=2"
echo %SLOT%| findstr /r /x "[2-9]" >nul || (
    echo Usage: launch-lotus-node.cmd 2-9 [--ui]
    exit /b 2
)
set "ROOTS_LOTUS_INSTANCE=%SLOT%"
if /i "%~2"=="--ui" goto ui
set /a MESHPORT=8233+(SLOT-1)*100
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Ensure-LanFirewall.ps1 -Port %MESHPORT%
if errorlevel 1 echo Mesh firewall setup incomplete; allow the node port on private networks if needed.
if not exist build\desktop-tree\Release\roots_tree.dll (
    call build-desktop-tree.cmd
    if errorlevel 1 exit /b 1
)
rem Reuse the current build when another node is running. Windows may lock
rem assemblies; after a git pull rebuild with the existing hosts stopped.
if not exist src\Wds.Roots.Host\bin\Release\net9.0\Wds.Roots.Host.dll (
    dotnet build src\Wds.Roots.Host -c Release
    if errorlevel 1 exit /b 1
)
if not exist src\Wds.Roots.Lotus\bin\Release\net9.0-windows\Wds.Roots.Lotus.exe (
    dotnet build src\Wds.Roots.Lotus -c Release
    if errorlevel 1 exit /b 1
)
start "Roots Lotus node %SLOT%" dotnet "%CD%\src\Wds.Roots.Host\bin\Release\net9.0\Wds.Roots.Host.dll" --lotus-node %SLOT%
goto open
:ui
if not exist src\Wds.Roots.Lotus\bin\Release\net9.0-windows\Wds.Roots.Lotus.exe (
    dotnet build src\Wds.Roots.Lotus -c Release
    if errorlevel 1 exit /b 1
)
:open
start "" "%CD%\src\Wds.Roots.Lotus\bin\Release\net9.0-windows\Wds.Roots.Lotus.exe"
exit /b 0
