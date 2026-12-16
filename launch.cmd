@echo off
setlocal
cd /d "%~dp0"
if /i "%~1"=="--lotus" goto lotus
set "ROOTS_LAN=--lan"
for %%A in (%*) do if "%%~A"=="--local-only" set "ROOTS_LAN="
if defined ROOTS_LAN (
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Ensure-LanFirewall.ps1
    if errorlevel 1 echo Roots LAN firewall setup was not completed. Continuing launch.
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Ensure-LanFirewall.ps1 -Port 8233
    if errorlevel 1 echo Roots Mesh firewall setup was not completed. Continuing launch.
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Ensure-LanFirewall.ps1 -Port 8235
    if errorlevel 1 echo Roots Encounter Lotus TLS firewall setup was not completed. Continuing launch.
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Ensure-LanFirewall.ps1 -Port 8235 -Protocol UDP
    if errorlevel 1 echo Roots Encounter Lotus discovery firewall setup was not completed. Continuing launch.
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Ensure-LanFirewall.ps1 -Port 8225
    if errorlevel 1 echo Roots browser discovery firewall setup was not completed. Continuing launch.
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Ensure-LanFirewall.ps1 -Port 8226 -Protocol UDP
    if errorlevel 1 echo Roots browser TLS firewall setup was not completed. Continuing launch.
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Ensure-LanFirewall.ps1 -Port 5353 -Protocol UDP
    if errorlevel 1 echo Roots mDNS firewall setup was not completed. Continuing launch.
)
rem Optional Windows WinRT BLE route reader. Local IP discovery works without it.
if defined ROOTS_LAN (
    if not "%ROOTS_PUBLIC_AXONS_DISABLED%"=="1" (
        dotnet build src\Wds.Roots.BleDiscovery -c Release
        if errorlevel 1 echo BLE route reader build unavailable. Continuing with local IP discovery.
    )
)
call build-desktop-tree.cmd
if errorlevel 1 (
    set "ROOTS_TREE_DISABLED=1"
    echo Roots Tree build failed. Continuing translation-only host.
)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Install-LanguageDetectorModel.ps1
if errorlevel 1 exit /b %ERRORLEVEL%
dotnet build src\Wds.Roots.Host -c Release
if errorlevel 1 exit /b %ERRORLEVEL%
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Build-DesktopExpression.ps1
if errorlevel 1 echo Optional Roots Expression provider unavailable. Continuing host.
rem Voice Forge is available automatically; prepare its cached native runtime.
set "ROOTS_PREPARE_VOICE_RUNTIME=1"
if "%ROOTS_VOICE_FORGE_ENABLED%"=="0" set "ROOTS_PREPARE_VOICE_RUNTIME="
for %%A in (%*) do if /i "%%~A"=="--no-voice-forge" set "ROOTS_PREPARE_VOICE_RUNTIME="
if defined ROOTS_PREPARE_VOICE_RUNTIME if exist "%LOCALAPPDATA%\Roots\models\voice-reading-v1\model_fp16.onnx" (
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\Ensure-VoiceReadingRuntime.ps1
    if errorlevel 1 echo Optional voice neural reading runtime unavailable. Continuing Roots normally.
)
rem Default to a resident, windowless tray; keep foreground diagnostics and batch tools.
for %%A in (%*) do if /i "%%~A"=="--foreground" goto foreground
dotnet build src\Wds.Roots.Lotus -c Release
if errorlevel 1 exit /b %ERRORLEVEL%
start "" "%CD%\src\Wds.Roots.Lotus\bin\Release\net9.0-windows\Wds.Roots.Lotus.exe" --tray %ROOTS_LAN% %*
exit /b %ERRORLEVEL%

:foreground
dotnet "%CD%\src\Wds.Roots.Host\bin\Release\net9.0\Wds.Roots.Host.dll" %ROOTS_LAN% %*
exit /b %ERRORLEVEL%

:lotus
call "%~dp0launch-lotus.cmd" %*
exit /b %ERRORLEVEL%
