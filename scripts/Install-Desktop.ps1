[CmdletBinding()]
param([switch]$LocalOnly,[switch]$NoLaunch)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    & dotnet build src/Wds.Roots.Host -c Release
    if($LASTEXITCODE -ne 0){throw 'Roots host build failed.'}
    & cmd.exe /d /c build-desktop-tree.cmd
    if($LASTEXITCODE -ne 0){throw 'Desktop Tree build failed.'}
    & (Join-Path $PSScriptRoot 'Install-LanguageDetectorModel.ps1')
    $desktop=Join-Path $env:LOCALAPPDATA 'Roots\Desktop'
    New-Item -ItemType Directory -Force -Path $desktop | Out-Null
    $localFlag=Join-Path $desktop 'local-only.flag'
    if($LocalOnly){ New-Item -ItemType File -Force -Path $localFlag | Out-Null }
    elseif(Test-Path $localFlag){ Remove-Item -LiteralPath $localFlag }
    if(-not $LocalOnly){
        foreach($port in @(8223,8233)){
            & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Ensure-LanFirewall.ps1') -Port $port
            if($LASTEXITCODE -ne 0){Write-Warning "LAN firewall setup not completed for $port."}
        }
        & dotnet build src/Wds.Roots.BleDiscovery -c Release
        if($LASTEXITCODE -ne 0){Write-Warning 'Optional BLE reader unavailable.'}
    }
    if(Test-Path (Join-Path $env:LOCALAPPDATA 'Roots\models\voice-reading-v1\model_fp16.onnx')){
        & powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Ensure-VoiceReadingRuntime.ps1')
        if($LASTEXITCODE -ne 0){Write-Warning 'Optional neural voice reading runtime unavailable.'}
    }
    & dotnet build src/Wds.Roots.Launcher -c Release
    if($LASTEXITCODE -ne 0){throw 'Roots desktop launcher build failed.'}
    $exe=Join-Path $root 'src\Wds.Roots.Launcher\bin\Release\net9.0-windows\Roots.exe'
    if(-not (Test-Path -LiteralPath $exe -PathType Leaf)){throw 'Roots.exe missing after build.'}
    $programs=[Environment]::GetFolderPath('Programs')
    $shell=New-Object -ComObject WScript.Shell
    foreach($entry in @(@{Name='Roots';Args=''},@{Name='Roots Surface';Args='--surface'},@{Name='Roots Speech';Args='--speech'})){
        $link=$shell.CreateShortcut((Join-Path $programs ($entry.Name+'.lnk')))
        $link.TargetPath=$exe; $link.Arguments=$entry.Args; $link.WorkingDirectory=$root; $link.IconLocation="$exe,0"; $link.Save()
    }
    # First installation opts into sign-in startup; reinstall does not undo a
    # user's toggle. Update a previously enabled path if the checkout moved.
    $run='HKCU:\Software\Microsoft\Windows\CurrentVersion\Run'
    if(-not (Test-Path $run)){New-Item -Path $run | Out-Null}
    $marker=Join-Path $desktop 'installed.flag'
    $existing=Get-ItemProperty -Path $run -Name 'Wds.Roots' -ErrorAction SilentlyContinue
    if(-not (Test-Path $marker) -or $null -ne $existing){
        New-ItemProperty -Path $run -Name 'Wds.Roots' -Value ('"'+$exe+'" --tray') -PropertyType String -Force | Out-Null
    }
    New-Item -ItemType File -Force -Path $marker | Out-Null
    Write-Host 'Roots installed in the current checkout. Start Menu: Roots, Roots Surface, Roots Speech.'
    Write-Host 'Surface and speech are optional: build-surface.cmd and build-speech.cmd prepare those modules.'
    if(-not $NoLaunch){Start-Process -FilePath $exe -WorkingDirectory $root}
} finally {Pop-Location}
