[CmdletBinding()]
param([string]$ExtensionId)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$extensionPath = (Resolve-Path (Join-Path $root 'chrome-extension\roots-translate')).Path
$ids = @()
if ($ExtensionId) { $ids += $ExtensionId }
else {
    foreach ($browser in @("$env:LOCALAPPDATA\Google\Chrome\User Data", "$env:LOCALAPPDATA\Microsoft\Edge\User Data")) {
        if (!(Test-Path $browser)) { continue }
        foreach ($profile in Get-ChildItem -LiteralPath $browser -Directory) {
            foreach ($file in @('Preferences','Secure Preferences')) {
                $prefs = Join-Path $profile.FullName $file
                if (!(Test-Path $prefs)) { continue }
                try {
                    $settings = (Get-Content -LiteralPath $prefs -Raw | ConvertFrom-Json).extensions.settings
                    foreach ($entry in $settings.PSObject.Properties) {
                        $path = [string]$entry.Value.path
                        if ($path -eq $extensionPath -and $entry.Name -cmatch '^[a-p]{32}
                            $ids += $entry.Name
                        }
                    }
                } catch { }
            }
        }
    }
}
$ids = @($ids | Sort-Object -Unique)
if (!$ids.Count) {
    Write-Host 'Load the unpacked Roots extension at chrome://extensions (Developer mode), then copy its ID.'
    $ids = @(Read-Host 'Roots extension ID')
}
foreach ($id in $ids) { if ($id -cnotmatch '^[a-p]{32}$') { throw 'Invalid Chrome extension ID.' } }
$target = Join-Path $env:LOCALAPPDATA 'Roots\BrowserBridge'
New-Item -ItemType Directory -Path $target -Force | Out-Null
dotnet publish (Join-Path $root 'src\Wds.Roots.BrowserBridge\Wds.Roots.BrowserBridge.csproj') -c Release -o $target --self-contained false
if ($LASTEXITCODE -ne 0) { throw 'Browser bridge build failed.' }
$exe = Join-Path $target 'Wds.Roots.BrowserBridge.exe'
if (!(Test-Path $exe)) { throw 'Browser bridge executable not found.' }
$manifest = Join-Path $target 'native-host.json'
$manifestJson = @{
    name = 'io.roots.browser_bridge'
    description = 'Roots authenticated LAN browser bridge'
    path = $exe
    type = 'stdio'
    allowed_origins = @($ids | ForEach-Object { "chrome-extension://$_/" })
} | ConvertTo-Json -Depth 5
[IO.File]::WriteAllText($manifest, $manifestJson, [Text.UTF8Encoding]::new($false))
foreach ($key in @('HKCU:\Software\Google\Chrome\NativeMessagingHosts\io.roots.browser_bridge','HKCU:\Software\Microsoft\Edge\NativeMessagingHosts\io.roots.browser_bridge')) {
    New-Item -Path $key -Force | Out-Null
    Set-Item -Path $key -Value $manifest
}
Write-Host 'Roots browser bridge installed. Reload the extension. The saved desktop key is retained.'
) {
                            $ids += $entry.Name
                        }
                    }
                } catch { }
            }
        }
    }
}
$ids = @($ids | Sort-Object -Unique)
if (!$ids.Count) {
    Write-Host 'Load the unpacked Roots extension at chrome://extensions (Developer mode), then copy its ID.'
    $ids = @(Read-Host 'Roots extension ID')
}
foreach ($id in $ids) { if ($id -cnotmatch '^[a-p]{32}$') { throw 'Invalid Chrome extension ID.' } }
$target = Join-Path $env:LOCALAPPDATA 'Roots\BrowserBridge'
New-Item -ItemType Directory -Path $target -Force | Out-Null
dotnet publish (Join-Path $root 'src\Wds.Roots.BrowserBridge\Wds.Roots.BrowserBridge.csproj') -c Release -o $target --self-contained false
if ($LASTEXITCODE -ne 0) { throw 'Browser bridge build failed.' }
$exe = Join-Path $target 'Wds.Roots.BrowserBridge.exe'
if (!(Test-Path $exe)) { throw 'Browser bridge executable not found.' }
$manifest = Join-Path $target 'native-host.json'
@{
    name = 'io.roots.browser_bridge'
    description = 'Roots authenticated LAN browser bridge'
    path = $exe
    type = 'stdio'
    allowed_origins = @($ids | ForEach-Object { "chrome-extension://$_/" })
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $manifest -Encoding UTF8
foreach ($key in @('HKCU:\Software\Google\Chrome\NativeMessagingHosts\io.roots.browser_bridge','HKCU:\Software\Microsoft\Edge\NativeMessagingHosts\io.roots.browser_bridge')) {
    New-Item -Path $key -Force | Out-Null
    Set-Item -Path $key -Value $manifest
}
Write-Host 'Roots browser bridge installed. Reload the extension. The saved desktop key is retained.'
