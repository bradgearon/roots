# Export the same desktop credential with bounded, untrusted route hints.
# The ordinary get-key.cmd format remains compatible with Android.
[CmdletBinding()]
param()
$ErrorActionPreference='Stop'
$root=Join-Path $env:LOCALAPPDATA 'Roots'
$token=(Get-Content -LiteralPath (Join-Path $root 'translation-token.txt') -Raw).Trim().ToLowerInvariant()
$pin=(Get-Content -LiteralPath (Join-Path $root 'compute-tls-sha256.txt') -Raw).Trim().ToLowerInvariant()
if($token -notmatch '^[0-9a-f]{64}$' -or $pin -notmatch '^[0-9a-f]{64}$'){
    throw 'Invalid Roots connection key. Start launch.cmd first.'
}
# Prefer interfaces with a default route and exclude inactive adapters.
# Do not export public addresses, credentials for other devices, or a
# guessed network range. The browser verifies the selected host anew.
$routes=@(
    Get-NetIPConfiguration | Where-Object {$_.NetAdapter.Status -eq 'Up'} |
    Sort-Object @{Expression={if($_.IPv4DefaultGateway){0}else{1}}} |
    ForEach-Object {$_.IPv4Address} |
    ForEach-Object {$_.IPAddress} |
    Where-Object {
        $_ -match '^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)'
    } | Select-Object -Unique -First 4
)
$key=$token+':'+$pin
if($routes.Count -gt 0){$key+='@'+($routes -join ',')}
Set-Clipboard -Value $key
Write-Host $key
Write-Host 'Roots Surface connection key copied. Paste into the extension and save. Keep private.'
if($routes.Count -eq 0){Write-Warning 'No active private IPv4 route found; the extension will use key-derived name discovery.'}
