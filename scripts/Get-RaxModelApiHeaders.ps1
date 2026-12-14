param(
    [ValidateRange(1024,65535)][int]$Port=18083,
    [switch]$EnvironmentKey
)
$ErrorActionPreference='Stop'
if($EnvironmentKey){$key=$env:ROOTS_RESIDENT_API_KEY}
else{$key=& (Join-Path $PSScriptRoot 'Get-RaxModelApiKey.ps1') -Port $Port}
if([string]::IsNullOrWhiteSpace($key)){throw 'No RAX API credential configured.'}
return @{ Authorization = "Bearer $key" }
