# Compatibility entry point. There is only one paired compute identity.
$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot '..\get-key.cmd')
exit $LASTEXITCODE
