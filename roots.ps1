# PowerShell entry point: forward the original argument array to the native CLI.
# Deliberately avoid cmd.exe and batch-file expansion of the command line.
$native = Join-Path $PSScriptRoot 'build/rax-live/Release/roots.exe'
if (-not (Test-Path -LiteralPath $native -PathType Leaf)) {
    $native = Join-Path $PSScriptRoot 'build/rax-live/roots.exe'
}
if (-not (Test-Path -LiteralPath $native -PathType Leaf)) {
    [Console]::Error.WriteLine('roots.exe missing. Build: cmake --build build/rax-live --config Release --target roots roots-rax-host --parallel')
    exit 1
}
& $native @args
exit $LASTEXITCODE
