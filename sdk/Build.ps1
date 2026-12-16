[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$LlamaSource,
    [string]$Architectures = '86;120',
    [int]$Parallel = 4,
    [switch]$SkipTests
)
$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$LlamaSource = (Resolve-Path -LiteralPath $LlamaSource).Path
$Build = Join-Path $Repo 'build\roots-sdk'
$Dist = Join-Path $Repo 'dist\roots-windows-x64'
$Stage = "$Dist.staging-$PID"
$Backup = "$Dist.backup-$PID"
function Invoke-Checked([string]$Command, [string[]]$Arguments) {
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Command failed ($LASTEXITCODE)" }
}
if (Test-Path -LiteralPath $Stage) { throw "Staging directory already exists: $Stage" }
Invoke-Checked cmake @('-S', $PSScriptRoot, '-B', $Build, '-G', 'Visual Studio 17 2022', '-A', 'x64',
    "-DROOTS_LLAMA_SOURCE=$LlamaSource", "-DCMAKE_CUDA_ARCHITECTURES=$Architectures", '-DBUILD_TESTING=ON')
Invoke-Checked cmake @('--build', $Build, '--config', 'Release', '--target', 'roots-sdk', '--parallel', "$Parallel")
if (-not $SkipTests) {
    Invoke-Checked cmake @('--build', $Build, '--config', 'Release', '--target', 'roots-sdk-checks', '--parallel', "$Parallel")
    Invoke-Checked ctest @('--test-dir', $Build, '-C', 'Release', '--output-on-failure', '--no-tests=error',
        '-R', '^(roots-native-run-cli|roots-runtime-.*|roots-mixed-contract|roots-intent-contract|roots-tiering-contract|rax-operation-memo|rax-persistent-memo|rax-hierarchical-memo|rax-attention-evaluation|rax-kv-mesh-reference|rax-kv-metadata-persistence|rax-attention-evaluation-gpu|rax-kv-streaming-mesh-gpu|rax-kv-transfer-gpu)$')
}
Invoke-Checked cmake @('--install', $Build, '--config', 'Release', '--component', 'Runtime', '--prefix', $Stage)
foreach ($Name in @('roots.exe','roots-rax-host.exe','roots-rct.exe','roots-runtime-cli.exe')) {
    if (-not (Test-Path -LiteralPath (Join-Path $Stage "bin\$Name") -PathType Leaf)) { throw "Missing packaged $Name" }
}
$Cli = Join-Path $Stage 'bin\roots.exe'
Invoke-Checked $Cli @('--help')
Invoke-Checked $Cli @('--self-test-native-run')
Invoke-Checked $Cli @('runtime','info')
if (Get-Command python -ErrorAction SilentlyContinue) { Invoke-Checked $Cli @('serve','--help') }
else { Write-Warning 'Python not found; raw HTTP transport was not smoke-tested. Native run does not require Python.' }
# Publish only after install and packaged smoke tests succeed. Do not replace
# the previous usable package on a compilation/test failure.
if (Test-Path -LiteralPath $Dist) {
    if (Test-Path -LiteralPath $Backup) { throw "Backup already exists: $Backup" }
    Move-Item -LiteralPath $Dist -Destination $Backup
}
try { Move-Item -LiteralPath $Stage -Destination $Dist }
catch {
    if ((Test-Path -LiteralPath $Backup) -and -not (Test-Path -LiteralPath $Dist)) {
        Move-Item -LiteralPath $Backup -Destination $Dist
    }
    throw
}
if (Test-Path -LiteralPath $Backup) { Write-Host "Previous package retained: $Backup" }
Write-Host "Roots package: $Dist"
if ($SkipTests) { Write-Warning 'Qualification skipped; this is a development package.' }
