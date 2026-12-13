# Dedicated local Qwen reference server: publish readiness only after voice warmup.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$TtsExe,
    [Parameter(Mandatory=$true)][string]$Talker,
    [Parameter(Mandatory=$true)][string]$Codec,
    [Parameter(Mandatory=$true)][string]$Reference,
    [string]$ReferenceText,
    [ValidateRange(1024,65535)][int]$Port = 8080,
    [string]$Python = "python",
    [ValidateRange(1,10)][int]$Warmups = 1,
    [ValidateRange(5,3600)][int]$Timeout = 180,
    [string]$Output = "build/audio-qualification"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
function Resolve-File([string]$Path) {
    $item = Get-Item -LiteralPath $Path -ErrorAction Stop
    if ($item.PSIsContainer) { throw "Expected file: $Path" }
    return $item.FullName
}
$TtsExe = Resolve-File $TtsExe
$Talker = Resolve-File $Talker
$Codec = Resolve-File $Codec
$Reference = Resolve-File $Reference
if ($ReferenceText) { $ReferenceText = Resolve-File $ReferenceText }
$Output = [IO.Path]::GetFullPath($Output)
New-Item -ItemType Directory -Path $Output -Force | Out-Null
$listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, $Port)
try { $listener.Start() } catch { throw "Port $Port is in use; choose a dedicated port or warm the existing server with audio-reference-bench.py --mode warmup." }
finally { $listener.Stop() }
$run = Join-Path $Output ("qwen-server-" + (Get-Date -Format "yyyyMMdd-HHmmss") + "-" + [Guid]::NewGuid().ToString("N").Substring(0,6))
New-Item -ItemType Directory -Path $run | Out-Null
function Quote-Argument([string]$Value) {
    if ($Value.Contains('"')) { throw "Unexpected double quote in argument" }
    return '"' + $Value + '"'
}
$argsList = @(
    "--model", (Quote-Argument $Talker),
    "--codec", (Quote-Argument $Codec),
    "--alias", "qwen3-tts-base",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--lang", "auto"
)
$launch = @{
    FilePath = $TtsExe
    ArgumentList = $argsList
    WorkingDirectory = (Split-Path $TtsExe -Parent)
    PassThru = $true
    RedirectStandardOutput = (Join-Path $run "server.stdout.log")
    RedirectStandardError = (Join-Path $run "server.stderr.log")
}
$server = Start-Process @launch
try {
    $bench = @(
        (Join-Path $repo "tests/audio-reference-bench.py"), "--reference", $Reference,
        "--tts-url", "http://127.0.0.1:$Port", "--mode", "warmup",
        "--warmups", "$Warmups", "--timeout", "$Timeout", "--output", $run
    )
    if ($ReferenceText) { $bench += @("--reference-text", $ReferenceText) }
    & $Python @bench
    if ($LASTEXITCODE -ne 0) { throw "Qwen startup voice warmup failed (exit $LASTEXITCODE)" }
    $server.Refresh()
    if ($server.HasExited) { throw "Qwen server exited during warmup" }
    $reportFile = Get-ChildItem -LiteralPath $run -Recurse -Filter report.json |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $reportFile) { throw "Warmup report missing" }
    $report = Get-Content -LiteralPath $reportFile.FullName -Raw | ConvertFrom-Json
    if (-not $report.completed -or -not $report.voice) { throw "Warmup report not ready" }
    $ready = @{
        pid = $server.Id
        url = "http://127.0.0.1:$Port"
        voice = $report.voice
        report = $reportFile.FullName
        state = "voice_ready"
    }
    $ready | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $run "ready.json") -Encoding UTF8
    Write-Host ("Qwen voice ready: " + ($ready | ConvertTo-Json -Compress))
    Write-Host "Server remains running; reuse the voice ID without sending the reference WAV again."
} catch {
    $server.Refresh()
    if (-not $server.HasExited) { Stop-Process -Id $server.Id }
    Write-Host "Server logs: $run"
    throw
}
