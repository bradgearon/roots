param(
  [Parameter(Mandatory=$true)][string]$ChromiumSrc,
  [string]$Url = "https://en.wikipedia.org/",
  [string]$Out = "out/RootsBlink",
  [int]$Port = 9225,
  [string]$Profile = "$env:LOCALAPPDATA\Roots\BlinkLab",
  [switch]$Trace,
  [string]$TraceFile = "$env:TEMP\roots-blink-trace.json"
)
$ErrorActionPreference = "Stop"
$exe = Join-Path (Resolve-Path $ChromiumSrc).Path "$Out/content_shell.exe"
if (!(Test-Path $exe)) { throw "Build content_shell first: $exe" }
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "Debug port is in use: $Port" }
New-Item -ItemType Directory -Force $Profile | Out-Null
$argsList = @("--user-data-dir=$Profile", "--remote-debugging-port=$Port", "--remote-debugging-address=127.0.0.1")
if ($Trace) {
  $argsList += @("--trace-startup=blink,cc,viz,gpu,devtools.timeline", "--trace-startup-duration=30", "--trace-startup-format=json", "--trace-startup-file=$TraceFile")
}
$argsList += $Url
& $exe @argsList
