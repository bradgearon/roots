param(
  [Parameter(Mandatory=$true)][string]$ChromiumSrc,
  [string]$DepotTools = "U:\depot_tools",
  [string]$Out = "out/RootsBlink",
  [switch]$Stock,
  [switch]$NoBuild
)
$ErrorActionPreference = "Stop"
$ChromiumSrc = (Resolve-Path $ChromiumSrc).Path
$DepotTools = (Resolve-Path $DepotTools).Path
$env:PATH = "$DepotTools;$env:PATH"
$env:DEPOT_TOOLS_WIN_TOOLCHAIN = "0"
function Check-Exit { if ($LASTEXITCODE -ne 0) { throw "Command failed: $LASTEXITCODE" } }
Push-Location $ChromiumSrc
try {
  & git rev-parse HEAD
  Check-Exit
  $prepareArgs = @((Join-Path $PSScriptRoot "prepare.py"), $ChromiumSrc)
  if ($Stock) { $prepareArgs += "--remove" }
  & python @prepareArgs
  Check-Exit
  $gnArgs = 'is_debug=false is_component_build=true symbol_level=0 blink_symbol_level=0 v8_symbol_level=0'
  & gn gen $Out "--args=$gnArgs"
  Check-Exit
  if (!$NoBuild) {
    & autoninja -C $Out content_shell
    Check-Exit
    $exe = Join-Path $ChromiumSrc "$Out/content_shell.exe"
    if (!(Test-Path $exe)) { throw "Content Shell not found: $exe" }
    Write-Host "Built: $exe"
  }
} finally { Pop-Location }
