[CmdletBinding()]
param(
    [Parameter(Mandatory=$true,Position=0)][string]$Manifest,
    [long]$Bytes=5GB,
    [ValidateRange(3,20)][int]$Repeats=4,
    [ValidateSet('auto','graphics','transfer')][string]$Queue='auto',
    [switch]$Probe,
    [string]$Engine=(Join-Path (Split-Path $PSScriptRoot -Parent) 'build\memory-fabric\Release\roots-striped-hello.exe')
)
$ErrorActionPreference='Stop'
$map=(Get-Item -LiteralPath $Manifest).FullName
$exe=(Get-Item -LiteralPath $Engine).FullName
if($Bytes -le 0 -or $Bytes % 4){throw 'Bytes must be positive and divisible by four.'}
if($Probe){
    Write-Host 'Independent shard throughput probes (not concurrent):'
    & $exe probe $map 1073741824
    if($LASTEXITCODE -ne 0){throw 'Probe failed.'}
}
$configs=@(
    @{Slots=8;Chunk=16},@{Slots=12;Chunk=16},@{Slots=16;Chunk=8},
    @{Slots=24;Chunk=8},@{Slots=32;Chunk=8},@{Slots=24;Chunk=4},
    @{Slots=32;Chunk=4},@{Slots=32;Chunk=2}
)
$results=@()
foreach($cfg in $configs){
    Write-Host ("Testing {0} total slots x {1} MiB" -f $cfg.Slots,$cfg.Chunk)
    $output=@(& $exe load-gpu-native $map 0 $Bytes $cfg.Slots $cfg.Chunk $Repeats $Queue)
    $code=$LASTEXITCODE
    $output | ForEach-Object {Write-Host $_}
    if($code -ne 0){Write-Warning "Configuration failed, exit $code";continue}
    $rates=@(foreach($line in $output){
        if($line -match '^trial=(\d+) .*?\bGBps=([0-9.eE+-]+)'){
            if([int]$Matches[1] -gt 1){[double]::Parse($Matches[2],[Globalization.CultureInfo]::InvariantCulture)}
        }
    })
    if($rates.Count -ne ($Repeats-1)){Write-Warning 'Missing trial rates';continue}
    $sorted=@($rates | Sort-Object)
    $mid=[int][Math]::Floor($sorted.Count/2)
    $median=if($sorted.Count%2){$sorted[$mid]}else{($sorted[$mid-1]+$sorted[$mid])/2}
    $results+=[pscustomobject]@{Slots=$cfg.Slots;ChunkMiB=$cfg.Chunk;MedianGBps=[Math]::Round($median,3);MinGBps=[Math]::Round($sorted[0],3);MaxGBps=[Math]::Round($sorted[-1],3)}
}
if(!$results.Count){throw 'No successful native configurations.'}
$ranked=@($results | Sort-Object MedianGBps -Descending)
$ranked | Format-Table -AutoSize
$best=$ranked[0]
Write-Host ("Recommended for this run: {0} total slots, {1} MiB chunk, queue={2}" -f $best.Slots,$best.ChunkMiB,$Queue)
Write-Host 'Recommendation excludes first trial; no model readback and no cache redistribution.'
