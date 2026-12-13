[CmdletBinding()]
param(
    [Parameter(Mandatory=$true,Position=0)][string]$Manifest,
    [long]$SampleBytes=1GB,
    [int]$Repeats=2,
    [int[]]$Depths=@(4,8,16,32),
    [int[]]$ChunksKiB=@(128,512,1024,4096,8192),
    [string]$Engine=(Join-Path (Split-Path $PSScriptRoot -Parent) 'build\memory-fabric\Release\roots-striped-hello.exe'),
    [string]$Out,
    [switch]$Gpu
)
$ErrorActionPreference='Stop'
$map=(Resolve-Path -LiteralPath $Manifest).Path
$exe=(Resolve-Path -LiteralPath $Engine).Path
if ($SampleBytes -lt 65536 -or $SampleBytes -gt 4GB -or $Repeats -lt 1 -or $Repeats -gt 20) { throw 'Invalid sample size or repeat count.' }
$header=(Get-Content -LiteralPath $map -TotalCount 1) -split '\s+'
if ($header.Count -ne 5 -or $header[0] -ne 'ROOTS_STRIPE_1') { throw 'Invalid RootsMap header.' }
$lanes=[int]$header[3]
if ($lanes -lt 1 -or $lanes -gt 16 -or $SampleBytes -gt [math]::Floor(8GB/$lanes)) { throw 'Combined scratch exceeds 8 GiB; reduce SampleBytes.' }
if (!$Out) { $Out=Join-Path ([IO.Path]::GetTempPath()) ('roots-nvme-saturation-'+[guid]::NewGuid().ToString('N')) }
$Out=[IO.Path]::GetFullPath($Out)
if (Test-Path -LiteralPath $Out) { throw 'Choose a new output folder.' }
New-Item -ItemType Directory -Path $Out | Out-Null
$culture=[Globalization.CultureInfo]::InvariantCulture
$rows=[System.Collections.Generic.List[object]]::new()
$totals=[System.Collections.Generic.List[object]]::new()
function Median($values) {
    $v=@($values | Sort-Object)
    if (!$v.Count) { throw 'No samples' }
    $mid=[int][math]::Floor($v.Count/2)
    if ($v.Count % 2) { return [double]$v[$mid] }
    return ([double]$v[$mid-1]+[double]$v[$mid])/2
}
function Run-Probe([string]$Selection,[int]$Depth,[int]$Chunk,[string]$Mode,[int]$Trial) {
    Write-Host "lane=$Selection depth=$Depth chunk_KiB=$Chunk mode=$Mode trial=$Trial"
    $lines=@(& $exe probe-saturation $map $SampleBytes $Selection $Depth $Chunk $Mode)
    $code=$LASTEXITCODE
    $log=Join-Path $Out ("$Selection-$Depth-$Chunk-$Mode-$Trial.log")
    $lines | Set-Content -LiteralPath $log
    if ($code -ne 0) { throw "Native probe failed ($code); see $log" }
    $found=0;$aggregate=0
    foreach ($line in $lines) {
        if ($line -match '^saturation lane=(\d+) bytes=(\d+) elapsed_ms=([0-9.eE+-]+) GBps=([0-9.eE+-]+) requests=(\d+) effective_depth=(\d+) peak_pending=(\d+) peak_pending_bytes=(\d+) setup_ms=([0-9.eE+-]+) submit_ms=([0-9.eE+-]+) wait_ms=([0-9.eE+-]+) completion_ms=([0-9.eE+-]+) copy_ms=([0-9.eE+-]+) path=(.*)$') {
            $rows.Add([pscustomobject]@{
                Selection=$Selection; Mode=$Mode; Depth=$Depth; ChunkKiB=$Chunk; Trial=$Trial
                Lane=[int]$Matches[1]; Bytes=[long]$Matches[2]; Ms=[double]::Parse($Matches[3],$culture)
                GBps=[double]::Parse($Matches[4],$culture); Requests=[long]$Matches[5]; EffectiveDepth=[int]$Matches[6]
                PeakPending=[int]$Matches[7]; PeakBytes=[long]$Matches[8]; SetupMs=[double]::Parse($Matches[9],$culture)
                SubmitMs=[double]::Parse($Matches[10],$culture); WaitMs=[double]::Parse($Matches[11],$culture)
                CompletionMs=[double]::Parse($Matches[12],$culture); CopyMs=[double]::Parse($Matches[13],$culture)
                Path=$Matches[14]
            });$found++
        } elseif ($line -match '^saturation total lanes=(\d+) bytes=(\d+) elapsed_ms=([0-9.eE+-]+) GBps=([0-9.eE+-]+)') {
            $totals.Add([pscustomobject]@{Selection=$Selection;Mode=$Mode;Depth=$Depth;ChunkKiB=$Chunk;Trial=$Trial
                Bytes=[long]$Matches[2];Ms=[double]::Parse($Matches[3],$culture);GBps=[double]::Parse($Matches[4],$culture)})
            Write-Host ("  aggregate {0} GB/s" -f $Matches[4]);$aggregate++
        }
    }
    $expected=if ($Selection -eq 'all') { $lanes } else { 1 }
    if ($found -ne $expected -or $aggregate -ne 1) { throw "Missing probe output: $log" }
    $rows | Export-Csv -LiteralPath (Join-Path $Out 'lanes.csv') -NoTypeInformation
    $totals | Export-Csv -LiteralPath (Join-Path $Out 'totals.csv') -NoTypeInformation
}
$configs=@(foreach ($d in ($Depths | Select-Object -Unique)) {
    foreach ($k in ($ChunksKiB | Select-Object -Unique)) {
        if ($d -lt 1 -or $d -gt 32 -or $k -lt 4 -or $k -gt 65536) { throw 'Invalid queue depth or chunk KiB.' }
        if ([long]$d*$k -le 262144) { [pscustomobject]@{Depth=$d;Chunk=$k} }
    }
})
if (!$configs.Count) { throw 'No valid configurations.' }
$selections=@(0..($lanes-1) | ForEach-Object { "$_" })+@('all')
foreach ($sel in $selections) {
    for ($i=1;$i -le $Repeats;$i++) {
        Run-Probe $sel 8 8192 batched $i
        foreach ($cfg in $configs) { Run-Probe $sel $cfg.Depth $cfg.Chunk direct $i }
    }
}
$ranked=@($totals | Group-Object Selection,Mode,Depth,ChunkKiB | ForEach-Object {
    $g=$_.Group
    [pscustomobject]@{Selection=$g[0].Selection;Mode=$g[0].Mode;Depth=$g[0].Depth;ChunkKiB=$g[0].ChunkKiB
        MedianGBps=(Median @($g.GBps));MinGBps=($g.GBps | Measure-Object -Minimum).Minimum
        MaxGBps=($g.GBps | Measure-Object -Maximum).Maximum}
} | Sort-Object MedianGBps -Descending)
$best=@(foreach ($sel in $selections) {
    $ranked | Where-Object { $_.Selection -eq $sel -and $_.Mode -eq 'direct' } | Select-Object -First 1
})
$all=$best | Where-Object Selection -eq 'all'
# Compare staged copying with the fastest direct concurrent configuration.
for ($i=1;$i -le $Repeats;$i++) { Run-Probe all $all.Depth $all.ChunkKiB staged $i }
$staged=@($totals | Where-Object Mode -eq 'staged')
$rates=@(for ($lane=0;$lane -lt $lanes;$lane++) {
    $g=@($rows | Where-Object { $_.Selection -eq 'all' -and $_.Mode -eq 'direct' -and $_.Depth -eq $all.Depth -and $_.ChunkKiB -eq $all.ChunkKiB -and $_.Lane -eq $lane })
    $rate=Median @($g.GBps)
    [pscustomobject]@{Lane=$lane;Path=$g[0].Path;ConcurrentGBps=$rate;Weight=[math]::Max(1,[math]::Round(100*$rate))}
})
$ranked | Export-Csv -LiteralPath (Join-Path $Out 'ranked.csv') -NoTypeInformation
$rates | Export-Csv -LiteralPath (Join-Path $Out 'suggested-weights.csv') -NoTypeInformation
$best | Format-Table -AutoSize
$rates | Format-Table -AutoSize
Write-Host ("Best concurrent direct: {0:N3} GB/s; staged: {1:N3} GB/s" -f $all.MedianGBps,(Median @($staged.GBps)))
if ($lanes -eq 3) {
    $ordered=@(foreach ($letter in @('C','R','U')) { $rates | Where-Object { $_.Path.StartsWith(($letter+':\'),[StringComparison]::OrdinalIgnoreCase) } })
    if ($ordered.Count -eq 3) { Write-Host ("Suggested C/R/U weights (candidate, not applied): "+($ordered.Weight -join ',')) }
}
if ($Gpu) {
    $n=[math]::Min([long]5GB,[long]$header[1]);$n=[long]($n-$n%4)
    $gpuLog=Join-Path $Out 'gpu-publication.log'
    & $exe load-gpu-native $map 0 $n 12 16 3 transfer | Tee-Object -FilePath $gpuLog
    if ($LASTEXITCODE -ne 0) { throw "GPU publication test failed; see $gpuLog" }
}
Write-Host "Reports: $Out"
