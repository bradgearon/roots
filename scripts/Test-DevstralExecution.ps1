[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Model,
    [Parameter(Mandatory=$true)][string]$Manifest,
    [string]$Build=(Join-Path $env:LOCALAPPDATA 'Roots\engines\llama-quest-b11960-vulkan-build'),
    [string]$Source=(Join-Path $env:LOCALAPPDATA 'Roots\engines\llama-quest-b11960-source'),
    [long]$HostLayers=16,
    [long]$LookaheadMiB=1024,
    [long]$LookaheadSplits=8,
    [long]$ExecutionSlotsMiB=1024,
    [long]$RetainedWeightsMiB=0,
    [int]$Threads=8,
    [int]$Context=2048,
    [int]$Tokens=96,
    [int]$Jobs=8,
    [int]$Repeats=1,
    [int]$Timeout=300,
    [string]$Python='python',
    [string]$Out,
    [switch]$Sweep,
    [switch]$GpuRetirement,
    [switch]$NoBuild
)
$ErrorActionPreference='Stop'
if ($HostLayers -lt 0 -or $LookaheadMiB -le 0 -or $LookaheadSplits -le 0 -or $ExecutionSlotsMiB -le 0 -or
    $Threads -lt 0 -or $Repeats -lt 1 -or $Timeout -lt 1 -or $Jobs -lt 1 -or $Context -lt 512 -or
    $Tokens -lt 1 -or $Tokens -ge $Context) { throw 'Invalid numeric settings for execution-slot test.' }
if ($RetainedWeightsMiB -lt 0 -or $RetainedWeightsMiB -ge $ExecutionSlotsMiB) { throw 'Retained weight budget must be nonnegative and smaller than execution pool.' }
if ($RetainedWeightsMiB -gt 0) { $GpuRetirement=$true }
if ($HostLayers -eq 0) { throw 'This test requires host-resident weights. Use the ordinary smoke test for full residency.' }
$Model=(Resolve-Path -LiteralPath $Model).Path
$Manifest=(Resolve-Path -LiteralPath $Manifest).Path
$root=Split-Path $PSScriptRoot -Parent
$smoke=Join-Path $root 'tests\devstral-striped-smoke.py'
if (!$Out) { $Out=Join-Path ([IO.Path]::GetTempPath()) ('roots-devstral-execution-'+[guid]::NewGuid().ToString('N')) }
$Out=[IO.Path]::GetFullPath($Out)
if (Test-Path -LiteralPath $Out) { throw 'Choose a new output directory; previous results must not be reused.' }
New-Item -ItemType Directory -Path $Out | Out-Null
$Build=[IO.Path]::GetFullPath($Build)
if (!$NoBuild) {
    & (Join-Path $PSScriptRoot 'Build-PoeticQuest.ps1') -Backend Vulkan -Jobs $Jobs -Build $Build -Source $Source
    if ($LASTEXITCODE -ne 0) { throw 'Poetic Quest build failed.' }
}
$engine=Join-Path $Build 'bin\Release\llama-server.exe'
if (!(Test-Path -LiteralPath $engine -PathType Leaf)) { $engine=Join-Path $Build 'bin\llama-server.exe' }
$engine=(Resolve-Path -LiteralPath $engine).Path
Write-Host "Testing engine: $engine"
Write-Host "Results: $Out"
$profiles=@(
    [pscustomobject]@{Name='control'; Look=$LookaheadMiB; Splits=$LookaheadSplits; Slots=0; Independent=$false; Cross=$false},
    [pscustomobject]@{Name='slots'; Look=$LookaheadMiB; Splits=$LookaheadSplits; Slots=$ExecutionSlotsMiB; Independent=$false; Cross=$true},
    [pscustomobject]@{Name='independent'; Look=$LookaheadMiB; Splits=$LookaheadSplits; Slots=$ExecutionSlotsMiB; Independent=$true; Cross=$true}
)
if ($GpuRetirement) {
    $profiles+= [pscustomobject]@{Name='gpu-retirement'; Look=$LookaheadMiB; Splits=$LookaheadSplits; Slots=$ExecutionSlotsMiB; Independent=$true; Cross=$true}
}
if ($RetainedWeightsMiB -gt 0) {
    $profiles+= [pscustomobject]@{Name='retained-weights'; Look=$LookaheadMiB; Splits=$LookaheadSplits; Slots=$ExecutionSlotsMiB; Independent=$true; Cross=$true}
}
if ($Sweep) {
    foreach ($p in @(
        [pscustomobject]@{Name='independent-768-4'; Look=768; Splits=4; Slots=768; Independent=$true; Cross=$true},
        [pscustomobject]@{Name='independent-1536-12'; Look=1536; Splits=12; Slots=1536; Independent=$true; Cross=$true},
        [pscustomobject]@{Name='independent-2048-16'; Look=2048; Splits=16; Slots=2048; Independent=$true; Cross=$true}
    )) {
        if (!($profiles | Where-Object { $_.Independent -and $_.Look -eq $p.Look -and $_.Splits -eq $p.Splits -and $_.Slots -eq $p.Slots })) {
            $profiles+= $p
        }
    }
}
$rows=@()
$reference=$null
$gpuBaselineBytes=$null
for ($i=1; $i -le $Repeats; $i++) {
    foreach ($p in $profiles) {
        $folder=Join-Path $Out ($p.Name+'-'+$i)
        $arguments=@($smoke,'--engine',$engine,'--model',$Model,'--map',$Manifest,
            '--host-layers',"$HostLayers",'--lookahead-mib',"$($p.Look)",'--lookahead-splits',"$($p.Splits)",
            '--execution-slots-mib',"$($p.Slots)",'--threads',"$Threads",'--context',"$Context",
            '--tokens',"$Tokens",'--timeout',"$Timeout",'--out',$folder)
        if ($p.Cross) { $arguments+='--cross-split-group' }
        if ($p.Independent) { $arguments+='--independent-dma' }
        if ($p.Name -in @('gpu-retirement','retained-weights')) { $arguments+='--gpu-retirement' }
        if ($p.Name -eq 'retained-weights') { $arguments+=@('--retained-weights-mib',"$RetainedWeightsMiB") }
        Write-Host "=== $($p.Name) trial $i : lookahead=$($p.Look) MiB splits=$($p.Splits) slots=$($p.Slots) MiB ==="
        & $Python @arguments
        $code=$LASTEXITCODE
        $reportPath=Join-Path $folder 'report.json'
        $r=$null
        if (Test-Path -LiteralPath $reportPath -PathType Leaf) {
            $r=Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
        }
        $status='failed'
        $tokensKey=$null
        if ($r -and $r.stream_completed -and $r.tokens.Count -gt 0) {
            $tokensKey=($r.tokens -join ',')
        }
        if ($r -and $code -eq 0 -and $r.fast_observed -and $tokensKey -and $r.startup_storage.verified_bytes -eq 0) {
            if (!$r.native_tuning_observed) { $status='stale-engine' }
            elseif ($p.Name -eq 'control' -and !$reference) { $reference=$tokensKey; $status='control' }
            elseif (!$reference) { $status='no-reference' }
            elseif ($tokensKey -ne $reference) { $status='token-mismatch' }
            elseif ($p.Slots -gt 0 -and (!$r.execution_pool_slots -or !$r.execution_slot_copies)) { $status='slot-fallback' }
            elseif ($p.Independent -and (!$r.independent_dma_observed -or !$r.slot_dma_copies -or !$r.slot_dma_consumer_waits)) { $status='dma-fallback' }
            elseif ($p.Name -eq 'retained-weights') {
                $actual=[long]$r.request_host_copy_bytes.async+[long]$r.request_host_copy_bytes.sync
                if ($r.retained_weights_observed -and $r.retained_weight_saved_bytes -gt 0 -and $r.gpu_retirement_observed -and
                    $null -ne $gpuBaselineBytes -and $actual -lt $gpuBaselineBytes -and
                    ($gpuBaselineBytes-$actual) -eq [long]$r.retained_weight_saved_bytes) { $status='retained-confirmed' }
                else { $status='retained-fallback' }
            }
            elseif ($p.Name -eq 'gpu-retirement') {
                if ($r.gpu_retirement_observed -and $r.gpu_retirement_dependencies -gt 0) { $status='gpu-retirement-confirmed' }
                else { $status='gpu-retirement-fallback' }
            }
            elseif ($p.Independent) { $status='independent-confirmed' }
            elseif ($p.Slots -gt 0) { $status='slots-confirmed' }
            else { $status='control' }
        }
        if ($status -eq 'gpu-retirement-confirmed') {
            $gpuBaselineBytes=[long]$r.request_host_copy_bytes.async+[long]$r.request_host_copy_bytes.sync
        }
        $rows += [pscustomobject]@{
            Profile=$p.Name; Trial=$i; Status=$status; ExitCode=$code
            LookaheadMiB=$p.Look; RequestedSplits=$p.Splits; ExecutionMiB=$p.Slots
            ActualSplits=$r.lookahead_max_splits; Slots=$r.execution_pool_slots
            SlotCopies=$r.execution_slot_copies; DmaCopies=$r.slot_dma_copies
            DmaWaits=$r.slot_dma_consumer_waits; CrossGroups=$r.cross_split_groups
            GpuRetirementDependencies=$r.gpu_retirement_dependencies; RetirementMs=$r.slot_retirement_wait_ms; BroadWaitMs=$r.broad_prefetch_wait_ms
            RetainedHits=$r.retained_weight_hits; RetainedSavedBytes=$r.retained_weight_saved_bytes
            TransferBytes=([long]$r.request_host_copy_bytes.async+[long]$r.request_host_copy_bytes.sync)
            TokensPerSecond=$r.timings.predicted_per_second; ReadyMs=$r.ready_ms
            FirstTokenMs=$r.ttft_ms; Report=$reportPath
        }
        $rows | Export-Csv -LiteralPath (Join-Path $Out 'runs.csv') -NoTypeInformation
        ConvertTo-Json -InputObject @($rows) -Depth 5 | Set-Content -LiteralPath (Join-Path $Out 'runs.json') -Encoding UTF8
        if ($status -eq 'stale-engine') { throw "Native tuning telemetry missing. Rebuild the intended engine. See $reportPath" }
        if ($status -eq 'token-mismatch') { throw "Generated token IDs differ from control. Stop and inspect $reportPath" }
        if ($p.Name -eq 'control' -and $status -ne 'control') { throw "Control failed; cannot compare slot runs. See $reportPath" }
    }
}
$rows | Format-Table Profile,Trial,Status,ActualSplits,Slots,DmaCopies,DmaWaits,TokensPerSecond -AutoSize
Write-Host "Results: $Out"
if ($RetainedWeightsMiB -gt 0 -and !($rows | Where-Object Status -eq 'retained-confirmed')) {
    throw 'Retained weights not qualified against matching GPU retirement control. Inspect saved reports.'
}
if ($GpuRetirement -and !($rows | Where-Object Status -eq 'gpu-retirement-confirmed')) {
    throw 'No GPU retirement run qualified. Inspect saved native reports.'
}
if (!($rows | Where-Object Status -eq 'independent-confirmed')) {
    throw 'No independent DMA run qualified. Inspect slot gate, admission and allocation diagnostics in the saved reports.'
}
