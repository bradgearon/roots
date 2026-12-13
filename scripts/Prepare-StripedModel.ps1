[CmdletBinding()]
param(
    [Parameter(Position=0)][string]$Model,
    [string]$Manifest,
    [ValidateCount(3,3)][int[]]$Weights=@(1,1,1),
    [string]$Engine=(Join-Path (Split-Path $PSScriptRoot -Parent) 'build\memory-fabric\Release\roots-striped-hello.exe')
)
$ErrorActionPreference='Stop'
$letters=@('C','R','U')
if(@($Weights | Where-Object {$_ -lt 1 -or $_ -gt 1000000}).Count){throw 'Weights must be 1..1000000, in C/R/U order.'}
if(!$Model){
    # Only look in obvious model directories; do not walk entire drives.
    $locations=@((Get-Location).Path,'C:\models','R:\models','U:\models')
    $matches=@(foreach($dir in ($locations | Select-Object -Unique)){
        if(Test-Path -LiteralPath $dir -PathType Container){
            Get-ChildItem -LiteralPath $dir -File -Filter '*devstral*Q6_K.gguf'
        }
    })
    $matches=@($matches | Sort-Object FullName -Unique)
    if($matches.Count -ne 1){
        if($matches.Count){$matches | ForEach-Object {Write-Host $_.FullName}}
        throw 'Specify -Model with the full path of the Devstral Q6_K GGUF.'
    }
    $Model=$matches[0].FullName
}
$source=Get-Item -LiteralPath $Model
if($source.PSIsContainer -or $source.Extension -ine '.gguf' -or $source.Length -le 0){throw 'Model must be a nonempty GGUF file.'}
if($source.Name -match '-\d{5}-of-\d{5}\.gguf$'){throw 'Use a single-file GGUF; this wrapper does not combine GGUF shards.'}
if(!$Manifest){$Manifest=[IO.Path]::ChangeExtension($source.FullName,'rootsmap')}
$Manifest=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Manifest)
if(Test-Path -LiteralPath $Manifest){throw "Manifest already exists: $Manifest. Choose a new -Manifest; existing cache is not overwritten."}
if(!(Test-Path -LiteralPath (Split-Path $Manifest -Parent) -PathType Container)){throw 'Manifest parent directory does not exist.'}
$engineItem=Get-Item -LiteralPath $Engine
if($engineItem.PSIsContainer){throw 'Engine must point to roots-striped-hello.exe.'}

# Reproduce the native 64 MiB weighted finish-time planner to estimate
# per-volume capacity before opening any output files.
$stripe=[long](64MB)
$assigned=@([long]0,[long]0,[long]0)
for([long]$remaining=$source.Length;$remaining -gt 0;){
    $n=[Math]::Min($stripe,$remaining)
    $best=0
    for($i=1;$i -lt 3;$i++){
        if(([decimal]($assigned[$i]+$n)*$Weights[$best]) -lt ([decimal]($assigned[$best]+$n)*$Weights[$i])){$best=$i}
    }
    $assigned[$best]+=$n
    $remaining-=$n
}
$diskNumbers=@()
$dirs=@()
for($i=0;$i -lt 3;$i++){
    $letter=$letters[$i]
    $root=$letter+':\'
    if(!(Test-Path -LiteralPath $root -PathType Container)){throw "Drive $letter is unavailable."}
    $drive=Get-PSDrive -Name $letter -PSProvider FileSystem
    if($null -ne $drive.Free -and $drive.Free -lt ($assigned[$i]+64MB)){throw "Insufficient free space on $letter for its shard plus safety margin."}
    try{
        $partition=Get-Partition -DriveLetter $letter -ErrorAction Stop
        $disk=Get-Disk -Number $partition.DiskNumber -ErrorAction Stop
        $diskNumbers+=@($disk.Number)
        Write-Host ("{0}: disk {1}, {2}, planned {3:N2} GiB" -f $letter,$disk.Number,$disk.BusType,($assigned[$i]/1GB))
        if($disk.BusType -ne 'NVMe'){Write-Warning "$letter is not reported as NVMe; performance may differ."}
    }catch{
        Write-Warning "Could not identify the physical disk for $letter; independent bandwidth is unverified."
    }
    $dirs+=@(Join-Path $root 'roots-cache')
}
if(@($diskNumbers | Select-Object -Unique).Count -lt $diskNumbers.Count){Write-Warning 'Some drive letters share a physical disk. The layout works but those channels are not independent.'}
foreach($dir in $dirs){New-Item -ItemType Directory -Path $dir -Force | Out-Null}
Write-Host "Source: $($source.FullName)"
Write-Host "Manifest: $Manifest"
Write-Host "Weights (C/R/U): $($Weights -join '/')"
Write-Host 'Preparing cache; the original model is preserved.'
$nativeArgs=@('prepare',$source.FullName,$Manifest)
for($i=0;$i -lt 3;$i++){$nativeArgs+=@($dirs[$i],[string]$Weights[$i])}
& $engineItem.FullName @nativeArgs
if($LASTEXITCODE -ne 0){throw "Striped preparation failed with exit code $LASTEXITCODE."}
if(!(Test-Path -LiteralPath $Manifest -PathType Leaf)){throw 'Preparation exited without a manifest.'}
Write-Host "Ready: $Manifest"
Write-Host 'The existing load command reads this map into RAM; llama.cpp auto-discovery is not enabled yet.'
