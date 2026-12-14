param(
    [Parameter(Mandatory=$true)][string]$Model,
    [string]$Selection='26-29@auto+workers',
    [ValidateRange(1,256)][int]$GpuLayers=20,
    [ValidateRange(128,131072)][int]$ContextSize=512,
    [ValidateRange(1,128)][int]$Threads=20,
    [ValidateRange(1,128)][int]$ThreadsBatch=24,
    [ValidateRange(1024,65535)][int]$Port=18083,
    [string]$HostExe=(Join-Path $PSScriptRoot '..\build\rax-live\Release\roots-rax-host.exe'),
    [string]$Python='python'
)
$ErrorActionPreference='Stop'
if([string]::IsNullOrWhiteSpace($env:ROOTS_RESIDENT_API_KEY)){
    throw 'Set ROOTS_RESIDENT_API_KEY to a private API key before starting the native API.'
}
$exe=(Resolve-Path -LiteralPath $HostExe).Path
$gguf=(Resolve-Path -LiteralPath $Model).Path
$adapter=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\native\memory-fabric\serve-gemma-native.py')).Path
& $Python $adapter --backend rax --exe $exe --gguf $gguf --selection $Selection --gpu-layers $GpuLayers --context $ContextSize --threads $Threads --threads-batch $ThreadsBatch --port $Port
if($LASTEXITCODE -ne 0){throw "RAX model API exited with code $LASTEXITCODE"}
