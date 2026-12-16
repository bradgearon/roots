[CmdletBinding()]
param(
    [string]$LlamaSource,
    [ValidateSet('cpu','cuda','vulkan')][string]$Backend='cuda',
    [string]$Architectures='86;120',
    [ValidateSet('full','compact')][string]$CudaProfile='full',
    [int]$Parallel=4,
    [switch]$TensorOnly,
    [switch]$SkipTests,
    [string]$Ndk,
    [ValidateSet('arm64-v8a','x86_64')][string]$Abi='arm64-v8a',
    [string]$OrtRoot
)
$ErrorActionPreference='Stop'
$ArgsList=@((Join-Path $PSScriptRoot 'Build.py'),'--backend',$Backend,'--cuda-architectures',$Architectures,'--cuda-profile',$CudaProfile,'--parallel',"$Parallel")
if($LlamaSource){$ArgsList+=@('--llama-source',$LlamaSource)}
if($TensorOnly){$ArgsList+='--tensor-only'}
if($SkipTests){$ArgsList+='--skip-tests'}
if($Ndk){$ArgsList+=@('--ndk',$Ndk,'--abi',$Abi)}
if($OrtRoot){$ArgsList+=@('--ort-root',$OrtRoot)}
& python @ArgsList
if($LASTEXITCODE -ne 0){throw "Roots SDK build failed ($LASTEXITCODE)"}
