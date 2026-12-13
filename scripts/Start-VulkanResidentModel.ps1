param(
    [Parameter(Mandatory=$true)][string]$Model,
    [string]$Engine=(Join-Path $env:LOCALAPPDATA 'Roots\engines\llama-quest-b11960-vulkan-build\bin\Release\llama-server.exe'),
    [ValidatePattern('^Vulkan[0-9]+$')][string]$Device='Vulkan0',
    [ValidateRange(1024,65535)][int]$Port=18082,
    [ValidateRange(512,131072)][int]$ContextSize=2048
)
$ErrorActionPreference='Stop'
$exe=(Resolve-Path -LiteralPath $Engine).Path
$gguf=(Resolve-Path -LiteralPath $Model).Path
if([IO.Path]::GetExtension($gguf) -ine '.gguf'){throw 'A local GGUF file is required.'}
if([string]::IsNullOrWhiteSpace($env:ROOTS_RESIDENT_API_KEY)){
    throw 'Set ROOTS_RESIDENT_API_KEY to a private API key before starting the resident server.'
}
# Scope settings to this foreground child. Restore the caller environment
# even if the native process exits with an error.
$settings=@{
    WDS_LLAMA_DIRECTSTORAGE='0'
    WDS_LLAMA_DIRECTSTORAGE_FINAL='0'
    WDS_LLAMA_DIRECTSTORAGE_VERIFY='0'
    WDS_LLAMA_VULKAN_BAR='1'
    WDS_LLAMA_VULKAN_BAR_VERIFY='0'
    WDS_NVME_GPU_PUBLICATION='1'
    WDS_NVME_GPU_PUBLICATION_FAST='1'
    WDS_NVME_GPU_PUBLICATION_CACHE='1'
    WDS_NVME_CHUNK_KIB='65536'
    WDS_NVME_QUEUE_DEPTH='4'
    WDS_NVME_INFLIGHT_MIB='256'
    WDS_NVME_SECTOR_LAYOUT='1'
    WDS_NVME_STREAM='1'
    WDS_NVME_PACK_SECTORS='1'
    WDS_NVME_COALESCE='1'
    WDS_NVME_METADATA_CACHE='1'
    WDS_NVME_SERVER_POOL_MIB='0'
    WDS_NVME_SERVER_WARM_SECONDS=$null
    WDS_NVME_PREWARM_BUFFER_BYTES=$null
    WDS_NVME_INFERENCE_STREAM='0'
    WDS_NVME_INFERENCE_TRACE='0'
    ROOTS_KV_PAGE_MODE=$null
    ROOTS_KV_PAGE_DIR=$null
    ROOTS_QUEST_PAGES=$null
}
foreach($item in Get-ChildItem Env:LLAMA_ARG_*){$settings[$item.Name]=$null}
$prior=@{}
foreach($key in $settings.Keys){$prior[$key]=[Environment]::GetEnvironmentVariable($key,'Process')}
Push-Location (Split-Path $exe -Parent)
try{
    foreach($key in $settings.Keys){[Environment]::SetEnvironmentVariable($key,$settings[$key],'Process')}
    Write-Host "Preparing actual GGUF in one resident process: $gguf"
    Write-Host "Loopback endpoint: http://127.0.0.1:$Port (wait for /health before sending requests)"
    Write-Host 'No synthetic prewarm, full byte readback, idle unload or duplicate model allocation.'
    # Use the native process exit code; Windows PowerShell must not turn
    # ordinary stderr diagnostic messages into terminating errors.
    & $exe -m $gguf --host 127.0.0.1 --port $Port --api-key $env:ROOTS_RESIDENT_API_KEY --device $Device -ngl all --split-mode none --main-gpu 0 --fit off --load-mode mmap --no-warmup --ctx-size $ContextSize --parallel 1 --cache-ram 0 --spec-type none --sleep-idle-seconds -1 --no-webui
    if($LASTEXITCODE -ne 0){throw "Resident native server exited with code $LASTEXITCODE"}
}finally{
    foreach($key in $prior.Keys){[Environment]::SetEnvironmentVariable($key,$prior[$key],'Process')}
    Pop-Location
}
