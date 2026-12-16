param(
    [Parameter(Mandatory=$true)][string]$Model,
    [string]$Engine=(Join-Path $env:LOCALAPPDATA 'Roots\engines\llama-quest-b11960-vulkan-build\bin\Release\llama-server.exe'),
    [ValidatePattern('^Vulkan[0-9]+$')][string]$Device='Vulkan0',
    [ValidateRange(1024,65535)][int]$Port=18082,
    [ValidateRange(512,131072)][int]$ContextSize=2048,
    [ValidateSet('legacy','devstral-24b-q6k-5080')][string]$Profile='legacy',
    [string]$Map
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
$gpuLayers='all'
$extraArgs=@()
if($Profile -ne 'legacy'){
    if(!$Map){throw 'The selected profile requires a tuned RootsMap made from this exact unchanged GGUF.'}
    $mapPath=(Resolve-Path -LiteralPath $Map).Path
    $profilePath=Join-Path $PSScriptRoot "../native/llama-vulkan-bar/profiles/$Profile.json"
    $cfg=Get-Content -LiteralPath $profilePath -Raw | ConvertFrom-Json
    if($cfg.schema -ne 1 -or $cfg.id -ne $Profile){throw 'Unsupported Roots llama profile.'}
    $s=$cfg.storage
    $l=$cfg.llama
    if(!$PSBoundParameters.ContainsKey('Device')){$Device=$l.device}
    if(!$PSBoundParameters.ContainsKey('ContextSize')){$ContextSize=$l.context}
    if($ContextSize -lt $l.batch){throw 'Context must fit the profile batch.'}
    if($Device -ne $l.device -or $ContextSize -ne $l.context){Write-Warning 'Device/context differs from qualification; memory fit and speed must be retested.'}
    $gpuLayers=[string]$l.gpu_layers
    $extraArgs=@('-b',[string]$l.batch,'-ub',[string]$l.ubatch,'--threads',[string]$l.threads,'--threads-batch',[string]$l.threads_batch)
    # Do not inherit request-specific early graph, sampling nonce, or
    # tuning flags from another engine. Restore caller settings on exit.
    foreach($item in Get-ChildItem Env:){
        if(($item.Name -match '^(WDS_NVME_|WDS_LLAMA_|GGML_VK_|GGML_OP_OFFLOAD_MIN_BATCH)') -and !$settings.ContainsKey($item.Name)){
            $settings[$item.Name]=$null
        }
    }
    $settings.WDS_NVME_QUEUE_DEPTH=[string]$s.depth
    $settings.WDS_NVME_CHUNK_KIB=[string]$s.chunk_kib
    $settings.WDS_NVME_INFLIGHT_MIB=[string]$s.inflight_mib
    $settings.WDS_NVME_HOST_COPY_WORKERS=[string]$s.host_copy_workers
    $settings.WDS_NVME_GPU_RESERVED_SLOTS=[string]$s.gpu_reserved_slots
    $settings.WDS_NVME_RESERVE_RANK_LOOKAHEAD=[string]$s.reserve_rank_lookahead
    $settings.WDS_NVME_STRIPED_SCHEDULE=$s.schedule
    $settings.WDS_NVME_ROOTSMAP=$mapPath
    $settings.WDS_NVME_ROOTSMAP_MODEL=$gguf
    $settings.WDS_NVME_ROOTSMAP_CPU='1'
    $settings.WDS_NVME_ROOTSMAP_HOST='1'
    $settings.WDS_NVME_DEVICE_LOCAL='1'
    $settings.WDS_NVME_SHARED_STORAGE='1'
    $settings.WDS_NVME_PARALLEL_HOST='1'
    $settings.WDS_NVME_LOAD_LAYER_ORDER='1'
    $settings.WDS_NVME_LOAD_LAYER_FINE='1'
    $settings.WDS_NVME_STARTUP_PREPARE_INGRESS=[string][int][bool]$cfg.startup.prepare_ingress
    $settings.WDS_NVME_STARTUP_PLAN_CACHE=[string][int][bool]$cfg.startup.plan_cache
    $settings.WDS_NVME_STARTUP_INGRESS_LOGITS='0'
    $settings.GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM='1'
    # No known prompt at startup in a general-purpose server.
    $settings.WDS_NVME_EARLY_RANGE_ACQUIRE='0'
    $settings.WDS_NVME_EARLY_ASYNC_ACQUIRE='0'
    $settings.WDS_NVME_MISTRAL3_RESERVE_FAST='1'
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
    & $exe -m $gguf --host 127.0.0.1 --port $Port --api-key $env:ROOTS_RESIDENT_API_KEY --device $Device -ngl $gpuLayers --split-mode none --main-gpu 0 --fit off --load-mode mmap --no-warmup --ctx-size $ContextSize --parallel 1 --cache-ram 0 --spec-type none --sleep-idle-seconds -1 --no-webui @extraArgs
    if($LASTEXITCODE -ne 0){throw "Resident native server exited with code $LASTEXITCODE"}
}finally{
    foreach($key in $prior.Keys){[Environment]::SetEnvironmentVariable($key,$prior[$key],'Process')}
    Pop-Location
}
