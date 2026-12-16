param(
    [Parameter(Mandatory=$true)][string]$Model,
    [string]$Upstream='U:/llama-roots-stock',
    [string]$Source,
    [string]$Build,
    [ValidateRange(0,15)][int]$Device=0,
    [ValidateRange(2,256)][int]$Steps=64,
    [ValidateRange(256,32768)][int]$Context=2048,
    [ValidateRange(0,8192)][int]$PrefixTokens=0,
    [switch]$Memo,
    [string]$MemoDirectory,
    [ValidateRange(1,32)][int]$Jobs=8,
    [switch]$StreamLoader,
    [string]$RootsMap,
    [switch]$NoBuild,
    [string]$Prompt='Explain why a scientific experiment should compare its results with a control.'
)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
$Model=(Resolve-Path -LiteralPath $Model).Path
if(!$Source){$Source=Join-Path $root 'build/rax-vulkan-live-upstream'}
if(!$Build){$Build=Join-Path $root 'build/rax-vulkan-live'}
if(!$NoBuild){
    if(!(Test-Path -LiteralPath $Source)){
        git -C $Upstream worktree add --detach $Source 8642541b255bfb5dc39cd351a178be09013a55d6
        if($LASTEXITCODE -ne 0){throw 'Pinned Vulkan worktree creation failed'}
    }
    if($StreamLoader){
        # Existing Windows storage and ownership implementation, not a
        # second NVMe-to-Vulkan loader. Never touch the clean stock tree.
        & (Join-Path $PSScriptRoot 'Build-PoeticQuest.ps1') -Source $Source -Backend Vulkan -PatchOnly
    }else{
        & (Join-Path $PSScriptRoot 'Apply-LlamaVulkanRax.ps1') -SourceDir $Source
    }
    cmake -S (Join-Path $root 'native/rax-vulkan-math') -B $Build -G 'Visual Studio 17 2022' -A x64 "-DROOTS_LLAMA_SOURCE=$Source" -DROOTS_VULKAN_LIVE_GRAPH=ON
    if($LASTEXITCODE -ne 0){throw 'Vulkan live configure failed'}
    cmake --build $Build --config Release --target roots-rax-vulkan-live --parallel $Jobs
    if($LASTEXITCODE -ne 0){throw 'Vulkan live build failed'}
}
$exe=Join-Path $Build 'Release/roots-rax-vulkan-live.exe'
if(!(Test-Path -LiteralPath $exe)){throw 'Live benchmark executable not found'}
$run=Join-Path $Build ('qualification-'+[DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss')+'-'+[guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $run -Force|Out-Null
$ref=Join-Path $run 'stock.logits'
$keys=@('ROOTS_VK_RAX_PROJECTION','ROOTS_VK_RAX_SCALAR','ROOTS_VK_RAX_MESH','ROOTS_VK_RAX_MESH_SEGMENTS','ROOTS_VK_RAX_FUSED_NORM','ROOTS_VK_RAX_MEMO','ROOTS_VK_RAX_TRACE','ROOTS_VK_RAX_PROMPT','ROOTS_VK_RAX_INGRESS_PROMPT','ROOTS_VK_RAX_PREFIX_TOKENS','ROOTS_VK_RAX_MEMO_DIR',
    'WDS_LLAMA_VULKAN_BAR','WDS_LLAMA_VULKAN_BAR_VERIFY','WDS_NVME_GPU_PUBLICATION','WDS_NVME_GPU_PUBLICATION_FAST','WDS_NVME_DEVICE_LOCAL','WDS_NVME_SHARED_STORAGE','WDS_NVME_EARLY_RANGE_ACQUIRE','WDS_NVME_LOAD_LAYER_ORDER','WDS_NVME_ROOTSMAP','WDS_NVME_GPU_PUBLICATION_CACHE')
$old=@{};foreach($k in $keys){$old[$k]=[Environment]::GetEnvironmentVariable($k,'Process')}
function Set-Mode([string]$p,[string]$s,[string]$m,[string]$segments){
    $env:ROOTS_VK_RAX_PROJECTION=$p;$env:ROOTS_VK_RAX_SCALAR=$s;$env:ROOTS_VK_RAX_MESH=$m
    $env:ROOTS_VK_RAX_MESH_SEGMENTS=$segments
    $env:ROOTS_VK_RAX_FUSED_NORM='0';$env:ROOTS_VK_RAX_MEMO='0'
}
function Invoke-Run([string]$name,[string]$mode){
    $path=Join-Path $run "$name.log"
    Write-Host "=== $name ==="
    # Capture native stderr together with stdout without turning every
    # normal llama log line into a terminating PowerShell error.
    $previous=$ErrorActionPreference;$ErrorActionPreference='Continue'
    try { & $exe $Model $Device $Steps $Context $mode $ref 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $path | Where-Object {$_ -match 'rax_vk_|roots graph pipe|WDS Vulkan NVMe gpu_publication'} | ForEach-Object {Write-Host $_}; $rc=$LASTEXITCODE }
    finally {$ErrorActionPreference=$previous}
    if($rc -ne 0){Write-Warning "$name exited $rc; inspect $path"}
    return $rc
}
try{
    $env:ROOTS_VK_RAX_PROMPT=$Prompt;$env:ROOTS_VK_RAX_TRACE='1'
    $env:ROOTS_VK_RAX_PREFIX_TOKENS=[string]$PrefixTokens
    # Isolate arithmetic first. For ingress compare keep the exact same
    # loader route in stock and RAX cases, with an explicit separate run.
    foreach($k in $keys | Where-Object {$_ -like 'WDS_*'}){[Environment]::SetEnvironmentVariable($k,$null,'Process')}
    Remove-Item Env:WDS_NVME_ROOTSMAP -ErrorAction SilentlyContinue
    Remove-Item Env:ROOTS_VK_RAX_INGRESS_PROMPT -ErrorAction SilentlyContinue
    Set-Mode '0' '0' '0' ''
    $rc=Invoke-Run 'stock' 'record'
    if($rc -ne 0){throw 'Stock reference failed'}
    foreach($case in @(
        @{name='projection';p='1';s='0';m='0';segments=''},
        @{name='scalar';p='0';s='1';m='0';segments=''},
        @{name='mesh';p='0';s='0';m='1';segments=''},
        @{name='combined';p='1';s='1';m='1';segments=''},
        @{name='mesh512-32';p='0';s='0';m='2';segments='32'},
        @{name='mesh512-64';p='0';s='0';m='2';segments='64'}
    )){
        Set-Mode $case.p $case.s $case.m $case.segments
        [void](Invoke-Run $case.name 'compare')
    }
    if($Memo){
        if(!$MemoDirectory){$MemoDirectory=Join-Path $run 'memo'}
        New-Item -ItemType Directory -Path $MemoDirectory -Force | Out-Null
        $env:ROOTS_VK_RAX_MEMO_DIR=(Resolve-Path -LiteralPath $MemoDirectory).Path
        Set-Mode '1' '0' '0' ''; $env:ROOTS_VK_RAX_MEMO='1'
        [void](Invoke-Run 'memo-first' 'compare')
        [void](Invoke-Run 'memo-repeat' 'compare')
        Remove-Item Env:ROOTS_VK_RAX_MEMO_DIR -ErrorAction SilentlyContinue
    }
    if($StreamLoader){
        if(!$RootsMap){Write-Warning 'No RootsMap supplied: mixed ingress probe not admitted; run with -RootsMap for direct publication overlap.'}
        else{
            $env:WDS_NVME_ROOTSMAP=(Resolve-Path -LiteralPath $RootsMap).Path
            foreach($k in @('WDS_LLAMA_VULKAN_BAR','WDS_LLAMA_VULKAN_BAR_VERIFY','WDS_NVME_GPU_PUBLICATION','WDS_NVME_DEVICE_LOCAL','WDS_NVME_SHARED_STORAGE','WDS_NVME_EARLY_RANGE_ACQUIRE','WDS_NVME_LOAD_LAYER_ORDER')){[Environment]::SetEnvironmentVariable($k,'1','Process')}
            $env:ROOTS_VK_RAX_INGRESS_PROMPT=$Prompt
            Set-Mode '0' '0' '0' ''
            [void](Invoke-Run 'ingress-stock' 'compare')
            Set-Mode '1' '1' '1' ''
            [void](Invoke-Run 'ingress-rax' 'compare')
        }
    }
}finally{foreach($k in $keys){[Environment]::SetEnvironmentVariable($k,$old[$k],'Process')}}
Write-Host "Qualification logs: $run"
