param(
    [string]$RctBuild,
    [string]$FabricBuild,
    [ValidateRange(1,32)][int]$Jobs=6,
    [switch]$RunLlama,
    [switch]$RebuildVulkan,
    [string]$Engine,
    [string]$Model,
    [string]$Map,
    [ValidateRange(1,256)][int]$GpuLayers=31
)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot -Parent
if(!$RctBuild){$RctBuild=Join-Path $root 'build\rct'}
if(!$FabricBuild){$FabricBuild=Join-Path $root 'build\storage-array'}
function Check([string]$stage){if($LASTEXITCODE -ne 0){throw "$stage failed ($LASTEXITCODE)"}}
if(!(Test-Path (Join-Path $RctBuild 'CMakeCache.txt'))){throw 'Supply the existing pinned CUDA RCT CMake build with -RctBuild.'}
cmake -S (Join-Path $root 'native\memory-fabric') -B $FabricBuild -DROOTS_MEMORY_FABRIC_CUDA=ON -DROOTS_MEMORY_FABRIC_VULKAN=ON
Check 'Storage array configure'
cmake --build $FabricBuild --config Release --target roots-storage-array-pipe-check roots-cuda-destination-check roots-memory-fabric-vulkan-check --parallel $Jobs
Check 'Storage array build'
ctest --test-dir $FabricBuild -C Release -R 'memory-fabric-(storage-array-pipe|cuda-destination|vulkan-hardware)$' --output-on-failure -V
Check 'Storage array contract'
cmake --build $RctBuild --config Release --target roots-rct roots-array-graph-check --parallel $Jobs
Check 'RCT and CUDA graph build'
$graph=Join-Path $RctBuild 'Release\roots-array-graph-check.exe'
if(!(Test-Path $graph)){$graph=Join-Path $RctBuild 'roots-array-graph-check.exe'}
if(!(Test-Path $graph)){throw 'CUDA graph executable not found'}
& $graph
Check 'CUDA graph'
if(!$RunLlama){return}
if(!$Model -or !$Map){throw 'RunLlama requires the original GGUF and its original (not RCT-packed) RootsMap.'}
if(!(Test-Path $Model) -or !(Test-Path $Map)){throw 'Original model or RootsMap missing.'}
if((Get-Content -LiteralPath $Map -TotalCount 1) -notmatch '^ROOTS_STRIPE_1 '){throw 'Vulkan llama requires an original, non-compact RootsMap.'}
if($RebuildVulkan){
    # Rebuild only the Vulkan engine via the existing pinned build script.
    # The RCT build uses a different, clean upstream checkout.
    & (Join-Path $PSScriptRoot 'Build-PoeticQuest.ps1') -Backend Vulkan -Jobs $Jobs
    if(!$Engine){$Engine=Join-Path $env:LOCALAPPDATA 'Roots\engines\llama-quest-b11960-vulkan-build\bin\Release\llama-server.exe'}
}
if(!$Engine -or !(Test-Path $Engine)){throw 'Supply the rebuilt Roots Vulkan llama-server.exe with -Engine (or use -RebuildVulkan).'}
$runner=Join-Path $root 'tests\devstral-striped-smoke.py'
$run=@('--engine',$Engine,'--model',$Model,'--map',$Map,'--placement','native','--device','Vulkan0',
    '--gpu-layers',"$GpuLayers",'--striped-cpu','--shared-storage','--early-range-acquire','--early-async-acquire',
    '--early-gpu-worker','--early-gpu-resident','--load-order','layer-fine','--storage-depth','8',
    '--storage-chunk-kib','65536','--storage-inflight-mib','512','--striped-schedule','adaptive',
    '--threads','20','--threads-batch','24','--context','2048','--tokens','96','--gpu-timestamps','--inference-timestamps')
# Diagnostic run compares actual early layer outputs to the ordinary graph.
python $runner @run
Check 'Early llama graph comparison'
# Separate reuse run leaves the normal KV admission checks intact.
python $runner @run --early-prefix-compact
Check 'Early llama prefix reuse'
