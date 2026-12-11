param([Parameter(Mandatory=$true)][string]$SourceDir)
$ErrorActionPreference='Stop'
$source=(Resolve-Path $SourceDir).Path
$head=git -C $source rev-parse HEAD
if($LASTEXITCODE -ne 0 -or $head -ne '8642541b255bfb5dc39cd351a178be09013a55d6'){throw 'Vulkan BAR requires pinned b11960.'}
$native=Join-Path (Split-Path $PSScriptRoot -Parent) 'native/llama-vulkan-bar'
$utf8=[Text.UTF8Encoding]::new($false)
# Avoid invalidating unchanged native sources (especially the Vulkan
# backend include) on every incremental engine rebuild.
function Copy-Changed([string]$from,[string]$to){
    if (!(Test-Path -LiteralPath $to) -or (Get-FileHash -LiteralPath $from -Algorithm SHA256).Hash -ne (Get-FileHash -LiteralPath $to -Algorithm SHA256).Hash) {
        Copy-Item -LiteralPath $from -Destination $to -Force
    }
}
function Replace-One([string]$s,[string]$a,[string]$b){
    $s=$s.Replace([string][char]13,'');$a=$a.Replace([string][char]13,'');$b=$b.Replace([string][char]13,'')
    if([regex]::Matches($s,[regex]::Escape($a)).Count -ne 1){throw "Vulkan BAR anchor mismatch: $a"}
    return $s.Replace($a,$b)
}
function Edit-Source([string]$relative,[string]$marker,[scriptblock]$edit){
    $path=Join-Path $source $relative
    $s=[IO.File]::ReadAllText($path).Replace([string][char]13,'')
    if(!$s.Contains($marker)){
        $out=& $edit $s
        if(!$out.Contains($marker)){throw "Missing Vulkan BAR marker: $relative"}
        [IO.File]::WriteAllText($path,$out,$utf8)
    }
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan-types.h' 'bool wds_owned_allocation = false;' {
    param($s)
    Replace-One $s 'struct ggml_backend_vk_buffer_context {' @'
struct ggml_backend_vk_buffer_context {
    bool wds_owned_allocation = false;
'@
}
$vkPath=Join-Path $source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp'
$v=[IO.File]::ReadAllText($vkPath).Replace([string][char]13,'')
$inc='#include "wds-vulkan-bar-backend.inc"'
if(!$v.Contains($inc)){
    if($v.Contains('wds_vk_bar_read_v1')){
        # Migrate the old inline block, using exact boundaries.
        $first=$v.IndexOf('#ifdef _WIN32'+[char]10+'// Private load-time callback on an actual Vulkan-owned mapping, never on')
        $last=$v.IndexOf('static const struct ggml_backend_reg_i ggml_backend_vk_reg_i = {',$first)
        if($first -lt 0 -or $last -le $first){throw 'Cannot upgrade previous Vulkan adapter; use clean pinned source.'}
        $v=$v.Substring(0,$first)+$inc+[char]10+[char]10+$v.Substring($last)
    }else{
        $v=Replace-One $v '    ggml_backend_vk_buffer_context * bufctx = new ggml_backend_vk_buffer_context(ctx->device, std::move(dev_buffer), ctx->name);' @'
    ggml_backend_vk_buffer_context * bufctx = new ggml_backend_vk_buffer_context(ctx->device, std::move(dev_buffer), ctx->name);
    bufctx->wds_owned_allocation = true;
'@
        $v=Replace-One $v 'static const struct ggml_backend_reg_i ggml_backend_vk_reg_i = {' ($inc+[char]10+[char]10+'static const struct ggml_backend_reg_i ggml_backend_vk_reg_i = {')
        $v=Replace-One $v '    /* .get_proc_address = */ NULL,' @'
#ifdef _WIN32
    /* .get_proc_address = */ wds_vk_reg_proc,
#else
    /* .get_proc_address = */ NULL,
#endif
'@
    }
    [IO.File]::WriteAllText($vkPath,$v,$utf8)
}
# Force the actual backend translation unit to change for v7, even
# on incremental Visual Studio builds of a previously patched source.
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// WDS_VULKAN_POOL_BACKEND_V7' {
    param($s)
    Replace-One $s '#include "wds-vulkan-bar-backend.inc"' @'
 // WDS_VULKAN_POOL_BACKEND_V7
#include "wds-vulkan-bar-backend.inc"
'@
}
Copy-Changed (Join-Path $native 'wds-vulkan-bar-backend.inc') (Join-Path $source 'ggml/src/ggml-vulkan/wds-vulkan-bar-backend.inc')
Edit-Source 'src/llama-model-loader.cpp' 'vulkan_bar.enqueue(' {
    param($s)
    $old=@'
#ifdef WDS_LLAMA_VULKAN_BAR
        if (from_mapping && !lmlocks && !check_tensors && !lazy.has(cur) && weight->tensor &&
                ggml_nbytes(weight->tensor) == n_size && weight->tensor->type == cur->type &&
                cur->buffer && cur->data && !ggml_backend_buffer_is_host(cur->buffer)) {
            const void * reference = static_cast<const uint8_t *>(mappings.at(weight->idx)->addr()) + weight->offs;
            if (vulkan_bar.load(*files.at(weight->idx),weight->offs,cur,n_size,reference)) {
                size_done += n_size;
                continue;
            }
        }
#endif
        if (from_mapping) {
'@
    $new=@'
#ifdef WDS_LLAMA_VULKAN_BAR
        if (from_mapping && !lmlocks && !check_tensors && !lazy.has(cur) && weight->tensor &&
                ggml_nbytes(weight->tensor) == n_size && weight->tensor->type == cur->type &&
                cur->buffer && cur->data && !ggml_backend_buffer_is_host(cur->buffer)) {
            const void * reference = static_cast<const uint8_t *>(mappings.at(weight->idx)->addr()) + weight->offs;
            if (vulkan_bar.enqueue(*files.at(weight->idx),weight->offs,cur,n_size,reference,size_done)) {
                continue;
            }
        }
        // Preserve ordering with every noneligible upstream tensor load.
        size_done += vulkan_bar.flush();
#endif
        if (from_mapping) {
'@
    if($s.Contains('vulkan_bar.load(')){
        $s=Replace-One $s $old $new
    }else{
        $s=Replace-One $s '#include "llama-model-loader.h"' @'
#include "llama-model-loader.h"
#ifdef WDS_LLAMA_VULKAN_BAR
#include "wds-vulkan-bar-loader.h"
#endif
'@
        $s=Replace-One $s '    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;' @'
#ifdef WDS_LLAMA_VULKAN_BAR
    wds_vulkan_bar_loader vulkan_bar;
#endif
    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;
'@
        $s=Replace-One $s '        if (from_mapping) {' $new
    }
    # Flush before final validation, progress completion, unmap and cleanup.
    $s=Replace-One $s '    // free temporary resources used for async uploads' @'
#ifdef WDS_LLAMA_VULKAN_BAR
    size_done += vulkan_bar.flush();
#endif
    // free temporary resources used for async uploads
'@
    $s
}
# Migrate both fresh and already patched b11960 builds. This marker
# describes a runtime diagnostic in llama.dll, not only a help string.
Edit-Source 'src/llama-model-loader.cpp' 'vulkan_bar.context(' {
    param($s)
    $s=Replace-One $s '    wds_vulkan_bar_loader vulkan_bar;' @'
    wds_vulkan_bar_loader vulkan_bar;
    vulkan_bar.context(use_mmap,lmlocks!=nullptr,check_tensors);
'@
    Replace-One $s @'
        // Preserve ordering with every noneligible upstream tensor load.
        size_done += vulkan_bar.flush();
'@ @'
        // Preserve ordering with every noneligible upstream tensor load.
        vulkan_bar.rejected_by_hook();
        size_done += vulkan_bar.flush();
'@
}
# Revert the v4 header-layout change on an already patched checkout.
# A clean source never acquires that field.
$loaderHeader=Join-Path $source 'src/llama-model-loader.h'
$h=[IO.File]::ReadAllText($loaderHeader).Replace([string][char]13,'')
if($h.Contains('wds_storage_extents;')){
    $h=Replace-One $h @'
#include "llama-mmap.h"
#include "wds-vulkan-bar-loader.h"
'@ '#include "llama-mmap.h"'
    $h=Replace-One $h @'
    llama_files files;
    std::unordered_map<const ggml_tensor *,wds_nvme_extent> wds_storage_extents;
'@ '    llama_files files;'
    [IO.File]::WriteAllText($loaderHeader,$h,$utf8)
}
$loaderPath=Join-Path $source 'src/llama-model-loader.cpp'
$loaderText=[IO.File]::ReadAllText($loaderPath).Replace([string][char]13,'')
if($loaderText.Contains('wds_storage_extents.find(cur)')){
    $loaderText=Replace-One $loaderText @'
            const auto storage_extent = wds_storage_extents.find(cur);
            if (vulkan_bar.enqueue(*files.at(weight->idx),weight->offs,cur,n_size,reference,size_done,
                    storage_extent == wds_storage_extents.end() ? nullptr : &storage_extent->second)) {
'@ '            if (vulkan_bar.enqueue(*files.at(weight->idx),weight->offs,cur,n_size,reference,size_done)) {'
    [IO.File]::WriteAllText($loaderPath,$loaderText,$utf8)
}

Edit-Source 'src/llama-model.cpp' 'wds_vulkan_bar_enabled()' {
    param($s)
    $s=Replace-One $s '#include "llama-model-loader.h"' @'
#include "llama-model-loader.h"
#ifdef WDS_LLAMA_VULKAN_BAR
#include "wds-vulkan-bar-loader.h"
#endif
'@
    Replace-One $s '    ml.init_mappings(true, use_mlock ? &pimpl->mlock_mmaps : nullptr);' @'
#ifdef WDS_LLAMA_VULKAN_BAR
    ml.init_mappings(!wds_vulkan_bar_enabled() || use_mlock, use_mlock ? &pimpl->mlock_mmaps : nullptr);
#else
    ml.init_mappings(true, use_mlock ? &pimpl->mlock_mmaps : nullptr);
#endif
'@
}
Edit-Source 'src/llama-model.cpp' 'wds_vulkan_bar_allocate(ml' {
    param($s)
    # Insert a new branch between imported host mappings and the
    # ordinary allocation path. This avoids changing upstream ownership.
    Replace-One $s @'
        } else {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc) {
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
        } else if (!ctx_key.lazy && !use_mlock && wds_vulkan_bar_allocate(ml,ctx,buft,bufs)) {
            // Already allocated and bound using private sector envelopes.
#endif
        } else {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc) {
'@
}
Edit-Source 'src/llama-model.cpp' 'wds_sector_scope storage_scope;' {
    param($s)
    Replace-One $s 'bool llama_model_base::load_tensors(llama_model_loader & ml) {' @'
bool llama_model_base::load_tensors(llama_model_loader & ml) {
#ifdef WDS_LLAMA_VULKAN_BAR
    wds_sector_scope storage_scope;
#endif
'@
}
# Synchronous tracing before/after the metadata constructor. It is
# available even when experimental storage itself is disabled.
Edit-Source 'src/llama.cpp' 'wds_vulkan_trace("metadata constructor begin")' {
    param($s)
    $s=Replace-One $s '#include "llama-model-loader.h"' @'
#include "llama-model-loader.h"
#ifdef WDS_LLAMA_VULKAN_BAR
#include "wds-vulkan-bar-loader.h"
#endif
'@
    $s=Replace-One $s '        llama_model_loader ml(metadata, set_tensor_data, set_tensor_data_ud, fname, splits, file, params.load_mode,' @'
#ifdef WDS_LLAMA_VULKAN_BAR
        wds_vulkan_trace("metadata constructor begin");
#endif
        llama_model_loader ml(metadata, set_tensor_data, set_tensor_data_ud, fname, splits, file, params.load_mode,
'@
    Replace-One $s '        ml.lazy.mode = params.lazy_mode;' @'
#ifdef WDS_LLAMA_VULKAN_BAR
        wds_vulkan_trace("metadata constructor complete");
#endif
        ml.lazy.mode = params.lazy_mode;
'@
}
Edit-Source 'src/CMakeLists.txt' 'wds-vulkan-bar-loader.cpp' {
    param($s)
    $s+@'

if(WIN32 AND GGML_VULKAN AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    target_sources(llama PRIVATE "${CMAKE_CURRENT_LIST_DIR}/wds-vulkan-bar-loader.cpp")
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/wds-vulkan-bar-loader.cpp" PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    target_compile_definitions(llama PRIVATE WDS_LLAMA_VULKAN_BAR=1)
endif()
'@
}
Edit-Source 'common/CMakeLists.txt' 'WDS_ROOTS_VULKAN_BAR_CAPABILITY' {
    param($s)
    $s+@'

if(WIN32 AND GGML_VULKAN AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    target_compile_definitions(llama-common PRIVATE WDS_ROOTS_VULKAN_BAR_CAPABILITY=1)
endif()
'@
}
Edit-Source 'common/arg.cpp' 'wds-vulkan-bar-v2' {
    param($s)
    if($s.Contains('wds-vulkan-bar-v1')){
        Replace-One $s 'wds-vulkan-bar-v1: experimental NVIDIA Vulkan mapped weights with WDS_LLAMA_VULKAN_BAR=1' 'wds-vulkan-bar-v2: experimental portable Vulkan NVMe weights with WDS_LLAMA_VULKAN_BAR=1'
        return
    }
    Replace-One $s '        "- dio: use DirectIO if available\n"' @'
        "- dio: use DirectIO if available\n"
#ifdef WDS_ROOTS_VULKAN_BAR_CAPABILITY
        "wds-vulkan-bar-v2: experimental portable Vulkan NVMe weights with WDS_LLAMA_VULKAN_BAR=1\n"
#endif
'@
}
Edit-Source 'common/arg.cpp' 'wds-vulkan-bar-fast-v3' {
    param($s)
    Replace-One $s 'wds-vulkan-bar-v2: experimental portable Vulkan NVMe weights with WDS_LLAMA_VULKAN_BAR=1\n' 'wds-vulkan-bar-v2: experimental portable Vulkan NVMe weights with WDS_LLAMA_VULKAN_BAR=1\nwds-vulkan-bar-fast-v3: optional GPU readback (WDS_LLAMA_VULKAN_BAR_VERIFY=1), explicit experimental fast load\n'
}
Edit-Source 'common/arg.cpp' 'wds-vulkan-sector-v4' {
    param($s)
    Replace-One $s 'wds-vulkan-bar-fast-v3: optional GPU readback (WDS_LLAMA_VULKAN_BAR_VERIFY=1), explicit experimental fast load\n' 'wds-vulkan-bar-fast-v3: optional GPU readback (WDS_LLAMA_VULKAN_BAR_VERIFY=1), explicit experimental fast load\nwds-vulkan-sector-v4: GGUF-indexed private sector weight slots (WDS_NVME_SECTOR_LAYOUT=0 disables)\n'
}
Edit-Source 'common/arg.cpp' 'wds-vulkan-stream-v5' {
    param($s)
    Replace-One $s 'wds-vulkan-sector-v4: GGUF-indexed private sector weight slots (WDS_NVME_SECTOR_LAYOUT=0 disables)\n' 'wds-vulkan-sector-v4: GGUF-indexed sector weight slots (WDS_NVME_SECTOR_LAYOUT=0 disables)\nwds-vulkan-stream-v5: whole-context queued reads and shared sectors (WDS_NVME_STREAM=0 WDS_NVME_PACK_SECTORS=0 restores private batches)\n'
}
# Keep the pool API opt-in and confined to private model ownership. No
# changes to llama_model_loader's layout and no backend-wide free hook.
Edit-Source 'src/llama-model.cpp' 'uint64_t wds_pool_session_id = 0;' {
    param($s)
    $s=Replace-One $s '    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;' @'
    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;
#ifdef WDS_LLAMA_VULKAN_BAR
    uint64_t wds_pool_session_id = 0;
    bool wds_pool_ready = false;
    std::vector<ggml_backend_buffer_t> wds_pool_weights;
#endif
'@
    $s=Replace-One $s @'
llama_model::~llama_model() {
    for (auto * lora : loras) {
        delete lora;
    }
}
'@ @'
llama_model::~llama_model() {
    for (auto * lora : loras) {
        delete lora;
    }
#ifdef WDS_LLAMA_VULKAN_BAR
    if (pimpl && pimpl->wds_pool_ready && pimpl->wds_pool_session_id &&
        pimpl->wds_pool_session_id == wds_vulkan_pool_session()) {
        for (auto & entry : pimpl->ctxs_bufs) {
            for (auto & buf : entry.second) {
                if (std::find(pimpl->wds_pool_weights.begin(),pimpl->wds_pool_weights.end(),buf.get()) !=
                    pimpl->wds_pool_weights.end())
                    wds_vulkan_pool_recycle(pimpl->wds_pool_session_id,buf);
            }
        }
    }
#endif
}
'@
    $s=Replace-One $s '    wds_sector_scope storage_scope;' @'
    wds_sector_scope storage_scope;
    pimpl->wds_pool_session_id = wds_vulkan_pool_session();
'@
    $s=Replace-One $s '            // Already allocated and bound using private sector envelopes.' @'
            // Already allocated and bound using sector envelopes.
            if (pimpl->wds_pool_session_id)
                for (const auto & b : bufs) pimpl->wds_pool_weights.push_back(b.get());
'@
    $s=Replace-One $s '    // print memory requirements per buffer type' @'
#ifdef WDS_LLAMA_VULKAN_BAR
    // Idle buffers not consumed by the new model must not compete with
    // its context, KV cache, or workspace allocations.
    wds_vulkan_pool_trim_unused(pimpl->wds_pool_session_id);
#endif
    // print memory requirements per buffer type
'@
    Replace-One $s @'
    load_tensors_hadamard();

    return true;
'@ @'
    load_tensors_hadamard();
#ifdef WDS_LLAMA_VULKAN_BAR
    pimpl->wds_pool_ready = true;
#endif

    return true;
'@
}
# Migration for existing v6 model source. Record the ownership gate
# even when it rejects all buffers, not just successful returns.
Edit-Source 'src/llama-model.cpp' 'WDS Vulkan pool release:' {
    param($s)
    $s=Replace-One $s @'
    if (pimpl && pimpl->wds_pool_ready && pimpl->wds_pool_session_id &&
        pimpl->wds_pool_session_id == wds_vulkan_pool_session()) {
'@ @'
    if (pimpl && pimpl->wds_pool_session_id) {
        std::fprintf(stderr,"WDS Vulkan pool release: model_session=%llu current_session=%llu ready=%d tracked=%zu contexts=%zu\n",
            (unsigned long long)pimpl->wds_pool_session_id,(unsigned long long)wds_vulkan_pool_session(),
            int(pimpl->wds_pool_ready),pimpl->wds_pool_weights.size(),pimpl->ctxs_bufs.size());
        std::fflush(stderr);
    }
    if (pimpl && pimpl->wds_pool_ready && pimpl->wds_pool_session_id &&
        pimpl->wds_pool_session_id == wds_vulkan_pool_session()) {
'@
    $s=Replace-One $s @'
                if (std::find(pimpl->wds_pool_weights.begin(),pimpl->wds_pool_weights.end(),buf.get()) !=
                    pimpl->wds_pool_weights.end())
                    wds_vulkan_pool_recycle(pimpl->wds_pool_session_id,buf);
'@ @'
                if (std::find(pimpl->wds_pool_weights.begin(),pimpl->wds_pool_weights.end(),buf.get()) !=
                    pimpl->wds_pool_weights.end()) {
                    wds_vulkan_pool_recycle(pimpl->wds_pool_session_id,buf);
                }
'@
    $s
}
Edit-Source 'src/CMakeLists.txt' 'add_executable(roots-vulkan-residency-check' {
    param($s)
    $s+@'

if(WIN32 AND GGML_VULKAN AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    add_executable(roots-vulkan-residency-check EXCLUDE_FROM_ALL wds-vulkan-residency-check.cpp)
    target_compile_features(roots-vulkan-residency-check PRIVATE cxx_std_17)
    target_link_libraries(roots-vulkan-residency-check PRIVATE llama ggml)
endif()
'@
}
foreach($name in @('wds-vulkan-bar-loader.h','wds-vulkan-bar-loader.cpp','wds-sector-layout.h','wds-vulkan-pool-api.h','wds-vulkan-residency-check.cpp')){
    Copy-Changed (Join-Path $native $name) (Join-Path $source "src/$name")
}
Copy-Changed (Join-Path (Split-Path $native -Parent) 'windows-nvme-bar/wds-overlapped-read.h') (Join-Path $source 'src/wds-overlapped-read.h')
Write-Host 'Applied pinned portable Windows Vulkan NVMe weight-read adapter with bounded overlapped I/O.'
