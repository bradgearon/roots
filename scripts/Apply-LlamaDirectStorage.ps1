param([Parameter(Mandatory=$true)][string]$SourceDir)
$ErrorActionPreference = "Stop"
$source = (Resolve-Path $SourceDir).Path
$head=git -C $source rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $head -ne '8642541b255bfb5dc39cd351a178be09013a55d6') { throw 'DirectStorage requires pinned b11960 source.' }
$native = Join-Path (Split-Path -Parent $PSScriptRoot) "native/llama-directstorage"
function Replace-Once([string]$text,[string]$from,[string]$to) {
    $text=$text.Replace([string][char]13,''); $from=$from.Replace([string][char]13,''); $to=$to.Replace([string][char]13,'')
    $first=$text.IndexOf($from,[StringComparison]::Ordinal)
    if ($first -lt 0 -or $text.IndexOf($from,$first+$from.Length,[StringComparison]::Ordinal) -ge 0) {
        throw "Unsupported llama.cpp loader source: anchor absent or ambiguous: $from"
    }
    return $text.Substring(0,$first)+$to+$text.Substring($first+$from.Length)
}
$utf8 = [System.Text.UTF8Encoding]::new($false)
$loader = Join-Path $source "src/llama-model-loader.cpp"
$cmake = Join-Path $source "src/CMakeLists.txt"
$s = [IO.File]::ReadAllText($loader).Replace("`r`n","`n")
$c = [IO.File]::ReadAllText($cmake).Replace("`r`n","`n")
if (!$s.Contains('WDS_LLAMA_DIRECTSTORAGE')) {
    $s = Replace-Once $s '#include "llama-model-loader.h"' @'
#include "llama-model-loader.h"
#ifdef WDS_LLAMA_DIRECTSTORAGE
#include "wds-directstorage-loader.h"
#endif
'@
    $s = Replace-Once $s '    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;' @'
#ifdef WDS_LLAMA_DIRECTSTORAGE
    wds_directstorage_loader directstorage;
#endif
    std::vector<std::future<std::pair<ggml_tensor *, bool>>> validation_result;
'@
    $s = Replace-Once $s '        if (from_mapping) {' @'
#ifdef WDS_LLAMA_DIRECTSTORAGE
        // The native loader has already validated the GGUF weight offset and byte length.
        // Leave mapped/lazy/validated/host/split tensors on the existing code path.
        if (!from_mapping && !check_tensors && directstorage.load(*files.at(weight->idx), weight->offs, cur, n_size)) {
            size_done += n_size;
            continue;
        }
#endif
        if (from_mapping) {
'@
}
if (!$s.Contains('WDS loader v2:')) {
    $s = Replace-Once $s @'
#ifdef WDS_LLAMA_DIRECTSTORAGE
        // The native loader has already validated the GGUF weight offset and byte length.
        // Leave mapped/lazy/validated/host/split tensors on the existing code path.
        if (!from_mapping && !check_tensors && directstorage.load(*files.at(weight->idx), weight->offs, cur, n_size)) {
            size_done += n_size;
            continue;
        }
#endif
        if (from_mapping) {
'@ @'
#ifdef WDS_LLAMA_DIRECTSTORAGE
        // WDS loader v2: staged reads use normal mapped model allocation.
        // Do not intercept lazy tensors or mix with native async uploads.
        if (!check_tensors && !lazy.has(cur) && weight->tensor &&
                ggml_nbytes(weight->tensor) == n_size && weight->tensor->type == cur->type &&
                cur->buffer && cur->data && !ggml_backend_buffer_is_host(cur->buffer)) {
            const void * reference = from_mapping
                ? static_cast<const uint8_t *>(mappings.at(weight->idx)->addr()) + weight->offs
                : nullptr;
            if (directstorage.load(*files.at(weight->idx), weight->offs, cur, n_size, reference)) {
                size_done += n_size;
                continue;
            }
        }
#endif
        if (from_mapping) {
'@
}
if (!$c.Contains('include(wds-directstorage.cmake)')) {
    $c += "`ninclude(wds-directstorage.cmake)`n"
}
foreach($name in @("wds-directstorage-loader.h","wds-directstorage-loader.cpp","wds-directstorage.cmake")) {
    Copy-Item (Join-Path $native $name) (Join-Path $source "src/$name") -Force
}
[IO.File]::WriteAllText($loader,$s,$utf8)
[IO.File]::WriteAllText($cmake,$c,$utf8)
Write-Host "DirectStorage native loader integration applied."

# Scope the shared allocator to real model weights. The backend keeps the
# usual CUDA buffer type/interface; no ABI changes to tensors or scheduler.
$model = Join-Path $source "src/llama-model.cpp"
$cuda = Join-Path $source "ggml/src/ggml-cuda/ggml-cuda.cu"
$cudaCmake = Join-Path $source "ggml/src/ggml-cuda/CMakeLists.txt"
$m = [IO.File]::ReadAllText($model)
$g = [IO.File]::ReadAllText($cuda)
$gc = [IO.File]::ReadAllText($cudaCmake)
if (!$m.Contains('wds_directstorage_weight_scope')) {
    $m = Replace-Once $m '#include "llama-model-loader.h"' @'
#include "llama-model-loader.h"
#ifdef WDS_LLAMA_DIRECTSTORAGE
#include "wds-directstorage-loader.h"
#endif
'@
    $m = Replace-Once $m '                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer' @'
#ifdef WDS_LLAMA_DIRECTSTORAGE
                wds_directstorage_weight_scope weight_scope(dev, buft, ml.files,
                    !ml.use_mmap && !ctx_key.lazy && !ml.check_tensors && !use_mlock);
#endif
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
'@
}
if (!$g.Contains('WDS_LLAMA_DIRECTSTORAGE_FINAL')) {
    $g = Replace-Once $g '#include "ggml-backend-impl.h"' @'
#include "ggml-backend-impl.h"
#ifdef WDS_LLAMA_DIRECTSTORAGE_FINAL
#include "wds-shared-weight.h"
static thread_local bool wds_cuda_weight_scope = false;
static bool wds_cuda_set_weight_scope(bool enabled) {
    const bool previous = wds_cuda_weight_scope;
    wds_cuda_weight_scope = enabled;
    return previous;
}
#endif
'@
    $g = Replace-Once $g '    ~ggml_backend_cuda_buffer_context() {' @'
#ifdef WDS_LLAMA_DIRECTSTORAGE_FINAL
    wds_shared_weight * shared_weight = nullptr;
#endif
    ~ggml_backend_cuda_buffer_context() {
#ifdef WDS_LLAMA_DIRECTSTORAGE_FINAL
        if (shared_weight) {
            wds_shared_weight_destroy(shared_weight);
            return;
        }
#endif
'@
    $g = Replace-Once $g '    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);' @'
#ifdef WDS_LLAMA_DIRECTSTORAGE_FINAL
    // No virtual CUDA devices, no generic compute allocations, no second backing store.
    if (wds_cuda_weight_scope &&
        ggml_cuda_info().device_count == ggml_cuda_info().physical_device_count &&
        ggml_cuda_info().devices[buft_ctx->device].physical_device == buft_ctx->device) {
        std::unique_ptr<wds_shared_weight, decltype(&wds_shared_weight_destroy)> shared(
            wds_shared_weight_create(buft_ctx->device, size, &dev_ptr), wds_shared_weight_destroy);
        if (shared) {
            auto * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);
            ctx->shared_weight = shared.release();
            GGML_LOG_INFO("%s: DirectStorage final CUDA weight allocation %.2f MiB on device %d\n",
                __func__, size / 1024.0 / 1024.0, buft_ctx->device);
            return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
        }
        (void)cudaGetLastError();
    }
#endif
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
'@
    $g = Replace-Once $g 'static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {' @'
#ifdef WDS_LLAMA_DIRECTSTORAGE_FINAL
static void * wds_cuda_shared_weight_resource(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_cuda(buffer)) return nullptr;
    auto * ctx = static_cast<ggml_backend_cuda_buffer_context *>(buffer->context);
    return wds_shared_weight_resource(ctx->shared_weight);
}
#endif
static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
#ifdef WDS_LLAMA_DIRECTSTORAGE_FINAL
    if (strcmp(name, "wds_cuda_weight_allocation_scope_v1") == 0) return (void *)wds_cuda_set_weight_scope;
    if (strcmp(name, "wds_cuda_shared_weight_resource_v1") == 0) return (void *)wds_cuda_shared_weight_resource;
#endif
'@
}
if (!$gc.Contains('WDS_LLAMA_DIRECTSTORAGE_FINAL')) {
    $gc += @'

if(WIN32 AND GGML_CUDA AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND WDS_DIRECTSTORAGE_SDK)
    target_sources(ggml-cuda PRIVATE wds-shared-weight.cpp)
    target_compile_definitions(ggml-cuda PRIVATE WDS_LLAMA_DIRECTSTORAGE_FINAL=1)
    target_link_libraries(ggml-cuda PRIVATE d3d12 dxgi)
endif()
'@
}
foreach($name in @("wds-shared-weight.h","wds-shared-weight.cpp")) {
    Copy-Item (Join-Path $native $name) (Join-Path $source "ggml/src/ggml-cuda/$name") -Force
}
[IO.File]::WriteAllText($model,$m,$utf8)
[IO.File]::WriteAllText($cuda,$g,$utf8)
[IO.File]::WriteAllText($cudaCmake,$gc,$utf8)
Write-Host "DirectStorage final CUDA allocator integration applied."

$arg=Join-Path $source 'common/arg.cpp'
$common=Join-Path $source 'common/CMakeLists.txt'
$a=[IO.File]::ReadAllText($arg)
$cc=[IO.File]::ReadAllText($common)
if (!$a.Contains('wds-directstorage-cuda-v1') -and !$a.Contains('wds-directstorage-cuda-v2')) {
    $a=Replace-Once $a '        "- dio: use DirectIO if available\n",' @'
        "- dio: use DirectIO if available\n"
#ifdef WDS_ROOTS_DIRECTSTORAGE_CAPABILITY
        "wds-directstorage-cuda-v1: native CUDA weight loading with WDS_LLAMA_DIRECTSTORAGE=1\n"
#endif
        ,
'@
}
if (!$cc.Contains('WDS_ROOTS_DIRECTSTORAGE_CAPABILITY')) {
    $cc+=@'

if(WIN32 AND GGML_CUDA AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND WDS_DIRECTSTORAGE_SDK)
    target_compile_definitions(llama-common PRIVATE WDS_ROOTS_DIRECTSTORAGE_CAPABILITY=1)
endif()
'@
}
$a=$a.Replace('wds-directstorage-cuda-v1','wds-directstorage-cuda-v2')
if (!$a.Contains('wds-gds-probe-v1')) {
    $a=Replace-Once $a 'wds-directstorage-cuda-v2: native CUDA weight loading with WDS_LLAMA_DIRECTSTORAGE=1\n' 'wds-directstorage-cuda-v2: native CUDA weight loading with WDS_LLAMA_DIRECTSTORAGE=1\nwds-gds-probe-v1: read-only CUDA driver and NVMe probe with WDS_LLAMA_GDS_PROBE=1 (not a storage DMA backend)\n'
}
[IO.File]::WriteAllText($arg,$a,$utf8)
[IO.File]::WriteAllText($common,$cc,$utf8)
