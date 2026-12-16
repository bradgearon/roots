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
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan-types.h' 'inline thread_local bool wds_concurrent_weight_scope' {
    param($s)
    Replace-One $s 'struct vk_buffer_struct {' @'
#ifdef _WIN32
inline thread_local bool wds_concurrent_weight_scope = false;
#endif
struct vk_buffer_struct {
#ifdef _WIN32
    bool wds_concurrent_weight = false;
#endif
'@
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp' 'buf->wds_concurrent_weight = true;' {
    param($s)
    Replace-One $s '    vk::ExternalMemoryBufferCreateInfo external_memory_bci;' @'
#ifdef _WIN32
    uint32_t weight_families[2]{};
    if (wds_concurrent_weight_scope && device->compute_queue && device->transfer_queue) {
        weight_families[0]=device->compute_queue->queue_family_index;
        weight_families[1]=device->transfer_queue->queue_family_index;
        if (weight_families[0]!=weight_families[1]) {
            buffer_create_info.sharingMode=vk::SharingMode::eConcurrent;
            buffer_create_info.queueFamilyIndexCount=2;
            buffer_create_info.pQueueFamilyIndices=weight_families;
            buf->wds_concurrent_weight = true;
        }
    }
#endif
    vk::ExternalMemoryBufferCreateInfo external_memory_bci;
'@
}
# Opt-in strict memory selection only while the existing sector-weight
# allocator holds its thread-local scope. Ordinary KV/scratch allocations
# keep upstream ReBAR preference. Never mutate the device-wide policy.
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp' 'static bool wds_vk_weight_local_only()' {
    param($s)
    $s=Replace-One $s 'static std::vector<uint32_t> ggml_vk_find_memory_properties(' @'
#ifdef _WIN32
static bool wds_vk_weight_local_only() {
    const char * value = std::getenv("WDS_NVME_WEIGHT_LOCAL_ONLY");
    return wds_concurrent_weight_scope && value && value[0] == '1' && value[1] == '\0';
}
#endif
static std::vector<uint32_t> ggml_vk_find_memory_properties(
'@
    # The preceding replacement ends at the opening parenthesis. Keep
    # the remainder of the original parameter list intact.
    $s=Replace-One $s '        vk::MemoryType memory_type = mem_props->memoryTypes[i];' @'
        vk::MemoryType memory_type = mem_props->memoryTypes[i];
#ifdef _WIN32
        if (wds_vk_weight_local_only() &&
            (!(memory_type.propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal) ||
             (memory_type.propertyFlags & vk::MemoryPropertyFlagBits::eHostVisible))) {
            continue;
        }
#endif
'@
    $s=Replace-One $s '        if (device->prefer_host_memory) {' @'
#ifdef _WIN32
        if (wds_vk_weight_local_only()) {
            if (device->uma) {
                throw vk::OutOfDeviceMemoryError("Roots strict local weight allocation requires discrete GPU memory");
            }
            buf = ggml_vk_create_buffer(device, size, {vk::MemoryPropertyFlagBits::eDeviceLocal});
            GGML_LOG_INFO("roots scoped weight allocation: bytes=%zu device_local=1 host_visible=0\n", size);
        } else
#endif
        if (device->prefer_host_memory) {
'@
    $s
}
# NVIDIA Q6_K single-column specialization. Keep quantization, workgroup
# width, reduction order and all multi-column pipelines unchanged.
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// ROOTS_Q6_ROWS_V1' {
    param($s)
    $s=Replace-One $s '    uint32_t rm_iq = 2 * rm_kq;' @'
    uint32_t rm_iq = 2 * rm_kq;
    // ROOTS_Q6_ROWS_V1
    uint32_t roots_q6_rows = rm_kq;
    if (device->vendor_id == VK_VENDOR_ID_NVIDIA) {
        const char * value = getenv("WDS_NVME_Q6_ROWS");
        if (value && (value[0] == '1' || value[0] == '2' || value[0] == '4') && value[1] == '\0') {
            roots_q6_rows = uint32_t(value[0] - '0');
            GGML_LOG_INFO("roots q6 vector rows: rows=%u default=%u\n", roots_q6_rows, rm_kq);
        }
    }
'@
    $s=Replace-One $s @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f32_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f32_f32", arr_dmmv_q6_k_f32_f32_len[reduc16], arr_dmmv_q6_k_f32_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {rm_kq, 1, 1}, {wg_size_subgroup16, rm_kq, i+1}, 1, true, use_subgroups16, force_subgroup_size16);
'@ @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f32_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f32_f32", arr_dmmv_q6_k_f32_f32_len[reduc16], arr_dmmv_q6_k_f32_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1}, 1, true, use_subgroups16, force_subgroup_size16);
'@
    $s=Replace-One $s @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f16_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f16_f32", arr_dmmv_q6_k_f16_f32_len[reduc16], arr_dmmv_q6_k_f16_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {rm_kq, 1, 1}, {wg_size_subgroup16, rm_kq, i+1}, 1, true, use_subgroups16, force_subgroup_size16);
'@ @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f16_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f16_f32", arr_dmmv_q6_k_f16_f32_len[reduc16], arr_dmmv_q6_k_f16_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1}, 1, true, use_subgroups16, force_subgroup_size16);
'@
    $s
}
# Q6_K decode workgroup selection uses existing compiled pipelines. Apply
# only to non-integer single-column NVIDIA paths; preserve all other routes.
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// ROOTS_Q6_WG_V1' {
    param($s)
    $s=Replace-One $s '    return b_type == GGML_TYPE_F32 ? ctx->device->pipeline_dequant_mul_mat_vec_f32_f32[dmmv_wg][a_type][num_cols-1] : ctx->device->pipeline_dequant_mul_mat_vec_f16_f32[dmmv_wg][a_type][num_cols-1];' @'
    // ROOTS_Q6_WG_V1
    if (a_type == GGML_TYPE_Q6_K && num_cols == 1 &&
        ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA &&
        ctx->device->architecture != vk_device_architecture::NVIDIA_PRE_TURING) {
        // The environment is fixed before backend initialization.
        static const int roots_q6_wg = []() {
            const char * value = getenv("WDS_NVME_Q6_WG");
            if (value && std::strcmp(value, "small") == 0) return 1;
            if (value && std::strcmp(value, "large") == 0) return 2;
            if (value && std::strcmp(value, "ffn-large") == 0) return 3;
            return 0;
        }();
        if (roots_q6_wg != 0) {
            // Log once, rather than on every token or dispatch.
            static const bool logged = []() {
                GGML_LOG_INFO("roots q6 vector workgroup: mode=%d\n", roots_q6_wg);
                return true;
            }();
            (void) logged;
            if (roots_q6_wg == 1) {
                dmmv_wg = DMMV_WG_SIZE_SUBGROUP;
            } else if (roots_q6_wg == 2 ||
                       (roots_q6_wg == 3 && m == 10240 && k == 2560)) {
                dmmv_wg = DMMV_WG_SIZE_LARGE;
            }
        }
    }
    return b_type == GGML_TYPE_F32 ? ctx->device->pipeline_dequant_mul_mat_vec_f32_f32[dmmv_wg][a_type][num_cols-1] : ctx->device->pipeline_dequant_mul_mat_vec_f16_f32[dmmv_wg][a_type][num_cols-1];
'@
    $s
}
# Experimental barrier-free scale loads. Specialization zero preserves the upstream path.
Edit-Source 'ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q6_k.comp' 'ROOTS_Q6_DIRECT_SCALES' {
    param($s)
    $s=Replace-One $s @'
shared FLOAT_TYPE sccache[2][BLOCK_SIZE/16][16];
'@ @'
layout(constant_id = 3) const uint ROOTS_Q6_DIRECT_SCALES = 0;
shared FLOAT_TYPE sccache[2][BLOCK_SIZE/16][16];
'@
    $s=Replace-One $s @'
            if (i < num_blocks_per_row)
                sccache[csel][ix][itid] = FLOAT_TYPE(data_a[ib0 + i].scales[itid]);
            barrier();
'@ @'
            if (ROOTS_Q6_DIRECT_SCALES == 0) {
                if (i < num_blocks_per_row)
                    sccache[csel][ix][itid] = FLOAT_TYPE(data_a[ib0 + i].scales[itid]);
                barrier();
            }
'@
    $s=Replace-One $s @'
        if (all_threads) {
'@ @'
        if (all_threads && ROOTS_Q6_DIRECT_SCALES == 0) {
'@
    $s=Replace-One $s @'
            temp[j][n] = fma(fma(sum[0], sccache[csel][ix][s_offset], fma(sum[1], sccache[csel][ix][s_offset + 2], fma(sum[2], sccache[csel][ix][s_offset + 4], sum[3] * sccache[csel][ix][s_offset + 6]))), d, temp[j][n]);
'@ @'
            if (ROOTS_Q6_DIRECT_SCALES != 0) {
                temp[j][n] = fma(fma(sum[0], FLOAT_TYPE(data_a[ib0 + i].scales[s_offset]), fma(sum[1], FLOAT_TYPE(data_a[ib0 + i].scales[s_offset + 2]), fma(sum[2], FLOAT_TYPE(data_a[ib0 + i].scales[s_offset + 4]), sum[3] * FLOAT_TYPE(data_a[ib0 + i].scales[s_offset + 6])))), d, temp[j][n]);
            } else {
                temp[j][n] = fma(fma(sum[0], sccache[csel][ix][s_offset], fma(sum[1], sccache[csel][ix][s_offset + 2], fma(sum[2], sccache[csel][ix][s_offset + 4], sum[3] * sccache[csel][ix][s_offset + 6]))), d, temp[j][n]);
            }
'@
    $s
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// ROOTS_Q6_DIRECT_SCALES_V1' {
    param($s)
    $s=Replace-One $s '    uint32_t roots_q6_rows = rm_kq;' @'
    uint32_t roots_q6_rows = rm_kq;
    // ROOTS_Q6_DIRECT_SCALES_V1
    const char * roots_q6_scale_env = getenv("WDS_NVME_Q6_DIRECT_SCALES");
    const uint32_t roots_q6_direct_scales =
        device->vendor_id == VK_VENDOR_ID_NVIDIA &&
        roots_q6_scale_env && std::strcmp(roots_q6_scale_env, "1") == 0 ? 1u : 0u;
    if (roots_q6_direct_scales) {
        GGML_LOG_INFO("roots q6 direct scales: enabled=1\n");
    }
'@
    $s=Replace-One $s @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f32_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f32_f32", arr_dmmv_q6_k_f32_f32_len[reduc16], arr_dmmv_q6_k_f32_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1}, 1, true, use_subgroups16, force_subgroup_size16);
'@ @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f32_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f32_f32", arr_dmmv_q6_k_f32_f32_len[reduc16], arr_dmmv_q6_k_f32_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1, i == 0 ? roots_q6_direct_scales : 0u}, 1, true, use_subgroups16, force_subgroup_size16);
'@
    $s=Replace-One $s @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f16_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f16_f32", arr_dmmv_q6_k_f16_f32_len[reduc16], arr_dmmv_q6_k_f16_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1}, 1, true, use_subgroups16, force_subgroup_size16);
'@ @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f16_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f16_f32", arr_dmmv_q6_k_f16_f32_len[reduc16], arr_dmmv_q6_k_f16_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1, i == 0 ? roots_q6_direct_scales : 0u}, 1, true, use_subgroups16, force_subgroup_size16);
'@
    $s
}
# Packed scale mode uses the existing 16-bit alias of the Q6_K block.
# Keep the 210-byte block layout, signed scale values and FMA order intact.
Edit-Source 'ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q6_k.comp' 'ROOTS_Q6_PACKED_SCALES_V1' {
    param($s)
    $s=Replace-One $s '            if (ROOTS_Q6_DIRECT_SCALES != 0) {' @'
            // ROOTS_Q6_PACKED_SCALES_V1
            if (ROOTS_Q6_DIRECT_SCALES == 2) {
                // s_offset is 0, 1, 8 or 9. Each packed word contains
                // two signed scale bytes; the four words are consecutive.
                const uint si = s_offset / 2;
                const int shift = int((s_offset & 1u) * 8u);
                const FLOAT_TYPE sc0 = FLOAT_TYPE(bitfieldExtract(int(data_a_packed16[ib0 + i].scales[si]), shift, 8));
                const FLOAT_TYPE sc1 = FLOAT_TYPE(bitfieldExtract(int(data_a_packed16[ib0 + i].scales[si + 1]), shift, 8));
                const FLOAT_TYPE sc2 = FLOAT_TYPE(bitfieldExtract(int(data_a_packed16[ib0 + i].scales[si + 2]), shift, 8));
                const FLOAT_TYPE sc3 = FLOAT_TYPE(bitfieldExtract(int(data_a_packed16[ib0 + i].scales[si + 3]), shift, 8));
                temp[j][n] = fma(fma(sum[0], sc0, fma(sum[1], sc1, fma(sum[2], sc2, sum[3] * sc3))), d, temp[j][n]);
            } else if (ROOTS_Q6_DIRECT_SCALES != 0) {
'@
    $s
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// ROOTS_Q6_PACKED_SCALES_V1' {
    param($s)
    $s=Replace-One $s @'
    const uint32_t roots_q6_direct_scales =
        device->vendor_id == VK_VENDOR_ID_NVIDIA &&
        roots_q6_scale_env && std::strcmp(roots_q6_scale_env, "1") == 0 ? 1u : 0u;
    if (roots_q6_direct_scales) {
        GGML_LOG_INFO("roots q6 direct scales: enabled=1\n");
    }
'@ @'
    // ROOTS_Q6_PACKED_SCALES_V1
    uint32_t roots_q6_direct_scales = 0;
    if (device->vendor_id == VK_VENDOR_ID_NVIDIA && roots_q6_scale_env) {
        if (std::strcmp(roots_q6_scale_env, "1") == 0) roots_q6_direct_scales = 1;
        if (std::strcmp(roots_q6_scale_env, "2") == 0) roots_q6_direct_scales = 2;
    }
    if (roots_q6_direct_scales) {
        GGML_LOG_INFO("roots q6 direct scales: enabled=1\n");
        GGML_LOG_INFO("roots q6 scale mode: mode=%u\n", roots_q6_direct_scales);
    }
'@
    $s
}
# Pair dispatch is not a gate/activation fusion: each workgroup still
# computes one projection. Preserve both outputs and the existing reduction.
Edit-Source 'ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_iface.glsl' 'ROOTS_Q6_PAIR_BINDINGS_V1' {
    param($s)
    $s=Replace-One $s 'layout (binding = 4) readonly buffer Fuse1 {D_TYPE data_fuse1[];};' @'
layout (binding = 4) readonly buffer Fuse1 {D_TYPE data_fuse1[];};
#ifdef ROOTS_Q6_PAIR_SHADER
// ROOTS_Q6_PAIR_BINDINGS_V1
layout (binding = 3) readonly buffer RootsPairA {A_TYPE roots_pair_a[];};
layout (binding = 3) readonly buffer RootsPairA16 {A_TYPE_PACKED16 roots_pair_a16[];};
layout (binding = 4) writeonly buffer RootsPairD {D_TYPE roots_pair_d[];};
#endif
'@
    $s
}
Edit-Source 'ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl' 'ROOTS_Q6_PAIR_BASE_V1' {
    param($s)
    $s=Replace-One $s 'void get_offsets(out uint a_offset, out uint b_offset, out uint d_offset) {' @'
#ifdef ROOTS_Q6_PAIR_SHADER
// ROOTS_Q6_PAIR_BASE_V1
layout(constant_id = 4) const uint ROOTS_Q6_PAIR_ENABLED = 0;
bool roots_pair_active() { return ROOTS_Q6_PAIR_ENABLED != 0 && (p.fusion_flags & 16u) != 0; }
bool roots_pair_second() { return roots_pair_active() && gl_WorkGroupID.y == 1; }
void roots_pair_store(uint idx, D_TYPE value) {
    if (roots_pair_second()) roots_pair_d[idx] = value;
    else data_d[idx] = value;
}
#endif
void get_offsets(out uint a_offset, out uint b_offset, out uint d_offset) {
#ifdef ROOTS_Q6_PAIR_SHADER
    if (roots_pair_active()) {
        a_offset = 0; b_offset = 0; d_offset = 0;
        return;
    }
#endif
'@
    $old='                data_d[j*p.batch_stride_d + d_offset + first_row + n] = D_TYPE(temp[j][n]);'
    if ([regex]::Matches($s,[regex]::Escape($old)).Count -ne 2) { throw 'Q6 pair reduction anchor' }
    $s=$s.Replace($old,@'
#ifdef ROOTS_Q6_PAIR_SHADER
                roots_pair_store(j*p.batch_stride_d + d_offset + first_row + n, D_TYPE(temp[j][n]));
#else
                data_d[j*p.batch_stride_d + d_offset + first_row + n] = D_TYPE(temp[j][n]);
#endif
'@)
    $s=Replace-One $s '                data_d[j*p.batch_stride_d + d_offset + first_row + n] = D_TYPE(tmpsh[j][n][0]);' @'
#ifdef ROOTS_Q6_PAIR_SHADER
                roots_pair_store(j*p.batch_stride_d + d_offset + first_row + n, D_TYPE(tmpsh[j][n][0]));
#else
                data_d[j*p.batch_stride_d + d_offset + first_row + n] = D_TYPE(tmpsh[j][n][0]);
#endif
'@
    $s
}
Edit-Source 'ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q6_k.comp' 'ROOTS_Q6_PAIR_READ_V1' {
    param($s)
    $s=Replace-One $s '#include "mul_mat_vec_base.glsl"' @'
#ifndef MUL_MAT_ID
#define ROOTS_Q6_PAIR_SHADER 1
#endif
#include "mul_mat_vec_base.glsl"
'@
    # Route weight reads before adding helper definitions. Keep original
    # scalar precision at all existing conversion sites.
    $s=[regex]::Replace($s,'data_a_packed16\[ib0 \+ i\]\.(ql|qh|scales)\[([^\]]+)\]', 'roots_q6_read_$1(ib0 + i, $2)')
    $s=[regex]::Replace($s,'data_a\[ib0 \+ i\]\.scales\[([^\]]+)\]', 'roots_q6_read_scale(ib0 + i, $1)')
    $s=Replace-One $s 'data_a[ib0 + i].d' 'roots_q6_read_d(ib0 + i)'
    $s=Replace-One $s 'uint csel = 0;' @'
uint csel = 0;
// ROOTS_Q6_PAIR_READ_V1
uint roots_q6_read_ql(uint b, uint i) {
#ifdef ROOTS_Q6_PAIR_SHADER
    if (roots_pair_second()) return uint(roots_pair_a16[b].ql[i]);
#endif
    return uint(data_a_packed16[b].ql[i]);
}
uint roots_q6_read_qh(uint b, uint i) {
#ifdef ROOTS_Q6_PAIR_SHADER
    if (roots_pair_second()) return uint(roots_pair_a16[b].qh[i]);
#endif
    return uint(data_a_packed16[b].qh[i]);
}
int roots_q6_read_scales(uint b, uint i) {
#ifdef ROOTS_Q6_PAIR_SHADER
    if (roots_pair_second()) return int(roots_pair_a16[b].scales[i]);
#endif
    return int(data_a_packed16[b].scales[i]);
}
int roots_q6_read_scale(uint b, uint i) {
#ifdef ROOTS_Q6_PAIR_SHADER
    if (roots_pair_second()) return int(roots_pair_a[b].scales[i]);
#endif
    return int(data_a[b].scales[i]);
}
float16_t roots_q6_read_d(uint b) {
#ifdef ROOTS_Q6_PAIR_SHADER
    if (roots_pair_second()) return roots_pair_a[b].d;
#endif
    return data_a[b].d;
}
'@
    $s
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// ROOTS_Q6_PAIR_DISPATCH_V1' {
    param($s)
    $s=Replace-One $s '    uint32_t roots_q6_direct_scales = 0;' @'
    uint32_t roots_q6_direct_scales = 0;
    const char * roots_pair_env = getenv("WDS_NVME_Q6_PAIR");
    const uint32_t roots_q6_pair = device->vendor_id == VK_VENDOR_ID_NVIDIA &&
        roots_pair_env && std::strcmp(roots_pair_env, "1") == 0 ? 1u : 0u;
'@
    $s=Replace-One $s @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f32_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f32_f32", arr_dmmv_q6_k_f32_f32_len[reduc16], arr_dmmv_q6_k_f32_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1, i == 0 ? roots_q6_direct_scales : 0u}, 1, true, use_subgroups16, force_subgroup_size16);
'@ @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f32_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f32_f32", arr_dmmv_q6_k_f32_f32_len[reduc16], arr_dmmv_q6_k_f32_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1, i == 0 ? roots_q6_direct_scales : 0u, i == 0 ? roots_q6_pair : 0u}, 1, true, use_subgroups16, force_subgroup_size16);
'@
    $s=Replace-One $s @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f16_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f16_f32", arr_dmmv_q6_k_f16_f32_len[reduc16], arr_dmmv_q6_k_f16_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1, i == 0 ? roots_q6_direct_scales : 0u}, 1, true, use_subgroups16, force_subgroup_size16);
'@ @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f16_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f16_f32", arr_dmmv_q6_k_f16_f32_len[reduc16], arr_dmmv_q6_k_f16_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1, i == 0 ? roots_q6_direct_scales : 0u, i == 0 ? roots_q6_pair : 0u}, 1, true, use_subgroups16, force_subgroup_size16);
'@
    $s=Replace-One $s 'static ggml_status ggml_backend_vk_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {' @'
// ROOTS_Q6_PAIR_DISPATCH_V1
static bool roots_vk_q6_pair_enabled() {
    static const bool enabled = []() {
        const char * value = getenv("WDS_NVME_Q6_PAIR");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static bool roots_vk_can_pair_q6(ggml_backend_vk_context * ctx, const ggml_cgraph * graph, int i) {
#ifdef GGML_VULKAN_CHECK_RESULTS
    return false;
#endif
    if (!roots_vk_q6_pair_enabled() || ctx->device->vendor_id != VK_VENDOR_ID_NVIDIA ||
        ctx->device->mmvq_mode == 1 || i + 1 >= graph->n_nodes) return false;
    const auto * a = graph->nodes[i];
    const auto * b = graph->nodes[i+1];
    if (a->op != GGML_OP_MUL_MAT || b->op != GGML_OP_MUL_MAT ||
        !(a->flags & GGML_TENSOR_FLAG_COMPUTE) || !(b->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !a->src[0] || !b->src[0] || !a->src[1] || a->src[1] != b->src[1]) return false;
    const auto * wa = a->src[0];
    const auto * wb = b->src[0];
    const auto * x = a->src[1];
    // First implementation only targets the measured Gemma FFN dimensions.
    if (wa->type != GGML_TYPE_Q6_K || wb->type != GGML_TYPE_Q6_K ||
        x->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        wa->ne[0] != 2560 || wa->ne[1] != 10240 || !ggml_are_same_shape(wa, wb) ||
        wa->ne[2] != 1 || wa->ne[3] != 1 || x->ne[0] != 2560 ||
        x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
        a->ne[0] != 10240 || a->ne[1] != 1 || a->ne[2] != 1 || a->ne[3] != 1 ||
        !ggml_are_same_shape(a,b) || wa == wb ||
        ctx->device->properties.limits.maxComputeWorkGroupCount[0] < 10240 ||
        ctx->device->properties.limits.maxComputeWorkGroupCount[1] < 2) return false;
    for (const auto * t : {a,b,wa,wb,x}) {
        if (!t->buffer || !ggml_backend_buffer_is_vk(t->buffer) ||
            t->buffer->buft != a->buffer->buft || !ggml_is_contiguous(t) ||
            get_misalign_bytes(ctx,t) != 0 ||
            ggml_nbytes(t) > ctx->device->properties.limits.maxStorageBufferRange) return false;
    }
    if (ggml_vk_tensors_overlap(a,b,false)) return false;
    for (const auto * t : {wa,wb,x}) {
        if (ggml_vk_tensors_overlap(a,t,false) || ggml_vk_tensors_overlap(b,t,false)) return false;
    }
    return true;
}

static ggml_status ggml_backend_vk_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
'@
    $s=Replace-One $s '            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_ADD })) {' @'
            } else if (roots_vk_can_pair_q6(ctx, cgraph, i)) {
                ctx->num_additional_fused_ops = 1;
                ctx->fused_ops_write_mask = 1u; // both projections remain live
                fusion_string = "Q6_PAIR_DISPATCH";
                op_srcs_fused_elementwise[0] = false;
                op_srcs_fused_elementwise[1] = false;
            } else if (ggml_vk_can_fuse(ctx, cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_ADD })) {
'@
    $s=Replace-One $s @'
    case GGML_OP_MUL_MAT:
        ggml_vk_mul_mat(ctx, compute_ctx, cgraph, node_idx);

        break;
'@ @'
    case GGML_OP_MUL_MAT:
        if (ctx->num_additional_fused_ops == 1 &&
            cgraph->nodes[node_idx + 1]->op == GGML_OP_MUL_MAT) {
            const auto * second = cgraph->nodes[node_idx + 1];
            auto pipe = ggml_vk_get_dequantize_mul_mat_vec(ctx, GGML_TYPE_Q6_K, GGML_TYPE_F32, 1, 10240, 2560);
            GGML_ASSERT(pipe);
            ggml_pipeline_request_descriptor_sets(ctx, pipe, 1);
            const vk_mat_vec_push_constants pc = {
                2560, 2560, 2560, 10240, 2560*10240, 2560, 10240,
                16u, 0, 1, 1, 1, 1,
            };
            ggml_vk_dispatch_pipeline(ctx, compute_ctx, pipe, {
                ggml_vk_tensor_subbuffer(ctx, src0),
                ggml_vk_tensor_subbuffer(ctx, src1),
                ggml_vk_tensor_subbuffer(ctx, node),
                ggml_vk_tensor_subbuffer(ctx, second->src[0]),
                ggml_vk_tensor_subbuffer(ctx, second),
            }, pc, {10240, 2, 1});
            static const bool logged = []() {
                GGML_LOG_INFO("roots q6 pair dispatch: observed=1\n");
                return true;
            }();
            (void) logged;
        } else {
            ggml_vk_mul_mat(ctx, compute_ctx, cgraph, node_idx);
        }
        break;
'@
    $s
}
# Dual-accumulator variant: one workgroup reads the input vector fragment
# once for both weight rows. The two reductions and outputs stay separate.
Edit-Source 'ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_base.glsl' 'ROOTS_Q6_REGISTER_PAIR_V1' {
    param($s)
    $s=Replace-One $s 'bool roots_pair_second() { return roots_pair_active() && gl_WorkGroupID.y == 1; }' @'
// ROOTS_Q6_REGISTER_PAIR_V1
bool roots_pair_lane = false;
bool roots_pair_registers() { return ROOTS_Q6_PAIR_ENABLED == 2 && roots_pair_active(); }
bool roots_pair_second() {
    return roots_pair_active() && (roots_pair_registers() ? roots_pair_lane : gl_WorkGroupID.y == 1);
}
'@
    $s
}
Edit-Source 'ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_vec_q6_k.comp' 'ROOTS_Q6_REGISTER_PAIR_V1' {
    param($s)
    $s=Replace-One $s 'FLOAT_TYPE temp[NUM_COLS][NUM_ROWS];' @'
FLOAT_TYPE temp[NUM_COLS][NUM_ROWS];
#ifdef ROOTS_Q6_PAIR_SHADER
// ROOTS_Q6_REGISTER_PAIR_V1
FLOAT_TYPE roots_pair_temp[NUM_COLS][NUM_ROWS];
vec4 roots_pair_by0, roots_pair_by32, roots_pair_by64, roots_pair_by96;
#endif
'@
    $s=Replace-One $s 'const uint num_rows, const bool all_threads) {' 'const uint num_rows, const bool all_threads, inout FLOAT_TYPE acc[NUM_COLS][NUM_ROWS]) {'
    # All accumulation expressions in calc_superblock use the passed array.
    $start=$s.IndexOf('void calc_superblock(')
    $end=$s.IndexOf('void compute_outputs(',$start)
    if($start -lt 0 -or $end -le $start){throw 'Q6 register pair block anchors'}
    $body=$s.Substring($start,$end-$start)
    $body=$body.Replace('temp[j][n]','acc[j][n]')
    $s=$s.Substring(0,$start)+$body+$s.Substring($end)
    $s=Replace-One $s @'
            vec4 by0  = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y_idx) / 4     ]);
            vec4 by32 = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y_idx) / 4 +  8]);
            vec4 by64 = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y_idx) / 4 + 16]);
            vec4 by96 = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y_idx) / 4 + 24]);
'@ @'
            vec4 by0, by32, by64, by96;
#ifdef ROOTS_Q6_PAIR_SHADER
            if (roots_pair_registers()) {
                by0 = roots_pair_by0; by32 = roots_pair_by32;
                by64 = roots_pair_by64; by96 = roots_pair_by96;
            } else
#endif
            {
                by0  = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y_idx) / 4     ]);
                by32 = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y_idx) / 4 +  8]);
                by64 = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y_idx) / 4 + 16]);
                by96 = vec4(data_b_v4[(j*p.batch_stride_b + b_offset + y_idx) / 4 + 24]);
            }
'@
    $s=Replace-One $s 'void compute_outputs(const uint first_row, const uint num_rows) {' @'
void roots_calc_block(const uint a_offset, const uint b_offset, const uint itid, const uint ix,
        const uint ql_offset, const uint qh_offset, const uint s_offset, const uint y_offset,
        const uint i, const uint num_blocks_per_row, const uint first_row, const uint num_rows,
        const bool all_threads) {
#ifdef ROOTS_Q6_PAIR_SHADER
    if (roots_pair_registers()) {
        // Mode 2 admits only single-column, single-row, direct-scale
        // dispatches. No scale-cache barriers are reached in this branch.
        if (i >= num_blocks_per_row) return;
        const uint y = (b_offset + i * QUANT_K + y_offset) / 4;
        roots_pair_by0 = vec4(data_b_v4[y]);
        roots_pair_by32 = vec4(data_b_v4[y + 8]);
        roots_pair_by64 = vec4(data_b_v4[y + 16]);
        roots_pair_by96 = vec4(data_b_v4[y + 24]);
        roots_pair_lane = false;
        calc_superblock(a_offset,b_offset,itid,ix,ql_offset,qh_offset,s_offset,y_offset,i,num_blocks_per_row,first_row,num_rows,all_threads,temp);
        roots_pair_lane = true;
        calc_superblock(a_offset,b_offset,itid,ix,ql_offset,qh_offset,s_offset,y_offset,i,num_blocks_per_row,first_row,num_rows,all_threads,roots_pair_temp);
        roots_pair_lane = false;
        return;
    }
#endif
    calc_superblock(a_offset,b_offset,itid,ix,ql_offset,qh_offset,s_offset,y_offset,i,num_blocks_per_row,first_row,num_rows,all_threads,temp);
}
void compute_outputs(const uint first_row, const uint num_rows) {
'@
    $s=Replace-One $s '            temp[j][i] = FLOAT_TYPE(0);' @'
            temp[j][i] = FLOAT_TYPE(0);
#ifdef ROOTS_Q6_PAIR_SHADER
            if (roots_pair_registers()) roots_pair_temp[j][i] = FLOAT_TYPE(0);
#endif
'@
    $s=Replace-One $s '        calc_superblock(a_offset, b_offset, itid, ix, ql_offset, qh_offset, s_offset, y_offset, i0 + ix, num_blocks_per_row, first_row, num_rows, true);' '        roots_calc_block(a_offset, b_offset, itid, ix, ql_offset, qh_offset, s_offset, y_offset, i0 + ix, num_blocks_per_row, first_row, num_rows, true);'
    $s=Replace-One $s '    calc_superblock(a_offset, b_offset, itid, ix, ql_offset, qh_offset, s_offset, y_offset, i0 + ix, num_blocks_per_row, first_row, num_rows, false);' '    roots_calc_block(a_offset, b_offset, itid, ix, ql_offset, qh_offset, s_offset, y_offset, i0 + ix, num_blocks_per_row, first_row, num_rows, false);'
    $s=Replace-One $s '    reduce_result(temp, d_offset, first_row, num_rows, tid);' @'
    reduce_result(temp, d_offset, first_row, num_rows, tid);
#ifdef ROOTS_Q6_PAIR_SHADER
    if (roots_pair_registers()) {
#ifndef USE_SUBGROUP_ADD_NO_SHMEM
        // The first reduction must finish reading tmpsh before reuse.
        barrier();
#endif
        roots_pair_lane = true;
        reduce_result(roots_pair_temp, d_offset, first_row, num_rows, tid);
        roots_pair_lane = false;
    }
#endif
'@
    $s
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// ROOTS_Q6_REGISTER_PAIR_V1' {
    param($s)
    $s=Replace-One $s @'
    const uint32_t roots_q6_pair = device->vendor_id == VK_VENDOR_ID_NVIDIA &&
        roots_pair_env && std::strcmp(roots_pair_env, "1") == 0 ? 1u : 0u;
'@ @'
    // ROOTS_Q6_REGISTER_PAIR_V1
    const uint32_t roots_q6_pair = device->vendor_id != VK_VENDOR_ID_NVIDIA || !roots_pair_env ? 0u :
        std::strcmp(roots_pair_env, "1") == 0 ? 1u :
        std::strcmp(roots_pair_env, "2") == 0 && roots_q6_rows == 1 &&
            roots_q6_direct_scales == 1 ? 2u : 0u;
'@
    # Scale configuration is assigned after the existing pair declaration.
    # Check mode 2 using the already available scale env instead.
    $s=Replace-One $s '            roots_q6_direct_scales == 1 ? 2u : 0u;' '            roots_q6_scale_env && std::strcmp(roots_q6_scale_env, "1") == 0 ? 2u : 0u;'
    $s=Replace-One $s @'
static bool roots_vk_q6_pair_enabled() {
    static const bool enabled = []() {
        const char * value = getenv("WDS_NVME_Q6_PAIR");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}
'@ @'
static int roots_vk_q6_pair_mode() {
    static const int mode = []() {
        const char * value = getenv("WDS_NVME_Q6_PAIR");
        if (value && std::strcmp(value, "1") == 0) return 1;
        if (value && std::strcmp(value, "2") == 0) {
            const char * rows = getenv("WDS_NVME_Q6_ROWS");
            const char * scales = getenv("WDS_NVME_Q6_DIRECT_SCALES");
            const char * wg = getenv("WDS_NVME_Q6_WG");
            if (rows && std::strcmp(rows,"1") == 0 && scales && std::strcmp(scales,"1") == 0 &&
                (!wg || std::strcmp(wg,"auto") == 0)) return 2;
        }
        return 0;
    }();
    return mode;
}
'@
    $s=Replace-One $s '!roots_vk_q6_pair_enabled()' '!roots_vk_q6_pair_mode()'
    # The dispatch site precedes the graph admission helper.
    $s=Replace-One $s 'bool ggml_vk_build_graph(ggml_backend_vk_context * ctx,' @'
static int roots_vk_q6_pair_mode();
bool ggml_vk_build_graph(ggml_backend_vk_context * ctx,
'@
    $s=Replace-One $s '            }, pc, {10240, 2, 1});' '            }, pc, {10240, roots_vk_q6_pair_mode() == 2 ? 1u : 2u, 1});'
    $s=Replace-One $s '                GGML_LOG_INFO("roots q6 pair dispatch: observed=1\n");' @'
                GGML_LOG_INFO("roots q6 pair dispatch: observed=1\n");
                GGML_LOG_INFO("roots q6 pair mode: mode=%d\n", roots_vk_q6_pair_mode());
'@
    $s
}
# Correct initialization ordering: the V1 declaration evaluated the default
# row count before the NVIDIA override was applied. Host mode 2 then issued
# only one row set while the shader specialization remained disabled.
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// ROOTS_Q6_PAIR_CONFIG_V2' {
    param($s)
    $s=Replace-One $s @'
    const char * roots_pair_env = getenv("WDS_NVME_Q6_PAIR");
    // ROOTS_Q6_REGISTER_PAIR_V1
    const uint32_t roots_q6_pair = device->vendor_id != VK_VENDOR_ID_NVIDIA || !roots_pair_env ? 0u :
        std::strcmp(roots_pair_env, "1") == 0 ? 1u :
        std::strcmp(roots_pair_env, "2") == 0 && roots_q6_rows == 1 &&
            roots_q6_scale_env && std::strcmp(roots_q6_scale_env, "1") == 0 ? 2u : 0u;
'@ '// ROOTS_Q6_REGISTER_PAIR_V1'
    # Share exactly one mode parser between pipeline construction and dispatch.
    $s=Replace-One $s 'static bool ggml_vk_matmul_cm1_int_shmem_support(' @'
static int roots_vk_q6_pair_mode();
static bool ggml_vk_matmul_cm1_int_shmem_support(
'@
    # Insert after the row and scale overrides, before pipeline creation.
    $s=Replace-One $s '    const bool use_subgroups = device->subgroup_arithmetic;' @'
    // ROOTS_Q6_PAIR_CONFIG_V2
    const uint32_t roots_q6_pair = device->vendor_id == VK_VENDOR_ID_NVIDIA ?
        uint32_t(roots_vk_q6_pair_mode()) : 0u;
    if (roots_q6_pair != 0) {
        GGML_ASSERT(roots_q6_pair != 2 || (roots_q6_rows == 1 && roots_q6_direct_scales == 1));
        GGML_LOG_INFO("roots q6 pair specialization: mode=%u rows=%u scales=%u\n",
                      roots_q6_pair, roots_q6_rows, roots_q6_direct_scales);
    }
    const bool use_subgroups = device->subgroup_arithmetic;
'@
    $s
}
# Restore the previously qualified shared Q6_K pipeline layout.
# The isolated-pipeline experiment caused a startup regression on Windows.
# Migrate existing patched sources as well as clean pinned checkouts.
$pairTypesPath=Join-Path $source 'ggml/src/ggml-vulkan/ggml-vulkan-types.h'
$pairTypes=[IO.File]::ReadAllText($pairTypesPath).Replace([string][char]13,'')
if($pairTypes.Contains('    vk_pipeline roots_q6_pair_pipeline[DMMV_WG_SIZE_COUNT];')){
    $pairTypes=Replace-One $pairTypes ("    vk_pipeline roots_q6_pair_pipeline[DMMV_WG_SIZE_COUNT];"+[char]10) ''
    [IO.File]::WriteAllText($pairTypesPath,$pairTypes,$utf8)
}
$pairCppPath=Join-Path $source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp'
$pairCpp=[IO.File]::ReadAllText($pairCppPath).Replace([string][char]13,'')
if($pairCpp.Contains('// ROOTS_Q6_ISOLATED_PAIR_V1')){
    $pairCpp=Replace-One $pairCpp @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f32_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f32_f32", arr_dmmv_q6_k_f32_f32_len[reduc16], arr_dmmv_q6_k_f32_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1, i == 0 ? roots_q6_direct_scales : 0u, 0u}, 1, true, use_subgroups16, force_subgroup_size16);
            // ROOTS_Q6_ISOLATED_PAIR_V1
            if (i == 0 && roots_q6_pair != 0) {
                ggml_vk_create_pipeline(device, device->roots_q6_pair_pipeline[w], "mul_mat_vec_q6_k_f32_f32", arr_dmmv_q6_k_f32_f32_len[reduc16], arr_dmmv_q6_k_f32_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1, i == 0 ? roots_q6_direct_scales : 0u, i == 0 ? roots_q6_pair : 0u}, 1, true, use_subgroups16, force_subgroup_size16);
            }
'@ @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f32_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f32_f32", arr_dmmv_q6_k_f32_f32_len[reduc16], arr_dmmv_q6_k_f32_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1, i == 0 ? roots_q6_direct_scales : 0u, i == 0 ? roots_q6_pair : 0u}, 1, true, use_subgroups16, force_subgroup_size16);
'@
    $pairCpp=Replace-One $pairCpp @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f16_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f16_f32", arr_dmmv_q6_k_f16_f32_len[reduc16], arr_dmmv_q6_k_f16_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1, i == 0 ? roots_q6_direct_scales : 0u, 0u}, 1, true, use_subgroups16, force_subgroup_size16);
'@ @'
            ggml_vk_create_pipeline(device, device->pipeline_dequant_mul_mat_vec_f16_f32[w][GGML_TYPE_Q6_K][i], "mul_mat_vec_q6_k_f16_f32", arr_dmmv_q6_k_f16_f32_len[reduc16], arr_dmmv_q6_k_f16_f32_data[reduc16], "main", mul_mat_vec_num_bindings, sizeof(vk_mat_vec_push_constants), {i == 0 ? roots_q6_rows : rm_kq, 1, 1}, {wg_size_subgroup16, i == 0 ? roots_q6_rows : rm_kq, i+1, i == 0 ? roots_q6_direct_scales : 0u, i == 0 ? roots_q6_pair : 0u}, 1, true, use_subgroups16, force_subgroup_size16);
'@
    $pairCpp=Replace-One $pairCpp @'
            const auto ordinary = ggml_vk_get_dequantize_mul_mat_vec(ctx, GGML_TYPE_Q6_K, GGML_TYPE_F32, 1, 10240, 2560);
            const uint32_t wg = ordinary == ctx->device->pipeline_dequant_mul_mat_vec_f32_f32[DMMV_WG_SIZE_LARGE][GGML_TYPE_Q6_K][0] ?
                DMMV_WG_SIZE_LARGE : DMMV_WG_SIZE_SUBGROUP;
            auto pipe = ctx->device->roots_q6_pair_pipeline[wg];
            GGML_ASSERT(pipe);
'@ @'
            auto pipe = ggml_vk_get_dequantize_mul_mat_vec(ctx, GGML_TYPE_Q6_K, GGML_TYPE_F32, 1, 10240, 2560);
            GGML_ASSERT(pipe);
'@
    [IO.File]::WriteAllText($pairCppPath,$pairCpp,$utf8)
}
if($pairCpp.Contains('roots_q6_pair_pipeline') -or $pairTypes.Contains('roots_q6_pair_pipeline')){
    throw 'Isolated Q6 pipeline rollback incomplete; inspect the pinned source before building.'
}
# Opt-in node-budget scheduling for the measured single-token dense Q6 graph.
# Keep the normal prefill and other-model policies unchanged.
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// ROOTS_DECODE_NODE_BUDGET_V1' {
    param($s)
    $s=Replace-One $s '    uint64_t flops_per_submit = std::min(flops_cap, ctx->last_total_flops / 40u);' @'
    uint64_t flops_per_submit = std::min(flops_cap, ctx->last_total_flops / 40u);
    // ROOTS_DECODE_NODE_BUDGET_V1
    static const bool roots_nodes_only_requested = []() {
        const char * v = getenv("WDS_NVME_DECODE_NODES_ONLY");
        return v && std::strcmp(v, "1") == 0;
    }();
    bool roots_nodes_only = false;
    if (roots_nodes_only_requested && ctx->device->vendor_id == VK_VENDOR_ID_NVIDIA &&
        !ctx->device->serialize_submissions) {
        bool single_column = true;
        bool target_ffn = false;
        for (int n = 0; n < cgraph->n_nodes; ++n) {
            const auto * op = cgraph->nodes[n];
            if (op->op == GGML_OP_MUL_MAT_ID) { single_column = false; break; }
            if (op->op != GGML_OP_MUL_MAT || !(op->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
            if (op->ne[1] != 1 || op->ne[2] != 1 || op->ne[3] != 1) {
                single_column = false;
                break;
            }
            target_ffn |= op->src[0] && op->src[0]->type == GGML_TYPE_Q6_K &&
                op->src[0]->ne[0] == 2560 && op->src[0]->ne[1] == 10240;
        }
        roots_nodes_only = single_column && target_ffn;
        if (roots_nodes_only) flops_per_submit = 0;
    }
'@
    $s=Replace-One $s '    ctx->last_total_flops = total_flops;' @'
    if (roots_nodes_only) {
        static const bool reported = [&]() {
            GGML_LOG_INFO("roots decode node budget: nodes=%d submits=%u max_nodes=%u\n",
                          cgraph->n_nodes, submit_count, uint32_t(ctx->device->max_nodes_per_submit));
            return true;
        }();
        (void) reported;
    }
    ctx->last_total_flops = total_flops;
'@
    $s
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// WDS_VULKAN_GPU_PUBLICATION_V1' {
    param($s)
    Replace-One $s '#include "wds-vulkan-bar-backend.inc"' @'
// WDS_VULKAN_GPU_PUBLICATION_V1
#include "wds-vulkan-bar-backend.inc"
'@
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// WDS_VULKAN_ROOTSMAP_V1' {
    param($s)
    Replace-One $s '#include "wds-vulkan-bar-backend.inc"' @'
 // WDS_VULKAN_ROOTSMAP_V1
#include "wds-vulkan-bar-backend.inc"
'@
}
Copy-Changed (Join-Path $native 'wds-vulkan-bar-backend.inc') (Join-Path $source 'ggml/src/ggml-vulkan/wds-vulkan-bar-backend.inc')
Copy-Changed (Join-Path $native 'wds-vulkan-gpu-abi.h') (Join-Path $source 'ggml/src/ggml-vulkan/wds-vulkan-gpu-abi.h')
$rootNative=Split-Path $native -Parent
$backendNative=Join-Path $source 'ggml/src/ggml-vulkan/roots-native'
foreach($rel in @('memory-fabric/vulkan-host-ingress.h','memory-fabric/striped-read-scheduler.h','memory-fabric/striped-storage.h','memory-fabric/striped-native-map.h','memory-fabric/publication-gate.h','memory-fabric/ranked-range-plan.h','memory-fabric/tensor-range-dependencies.h','memory-fabric/windows-ingress.h','memory-fabric/async-fabric.h','memory-fabric/memory-fabric.h','memory-fabric/vulkan-provider.h','memory-fabric/vulkan-readback.h','memory-fabric/arena-provider.h','peer-dma/transfer-address.h','windows-nvme-bar/wds-overlapped-read.h')){
    $dest=Join-Path $backendNative $rel
    New-Item -ItemType Directory -Path (Split-Path $dest -Parent) -Force | Out-Null
    Copy-Changed (Join-Path $rootNative $rel) $dest
}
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
Copy-Changed (Join-Path $native 'roots-q6-pair-check.cpp') (Join-Path $source 'src/roots-q6-pair-check.cpp')
Edit-Source 'src/CMakeLists.txt' 'add_executable(roots-q6-pair-check' {
    param($s)
    $s+@'

if(WIN32 AND GGML_VULKAN AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    add_executable(roots-q6-pair-check EXCLUDE_FROM_ALL roots-q6-pair-check.cpp)
    target_compile_features(roots-q6-pair-check PRIVATE cxx_std_17)
    target_link_libraries(roots-q6-pair-check PRIVATE ggml)
endif()
'@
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
# Keep cache data in the explicit pool session, not in public model
# parameters, the llama_model_loader layout, or a persistent sidecar.
Edit-Source 'src/llama-vocab.h' 'wds_swap_cached(' {
    param($s)
    Replace-One $s '    ~llama_vocab();' @'
    ~llama_vocab();

    // Exclusive lifecycle transfer of audited tokenizer state only.
    bool wds_cacheable() const noexcept;
    void wds_swap_cached(llama_vocab & other) noexcept;
'@
}
Edit-Source 'src/llama-vocab.cpp' 'void llama_vocab::wds_swap_cached(' {
    param($s)
    Replace-One $s 'llama_vocab::~llama_vocab() = default;' @'
llama_vocab::~llama_vocab() = default;

// Roots b11960: transfer only audited SPM/BPE value state. Their
// persistent tokenizer objects do not borrow a llama_vocab; temporary
// tokenization sessions do, and must have been destroyed by the caller.
bool llama_vocab::wds_cacheable() const noexcept {
    return (pimpl->type==LLAMA_VOCAB_TYPE_SPM || pimpl->type==LLAMA_VOCAB_TYPE_BPE) &&
        pimpl->id_to_token.size()<=524288 && pimpl->bpe_ranks.size()<=1048576 &&
        pimpl->precompiled_charsmap.empty();
}
void llama_vocab::wds_swap_cached(llama_vocab & other) noexcept {
    using std::swap;
    // Do not swap impl pointers: impl::vocab is a reference to its owner.
    swap(pimpl->n_token_types,other.pimpl->n_token_types);
    swap(pimpl->tokenizer_model,other.pimpl->tokenizer_model);
    swap(pimpl->tokenizer_pre,other.pimpl->tokenizer_pre);
    swap(pimpl->type,other.pimpl->type);
    swap(pimpl->pre_type,other.pimpl->pre_type);
    swap(pimpl->max_token_len,other.pimpl->max_token_len);
    swap(pimpl->special_bos_id,other.pimpl->special_bos_id);
    swap(pimpl->special_eos_id,other.pimpl->special_eos_id);
    swap(pimpl->special_eot_id,other.pimpl->special_eot_id);
    swap(pimpl->special_eom_id,other.pimpl->special_eom_id);
    swap(pimpl->special_unk_id,other.pimpl->special_unk_id);
    swap(pimpl->special_sep_id,other.pimpl->special_sep_id);
    swap(pimpl->special_pad_id,other.pimpl->special_pad_id);
    swap(pimpl->special_mask_id,other.pimpl->special_mask_id);
    swap(pimpl->linefeed_id,other.pimpl->linefeed_id);
    swap(pimpl->special_fim_pre_id,other.pimpl->special_fim_pre_id);
    swap(pimpl->special_fim_suf_id,other.pimpl->special_fim_suf_id);
    swap(pimpl->special_fim_mid_id,other.pimpl->special_fim_mid_id);
    swap(pimpl->special_fim_pad_id,other.pimpl->special_fim_pad_id);
    swap(pimpl->special_fim_rep_id,other.pimpl->special_fim_rep_id);
    swap(pimpl->special_fim_sep_id,other.pimpl->special_fim_sep_id);
    swap(pimpl->add_space_prefix,other.pimpl->add_space_prefix);
    swap(pimpl->add_bos,other.pimpl->add_bos);
    swap(pimpl->add_eos,other.pimpl->add_eos);
    swap(pimpl->add_sep,other.pimpl->add_sep);
    swap(pimpl->dna_auto_tags,other.pimpl->dna_auto_tags);
    swap(pimpl->ignore_merges,other.pimpl->ignore_merges);
    swap(pimpl->clean_spaces,other.pimpl->clean_spaces);
    swap(pimpl->remove_extra_whitespaces,other.pimpl->remove_extra_whitespaces);
    swap(pimpl->escape_whitespaces,other.pimpl->escape_whitespaces);
    swap(pimpl->treat_whitespace_as_suffix,other.pimpl->treat_whitespace_as_suffix);
    swap(pimpl->normalizer_opts,other.pimpl->normalizer_opts);
    swap(pimpl->metaspace_prepend_scheme,other.pimpl->metaspace_prepend_scheme);
    swap(pimpl->token_to_id,other.pimpl->token_to_id);
    swap(pimpl->id_to_token,other.pimpl->id_to_token);
    swap(pimpl->cache_special_tokens,other.pimpl->cache_special_tokens);
    swap(pimpl->cache_token_to_piece,other.pimpl->cache_token_to_piece);
    swap(pimpl->bpe_ranks,other.pimpl->bpe_ranks);
    swap(pimpl->special_eog_ids,other.pimpl->special_eog_ids);
    swap(pimpl->suppress_tokens,other.pimpl->suppress_tokens);
    swap(pimpl->tokenizer,other.pimpl->tokenizer);
    swap(pimpl->precompiled_charsmap,other.pimpl->precompiled_charsmap);
}
'@
}
Edit-Source 'src/llama-model-loader.cpp' 'wds_metadata_read(*files.back()' {
    param($s)
    $s=Replace-One $s '#include "wds-vulkan-bar-loader.h"' @'
#include "wds-vulkan-bar-loader.h"
#include "wds-vulkan-metadata-cache.h"
'@
    $s=Replace-One $s '        metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));' @'
#ifdef WDS_LLAMA_VULKAN_BAR
        bool guarded_metadata = false;
        if (wds_metadata_active() && use_mmap && !use_direct_io &&
            !no_alloc && splits.empty() && kv_overrides.empty() &&
            (!param_tensor_buft_overrides_p || !param_tensor_buft_overrides_p[0].pattern)) {
            files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
            guarded_metadata = wds_metadata_read(*files.back(),metadata_ptr,&ctx);
            if (!guarded_metadata) files.pop_back();
        }
        if (!guarded_metadata)
#endif
        metadata_ptr.reset(gguf_init_from_file(fname.c_str(), params));
'@
    Replace-One $s @'
        files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
        contexts.emplace_back(ctx);
'@ @'
        if (files.empty()) files.emplace_back(new llama_file(fname.c_str(), "rb", use_direct_io));
        contexts.emplace_back(ctx);
'@
}
Edit-Source 'src/llama-model.cpp' 'uint64_t wds_metadata_generation = 0;' {
    param($s)
    $s=Replace-One $s '#include "wds-vulkan-bar-loader.h"' @'
#include "wds-vulkan-bar-loader.h"
#include "wds-vulkan-metadata-cache.h"
'@
    $s=Replace-One $s '    uint64_t wds_pool_session_id = 0;' @'
    uint64_t wds_pool_session_id = 0;
    uint64_t wds_metadata_generation = 0;
'@
    $s=Replace-One $s '    vocab.load(ml, kv);' @'
#ifdef WDS_LLAMA_VULKAN_BAR
    pimpl->wds_metadata_generation = wds_metadata_load_vocab(vocab,ml,kv);
#else
    vocab.load(ml, kv);
#endif
'@
    Replace-One $s @'
        pimpl->wds_pool_session_id == wds_vulkan_pool_session()) {
        for (auto & entry : pimpl->ctxs_bufs) {
'@ @'
        pimpl->wds_pool_session_id == wds_vulkan_pool_session()) {
        wds_metadata_return_vocab(vocab,pimpl->wds_pool_session_id,pimpl->wds_metadata_generation);
        for (auto & entry : pimpl->ctxs_bufs) {
'@
}
Edit-Source 'src/llama.cpp' 'wds_metadata_scope wds_init_scope;' {
    param($s)
    $s=Replace-One $s '#include "wds-vulkan-bar-loader.h"' @'
#include "wds-vulkan-bar-loader.h"
#include "wds-vulkan-metadata-cache.h"
'@
    $s=Replace-One $s '        wds_vulkan_trace("metadata constructor begin");' @'
        wds_metadata_scope wds_init_scope;
        wds_vulkan_trace("metadata constructor begin");
'@
    $s=Replace-One $s '        wds_vulkan_trace("metadata constructor complete");' @'
        wds_vulkan_trace("metadata constructor complete");
        wds_init_scope.phase("gguf");
'@
    $s=Replace-One $s '        model->hparams.vocab_only = params.vocab_only;' @'
        model->hparams.vocab_only = params.vocab_only;
#ifdef WDS_LLAMA_VULKAN_BAR
        wds_init_scope.phase("model_devices");
#endif
'@
    $s=Replace-One $s '            model->load_vocab(ml);' @'
#ifdef WDS_LLAMA_VULKAN_BAR
            wds_init_scope.phase("hparams");
#endif
            model->load_vocab(ml);
#ifdef WDS_LLAMA_VULKAN_BAR
            wds_init_scope.phase("vocab");
#endif
'@
    $s=Replace-One $s '        model->print_info();' @'
        model->print_info();
#ifdef WDS_LLAMA_VULKAN_BAR
        wds_init_scope.phase("model_info");
#endif
'@
    Replace-One $s @'
        if (!model->load_tensors(ml)) {
            return {-2, nullptr};
        }

        return {0, model_ptr.release()};
'@ @'
        if (!model->load_tensors(ml)) {
            return {-2, nullptr};
        }
#ifdef WDS_LLAMA_VULKAN_BAR
        wds_init_scope.phase("tensors");
        if (!params.no_alloc && !params.vocab_only) wds_metadata_publish(ml);
#endif

        return {0, model_ptr.release()};
'@
}
Edit-Source 'src/CMakeLists.txt' 'wds-vulkan-metadata-cache.cpp' {
    param($s)
    Replace-One $s '    target_sources(llama PRIVATE "${CMAKE_CURRENT_LIST_DIR}/wds-vulkan-bar-loader.cpp")' @'
    target_sources(llama PRIVATE "${CMAKE_CURRENT_LIST_DIR}/wds-vulkan-bar-loader.cpp"
                                 "${CMAKE_CURRENT_LIST_DIR}/wds-vulkan-metadata-cache.cpp")
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/wds-vulkan-metadata-cache.cpp" PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
'@
}
# Real server-instance lifecycle (not router children, embedded CLI, or
# Roots exact-slot/KV-page processes). It uses upstream idle sleep/wake.
Edit-Source 'tools/server/CMakeLists.txt' 'WDS_ROOTS_SERVER_RESIDENCY=1' {
    param($s)
    $s+@'

if(WIN32 AND GGML_VULKAN AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    foreach(wds_target server-context llama-server-impl)
        target_compile_definitions(${wds_target} PRIVATE WDS_ROOTS_SERVER_RESIDENCY=1)
        target_include_directories(${wds_target} PRIVATE "${PROJECT_SOURCE_DIR}/src")
    endforeach()
endif()
'@
}
Edit-Source 'tools/server/server.cpp' 'wds_server::owner wds_owner;' {
    param($s)
    $s=Replace-One $s '#include "server-context.h"' @'
#include "server-context.h"
#ifdef WDS_ROOTS_SERVER_RESIDENCY
#include "wds-vulkan-server-owner.h"
#endif
'@
    $s=Replace-One $s @'
    // struct that contains llama context and inference
    server_context ctx_server;
'@ @'
#ifdef WDS_ROOTS_SERVER_RESIDENCY
    // llama_backend_free must run after model destruction and pool end.
    // The pinned backend shutdown previously ran before ctx_server's
    // destructor; move it to this instance scope for the patched build.
    struct wds_backend_scope { ~wds_backend_scope() { llama_backend_free(); } } wds_backend;
    wds_server::owner wds_owner;
    if (!wds_owner.begin(params,role.is_managed_by_router(),!opts.install_signal_handlers)) return 1;
#endif
    // struct that contains llama context and inference
    server_context ctx_server;
'@
    # Only change the instance clean_up, not the separate router path.
    $s=Replace-One $s @'
        ctx_server.terminate();
        mcp_mgr.shutdown();
        llama_backend_free();
'@ @'
        ctx_server.terminate();
        mcp_mgr.shutdown();
#ifndef WDS_ROOTS_SERVER_RESIDENCY
        llama_backend_free();
#endif
'@
    Replace-One $s @'
    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);
'@ @'
#ifdef WDS_ROOTS_SERVER_RESIDENCY
    if (!wds_owner.validate(llama_get_model(ctx_server.get_llama_context()))) {
        clean_up();
        ctx_http.join();
        return 1;
    }
#endif
    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);
'@
}
Edit-Source 'tools/server/server-context.cpp' 'WDS Vulkan server residency: active_slot_at_park' {
    param($s)
    $s=Replace-One $s '#include "server-context.h"' @'
#include "server-context.h"
#ifdef WDS_ROOTS_SERVER_RESIDENCY
#include "wds-vulkan-server-owner.h"
#endif
'@
    $s=Replace-One $s @'
    void destroy() {
        spec.reset();
'@ @'
    void destroy() {
#ifdef WDS_ROOTS_SERVER_RESIDENCY
        if (wds_server::active() && ctx_tgt) {
            // All callers have been drained by the upstream main loop
            // or server shutdown. No old slot sampler may borrow the
            // vocabulary that is about to be retired.
            llama_synchronize(ctx_tgt);
            for (auto & slot : slots) llama_set_sampler(ctx_tgt,slot.id,nullptr);
            slots.clear();
            batch = server_batch{};
            prompt_cache.reset();
            vocab = nullptr;
        }
#endif
        spec.reset();
'@
    $s=Replace-One $s @'
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
'@ @'
            SRV_INF("%s", "server is entering sleeping state\n");
#ifdef WDS_ROOTS_SERVER_RESIDENCY
            if (wds_server::active() &&
                std::any_of(slots.begin(),slots.end(),[](const auto & slot){return slot.is_processing();})) {
                // A live realtime slot must never become a recyclable
                // model. Stop the owned server rather than move weights.
                GGML_ABORT("WDS Vulkan server residency: active_slot_at_park");
            }
#endif
            destroy();
#ifdef WDS_ROOTS_SERVER_RESIDENCY
            if (wds_server::active()) {
                wds_server::log_pool("parked");
                if (wds_server::settings().warm_seconds==0) wds_server::trim("idle_trimmed");
            }
#endif
'@
    $s=Replace-One $s @'
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
'@ @'
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
#ifdef WDS_ROOTS_SERVER_RESIDENCY
            wds_server::log_pool("woke");
#endif
'@
    Replace-One $s '    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);' @'
#ifdef WDS_ROOTS_SERVER_RESIDENCY
    if (wds_server::active()) {
        const auto warm_ms=wds_server::settings().timeout_ms();
        impl->queue_tasks.start_loop(int64_t(params.sleep_idle_seconds)*1000,
            warm_ms>0?warm_ms:-1,[]{wds_server::trim("idle_expired");});
        return;
    }
#endif
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
'@
}
# A single deadline on the existing sleeping condition variable. No
# background allocator or new network endpoint; callbacks run on the
# same lifecycle thread as the original model load and destruction.
Edit-Source 'tools/server/server-queue.h' 'int64_t retained_idle_ms = -1' {
    param($s)
    Replace-One $s '    void start_loop(int64_t idle_sleep_ms = -1);' @'
    void start_loop(int64_t idle_sleep_ms = -1,int64_t retained_idle_ms = -1,
                    std::function<void()> on_retained_timeout = {});
'@
}
Edit-Source 'tools/server/server-queue.cpp' 'on_retained_timeout();' {
    param($s)
    $s=Replace-One $s 'void server_queue::start_loop(int64_t idle_sleep_ms) {' @'
void server_queue::start_loop(int64_t idle_sleep_ms,int64_t retained_idle_ms,
                              std::function<void()> on_retained_timeout) {
'@
    Replace-One $s @'
                condition_tasks.wait(lock, [&]{
                    return (!running || req_stop_sleeping);
                });
'@ @'
                auto wake_requested=[&]{return !running || req_stop_sleeping;};
                if (retained_idle_ms>0 && on_retained_timeout &&
                    !condition_tasks.wait_for(lock,std::chrono::milliseconds(retained_idle_ms),wake_requested)) {
                    // Still asleep and holding the same queue lock. The
                    // callback only trims idle buffers; never re-enters
                    // the queue or frees a live model/context.
                    on_retained_timeout();
                }
                condition_tasks.wait(lock,wake_requested);
'@
}
# Correct the first lifecycle revision's admission: parsed device
# lists carry a null terminator and default override arrays are padded.
# The native owner header implements those checks. Add an idle predicate
# rather than aborting if a realtime slot has no queued audio work.
Edit-Source 'tools/server/server-context.cpp' 'wds_server_slots_idle_v2' {
    param($s)
    $s=Replace-One $s @'
#ifdef WDS_ROOTS_SERVER_RESIDENCY
            if (wds_server::active() &&
                std::any_of(slots.begin(),slots.end(),[](const auto & slot){return slot.is_processing();})) {
                // A live realtime slot must never become a recyclable
                // model. Stop the owned server rather than move weights.
                GGML_ABORT("WDS Vulkan server residency: active_slot_at_park");
            }
#endif
'@ @'
// WDS Vulkan server residency: active_slot_at_park prevented by wds_server_slots_idle_v2
'@
    Replace-One $s @'
            warm_ms>0?warm_ms:-1,[]{wds_server::trim("idle_expired");});
'@ @'
            warm_ms>0?warm_ms:-1,[]{wds_server::trim("idle_expired");},
            [this]{return std::none_of(impl->slots.begin(),impl->slots.end(),
                [](const auto & slot){return slot.is_processing();});});
'@
}
Edit-Source 'tools/server/server-queue.h' 'std::function<bool()> can_park' {
    param($s)
    Replace-One $s '                    std::function<void()> on_retained_timeout = {});' '                    std::function<void()> on_retained_timeout = {},std::function<bool()> can_park = {});'
}
Edit-Source 'tools/server/server-queue.cpp' 'can_park &&' {
    param($s)
    $s=Replace-One $s '                              std::function<void()> on_retained_timeout) {' '                              std::function<void()> on_retained_timeout,std::function<bool()> can_park) {'
    Replace-One $s @'
        if (idle_sleep_ms < 0) {
            return false;
        }
'@ @'
        if (idle_sleep_ms < 0) {
            return false;
        }
        if (can_park && (!queue_tasks_deferred.empty() || !queue_tasks_unhandled.empty() || !can_park())) {
            return false;
        }
'@
}
Edit-Source 'common/arg.cpp' 'wds-vulkan-server-residency-v1' {
    param($s)
    Replace-One $s 'wds-vulkan-stream-v5: whole-context queued reads and shared sectors (WDS_NVME_STREAM=0 WDS_NVME_PACK_SECTORS=0 restores private batches)\n' 'wds-vulkan-stream-v5: whole-context queued reads and shared sectors (WDS_NVME_STREAM=0 WDS_NVME_PACK_SECTORS=0 restores private batches)\nwds-vulkan-server-residency-v1: opt-in standalone idle/wake pool with WDS_NVME_SERVER_POOL_MIB and WDS_NVME_SERVER_WARM_SECONDS\n'
}
Edit-Source 'common/arg.cpp' 'wds-vulkan-inflight-v1' {
    param($s)
    Replace-One $s 'wds-vulkan-server-residency-v1: opt-in standalone idle/wake pool with WDS_NVME_SERVER_POOL_MIB and WDS_NVME_SERVER_WARM_SECONDS\n' 'wds-vulkan-server-residency-v1: opt-in standalone idle/wake pool with WDS_NVME_SERVER_POOL_MIB and WDS_NVME_SERVER_WARM_SECONDS\nwds-vulkan-inflight-v1: WDS_NVME_INFLIGHT_MIB=64..256 (default 64); up to 32 requests of at most 16 MiB\n'
}
Edit-Source 'common/arg.cpp' 'wds-vulkan-large-request-v1' {
    param($s)
    Replace-One $s 'wds-vulkan-inflight-v1: WDS_NVME_INFLIGHT_MIB=64..256 (default 64); up to 32 requests of at most 16 MiB\n' 'wds-vulkan-inflight-v1: WDS_NVME_INFLIGHT_MIB=64..256 (default 64); up to 32 requests\nwds-vulkan-large-request-v1: explicit model WDS_NVME_CHUNK_KIB=4..65536; default unchanged\n'
}
Edit-Source 'common/arg.cpp' 'wds-vulkan-ram-staging-v1' {
    param($s)
    Replace-One $s 'wds-vulkan-large-request-v1: explicit model WDS_NVME_CHUNK_KIB=4..65536; default unchanged\n' 'wds-vulkan-large-request-v1: explicit model WDS_NVME_CHUNK_KIB=4..65536; default unchanged\nwds-vulkan-ram-staging-v1: aligned system RAM IO, completed-chunk CPU copy to Vulkan mapping\n'
}
Edit-Source 'common/arg.cpp' 'wds-vulkan-streaming-copy-v1' {
    param($s)
    Replace-One $s 'wds-vulkan-ram-staging-v1: aligned system RAM IO, completed-chunk CPU copy to Vulkan mapping\n' 'wds-vulkan-ram-staging-v1: aligned system RAM IO, completed-chunk CPU copy to Vulkan mapping\nwds-vulkan-streaming-copy-v1: optional WDS_NVME_STREAMING_COPY=1; default memcpy\n'
}
foreach($name in @('wds-vulkan-gpu-abi.h','wds-vulkan-bar-loader.h','wds-vulkan-bar-loader.cpp','wds-sector-layout.h','wds-vulkan-pool-api.h','wds-vulkan-residency-check.cpp','wds-vulkan-metadata-cache.h','wds-vulkan-metadata-cache.cpp','wds-server-retention.h','wds-vulkan-server-owner.h')){
    Copy-Changed (Join-Path $native $name) (Join-Path $source "src/$name")
}
Copy-Changed (Join-Path (Split-Path $native -Parent) 'windows-nvme-bar/wds-overlapped-read.h') (Join-Path $source 'src/wds-overlapped-read.h')
Write-Host 'Applied pinned portable Windows Vulkan NVMe weight-read adapter with bounded overlapped I/O.'

Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// WDS_VULKAN_GPU_PUBLICATION_V2' {
    param($s)
    Replace-One $s '#include "wds-vulkan-bar-backend.inc"' @'
// WDS_VULKAN_GPU_PUBLICATION_V2
#include "wds-vulkan-bar-backend.inc"
'@
}

Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan-types.h' 'std::shared_ptr<void> wds_gpu_ingress_cache;' {
    param($s)
    Replace-One $s 'struct vk_device_struct {' @'
struct vk_device_struct {
#ifdef _WIN32
    std::shared_ptr<void> wds_gpu_ingress_cache;
#endif
'@
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// WDS_VULKAN_GPU_PUBLICATION_CACHE_V1' {
    param($s)
    Replace-One $s '    VK_LOG_DEBUG("destroy device " << name);' @'
    VK_LOG_DEBUG("destroy device " << name);
#ifdef _WIN32
    // WDS_VULKAN_GPU_PUBLICATION_CACHE_V1
    wds_gpu_ingress_cache.reset();
#endif
'@
}

# Preserve the offsets of all pre-existing device fields. Upgrade the
# earlier cache-member-at-front patch in both fresh and existing trees.
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan-types.h' '// WDS_GPU_INGRESS_CACHE_TAIL_V2' {
    param($s)
    $s=Replace-One $s @'
struct vk_device_struct {
#ifdef _WIN32
    std::shared_ptr<void> wds_gpu_ingress_cache;
#endif
'@ 'struct vk_device_struct {'
    Replace-One $s '    ~vk_device_struct();' @'
#ifdef _WIN32
    // WDS_GPU_INGRESS_CACHE_TAIL_V2
    std::shared_ptr<void> wds_gpu_ingress_cache;
#endif
    ~vk_device_struct();
'@
}
# The allocation grouping target must not exceed the actual maximum
# VkBuffer size, even if the device allocation limit is larger.
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' '// WDS_VULKAN_BUFFER_LIMITS_V1' {
    param($s)
    Replace-One $s '        device->suballocation_block_size = std::min(device->suballocation_block_size, device->max_memory_allocation_size);' @'
        device->suballocation_block_size = std::min(device->suballocation_block_size, std::min(device->max_memory_allocation_size, device->max_buffer_size));
#ifdef _WIN32
        // WDS_VULKAN_BUFFER_LIMITS_V1
        std::fprintf(stderr,"WDS Vulkan device limits: max_buffer_bytes=%llu max_allocation_bytes=%llu group_target_bytes=%llu storage_range_bytes=%llu forced_buffer=%s forced_allocation=%s forced_group=%s\n",
            (unsigned long long)device->max_buffer_size,(unsigned long long)device->max_memory_allocation_size,
            (unsigned long long)device->suballocation_block_size,(unsigned long long)device->properties.limits.maxStorageBufferRange,
            GGML_VK_FORCE_MAX_BUFFER_SIZE?GGML_VK_FORCE_MAX_BUFFER_SIZE:"unset",
            GGML_VK_FORCE_MAX_ALLOCATION_SIZE?GGML_VK_FORCE_MAX_ALLOCATION_SIZE:"unset",
            GGML_VK_SUBALLOCATION_BLOCK_SIZE?GGML_VK_SUBALLOCATION_BLOCK_SIZE:"unset");
#endif
'@
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp' '// WDS_VULKAN_BUFFER_REJECTION_V1' {
    param($s)
    Replace-One $s '    if (size > device->max_buffer_size) {' @'
    if (size > device->max_buffer_size) {
#ifdef _WIN32
        // WDS_VULKAN_BUFFER_REJECTION_V1
        std::fprintf(stderr,"WDS Vulkan buffer rejected: requested_bytes=%llu max_buffer_bytes=%llu max_allocation_bytes=%llu group_target_bytes=%llu\n",
            (unsigned long long)size,(unsigned long long)device->max_buffer_size,
            (unsigned long long)device->max_memory_allocation_size,(unsigned long long)device->suballocation_block_size);
#endif
'@
}

# MSBuild has previously missed incremental changes to the included
# adapter. Stamp the actual translation unit with the content of every
# copied backend dependency, rather than requiring a new manual marker
# for each feature. Unchanged inputs leave the source timestamp intact.
$backendDir=Join-Path $source 'ggml/src/ggml-vulkan'
$backendInputs=@((Join-Path $backendDir 'wds-vulkan-bar-backend.inc'),(Join-Path $backendDir 'wds-vulkan-gpu-abi.h'))
$backendInputs+=@(Get-ChildItem -LiteralPath $backendNative -Recurse -File | Sort-Object FullName | ForEach-Object {$_.FullName})
$hashInput=($backendInputs | ForEach-Object {(Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash}) -join ':'
$sha256=[Security.Cryptography.SHA256]::Create()
try{$digest=[BitConverter]::ToString($sha256.ComputeHash([Text.Encoding]::UTF8.GetBytes($hashInput))).Replace('-','').ToLowerInvariant()}
finally{$sha256.Dispose()}
$stamp='// WDS_VULKAN_BACKEND_INPUT_SHA256: '+$digest
$v=[IO.File]::ReadAllText($vkPath).Replace([string][char]13,'')
$stampPattern='(?m)^// WDS_VULKAN_BACKEND_INPUT_SHA256: [0-9a-f]{64}\n'
$stampMatches=[regex]::Matches($v,$stampPattern)
if($stampMatches.Count -gt 1){throw 'Duplicate Vulkan backend input stamp'}
if($stampMatches.Count -eq 1){
    $updated=[regex]::Replace($v,$stampPattern,($stamp+[char]10))
}else{
    $updated=Replace-One $v $inc ($stamp+[char]10+$inc)
}
if($updated -cne $v){
    [IO.File]::WriteAllText($vkPath,$updated,$utf8)
    Write-Host "Vulkan backend inputs changed: $digest"
}

# Preload the already allocated pinned-host context as a bounded multi-drive
# batch. The normal per-tensor loop still accounts logical progress and
# honors cancellation. Metadata, lazy, imported mmap and validation stay upstream.
Edit-Source 'src/llama-model-loader.cpp' 'rootsmap_host_batch_v1' {
    param($s)
    $s=Replace-One $s '    for (struct ggml_tensor * cur : tensors) {' @'
#ifdef WDS_LLAMA_VULKAN_BAR
    // rootsmap_host_batch_v1
    std::vector<wds_rootsmap_host_range> rootsmap_host;
    const char * roots_host = getenv("WDS_NVME_ROOTSMAP_HOST");
    if (roots_host && strcmp(roots_host, "1") == 0 && files.size() == 1 &&
        use_mmap && !lmlocks && !check_tensors) {
        for (auto * t : tensors) {
            const auto * w = get_weight(ggml_get_name(t));
            if (w && w->idx == 0 && !lazy.has(t) && w->tensor &&
                ggml_nbytes(w->tensor) == ggml_nbytes(t) && w->tensor->type == t->type &&
                t->data && t->buffer && !t->view_src && !t->view_offs && ggml_is_contiguous(t) &&
                ggml_backend_buffer_is_host(t->buffer) &&
                strcmp(ggml_backend_buffer_name(t->buffer), "Vulkan_Host") == 0) {
                rootsmap_host.push_back({w->offs,t});
            }
        }
        if (!rootsmap_host.empty() && !wds_rootsmap_host_load(*files.at(0),rootsmap_host)) rootsmap_host.clear();
    }
#endif
    for (struct ggml_tensor * cur : tensors) {
'@
    Replace-One $s '        const bool from_mapping = use_mmap || lazy.has(cur);' @'
#ifdef WDS_LLAMA_VULKAN_BAR
        bool roots_host_loaded = false;
        for (const auto & r : rootsmap_host) if (r.tensor == cur) { roots_host_loaded = true; break; }
        if (roots_host_loaded) { size_done += n_size; continue; }
#endif
        const bool from_mapping = use_mmap || lazy.has(cur);
'@
}

Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan-types.h' 'roots_slot_requested' {
    param($s)
    Replace-One $s @'
    uint64_t transfer_semaphore_last_submitted {};
'@ @'
    uint64_t transfer_semaphore_last_submitted {};
#ifdef _WIN32
    vk_semaphore roots_slot_dma {};
    uint64_t roots_slot_requested {}, roots_slot_last_waited {};
#endif
'@
}

Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' 'ROOTS_SLOT_CONSUMER_TIMELINE_V1' {
    param($s)
    Replace-One $s @'
        ctx->transfer_semaphore_last_submitted = ctx->transfer_semaphore.value;
    }

    return result;
}

vk_context ggml_vk_get_transfer_ctx
'@ @'
        ctx->transfer_semaphore_last_submitted = ctx->transfer_semaphore.value;
    }
#ifdef _WIN32
    // ROOTS_SLOT_CONSUMER_TIMELINE_V1: wait only for the requested
    // slot batch, never automatically for the latest future transfer.
    if (ctx->roots_slot_last_waited<ctx->roots_slot_requested) {
        result->s->wait_semaphores.push_back({ctx->roots_slot_dma.s,ctx->roots_slot_requested});
        ctx->roots_slot_last_waited=ctx->roots_slot_requested;
    }
#endif

    return result;
}

vk_context ggml_vk_get_transfer_ctx
'@
}

Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' 'ROOTS_SLOT_SYNC_V1' {
    param($s)
    Replace-One $s @'
    VK_LOG_DEBUG("ggml_vk_synchronize()");

    bool do_transfer = !ctx->compute_ctx.expired();
'@ @'
    VK_LOG_DEBUG("ggml_vk_synchronize()");
#ifdef _WIN32
    // ROOTS_SLOT_SYNC_V1: all independent transfer command buffers must
    // retire before normal graph cleanup can reset the shared command pool.
    if (ctx->roots_slot_dma.s && ctx->roots_slot_dma.value) {
        auto sem=ctx->roots_slot_dma.s;
        auto val=ctx->roots_slot_dma.value;
        vk::SemaphoreWaitInfo info{vk::SemaphoreWaitFlags{},sem,val};
        VK_CHECK(ctx->device->device.waitSemaphores(info,UINT64_MAX),"slot DMA synchronize",ctx->device);
    }
#endif

    bool do_transfer = !ctx->compute_ctx.expired();
'@
}

Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' 'ROOTS_SLOT_DESTROY_V1' {
    param($s)
    Replace-One $s @'
    ggml_vk_graph_cleanup(ctx);

    ggml_vk_destroy_buffer(ctx->prealloc_x);
'@ @'
    ggml_vk_graph_cleanup(ctx);
#ifdef _WIN32
    // ROOTS_SLOT_DESTROY_V1: both queues were retired above.
    if (ctx->roots_slot_dma.s) ctx->device->device.destroySemaphore(ctx->roots_slot_dma.s);
    ctx->roots_slot_dma={};
#endif

    ggml_vk_destroy_buffer(ctx->prealloc_x);
'@
}

Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan-types.h' 'roots_slot_retired' {
    param($s)
    Replace-One $s @'
    vk_semaphore roots_slot_dma {};
'@ @'
    vk_semaphore roots_slot_dma {};
    vk_semaphore roots_slot_retired {};
'@
}

Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' 'ROOTS_SLOT_RETIRE_DESTROY_V1' {
    param($s)
    Replace-One $s @'
    ctx->roots_slot_dma={};
'@ @'
    ctx->roots_slot_dma={};
    // ROOTS_SLOT_RETIRE_DESTROY_V1: regular compute fence and slot DMA drained.
    if (ctx->roots_slot_retired.s) ctx->device->device.destroySemaphore(ctx->roots_slot_retired.s);
    ctx->roots_slot_retired={};
'@
}


Edit-Source 'src/llama-model-loader.cpp' 'rootsmap_host_load_or_join(' {
    param($s)
    Replace-One $s 'wds_rootsmap_host_load(*files.at(0),rootsmap_host)' 'wds_rootsmap_host_load_or_join(*files.at(0),rootsmap_host)'
}
Edit-Source 'src/llama-model.cpp' 'roots_parallel_host_scope_v1' {
    param($s)
    Replace-One $s @'
    // load tensor data
    for (auto & [ctx, bufs] : ctx_bufs) {
'@ @'
    // load tensor data
#ifdef WDS_LLAMA_VULKAN_BAR
    std::vector<ggml_context *> roots_host_contexts;
    for (const auto & entry:ctx_bufs) roots_host_contexts.push_back(entry.first);
    wds_rootsmap_host_scope roots_parallel_host_scope_v1(ml,roots_host_contexts,use_mlock);
    if (roots_parallel_host_scope_v1.active()) {
        // All destination buffers already exist. Load device contexts while
        // the worker reads disjoint pinned host tensors. Host contexts join
        // via load_all_data before accounting those tensors as complete.
        std::stable_partition(ctx_bufs.begin(),ctx_bufs.end(),[](const auto & x){
            return !x.second.empty() && !ggml_backend_buffer_is_host(x.second[0]);
        });
    }
#endif
    for (auto & [ctx, bufs] : ctx_bufs) {
'@
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan-types.h' 'roots_graph_retirement_ticket' {
    param($s)
    Replace-One $s '    vk_semaphore roots_slot_retired {};' @'
    vk_semaphore roots_slot_retired {};
    uint64_t roots_graph_retirement_ticket=0;
    uint64_t roots_fused_retirement_count=0;
    VkQueryPool roots_inference_queries=VK_NULL_HANDLE;
    struct roots_query { uint32_t bits; bool dma; bool ended; uint64_t bytes; };
    std::vector<roots_query> roots_inference_samples;
'@
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan-types.h' 'roots_inference_query_index' {
    param($s)
    Replace-One $s '    vk_command_pool * p {};' @'
    vk_command_pool * p {};
#ifdef _WIN32
    uint32_t roots_inference_query_index=UINT32_MAX;
#endif
'@
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' 'ROOTS_INFERENCE_PROFILE_V1' {
    param($s)
    Replace-One $s 'bool ggml_vk_build_graph(ggml_backend_vk_context * ctx, ggml_cgraph * cgraph, int node_idx, ggml_tensor *node_begin, int node_idx_begin, bool last_node, bool almost_ready, bool submit){' @'
#ifdef _WIN32
// ROOTS_INFERENCE_PROFILE_V1: bounded query pairs, collected only after
// existing queue synchronization, never wait for profiling on the hot path.
static bool roots_vk_flag(const char * name) {
    const char * p=std::getenv(name);return p && std::strcmp(p,"1")==0;
}
static void roots_vk_profile_begin(ggml_backend_vk_context * ctx,vk_context & command,bool dma,uint64_t bytes=0) {
    if (!roots_vk_flag("WDS_NVME_INFERENCE_TIMESTAMPS") || vk_perf_logger_enabled ||
        command->roots_inference_query_index!=UINT32_MAX || ctx->roots_inference_samples.size()>=4096) return;
    const auto family=dma?ctx->device->transfer_queue->queue_family_index:ctx->device->compute_queue->queue_family_index;
    const auto props=ctx->device->physical_device.getQueueFamilyProperties();
    if(family>=props.size() || !props[family].timestampValidBits || props[family].timestampValidBits>64)return;
    if(!ctx->roots_inference_queries){
        VkQueryPoolCreateInfo info{};info.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        info.queryType=VK_QUERY_TYPE_TIMESTAMP;info.queryCount=8192;
        if(vkCreateQueryPool(static_cast<VkDevice>(ctx->device->device),&info,nullptr,&ctx->roots_inference_queries)!=VK_SUCCESS)return;
    }
    const uint32_t i=uint32_t(ctx->roots_inference_samples.size());
    ctx->roots_inference_samples.push_back({props[family].timestampValidBits,dma,false,bytes});
    command->roots_inference_query_index=i;
    auto cmd=static_cast<VkCommandBuffer>(command->s->buffer->buf);
    vkCmdResetQueryPool(cmd,ctx->roots_inference_queries,i*2,2);
    vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,ctx->roots_inference_queries,i*2);
}
static void roots_vk_profile_end(ggml_backend_vk_context * ctx,vk_context & command) {
    const auto i=command->roots_inference_query_index;
    if(i==UINT32_MAX || i>=ctx->roots_inference_samples.size() || !command->s)return;
    if(ctx->roots_inference_samples[i].ended)return;
    vkCmdWriteTimestamp(static_cast<VkCommandBuffer>(command->s->buffer->buf),VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,ctx->roots_inference_queries,i*2+1);
    ctx->roots_inference_samples[i].ended=true;
}
static void roots_vk_profile_collect(ggml_backend_vk_context * ctx) {
    if(ctx->roots_inference_samples.empty() && !ctx->roots_fused_retirement_count)return;
    uint64_t copies=0,compute=0,bytes=0,missing=0;
    double dma_ms=0,compute_ms=0,dma_max=0,compute_max=0;
    for(uint32_t i=0;i<ctx->roots_inference_samples.size();++i){
        const auto & s=ctx->roots_inference_samples[i];
        uint64_t q[2]{};
        if(!s.ended || vkGetQueryPoolResults(static_cast<VkDevice>(ctx->device->device),ctx->roots_inference_queries,
             i*2,2,sizeof(q),q,sizeof(uint64_t),VK_QUERY_RESULT_64_BIT)!=VK_SUCCESS){++missing;continue;}
        const uint64_t mask=s.bits==64?UINT64_MAX:((uint64_t(1)<<s.bits)-1);
        const double ms=double((q[1]-q[0])&mask)*ctx->device->properties.limits.timestampPeriod/1e6;
        if(s.dma){++copies;bytes+=s.bytes;dma_ms+=ms;dma_max=std::max(dma_max,ms);}
        else{++compute;compute_ms+=ms;compute_max=std::max(compute_max,ms);}
    }
    std::fprintf(stderr,"roots inference GPU profile: dma_samples=%llu dma_bytes=%llu dma_ms=%.3f dma_max_ms=%.3f compute_samples=%llu compute_ms=%.3f compute_max_ms=%.3f missing=%llu fused_retirements=%llu\n",
        (unsigned long long)copies,(unsigned long long)bytes,dma_ms,dma_max,(unsigned long long)compute,compute_ms,compute_max,
        (unsigned long long)missing,(unsigned long long)ctx->roots_fused_retirement_count);
    ctx->roots_inference_samples.clear();ctx->roots_fused_retirement_count=0;
}
#endif
bool ggml_vk_build_graph(ggml_backend_vk_context * ctx, ggml_cgraph * cgraph, int node_idx, ggml_tensor *node_begin, int node_idx_begin, bool last_node, bool almost_ready, bool submit){
'@
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' 'ROOTS_COMPUTE_PROFILE_BEGIN_V1' {
    param($s)
    Replace-One $s @'
    vk_context compute_ctx = ggml_vk_get_compute_ctx(ctx);

    {
        // This logic detects dependencies
'@ @'
    vk_context compute_ctx = ggml_vk_get_compute_ctx(ctx);
#ifdef _WIN32
    roots_vk_profile_begin(ctx,compute_ctx,false); // ROOTS_COMPUTE_PROFILE_BEGIN_V1
#endif

    {
        // This logic detects dependencies
'@
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' 'ROOTS_FUSED_RETIREMENT_V1' {
    param($s)
    Replace-One $s @'
    if (submit || last_node) {
        ggml_vk_ctx_end(compute_ctx);
'@ @'
    if (submit || last_node) {
#ifdef _WIN32
        roots_vk_profile_end(ctx,compute_ctx);
        // ROOTS_FUSED_RETIREMENT_V1: signal on the final actual compute
        // submission, preserving the same timeline ordering. The existing
        // retire callback remains the fallback for an empty or unusual graph.
        if(last_node && ctx->roots_slot_retired.s && !vk_perf_logger_enabled &&
           ctx->device->async_use_transfer_queue && !ctx->device->serialize_submissions &&
           roots_vk_flag("WDS_NVME_FUSE_RETIREMENT")){
            ctx->roots_slot_retired.value++;
            compute_ctx->s->signal_semaphores.push_back(ctx->roots_slot_retired);
            ctx->roots_graph_retirement_ticket=ctx->roots_slot_retired.value;
            ++ctx->roots_fused_retirement_count;
        }
#endif
        ggml_vk_ctx_end(compute_ctx);
'@
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' 'ROOTS_GRAPH_RETIREMENT_RESET_V1' {
    param($s)
    Replace-One $s @'
    ctx->device->diag_cgraph = nullptr;
    ctx->device->diag_prev_start = -1;
'@ @'
#ifdef _WIN32
    ctx->roots_graph_retirement_ticket=0; // ROOTS_GRAPH_RETIREMENT_RESET_V1
#endif
    ctx->device->diag_cgraph = nullptr;
    ctx->device->diag_prev_start = -1;
'@
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' 'ROOTS_PROFILE_COLLECT_V1' {
    param($s)
    Replace-One $s '    VK_LOG_DEBUG("ggml_vk_graph_cleanup()");' @'
    VK_LOG_DEBUG("ggml_vk_graph_cleanup()");
#ifdef _WIN32
    roots_vk_profile_collect(ctx); // ROOTS_PROFILE_COLLECT_V1
#endif
'@
}
Edit-Source 'ggml/src/ggml-vulkan/ggml-vulkan.cpp' 'ROOTS_PROFILE_DESTROY_V1' {
    param($s)
    Replace-One $s '    ctx->roots_slot_retired={};' @'
    ctx->roots_slot_retired={};
    if(ctx->roots_inference_queries)vkDestroyQueryPool(static_cast<VkDevice>(ctx->device->device),ctx->roots_inference_queries,nullptr);
    ctx->roots_inference_queries=VK_NULL_HANDLE; // ROOTS_PROFILE_DESTROY_V1
'@
}


# Native CPU/GPU placement: use the same striped reader for ordinary
# allocated CPU weights, without changing their execution backend.
Edit-Source 'src/llama-model.cpp' 'roots_plain_cpu_stripes_v1' {
    param($s)
    Replace-One $s '        if ((ml.use_mmap || is_lazy_mapped) && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft) {' @'
        bool roots_plain_cpu_stripes_v1=false;
#ifdef WDS_LLAMA_VULKAN_BAR
        roots_plain_cpu_stripes_v1=ml.use_mmap && !is_lazy_mapped && !ml.no_alloc &&
            !ml.check_tensors && !use_mlock && ml.files.size()==1 && wds_rootsmap_cpu_allocate(buft);
#endif
        // Do not import a read-only GGUF mapping for a CPU buffer that
        // will receive real striped writes. All other buffer types retain
        // the upstream allocation and import policy.
        if (!roots_plain_cpu_stripes_v1 && (ml.use_mmap || is_lazy_mapped) && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft) {
'@
}
Edit-Source 'src/llama-model-loader.cpp' 'wds_rootsmap_host_tensor(t)' {
    param($s)
    Replace-One $s @'
                t->data && t->buffer && !t->view_src && !t->view_offs && ggml_is_contiguous(t) &&
                ggml_backend_buffer_is_host(t->buffer) &&
                strcmp(ggml_backend_buffer_name(t->buffer), "Vulkan_Host") == 0) {
'@ @'
                wds_rootsmap_host_tensor(t)) {
'@
}


Edit-Source 'src/llama-model.cpp' 'roots_startup_stages_v1' {
    param($s)
    $s=Replace-One $s '    // print memory requirements per buffer type' @'
#ifdef WDS_LLAMA_VULKAN_BAR
    wds_roots_startup_stage("buffers_allocated"); // roots_startup_stages_v1
#endif
    // print memory requirements per buffer type
'@
    $s=Replace-One $s '    // load tensor data' @'
#ifdef WDS_LLAMA_VULKAN_BAR
    wds_roots_startup_stage("weight_io_begin");
#endif
    // load tensor data
'@
    Replace-One $s '    load_tensors_hadamard();' @'
#ifdef WDS_LLAMA_VULKAN_BAR
    wds_roots_startup_stage("weight_io_complete");
#endif
    load_tensors_hadamard();
#ifdef WDS_LLAMA_VULKAN_BAR
    wds_roots_startup_stage("postprocessing_complete");
#endif
'@
}


Edit-Source 'src/llama-model.cpp' 'roots_parallel_host_scope_v1.require_publication();' {
    param($s)
    Replace-One $s '    wds_roots_startup_stage("weight_io_complete");' @'
    roots_parallel_host_scope_v1.require_publication();
    wds_roots_startup_stage("weight_io_complete");
'@
}

# Experimental exact-prompt embedding reuse. Only the selected graph path
# changes; ordinary token, mixed, adapter and transform paths remain intact.
Edit-Source 'src/llama-model.cpp' 'roots_early_prompt_tokens_v1' {
    param($s)
    $s=Replace-One $s '    wds_rootsmap_host_scope roots_parallel_host_scope_v1(ml,roots_host_contexts,use_mlock);' @'
    wds_rootsmap_host_scope roots_parallel_host_scope_v1(ml,roots_host_contexts,use_mlock);
    if (arch == LLM_ARCH_LLAMA && roots_parallel_host_scope_v1.active()) {
        if (const char* prompt=std::getenv("WDS_NVME_EARLY_PROMPT")) {
            if (*prompt && std::strlen(prompt)<=16384) {
                auto roots_early_prompt_tokens_v1=vocab.tokenize(std::string(prompt),true,true);
                if (!roots_early_prompt_tokens_v1.empty() && roots_early_prompt_tokens_v1.size()<=128)
                    roots_parallel_host_scope_v1.early_prompt_tokens=std::move(roots_early_prompt_tokens_v1);
            }
        }
    }
'@
    $s=Replace-One $s '    wds_roots_startup_stage("postprocessing_complete");' @'
    wds_roots_startup_stage("postprocessing_complete");
    roots_parallel_host_scope_v1.publish_early_prompt(tok_embd);
'@
    Replace-One $s 'llama_model::~llama_model() {' @'
llama_model::~llama_model() {
#ifdef WDS_LLAMA_VULKAN_BAR
    wds_early_prompt_forget(tok_embd);
#endif
'@
}
Edit-Source 'src/llama-graph.h' 'roots_early_prompt_selected_v1' {
    param($s)
    Replace-One $s '    float scale_tok = 1.0f;' @'
#ifdef WDS_LLAMA_VULKAN_BAR
    const ggml_tensor* roots_early_prompt_weight=nullptr;
    bool roots_early_prompt_selected_v1=false;
#endif
    float scale_tok = 1.0f;
'@
}
Edit-Source 'src/llama-graph.cpp' 'roots_early_prompt_selected_v1' {
    param($s)
    $s=Replace-One $s '#include "llama-graph.h"' @'
#include "llama-graph.h"
#ifdef WDS_LLAMA_VULKAN_BAR
#include "wds-vulkan-bar-loader.h"
#endif
'@
    $s=Replace-One $s 'void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {' @'
void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
#ifdef WDS_LLAMA_VULKAN_BAR
    if (roots_early_prompt_selected_v1) {
        std::vector<float> rows;
        if (!ubatch->token || ubatch->embd || ubatch->is_mixed() ||
            !wds_early_prompt_lookup(roots_early_prompt_weight,ubatch->token,ubatch->n_tokens,&rows) ||
            !embd || rows.size()*sizeof(float)!=ggml_nbytes(embd))
            throw std::runtime_error("early prompt graph input mismatch");
        ggml_backend_tensor_set(embd,rows.data(),0,ggml_nbytes(embd));
        std::fprintf(stderr,"roots early prompt reused: tokens=%u elements=%zu\n",
            ubatch->n_tokens,rows.size());
    }
#endif
'@
    $s=Replace-One $s 'bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {' @'
bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
#ifdef WDS_LLAMA_VULKAN_BAR
    // A different select branch changes graph topology. Rebuild instead
    // of using a reservation/previous graph with the wrong input path.
    if (roots_early_prompt_selected_v1 ||
        (roots_early_prompt_weight && !params.ubatch.embd && !params.ubatch.is_mixed() &&
         wds_early_prompt_lookup(roots_early_prompt_weight,params.ubatch.token,params.ubatch.n_tokens,nullptr)))
        return false;
#endif
'@
    $s=Replace-One $s '    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);' @'
    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);
#ifdef WDS_LLAMA_VULKAN_BAR
    // Preserve token semantics for all other graph inputs. Only unscaled,
    // unmodified Llama embeddings can bypass GET_ROWS via raw embeddings.
    if (arch==LLM_ARCH_LLAMA && n_embd_inp==n_embd && tok_scale==1.0f &&
        hparams.f_embedding_scale==0.0f && loras && loras->empty() &&
        (!hdmd || hdmd->inv.find(tok_embd)==hdmd->inv.end())) {
        inp->roots_early_prompt_weight=tok_embd;
        inp->roots_early_prompt_selected_v1=!ubatch.embd && !ubatch.is_mixed() &&
            wds_early_prompt_lookup(tok_embd,ubatch.token,ubatch.n_tokens,nullptr);
    }
#endif
'@
    Replace-One $s '    const int idx = ubatch.is_mixed() ? 2 : ubatch.token ? 0 : 1;' @'
    int idx = ubatch.is_mixed() ? 2 : ubatch.token ? 0 : 1;
#ifdef WDS_LLAMA_VULKAN_BAR
    if (inp->roots_early_prompt_selected_v1) idx=1;
#endif
'@
}

# Devstral Small 2 may use the mistral3 architecture rather than llama.
# Upgrade already-patched sources too; retain strict graph semantic gates.
Edit-Source 'src/llama-model.cpp' 'roots_early_prompt_admission_v2' {
    param($s)
    Replace-One $s @'
    if (arch == LLM_ARCH_LLAMA && roots_parallel_host_scope_v1.active()) {
        if (const char* prompt=std::getenv("WDS_NVME_EARLY_PROMPT")) {
            if (*prompt && std::strlen(prompt)<=16384) {
                auto roots_early_prompt_tokens_v1=vocab.tokenize(std::string(prompt),true,true);
                if (!roots_early_prompt_tokens_v1.empty() && roots_early_prompt_tokens_v1.size()<=128)
                    roots_parallel_host_scope_v1.early_prompt_tokens=std::move(roots_early_prompt_tokens_v1);
            }
        }
    }
'@ @'
    if (const char* prompt=std::getenv("WDS_NVME_EARLY_PROMPT")) {
        const bool supported=arch==LLM_ARCH_LLAMA || arch==LLM_ARCH_MISTRAL3;
        const char* reason="accepted";
        if (!supported) reason="architecture";
        else if (!roots_parallel_host_scope_v1.active()) reason="inactive_scope";
        else if (!*prompt || std::strlen(prompt)>16384) reason="prompt_length";
        else {
            auto roots_early_prompt_tokens_v1=vocab.tokenize(std::string(prompt),true,true);
            if (!roots_early_prompt_tokens_v1.empty() && roots_early_prompt_tokens_v1.size()<=128)
                roots_parallel_host_scope_v1.early_prompt_tokens=std::move(roots_early_prompt_tokens_v1);
            else reason="token_count";
        }
        std::fprintf(stderr,"roots early prompt admission: arch=%s active=%d tokens=%zu reason=%s\n",
            llm_arch_name(arch),int(roots_parallel_host_scope_v1.active()),
            roots_parallel_host_scope_v1.early_prompt_tokens.size(),reason); // roots_early_prompt_admission_v2
    }
'@
}
Edit-Source 'src/llama-graph.cpp' 'roots_early_prompt_graph_v2' {
    param($s)
    Replace-One $s @'
    if (arch==LLM_ARCH_LLAMA && n_embd_inp==n_embd && tok_scale==1.0f &&
        hparams.f_embedding_scale==0.0f && loras && loras->empty() &&
        (!hdmd || hdmd->inv.find(tok_embd)==hdmd->inv.end())) {
        inp->roots_early_prompt_weight=tok_embd;
        inp->roots_early_prompt_selected_v1=!ubatch.embd && !ubatch.is_mixed() &&
            wds_early_prompt_lookup(tok_embd,ubatch.token,ubatch.n_tokens,nullptr);
    }
'@ @'
    const bool roots_early_prompt_graph_v2=(arch==LLM_ARCH_LLAMA || arch==LLM_ARCH_MISTRAL3) &&
        n_embd_inp==n_embd && tok_scale==1.0f && hparams.f_embedding_scale==0.0f &&
        loras && loras->empty() && (!hdmd || hdmd->inv.find(tok_embd)==hdmd->inv.end());
    if (roots_early_prompt_graph_v2) {
        inp->roots_early_prompt_weight=tok_embd;
        inp->roots_early_prompt_selected_v1=!ubatch.embd && !ubatch.is_mixed() &&
            wds_early_prompt_lookup(tok_embd,ubatch.token,ubatch.n_tokens,nullptr);
    }
    if (std::getenv("WDS_NVME_EARLY_PROMPT") && ubatch.token && ubatch.n_tokens>1)
        std::fprintf(stderr,"roots early prompt graph admission: arch=%s tokens=%u eligible=%d selected=%d\n",
            llm_arch_name(arch),ubatch.n_tokens,int(roots_early_prompt_graph_v2),int(inp->roots_early_prompt_selected_v1));
'@
}

Edit-Source 'src/llama-model.cpp' 'roots_early_qkv_v1' {
    param($s)
    Replace-One $s '    if (roots_parallel_host_scope_v1.active()) {' @'
    // roots_early_qkv_v1: raw Mistral3 first-layer projections only.
    if (std::getenv("WDS_NVME_EARLY_QKV") &&
        arch==LLM_ARCH_MISTRAL3 && !roots_parallel_host_scope_v1.early_prompt_tokens.empty() &&
        hparams.f_embedding_scale==0.0f && hparams.n_embd_inp()==hparams.n_embd &&
        hparams.f_clamp_kqv==0.0f && hparams.n_layer()>0) {
        auto& l=layers[0];
        if (l.attn_norm && l.wq && l.wk && l.wv && !l.wqkv &&
            !l.wq_b && !l.wk_b && !l.wv_b && !l.wq_s && !l.wk_s && !l.wv_s) {
            roots_parallel_host_scope_v1.early_qkv_weights={l.attn_norm,l.wq,l.wk,l.wv};
            roots_parallel_host_scope_v1.early_qkv_eps=hparams.f_norm_rms_eps;
        }
    }
    if (roots_parallel_host_scope_v1.active()) {
'@
}

# Restore the architecture-local source from the already verified pinned
# git commit. Older migration attempts can leave mixed/duplicated blocks.
# Keep a byte-for-byte backup before replacing the obsolete consumer.
$mistralRelative='src/models/mistral3.cpp'
$mistralPath=Join-Path $source $mistralRelative
$mistralText=[IO.File]::ReadAllText($mistralPath)
if($mistralText -match 'roots_early_qkv_input_v1|roots_qkv_cached|roots_qkv_admission_v2|roots_qkv_consumer_moved_v3|roots_qkv_migration_v4'){
    $pinnedLines=git -C $source show "HEAD:$mistralRelative"
    if($LASTEXITCODE -ne 0 -or !$pinnedLines){throw 'Cannot read pinned Mistral3 source; no file changed.'}
    $pinnedText=($pinnedLines -join [char]10)+[char]10
    if(!$pinnedText.Contains('llama_model_mistral3::graph::graph(') -or !$pinnedText.Contains('build_qkv(model.layers[il], cur,') -or $pinnedText.Contains('roots_early_qkv_input_v1')){
        throw 'Unexpected pinned Mistral3 source; no file changed.'
    }
    $backupDir=Join-Path $source '.roots-qkv-migration-backups'
    New-Item -ItemType Directory -Path $backupDir -Force | Out-Null
    $hash=(Get-FileHash -LiteralPath $mistralPath -Algorithm SHA256).Hash
    $backup=Join-Path $backupDir ("mistral3-"+$hash+".cpp.bak")
    if(!(Test-Path -LiteralPath $backup)){Copy-Item -LiteralPath $mistralPath -Destination $backup -ErrorAction Stop}
    if((Get-FileHash -LiteralPath $backup -Algorithm SHA256).Hash -ne $hash){throw 'Mistral3 backup verification failed; no file changed.'}
    [IO.File]::WriteAllText($mistralPath,$pinnedText,$utf8)
    Write-Host "Restored pinned Mistral3 architecture source; previous source saved to $backup"
}
# Subsequent builds leave the architecture file untouched. The only QKV
# consumer is the shared graph patch below.

# Do not change the layout of llm_graph_context. Its header is consumed
# by multiple translation units, including model unity builds.
$graphHeader=Join-Path $source 'src/llama-graph.h'
$graphHeaderText=[IO.File]::ReadAllText($graphHeader).Replace([string][char]13,'')
if($graphHeaderText.Contains('roots_qkv_embedding_weight_v3')){
    $graphHeaderText=Replace-One $graphHeaderText @'
#ifdef WDS_LLAMA_VULKAN_BAR
    mutable const ggml_tensor* roots_qkv_embedding_weight_v3=nullptr;
#endif
'@ ''
    [IO.File]::WriteAllText($graphHeader,$graphHeaderText,$utf8)
}
Edit-Source 'src/llama-graph.cpp' 'roots_shared_qkv_input_v3' {
    param($s)
    $s=Replace-One $s '    if (inp->roots_early_prompt_selected_v1) idx=1;' @'
    if (inp->roots_early_prompt_selected_v1) {
        idx=1;
        roots_qkv_embedding_weight_v3=tok_embd;
    }
'@
    $s=Replace-One $s @'
llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
namespace {
class roots_shared_qkv_input_v3 final : public llm_graph_input_i {
public:
    const ggml_tensor* weight=nullptr;
    const ggml_tensor* norm=nullptr;
    const ggml_tensor* wq=nullptr;
    const ggml_tensor* wk=nullptr;
    const ggml_tensor* wv=nullptr;
    ggml_tensor* q=nullptr;
    ggml_tensor* k=nullptr;
    ggml_tensor* v=nullptr;
    void set_input(const llama_ubatch* ubatch) override {
        std::vector<float> rows;
        if (!ubatch->token || ubatch->embd || ubatch->is_mixed() ||
            !wds_early_qkv_lookup(weight,ubatch->token,ubatch->n_tokens,norm,wq,wk,wv,&rows) ||
            rows.size()*sizeof(float)!=ggml_nbytes(q)+ggml_nbytes(k)+ggml_nbytes(v))
            throw std::runtime_error("early QKV graph input mismatch");
        size_t offset=0;
        for (auto* t:{q,k,v}) {
            ggml_backend_tensor_set(t,rows.data()+offset,0,ggml_nbytes(t));
            offset+=ggml_nbytes(t)/sizeof(float);
        }
        std::fprintf(stderr,"roots early QKV reused: tokens=%u elements=%zu\n",ubatch->n_tokens,rows.size());
    }
    bool can_reuse(const llm_graph_params&) override { return false; }
};
}
#endif
llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
'@
    Replace-One $s @'
    const int64_t n_embd_q = n_embd_head_q * n_head_q;
    const int64_t n_embd_k = n_embd_head_k * n_head_k;

    ggml_tensor * Qcur, * Kcur, * Vcur;
'@ @'
    const int64_t n_embd_q = n_embd_head_q * n_head_q;
    const int64_t n_embd_k = n_embd_head_k * n_head_k;

#ifdef WDS_LLAMA_VULKAN_BAR
    if (arch==LLM_ARCH_MISTRAL3 && il==0 &&
        (roots_qkv_embedding_weight_v3 || std::getenv("WDS_NVME_EARLY_QKV_REUSE"))) {
        const char* reason="accepted";
        auto precision_override=[&](const ggml_tensor* w) {
            return prec_policy && (prec_policy->prec_src1.count(w) || prec_policy->prec_acc.count(w));
        };
        auto transformed=[&](const ggml_tensor* w) { return hdmd && hdmd->rot.count(w); };
        const auto& l=layer;
        if (!roots_qkv_embedding_weight_v3) reason="embedding_not_selected";
        else if (!reshape || !ubatch.token || ubatch.embd || ubatch.is_mixed()) reason="batch_type";
        else if (!loras || !loras->empty()) reason="lora";
        else if (hparams.f_clamp_kqv!=0.0f) reason="clamp";
        else if (!l.attn_norm || !l.wq || !l.wk || !l.wv || l.wqkv) reason="weight_layout";
        else if (!cur || cur->op!=GGML_OP_MUL || cur->src[1]!=l.attn_norm ||
                 !cur->src[0] || cur->src[0]->op!=GGML_OP_RMS_NORM) reason="norm_graph";
        else if (l.wq_b || l.wk_b || l.wv_b || l.wq_s || l.wk_s || l.wv_s) reason="bias_or_scale";
        else if (transformed(l.wq) || transformed(l.wk) || transformed(l.wv)) reason="hadamard";
        else if (precision_override(l.wq) || precision_override(l.wk) || precision_override(l.wv) ||
                 l.wq->type==GGML_TYPE_NVFP4 || l.wk->type==GGML_TYPE_NVFP4 || l.wv->type==GGML_TYPE_NVFP4) reason="precision";
        else if (l.wq->ne[1]!=n_embd_q || l.wk->ne[1]!=n_embd_k ||
                 l.wv->ne[1]!=n_embd_head_v*n_head_v) reason="projection_shape";
        else if (!wds_early_qkv_lookup(roots_qkv_embedding_weight_v3,ubatch.token,ubatch.n_tokens,
                     l.attn_norm,l.wq,l.wk,l.wv,nullptr)) reason="cache_miss";
        const bool selected=std::strcmp(reason,"accepted")==0;
        if (ubatch.n_tokens>1)
            std::fprintf(stderr,"roots early QKV graph admission: tokens=%u selected=%d reason=%s q=%lld k=%lld v=%lld expected_q=%lld expected_kv=%lld\n",
                ubatch.n_tokens,int(selected),reason,
                (long long)(l.wq?l.wq->ne[1]:0),(long long)(l.wk?l.wk->ne[1]:0),(long long)(l.wv?l.wv->ne[1]:0),
                (long long)n_embd_q,(long long)n_embd_k);
        if (selected) {
            auto inp=std::make_unique<roots_shared_qkv_input_v3>();
            inp->weight=roots_qkv_embedding_weight_v3;
            inp->norm=l.attn_norm; inp->wq=l.wq; inp->wk=l.wk; inp->wv=l.wv;
            inp->q=ggml_new_tensor_3d(ctx0,GGML_TYPE_F32,n_embd_head_q,n_head_q,n_tokens);
            inp->k=ggml_new_tensor_3d(ctx0,GGML_TYPE_F32,n_embd_head_k,n_head_k,n_tokens);
            inp->v=ggml_new_tensor_3d(ctx0,GGML_TYPE_F32,n_embd_head_v,n_head_v,n_tokens);
            for(auto* t:{inp->q,inp->k,inp->v}) ggml_set_input(t);
            cb(inp->q,"Qcur",il); cb(inp->k,"Kcur",il); cb(inp->v,"Vcur",il);
            llm_graph_qkv out={inp->q,inp->k,inp->v};
            res->add_input(std::move(inp));
            return out;
        }
    }
#endif

    ggml_tensor * Qcur, * Kcur, * Vcur;
'@
}

# The shared consumer must not depend on a new graph-context data member.
# Identify the selected raw embedding in the existing graph and resolve
# the cache key through the exact four model-owned weight identities.
Edit-Source 'src/llama-graph.cpp' 'roots_qkv_no_layout_v4' {
    param($s)
    $s=Replace-One $s @'
    if (inp->roots_early_prompt_selected_v1) {
        idx=1;
        roots_qkv_embedding_weight_v3=tok_embd;
    }
'@ @'
    if (inp->roots_early_prompt_selected_v1) idx=1;
'@
    $s=Replace-One $s @'
    if (arch==LLM_ARCH_MISTRAL3 && il==0 &&
        (roots_qkv_embedding_weight_v3 || std::getenv("WDS_NVME_EARLY_QKV_REUSE"))) {
        const char* reason="accepted";
'@ @'
    if (arch==LLM_ARCH_MISTRAL3 && il==0 &&
        std::getenv("WDS_NVME_EARLY_QKV_REUSE")) {
        const char* reason="accepted"; // roots_qkv_no_layout_v4
        const ggml_tensor* cached_weight=nullptr;
'@
    $s=Replace-One $s @'
        if (!roots_qkv_embedding_weight_v3) reason="embedding_not_selected";
        else if (!reshape || !ubatch.token || ubatch.embd || ubatch.is_mixed()) reason="batch_type";
'@ @'
        if (!reshape || !ubatch.token || ubatch.embd || ubatch.is_mixed()) reason="batch_type";
        else if (!res->t_inp_embd || res->t_inp_embd->op!=GGML_OP_NONE ||
                 !(res->t_inp_embd->flags & GGML_TENSOR_FLAG_INPUT) ||
                 hparams.n_embd_inp()!=n_embd || hparams.f_embedding_scale!=0.0f)
            reason="embedding_not_selected";
'@
    $s=Replace-One $s @'
                 !cur->src[0] || cur->src[0]->op!=GGML_OP_RMS_NORM) reason="norm_graph";
'@ @'
                 !cur->src[0] || cur->src[0]->op!=GGML_OP_RMS_NORM ||
                 cur->src[0]->src[0]!=res->t_inp_embd) reason="norm_graph";
'@
    $s=Replace-One $s @'
        else if (!wds_early_qkv_lookup(roots_qkv_embedding_weight_v3,ubatch.token,ubatch.n_tokens,
                     l.attn_norm,l.wq,l.wk,l.wv,nullptr)) reason="cache_miss";
'@ @'
        else if (!(cached_weight=wds_early_qkv_find_weight(ubatch.token,ubatch.n_tokens,
                     l.attn_norm,l.wq,l.wk,l.wv))) reason="cache_miss";
'@
    Replace-One $s '            inp->weight=roots_qkv_embedding_weight_v3;' '            inp->weight=cached_weight;'
}

# Layer-zero dense CPU prefill experiment, not a live KV-cache replacement.
Edit-Source 'src/llama-model.cpp' 'roots_early_layer_v1' {
    param($s)
    Replace-One $s '            roots_parallel_host_scope_v1.early_qkv_eps=hparams.f_norm_rms_eps;' @'
            roots_parallel_host_scope_v1.early_qkv_eps=hparams.f_norm_rms_eps;
            // roots_early_layer_v1: default causal, ordinary RoPE, dense SwiGLU.
            if (std::getenv("WDS_NVME_EARLY_LAYER")) {
                const bool rope_ok=hparams.rope_type==LLAMA_ROPE_TYPE_NORM &&
                    (hparams.rope_scaling_type_train==LLAMA_ROPE_SCALING_TYPE_NONE ||
                     hparams.rope_scaling_type_train==LLAMA_ROPE_SCALING_TYPE_LINEAR) &&
                    hparams.yarn_ext_factor<=0 && !l.rope_long && !l.rope_short;
                const bool dense_ok=l.wo && l.ffn_norm && l.ffn_up && l.ffn_gate && l.ffn_down &&
                    !l.wo_b && !l.wo_s && !l.ffn_gate_inp && !l.ffn_norm_ada_down &&
                    !l.ffn_up_b && !l.ffn_gate_b && !l.ffn_down_b &&
                    !l.ffn_up_s && !l.ffn_gate_s && !l.ffn_down_s &&
                    hparams.swiglu_clamp_shexp[0]<=1e-6f;
                const bool attention_ok=hparams.causal_attn &&
                    (hparams.n_swa==0 || hparams.n_swa>=roots_parallel_host_scope_v1.early_prompt_tokens.size()) &&
                    hparams.f_attn_temp_scale==0.0f && hparams.f_max_alibi_bias==0.0f &&
                    !hparams.attn_soft_cap && hparams.n_embd_head_k()==hparams.n_embd_head_v() &&
                    hparams.n_rot()==hparams.n_embd_head_k();
                if (rope_ok && dense_ok && attention_ok && hdmd.weight_blocks.empty() &&
                    hdmd.inverse_blocks.empty() && prec_policy.prec_src1.empty() && prec_policy.prec_acc.empty()) {
                    auto& spec=roots_parallel_host_scope_v1.early_layer;
                    spec.weights={l.wo,l.ffn_norm,l.ffn_up,l.ffn_gate,l.ffn_down};
                    if(l.rope_freqs)spec.weights.push_back(l.rope_freqs);
                    spec.head_dim=hparams.n_embd_head_k();
                    spec.heads=hparams.n_head();
                    spec.kv_heads=hparams.n_head_kv();
                    spec.ctx_orig=hparams.n_ctx_orig_yarn?hparams.n_ctx_orig_yarn:hparams.n_ctx_train;
                    spec.eps=hparams.f_norm_rms_eps;
                    spec.base=hparams.rope_freq_base_train;
                    spec.scale=hparams.rope_scaling_type_train==LLAMA_ROPE_SCALING_TYPE_NONE?1.0f:hparams.rope_freq_scale_train;
                    spec.attn_factor=hparams.yarn_attn_factor*hparams.rope_attn_factor;
                    spec.beta_fast=hparams.yarn_beta_fast;
                    spec.beta_slow=hparams.yarn_beta_slow;
                    spec.kq_scale=hparams.f_attention_scale==0.0f?1.0f/std::sqrt(float(spec.head_dim)):hparams.f_attention_scale;
                } else {
                    std::fprintf(stderr,"roots early layer unsupported: rope=%d dense=%d attention=%d\n",
                        int(rope_ok),int(dense_ok),int(attention_ok));
                }
            }
'@
}

# Match the default context's YaRN and attention-temperature initialization
# for Mistral3; still reject unsupported geometry, transforms and soft caps.
Edit-Source 'src/llama-model.cpp' 'roots_early_layer_yarn_v2' {
    param($s)
    $s=Replace-One $s @'
                const bool rope_ok=hparams.rope_type==LLAMA_ROPE_TYPE_NORM &&
                    (hparams.rope_scaling_type_train==LLAMA_ROPE_SCALING_TYPE_NONE ||
                     hparams.rope_scaling_type_train==LLAMA_ROPE_SCALING_TYPE_LINEAR) &&
                    hparams.yarn_ext_factor<=0 && !l.rope_long && !l.rope_short;
'@ @'
                const bool rope_ok=hparams.rope_type==LLAMA_ROPE_TYPE_NORM &&
                    (hparams.rope_scaling_type_train==LLAMA_ROPE_SCALING_TYPE_NONE ||
                     hparams.rope_scaling_type_train==LLAMA_ROPE_SCALING_TYPE_LINEAR ||
                     hparams.rope_scaling_type_train==LLAMA_ROPE_SCALING_TYPE_YARN) &&
                    !l.rope_long && !l.rope_short &&
                    std::isfinite(hparams.rope_freq_base_train) && hparams.rope_freq_base_train>0 &&
                    std::isfinite(hparams.rope_freq_scale_train) && hparams.rope_freq_scale_train>0;
'@
    $s=Replace-One $s @'
                    hparams.f_attn_temp_scale==0.0f && hparams.f_max_alibi_bias==0.0f &&
'@ @'
                    (hparams.f_attn_temp_scale==0.0f || hparams.n_attn_temp_floor_scale>0) &&
                    hparams.f_max_alibi_bias==0.0f &&
'@
    $s=Replace-One $s @'
                    spec.attn_factor=hparams.yarn_attn_factor*hparams.rope_attn_factor;
'@ @'
                    // roots_early_layer_yarn_v2: defaults from llama-context.cpp.
                    spec.ext_factor=hparams.yarn_ext_factor<0.0f?
                        (hparams.rope_scaling_type_train==LLAMA_ROPE_SCALING_TYPE_YARN?1.0f:0.0f):
                        hparams.yarn_ext_factor;
                    spec.attn_factor=hparams.yarn_attn_factor;
                    if(spec.ext_factor!=0.0f){
                        const float factor=1.0f/spec.scale;
                        const auto mscale=[](float f,float m){return f<=1.0f?1.0f:0.1f*m*std::log(f)+1.0f;};
                        spec.attn_factor=mscale(factor,1.0f);
                        if(hparams.rope_yarn_log_mul!=0.0f)
                            spec.attn_factor/=mscale(factor,hparams.rope_yarn_log_mul);
                        spec.attn_factor*=1.0f/(1.0f+0.1f*std::log(factor));
                    }
                    spec.attn_factor*=hparams.rope_attn_factor;
                    spec.temp_scale=hparams.f_attn_temp_scale;
                    spec.temp_offset=hparams.f_attn_temp_offset;
                    spec.temp_length=hparams.n_attn_temp_floor_scale;
                    spec.temp_pow=hparams.attn_temp_pow;
'@
    Replace-One $s @'
                    std::fprintf(stderr,"roots early layer unsupported: rope=%d dense=%d attention=%d\n",
                        int(rope_ok),int(dense_ok),int(attention_ok));
'@ @'
                    std::fprintf(stderr,"roots early layer unsupported: rope=%d dense=%d attention=%d\n",
                        int(rope_ok),int(dense_ok),int(attention_ok));
                    std::fprintf(stderr,"roots early layer config: rope_type=%d rope_scaling=%d ext=%.6g base=%.6g scale=%.6g rope_long=%d rope_short=%d causal=%d swa=%u temp=%.6g temp_length=%u alibi=%.6g softcap=%d head_k=%u head_v=%u rot=%u hdmd_weights=%zu hdmd_inverse=%zu precision=%zu\n",
                        int(hparams.rope_type),int(hparams.rope_scaling_type_train),double(hparams.yarn_ext_factor),
                        double(hparams.rope_freq_base_train),double(hparams.rope_freq_scale_train),
                        int(l.rope_long!=nullptr),int(l.rope_short!=nullptr),int(hparams.causal_attn),unsigned(hparams.n_swa),
                        double(hparams.f_attn_temp_scale),unsigned(hparams.n_attn_temp_floor_scale),
                        double(hparams.f_max_alibi_bias),int(hparams.attn_soft_cap),
                        unsigned(hparams.n_embd_head_k()),unsigned(hparams.n_embd_head_v()),unsigned(hparams.n_rot()),
                        hdmd.weight_blocks.size(),hdmd.inverse_blocks.size(),prec_policy.prec_src1.size()+prec_policy.prec_acc.size());
'@
}

# Compare the qualified early layer against the ordinary request graph.
# No live KV or activation substitution; no new context data members.
Edit-Source 'src/llama-context.cpp' 'roots_early_layer_compare_v1' {
    param($s)
    $s=Replace-One $s '#include "llama-context.h"' @'
#include "llama-context.h"
#ifdef WDS_LLAMA_VULKAN_BAR
#include "wds-vulkan-bar-loader.h"
#include "llama-model.h"
#include "llama-batch.h"
#include <cstdlib>
#include <cstdio>
#include <algorithm>
namespace {
bool roots_early_layer_compare_v1(const llama_model& model,const llama_ubatch& ubatch,std::vector<float>* rows){
    if(!std::getenv("WDS_NVME_EARLY_LAYER_COMPARE") || model.arch!=LLM_ARCH_MISTRAL3 ||
       !ubatch.token || ubatch.embd || ubatch.is_mixed() || !ubatch.pos || ubatch.n_seqs_unq!=1 ||
       !ubatch.n_tokens || ubatch.n_tokens>128)return false;
    for(uint32_t i=0;i<ubatch.n_tokens;++i)if(ubatch.pos[i]!=int32_t(i))return false;
    return wds_early_layer_lookup(model.tok_embd,ubatch.token,ubatch.n_tokens,rows);
}
}
#endif
'@
    $s=Replace-One $s @'
        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
        if(il==0 && std::strcmp(name,"l_out")==0 && roots_early_layer_compare_v1(model,ubatch,nullptr))
            ggml_set_output(cur);
#endif
        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
'@
    Replace-One $s @'
    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
    std::vector<float> early_layer;
    if(roots_early_layer_compare_v1(model,ubatch,&early_layer)){
        auto* actual=ggml_graph_get_tensor(res->get_gf(),"l_out-0");
        if(actual && actual->type==GGML_TYPE_F32 && ggml_is_contiguous(actual) &&
           (actual->flags & GGML_TENSOR_FLAG_OUTPUT) && actual->buffer &&
           ggml_nbytes(actual)==early_layer.size()*sizeof(float)){
            ggml_backend_sched_synchronize(sched.get());
            std::vector<float> live(early_layer.size());
            ggml_backend_tensor_get(actual,live.data(),0,ggml_nbytes(actual));
            double err2=0,ref2=0,max_abs=0;
            size_t nonfinite=0,exact=0;
            for(size_t i=0;i<live.size();++i){
                if(!std::isfinite(live[i])||!std::isfinite(early_layer[i])){++nonfinite;continue;}
                const double d=double(live[i])-early_layer[i];
                err2+=d*d;ref2+=double(live[i])*live[i];
                max_abs=std::max(max_abs,std::abs(d));
                exact+=live[i]==early_layer[i];
            }
            const double rel_l2=std::sqrt(err2/std::max(ref2,1e-30));
            std::fprintf(stderr,"roots early layer live compare: tokens=%u elements=%zu exact=%zu nonfinite=%zu max_abs=%.9g rel_l2=%.9g\n",
                ubatch.n_tokens,live.size(),exact,nonfinite,max_abs,rel_l2);
        }else{
            std::fprintf(stderr,"roots early layer live compare unavailable: layer output missing or invalid\n");
        }
    }
#endif
    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(
'@
}

# Consume the validated layer boundary, without bypassing ordinary attention
# and KV writes (build_attn explicitly expands both before build_cvec).
# No conditional changes to graph context layout.
Edit-Source 'src/llama-graph.cpp' 'roots_early_layer_reuse_v1' {
    param($s)
    Replace-One $s @'
ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    return cvec->apply_to(ctx0, cur, il);
}
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
namespace {
class roots_early_layer_reuse_v1 final : public llm_graph_input_i {
public:
    const ggml_tensor* weight=nullptr;
    ggml_tensor* output=nullptr;
    void set_input(const llama_ubatch* b) override {
        std::vector<float> rows;
        if(!b->token||!b->pos||b->embd||b->is_mixed()||b->n_seqs_unq!=1||
           !wds_early_layer_lookup(weight,b->token,b->n_tokens,&rows)||
           rows.size()*sizeof(float)!=ggml_nbytes(output))
            throw std::runtime_error("early layer input mismatch");
        for(uint32_t i=0;i<b->n_tokens;++i)
            if(b->pos[i]!=int32_t(i))throw std::runtime_error("early layer position mismatch");
        ggml_backend_tensor_set(output,rows.data(),0,ggml_nbytes(output));
        std::fprintf(stderr,"roots early layer reused: tokens=%u elements=%zu kv=ordinary attention=ordinary\n",b->n_tokens,rows.size());
    }
    bool can_reuse(const llm_graph_params&) override {return false;}
};
}
#endif
ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    auto* ordinary=cvec->apply_to(ctx0,cur,il);
#ifdef WDS_LLAMA_VULKAN_BAR
    if(arch==LLM_ARCH_MISTRAL3&&il==0&&std::getenv("WDS_NVME_EARLY_LAYER_REUSE")&&ubatch.n_tokens>1){
        const char* reason="accepted";
        const ggml_tensor* weight=nullptr;
        const auto* kv=dynamic_cast<const llama_kv_cache_context*>(mctx);
        // Match the dense Mistral residual topology: (FFN down + (wo + embedding)).
        const auto* down=cur&&cur->op==GGML_OP_ADD?cur->src[0]:nullptr;
        const auto* residual=cur&&cur->op==GGML_OP_ADD?cur->src[1]:nullptr;
        const auto* wo=residual&&residual->op==GGML_OP_ADD?residual->src[0]:nullptr;
        if(!ubatch.token||ubatch.embd||ubatch.is_mixed()||!ubatch.pos||
           ubatch.n_seqs_unq!=1||ubatch.n_tokens>128)reason="batch_type";
        else if(cparams.n_seq_max!=1||!cparams.causal_attn||!cparams.flash_attn||
                cparams.training||cparams.warmup||cparams.cb_eval||
                !kv||kv->type_k()!=GGML_TYPE_F16||kv->type_v()!=GGML_TYPE_F16)reason="context";
        else if(ordinary!=cur||!loras||!loras->empty()||hdmd)reason="adapter";
        else if(!res->t_inp_embd||res->t_inp_embd->op!=GGML_OP_NONE||
                !(res->t_inp_embd->flags&GGML_TENSOR_FLAG_INPUT))reason="embedding_not_selected";
        else if(!down||down->op!=GGML_OP_MUL_MAT||!down->src[0]||
                !wo||wo->op!=GGML_OP_MUL_MAT||!wo->src[0]||
                residual->src[1]!=res->t_inp_embd||
                cur->type!=GGML_TYPE_F32||cur->ne[0]!=n_embd||cur->ne[1]!=n_tokens)reason="layer_topology";
        else{
            for(uint32_t i=0;i<ubatch.n_tokens;++i)
                if(ubatch.pos[i]!=int32_t(i)){reason="positions";break;}
            if(std::strcmp(reason,"accepted")==0){
                wds_early_layer_spec actual;
                actual.head_dim=int(n_embd_head_k);
                actual.heads=int(n_head);actual.kv_heads=int(n_head_kv);actual.ctx_orig=int(n_ctx_orig);
                actual.eps=norm_rms_eps;actual.base=freq_base;actual.scale=freq_scale;
                actual.ext_factor=ext_factor;actual.attn_factor=attn_factor;
                actual.beta_fast=beta_fast;actual.beta_slow=beta_slow;
                actual.kq_scale=hparams.f_attention_scale==0.0f?1.0f/std::sqrt(float(n_embd_head_k)):hparams.f_attention_scale;
                actual.temp_scale=hparams.f_attn_temp_scale;actual.temp_offset=hparams.f_attn_temp_offset;
                actual.temp_length=hparams.n_attn_temp_floor_scale;actual.temp_pow=hparams.attn_temp_pow;
                weight=wds_early_layer_find_weight(ubatch.token,ubatch.n_tokens,down->src[0],wo->src[0],actual);
                if(!weight)reason="cache_or_context_mismatch";
            }
        }
        std::fprintf(stderr,"roots early layer reuse admission: tokens=%u selected=%d reason=%s\n",
            ubatch.n_tokens,int(weight!=nullptr),reason);
        if(weight){
            auto input=std::make_unique<roots_early_layer_reuse_v1>();
            input->weight=weight;
            input->output=ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,n_embd,n_tokens);
            ggml_set_input(input->output);
            // Keep the already selected embedding allocated for set_inputs.
            ggml_build_forward_expand(gf,res->t_inp_embd);
            auto* out=input->output;
            res->add_input(std::move(input));
            return out;
        }
    }
#endif
    return ordinary;
}
'@
}

# Admit a contiguous prefix of dense Mistral3 layers with identical geometry
# and semantics. The loader independently checks every actual host destination.
Edit-Source 'src/llama-model.cpp' 'roots_early_chain_v1' {
    param($s)
    Replace-One $s '                    spec.temp_pow=hparams.attn_temp_pow;' @'
                    spec.temp_pow=hparams.attn_temp_pow;
                    // roots_early_chain_v1: no gaps across GPU or unsupported layers.
                    if(std::getenv("WDS_NVME_EARLY_CHAIN")){
                        for(uint32_t i=1;i+1<hparams.n_layer();++i){
                            const auto& next=layers[i];
                            const bool supported=next.attn_norm&&next.wq&&next.wk&&next.wv&&!next.wqkv&&
                                !next.wq_b&&!next.wk_b&&!next.wv_b&&!next.wq_s&&!next.wk_s&&!next.wv_s&&
                                next.wo&&next.ffn_norm&&next.ffn_up&&next.ffn_gate&&next.ffn_down&&
                                !next.wo_b&&!next.wo_s&&!next.ffn_gate_inp&&!next.ffn_norm_ada_down&&
                                !next.ffn_up_b&&!next.ffn_gate_b&&!next.ffn_down_b&&
                                !next.ffn_up_s&&!next.ffn_gate_s&&!next.ffn_down_s&&
                                !next.rope_long&&!next.rope_short&&hparams.swiglu_clamp_shexp[i]<=1e-6f&&
                                hparams.n_head(i)==hparams.n_head()&&hparams.n_head_kv(i)==hparams.n_head_kv()&&
                                hparams.n_embd_head_k(i)==hparams.n_embd_head_k()&&
                                hparams.n_embd_head_v(i)==hparams.n_embd_head_v()&&hparams.n_rot(i)==hparams.n_rot();
                            if(!supported){
                                std::fprintf(stderr,"roots early chain stop: layer=%u reason=configuration\n",i);
                                break;
                            }
                            wds_early_chain_spec stage;
                            stage.qkv={next.attn_norm,next.wq,next.wk,next.wv};
                            stage.layer=spec;
                            stage.layer.weights={next.wo,next.ffn_norm,next.ffn_up,next.ffn_gate,next.ffn_down};
                            if(next.rope_freqs)stage.layer.weights.push_back(next.rope_freqs);
                            roots_parallel_host_scope_v1.early_chain.push_back(std::move(stage));
                        }
                    }
'@
}

# Pin and compare each retained boundary against the live graph. This is
# deliberately diagnostic only: later-layer reuse requires exact qualification.
Edit-Source 'src/llama-context.cpp' 'roots_early_chain_compare_v1' {
    param($s)
    $s=Replace-One $s @'
        if(il==0 && std::strcmp(name,"l_out")==0 && roots_early_layer_compare_v1(model,ubatch,nullptr))
            ggml_set_output(cur);
'@ @'
        if(std::strcmp(name,"l_out")==0 && roots_early_layer_compare_v1(model,ubatch,nullptr)){
            if(il==0 || (il>0 && std::getenv("WDS_NVME_EARLY_CHAIN") &&
               wds_early_chain_lookup(model.tok_embd,ubatch.token,ubatch.n_tokens,size_t(il),nullptr)))
                ggml_set_output(cur);
        }
'@
    Replace-One $s @'
            std::fprintf(stderr,"roots early layer live compare: tokens=%u elements=%zu exact=%zu nonfinite=%zu max_abs=%.9g rel_l2=%.9g\n",
                ubatch.n_tokens,live.size(),exact,nonfinite,max_abs,rel_l2);
'@ @'
            std::fprintf(stderr,"roots early layer live compare: tokens=%u elements=%zu exact=%zu nonfinite=%zu max_abs=%.9g rel_l2=%.9g\n",
                ubatch.n_tokens,live.size(),exact,nonfinite,max_abs,rel_l2);
            // roots_early_chain_compare_v1: synchronization above covers all
            // retained outputs. Never read an unpinned graph allocation.
            if(std::getenv("WDS_NVME_EARLY_CHAIN")){
                for(size_t il=1;il<model.hparams.n_layer();++il){
                    std::vector<float> expected;
                    if(!wds_early_chain_lookup(model.tok_embd,ubatch.token,ubatch.n_tokens,il,&expected))break;
                    const auto name=std::string("l_out-")+std::to_string(il);
                    auto* t=ggml_graph_get_tensor(res->get_gf(),name.c_str());
                    if(!t||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)||
                       !(t->flags&GGML_TENSOR_FLAG_OUTPUT)||!t->buffer||
                       ggml_nbytes(t)!=expected.size()*sizeof(float)){
                        std::fprintf(stderr,"roots early chain compare unavailable: layer=%zu\n",il);
                        break;
                    }
                    std::vector<float> values(expected.size());
                    ggml_backend_tensor_get(t,values.data(),0,ggml_nbytes(t));
                    size_t equal=0,bad=0;
                    double e2=0,r2=0,maxerr=0;
                    for(size_t k=0;k<values.size();++k){
                        if(!std::isfinite(values[k])||!std::isfinite(expected[k])){++bad;continue;}
                        const double d=double(values[k])-expected[k];
                        equal+=values[k]==expected[k];
                        e2+=d*d;r2+=double(values[k])*values[k];
                        maxerr=std::max(maxerr,std::abs(d));
                    }
                    std::fprintf(stderr,"roots early chain live compare: layer=%zu tokens=%u elements=%zu exact=%zu nonfinite=%zu max_abs=%.9g rel_l2=%.9g\n",
                        il,ubatch.n_tokens,values.size(),equal,bad,maxerr,std::sqrt(e2/std::max(r2,1e-30)));
                }
            }
'@
}

# Trace the first divergent ordinary layer, without substituting its output.
# Name the raw matmuls before the architecture reuses Qcur/Kcur names for RoPE.
Edit-Source 'src/llama-graph.cpp' 'roots_early_chain_trace_v1' {
    param($s)
    Replace-One $s @'
        if (reshape) {
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_q, n_head_q, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, n_head_k, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head_v, n_head_v, n_tokens);
        }
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
        if (arch==LLM_ARCH_MISTRAL3 && il==1 && std::getenv("WDS_NVME_EARLY_CHAIN_TRACE")) {
            // roots_early_chain_trace_v1: raw contiguous F32 projection matrices.
            cb(Qcur,"roots_chain_raw_q",il);
            cb(Kcur,"roots_chain_raw_k",il);
            cb(Vcur,"roots_chain_raw_v",il);
        }
#endif
        if (reshape) {
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_q, n_head_q, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, n_head_k, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head_v, n_head_v, n_tokens);
        }
'@
}
Edit-Source 'src/llama-context.cpp' 'roots_early_chain_trace_v1' {
    param($s)
    $s=Replace-One $s @'
        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
        if(il==1 && std::getenv("WDS_NVME_EARLY_CHAIN_TRACE") &&
           roots_early_layer_compare_v1(model,ubatch,nullptr) &&
           wds_early_chain_trace_lookup(model.tok_embd,ubatch.token,ubatch.n_tokens,nullptr,nullptr) &&
           (std::strcmp(name,"roots_chain_raw_q")==0||std::strcmp(name,"roots_chain_raw_k")==0||
            std::strcmp(name,"roots_chain_raw_v")==0||std::strcmp(name,"kqv_out")==0))
            ggml_set_output(cur);
#endif
        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
'@
    Replace-One $s @'
            // roots_early_chain_compare_v1: synchronization above covers all
'@ @'
            // roots_early_chain_trace_v1: identify the first divergent operation.
            if(std::getenv("WDS_NVME_EARLY_CHAIN_TRACE")){
                std::vector<float> qkv,attention;
                if(wds_early_chain_trace_lookup(model.tok_embd,ubatch.token,ubatch.n_tokens,&qkv,&attention)){
                    const size_t n=ubatch.n_tokens;
                    auto compare=[&](const char* name,const float* expected,size_t elements){
                        auto* t=ggml_graph_get_tensor(res->get_gf(),name);
                        if(!elements||elements%n||!t||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)||
                           !(t->flags&GGML_TENSOR_FLAG_OUTPUT)||!t->buffer||
                           ggml_nbytes(t)!=elements*sizeof(float)){
                            std::fprintf(stderr,"roots early chain trace unavailable: tensor=%s\n",name);
                            return;
                        }
                        std::vector<float> got(elements);
                        ggml_backend_tensor_get(t,got.data(),0,ggml_nbytes(t));
                        size_t exact=0,bad=0,exact_rows=0,first_bad=n;
                        double e2=0,r2=0,maxerr=0;
                        const size_t width=elements/n;
                        for(size_t row=0;row<n;++row){
                            bool equal=true;
                            for(size_t col=0;col<width;++col){
                                const size_t i=row*width+col;
                                if(!std::isfinite(got[i])||!std::isfinite(expected[i])){
                                    ++bad;equal=false;continue;
                                }
                                const double d=double(got[i])-expected[i];
                                exact+=got[i]==expected[i];
                                equal=equal&&got[i]==expected[i];
                                e2+=d*d;r2+=double(got[i])*got[i];
                                maxerr=std::max(maxerr,std::abs(d));
                            }
                            exact_rows+=equal;
                            if(!equal&&first_bad==n)first_bad=row;
                        }
                        std::fprintf(stderr,"roots early chain trace: tensor=%s elements=%zu exact=%zu nonfinite=%zu exact_rows=%zu first_bad=%zu max_abs=%.9g rel_l2=%.9g\n",
                            name,elements,exact,bad,exact_rows,first_bad,maxerr,std::sqrt(e2/std::max(r2,1e-30)));
                    };
                    const size_t qn=size_t(model.hparams.n_embd_head_k(1))*model.hparams.n_head(1)*n;
                    const size_t kn=size_t(model.hparams.n_embd_head_k(1))*model.hparams.n_head_kv(1)*n;
                    const size_t vn=size_t(model.hparams.n_embd_head_v(1))*model.hparams.n_head_kv(1)*n;
                    if(qkv.size()==qn+kn+vn){
                        compare("roots_chain_raw_q-1",qkv.data(),qn);
                        compare("roots_chain_raw_k-1",qkv.data()+qn,kn);
                        compare("roots_chain_raw_v-1",qkv.data()+qn+kn,vn);
                    }
                    compare("kqv_out-1",attention.data(),attention.size());
                    std::vector<float> expected;
                    if(wds_early_chain_lookup(model.tok_embd,ubatch.token,n,1,&expected))
                        compare("l_out-1",expected.data(),expected.size());
                }
            }
            // roots_early_chain_compare_v1: synchronization above covers all
'@
}

# Trace the exact attention inputs, including cache rows and padding mask.
# The original first-layer and normal non-trace execution remain unchanged.
Edit-Source 'src/llama-graph.cpp' 'roots_early_chain_attention_trace_v2' {
    param($s)
    $old=@'
    ggml_tensor * kq_mask = inp->get_kq_mask();

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);
'@
    $new=@'
    ggml_tensor * kq_mask = inp->get_kq_mask();
#ifdef WDS_LLAMA_VULKAN_BAR
    if(arch==LLM_ARCH_MISTRAL3 && il==1 && std::getenv("WDS_NVME_EARLY_CHAIN_TRACE")){
        // roots_early_chain_attention_trace_v2: capture the actual attention operands.
        cb(q_cur,"roots_chain_rope_q",il);
        cb(k_cur,"roots_chain_rope_k",il);
        cb(k,"roots_chain_cache_k",il);
        cb(v,"roots_chain_cache_v",il);
        cb(kq_mask,"roots_chain_mask",il);
    }
#endif

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);
'@
    # Restrict the anchor to the ordinary KV overload (other overloads can
    # have identical attention tails).
    $begin=$s.IndexOf("llm_graph_context::build_attn(`n        llm_graph_input_attn_kv * inp,")
    if($begin -lt 0){throw 'ordinary KV attention overload not found'}
    $end=$s.IndexOf('static std::unique_ptr<llm_graph_input_attn_k>', $begin)
    if($end -lt 0){throw 'ordinary KV attention overload end not found'}
    $part=$s.Substring($begin,$end-$begin)
    $s.Substring(0,$begin)+(Replace-One $part $old $new)+$s.Substring($end)
}
Edit-Source 'src/llama-context.cpp' 'roots_early_chain_attention_trace_v2' {
    param($s)
    $s=Replace-One $s @'
            std::strcmp(name,"roots_chain_raw_v")==0||std::strcmp(name,"kqv_out")==0))
'@ @'
            std::strcmp(name,"roots_chain_raw_v")==0||std::strcmp(name,"kqv_out")==0||
            std::strcmp(name,"roots_chain_rope_q")==0||std::strcmp(name,"roots_chain_rope_k")==0||
            std::strcmp(name,"roots_chain_cache_k")==0||std::strcmp(name,"roots_chain_cache_v")==0||
            std::strcmp(name,"roots_chain_mask")==0))
'@
    $s=Replace-One $s @'
                std::vector<float> qkv,attention;
                if(wds_early_chain_trace_lookup(model.tok_embd,ubatch.token,ubatch.n_tokens,&qkv,&attention)){
'@ @'
                std::vector<float> qkv,attention,rope;
                if(wds_early_chain_trace_lookup(model.tok_embd,ubatch.token,ubatch.n_tokens,&qkv,&attention,&rope)){
'@
    $s=Replace-One $s @'
                        if(!elements||elements%n||!t||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)||
                           !(t->flags&GGML_TENSOR_FLAG_OUTPUT)||!t->buffer||
                           ggml_nbytes(t)!=elements*sizeof(float)){
'@ @'
                        const bool cache=std::strncmp(name,"roots_chain_cache_",18)==0;
                        const bool half=t&&t->type==GGML_TYPE_F16;
                        const size_t bytes=elements*(half?sizeof(ggml_fp16_t):sizeof(float));
                        const bool cache_layout=cache&&half&&t&&t->ne[3]==1&&t->ne[2]>=int64_t(n)&&
                            size_t(t->ne[0]*t->ne[1])==elements/n&&t->nb[0]==sizeof(ggml_fp16_t)&&
                            t->nb[1]==size_t(t->ne[0])*sizeof(ggml_fp16_t)&&
                            t->nb[2]==elements/n*sizeof(ggml_fp16_t);
                        if(!elements||elements%n||!t||!(t->flags&GGML_TENSOR_FLAG_OUTPUT)||!t->buffer||
                           (cache?(!cache_layout||ggml_nbytes(t)<bytes):
                            (t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)||ggml_nbytes(t)!=bytes))){
'@
    $s=Replace-One $s @'
                        std::vector<float> got(elements);
                        ggml_backend_tensor_get(t,got.data(),0,ggml_nbytes(t));
'@ @'
                        std::vector<float> got(elements);
                        if(half){
                            std::vector<ggml_fp16_t> raw(elements);
                            ggml_backend_tensor_get(t,raw.data(),0,bytes);
                            for(size_t i=0;i<elements;++i)got[i]=ggml_fp16_to_fp32(raw[i]);
                        }else{
                            ggml_backend_tensor_get(t,got.data(),0,bytes);
                        }
'@
    Replace-One $s @'
                    compare("kqv_out-1",attention.data(),attention.size());
'@ @'
                    // roots_early_chain_attention_trace_v2: the first n cache rows
                    // are compared only for single-sequence contiguous F16 storage.
                    if(rope.size()==qn+2*kn+vn){
                        compare("roots_chain_rope_q-1",rope.data(),qn);
                        compare("roots_chain_rope_k-1",rope.data()+qn,kn);
                        compare("roots_chain_cache_k-1",rope.data()+qn+kn,kn);
                        compare("roots_chain_cache_v-1",rope.data()+qn+2*kn,vn);
                    }
                    auto* mask=ggml_graph_get_tensor(res->get_gf(),"roots_chain_mask-1");
                    if(mask&&mask->type==GGML_TYPE_F16&&mask->buffer&&
                       (mask->flags&GGML_TENSOR_FLAG_OUTPUT)&&ggml_is_contiguous(mask)&&
                       mask->ne[0]>=int64_t(n)&&mask->ne[1]==int64_t(n)&&mask->ne[2]==1&&mask->ne[3]==1&&
                       mask->ne[0]<=65536){
                        const size_t nk=size_t(mask->ne[0]);
                        std::vector<ggml_fp16_t> data(n*nk);
                        ggml_backend_tensor_get(mask,data.data(),0,ggml_nbytes(mask));
                        size_t wrong=0,first_bad=n,visible=0;
                        for(size_t i=0;i<n;++i){
                            for(size_t k=0;k<nk;++k){
                                const float value=ggml_fp16_to_fp32(data[i*nk+k]);
                                const bool ok=k<=i?value==0.0f:value==-INFINITY;
                                visible+=std::isfinite(value);
                                if(!ok){++wrong;if(first_bad==n)first_bad=i;}
                            }
                        }
                        std::fprintf(stderr,"roots early chain mask: tokens=%zu kv=%zu visible=%zu mismatches=%zu first_bad=%zu\n",
                            n,nk,visible,wrong,first_bad);
                    }else{
                        std::fprintf(stderr,"roots early chain trace unavailable: tensor=roots_chain_mask-1\n");
                    }
                    compare("kqv_out-1",attention.data(),attention.size());
'@
}

# Record the scheduled backend and the actual flash attention operation
# shape after graph execution, not the backend of the reshaped output view.
Edit-Source 'src/llama-context.cpp' 'roots_early_chain_attention_geometry_v3' {
    param($s)
    Replace-One $s @'
                    compare("kqv_out-1",attention.data(),attention.size());
'@ @'
                    // roots_early_chain_attention_geometry_v3
                    for(int il=0;il<=1;++il){
                        const auto name=std::string("kqv_out-")+std::to_string(il);
                        auto* fa=ggml_graph_get_tensor(res->get_gf(),name.c_str());
                        while(fa && fa->op!=GGML_OP_FLASH_ATTN_EXT &&
                              (fa->op==GGML_OP_RESHAPE||fa->op==GGML_OP_VIEW||fa->op==GGML_OP_PERMUTE||fa->op==GGML_OP_CONT))
                            fa=fa->src[0];
                        if(fa&&fa->op==GGML_OP_FLASH_ATTN_EXT&&fa->src[0]&&fa->src[1]&&fa->src[2]){
                            auto* be=ggml_backend_sched_get_tensor_backend(sched.get(),fa);
                            float scale=0;
                            memcpy(&scale,fa->op_params,sizeof(scale));
                            std::fprintf(stderr,"roots live attention geometry: layer=%d backend=%s tokens=%lld kv=%lld q_stride=%zu k_stride=%zu v_stride=%zu scale=%.9g\n",
                                il,be?ggml_backend_name(be):"unknown",(long long)fa->src[0]->ne[1],
                                (long long)fa->src[1]->ne[1],fa->src[0]->nb[1],fa->src[1]->nb[1],fa->src[2]->nb[1],double(scale));
                        }else{
                            std::fprintf(stderr,"roots live attention geometry unavailable: layer=%d\n",il);
                        }
                    }
                    compare("kqv_out-1",attention.data(),attention.size());
'@
}

# The v1 chain anchor was before beta_fast, beta_slow and kq_scale were
# initialized. Move the existing block after all three assignments.
# Preserve its original marker so incremental builds remain idempotent.
Edit-Source 'src/llama-model.cpp' 'roots_early_chain_initialized_v2' {
    param($s)
    Replace-One $s @'
                    // roots_early_chain_v1: no gaps across GPU or unsupported layers.
                    if(std::getenv("WDS_NVME_EARLY_CHAIN")){
                        for(uint32_t i=1;i+1<hparams.n_layer();++i){
                            const auto& next=layers[i];
                            const bool supported=next.attn_norm&&next.wq&&next.wk&&next.wv&&!next.wqkv&&
                                !next.wq_b&&!next.wk_b&&!next.wv_b&&!next.wq_s&&!next.wk_s&&!next.wv_s&&
                                next.wo&&next.ffn_norm&&next.ffn_up&&next.ffn_gate&&next.ffn_down&&
                                !next.wo_b&&!next.wo_s&&!next.ffn_gate_inp&&!next.ffn_norm_ada_down&&
                                !next.ffn_up_b&&!next.ffn_gate_b&&!next.ffn_down_b&&
                                !next.ffn_up_s&&!next.ffn_gate_s&&!next.ffn_down_s&&
                                !next.rope_long&&!next.rope_short&&hparams.swiglu_clamp_shexp[i]<=1e-6f&&
                                hparams.n_head(i)==hparams.n_head()&&hparams.n_head_kv(i)==hparams.n_head_kv()&&
                                hparams.n_embd_head_k(i)==hparams.n_embd_head_k()&&
                                hparams.n_embd_head_v(i)==hparams.n_embd_head_v()&&hparams.n_rot(i)==hparams.n_rot();
                            if(!supported){
                                std::fprintf(stderr,"roots early chain stop: layer=%u reason=configuration\n",i);
                                break;
                            }
                            wds_early_chain_spec stage;
                            stage.qkv={next.attn_norm,next.wq,next.wk,next.wv};
                            stage.layer=spec;
                            stage.layer.weights={next.wo,next.ffn_norm,next.ffn_up,next.ffn_gate,next.ffn_down};
                            if(next.rope_freqs)stage.layer.weights.push_back(next.rope_freqs);
                            roots_parallel_host_scope_v1.early_chain.push_back(std::move(stage));
                        }
                    }
                    spec.beta_fast=hparams.yarn_beta_fast;
                    spec.beta_slow=hparams.yarn_beta_slow;
                    spec.kq_scale=hparams.f_attention_scale==0.0f?1.0f/std::sqrt(float(spec.head_dim)):hparams.f_attention_scale;
'@ @'
                    spec.beta_fast=hparams.yarn_beta_fast;
                    spec.beta_slow=hparams.yarn_beta_slow;
                    spec.kq_scale=hparams.f_attention_scale==0.0f?1.0f/std::sqrt(float(spec.head_dim)):hparams.f_attention_scale;
                    // roots_early_chain_initialized_v2: copy only the fully initialized spec.
                    // roots_early_chain_v1: no gaps across GPU or unsupported layers.
                    if(std::getenv("WDS_NVME_EARLY_CHAIN")){
                        for(uint32_t i=1;i+1<hparams.n_layer();++i){
                            const auto& next=layers[i];
                            const bool supported=next.attn_norm&&next.wq&&next.wk&&next.wv&&!next.wqkv&&
                                !next.wq_b&&!next.wk_b&&!next.wv_b&&!next.wq_s&&!next.wk_s&&!next.wv_s&&
                                next.wo&&next.ffn_norm&&next.ffn_up&&next.ffn_gate&&next.ffn_down&&
                                !next.wo_b&&!next.wo_s&&!next.ffn_gate_inp&&!next.ffn_norm_ada_down&&
                                !next.ffn_up_b&&!next.ffn_gate_b&&!next.ffn_down_b&&
                                !next.ffn_up_s&&!next.ffn_gate_s&&!next.ffn_down_s&&
                                !next.rope_long&&!next.rope_short&&hparams.swiglu_clamp_shexp[i]<=1e-6f&&
                                hparams.n_head(i)==hparams.n_head()&&hparams.n_head_kv(i)==hparams.n_head_kv()&&
                                hparams.n_embd_head_k(i)==hparams.n_embd_head_k()&&
                                hparams.n_embd_head_v(i)==hparams.n_embd_head_v()&&hparams.n_rot(i)==hparams.n_rot();
                            if(!supported){
                                std::fprintf(stderr,"roots early chain stop: layer=%u reason=configuration\n",i);
                                break;
                            }
                            wds_early_chain_spec stage;
                            stage.qkv={next.attn_norm,next.wq,next.wk,next.wv};
                            stage.layer=spec;
                            stage.layer.weights={next.wo,next.ffn_norm,next.ffn_up,next.ffn_gate,next.ffn_down};
                            if(next.rope_freqs)stage.layer.weights.push_back(next.rope_freqs);
                            roots_parallel_host_scope_v1.early_chain.push_back(std::move(stage));
                        }
                    }
'@
}


# Actual request only: do not select a cached prefix for sizing/warmup graphs.
Edit-Source 'src/llama-context.cpp' 'roots_early_prefix_request_v1' {
    param($s)
    Replace-One $s '        gf = model.build_graph(gparams);' @'
#ifdef WDS_LLAMA_VULKAN_BAR
        {
            struct roots_early_prefix_request_v1 {
                bool previous=wds_early_prefix_request_graph;
                roots_early_prefix_request_v1(){wds_early_prefix_request_graph=true;}
                ~roots_early_prefix_request_v1(){wds_early_prefix_request_graph=previous;}
            } guard;
            gf = model.build_graph(gparams);
        }
#else
        gf = model.build_graph(gparams);
#endif
'@
}
# Reuse full Mistral3 layer boundaries and install the corresponding K/V
# using the normal cache operations, not a private cache representation.
Edit-Source 'src/models/mistral3.cpp' 'roots_early_prefix_reuse_v1' {
    param($s)
    $s=Replace-One $s '#include "models.h"' @'
#include "models.h"
#ifdef WDS_LLAMA_VULKAN_BAR
#include "wds-vulkan-bar-loader.h"
#include "llama-kv-cache.h"
#include "llama-adapter.h"
#include "llama-batch.h"
#include "ggml-cpu.h"
#include <cstdlib>
#include <cstdio>
#include <algorithm>
namespace {
class roots_early_prefix_reuse_v1 final : public llm_graph_input_i {
public:
    std::vector<int32_t> tokens;
    std::vector<float> rows,kv;
    ggml_tensor * out=nullptr,*k=nullptr,*v=nullptr;
    int layer=0;
    void set_input(const llama_ubatch* b) override {
        if(!b->token||!b->pos||b->embd||b->is_mixed()||b->n_seqs_unq!=1||
           tokens.size()!=b->n_tokens||!std::equal(tokens.begin(),tokens.end(),b->token)||
           rows.size()*sizeof(float)!=ggml_nbytes(out)||kv.size()*sizeof(float)!=ggml_nbytes(k)+ggml_nbytes(v))
            throw std::runtime_error("early prefix input mismatch");
        for(size_t i=0;i<tokens.size();++i)
            if(b->pos[i]!=int32_t(i))throw std::runtime_error("early prefix position mismatch");
        ggml_backend_tensor_set(k,kv.data(),0,ggml_nbytes(k));
        ggml_backend_tensor_set(v,kv.data()+ggml_nbytes(k)/sizeof(float),0,ggml_nbytes(v));
        ggml_backend_tensor_set(out,rows.data(),0,ggml_nbytes(out));
        std::fprintf(stderr,"roots early prefix reused: layer=%d tokens=%u elements=%zu kv_elements=%zu\n",
            layer,b->n_tokens,rows.size(),kv.size());
    }
    bool can_reuse(const llm_graph_params&) override {return false;}
};
// Confirm the real applied cache has exactly the prompt's causal visibility
// and consecutive destination slots. This avoids stale-prefix reuse.
bool roots_prefix_fresh_mask(const llama_kv_cache_context* kv,const llama_ubatch& b){
    if(!kv||kv->get_n_kv()!=256||!b.n_tokens||b.n_tokens>128)return false;
    ggml_context_ptr ctx(ggml_init({4*ggml_tensor_overhead()+1024,nullptr,true}));
    if(!ctx)return false;
    auto* mask=ggml_new_tensor_4d(ctx.get(),GGML_TYPE_F32,256,b.n_tokens,1,1);
    auto* idx=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_I64,b.n_tokens);
    auto* vi=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_I64,b.n_tokens);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(),ggml_backend_cpu_buffer_type()));
    if(!buffer)return false;
    kv->set_input_kq_mask(mask,&b,true);
    kv->set_input_k_idxs(idx,&b);
    kv->set_input_v_idxs(vi,&b);
    const auto* m=static_cast<const float*>(mask->data);
    const auto* k=static_cast<const int64_t*>(idx->data);
    const auto* v=static_cast<const int64_t*>(vi->data);
    for(size_t i=0;i<b.n_tokens;++i){
        if(k[i]!=int64_t(i)||v[i]!=int64_t(i))return false;
        for(size_t j=0;j<256;++j)
            if(m[i*256+j]!=(j<=i?0.0f:-INFINITY))return false;
    }
    return true;
}
}
#endif
'@
    Replace-One $s @'
    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
    bool roots_prefix_active=wds_early_prefix_request_graph&&std::getenv("WDS_NVME_EARLY_PREFIX_REUSE")&&
        ubatch.token&&!ubatch.embd&&!ubatch.is_mixed()&&ubatch.pos&&ubatch.n_seqs_unq==1&&
        ubatch.n_tokens>1&&ubatch.n_tokens<=128&&cparams.n_seq_max==1&&cparams.causal_attn&&
        cparams.flash_attn&&!cparams.training&&!cparams.warmup&&!cparams.cb_eval&&
        !t_cond&&loras&&loras->empty()&&!hdmd&&
        (!prec_policy||(prec_policy->prec_acc.empty()&&prec_policy->prec_src1.empty()))&&
        !inp_attn->self_k_rot&&!inp_attn->self_v_rot&&
        inp_attn->mctx->type_k()==GGML_TYPE_F16&&inp_attn->mctx->type_v()==GGML_TYPE_F16&&
        res->t_inp_embd&&res->t_inp_embd->op==GGML_OP_NONE&&
        (res->t_inp_embd->flags&GGML_TENSOR_FLAG_INPUT)&&
        hparams.f_embedding_scale==0.0f&&hparams.n_embd_inp()==n_embd;
    if(roots_prefix_active){
        for(uint32_t i=0;i<ubatch.n_tokens;++i)
            if(ubatch.pos[i]!=int32_t(i))roots_prefix_active=false;
        if(roots_prefix_active)roots_prefix_active=roots_prefix_fresh_mask(inp_attn->mctx,ubatch);
    }
#endif
    for (int il = 0; il < n_layer; ++il) {
#ifdef WDS_LLAMA_VULKAN_BAR
        if(roots_prefix_active&&il+1<n_layer){
            const auto& l=model.layers[il];
            wds_early_chain_spec actual;
            actual.qkv={l.attn_norm,l.wq,l.wk,l.wv};
            auto& a=actual.layer;
            a.weights={l.wo,l.ffn_norm,l.ffn_up,l.ffn_gate,l.ffn_down};
            if(auto* factors=model.get_rope_factors(cparams,il))a.weights.push_back(factors);
            a.head_dim=int(n_embd_head);a.heads=int(n_head);a.kv_heads=int(n_head_kv);
            a.ctx_orig=int(n_ctx_orig);a.eps=norm_rms_eps;a.base=freq_base;a.scale=freq_scale;
            a.ext_factor=ext_factor;a.attn_factor=attn_factor;a.beta_fast=beta_fast;a.beta_slow=beta_slow;
            a.kq_scale=kq_scale;a.temp_scale=hparams.f_attn_temp_scale;a.temp_offset=hparams.f_attn_temp_offset;
            a.temp_length=hparams.n_attn_temp_floor_scale;a.temp_pow=hparams.attn_temp_pow;
            auto input=std::make_unique<roots_early_prefix_reuse_v1>();
            if(cvec->tensor_for(il)==nullptr&&
               wds_early_prefix_lookup(model.tok_embd,ubatch.token,ubatch.n_tokens,size_t(il),actual,&input->rows,&input->kv)){
                input->layer=il;
                input->tokens.assign(ubatch.token,ubatch.token+ubatch.n_tokens);
                input->k=ggml_new_tensor_3d(ctx0,GGML_TYPE_F32,n_embd_head,n_head_kv,n_tokens);
                input->v=ggml_new_tensor_3d(ctx0,GGML_TYPE_F32,n_embd_head,n_head_kv,n_tokens);
                input->out=ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,n_embd,n_tokens);
                for(auto* t:{input->k,input->v,input->out})ggml_set_input(t);
                if(il==0)ggml_build_forward_expand(gf,res->t_inp_embd);
                ggml_build_forward_expand(gf,inp_attn->mctx->cpy_k(ctx0,input->k,inp_attn->get_k_idxs(),il));
                ggml_build_forward_expand(gf,inp_attn->mctx->cpy_v(ctx0,input->v,inp_attn->get_v_idxs(),il));
                // Each supplied input must be allocated, even if the next layer
                // also uses a precomputed boundary.
                ggml_build_forward_expand(gf,input->out);
                inpL=input->out;
                cb(inpL,"l_out",il);
                res->add_input(std::move(input));
                continue;
            }
            roots_prefix_active=false; // no gaps in the prefix
        }
#endif
        ggml_tensor * inpSA = inpL;
'@
}

# Explain every admission rejection without relaxing any semantic guard.
Edit-Source 'src/models/mistral3.cpp' 'roots_early_prefix_admission_v2' {
    param($s)
    $s=Replace-One $s @'
    bool roots_prefix_active=wds_early_prefix_request_graph&&std::getenv("WDS_NVME_EARLY_PREFIX_REUSE")&&
        ubatch.token&&!ubatch.embd&&!ubatch.is_mixed()&&ubatch.pos&&ubatch.n_seqs_unq==1&&
        ubatch.n_tokens>1&&ubatch.n_tokens<=128&&cparams.n_seq_max==1&&cparams.causal_attn&&
        cparams.flash_attn&&!cparams.training&&!cparams.warmup&&!cparams.cb_eval&&
        !t_cond&&loras&&loras->empty()&&!hdmd&&
        (!prec_policy||(prec_policy->prec_acc.empty()&&prec_policy->prec_src1.empty()))&&
        !inp_attn->self_k_rot&&!inp_attn->self_v_rot&&
        inp_attn->mctx->type_k()==GGML_TYPE_F16&&inp_attn->mctx->type_v()==GGML_TYPE_F16&&
        res->t_inp_embd&&res->t_inp_embd->op==GGML_OP_NONE&&
        (res->t_inp_embd->flags&GGML_TENSOR_FLAG_INPUT)&&
        hparams.f_embedding_scale==0.0f&&hparams.n_embd_inp()==n_embd;
    if(roots_prefix_active){
        for(uint32_t i=0;i<ubatch.n_tokens;++i)
            if(ubatch.pos[i]!=int32_t(i))roots_prefix_active=false;
        if(roots_prefix_active)roots_prefix_active=roots_prefix_fresh_mask(inp_attn->mctx,ubatch);
    }
'@ @'
    // roots_early_prefix_admission_v2: first failed predicate, actual request only.
    const char* prefix_reason="accepted";
    const bool prefix_requested=std::getenv("WDS_NVME_EARLY_PREFIX_REUSE")!=nullptr;
    if(!prefix_requested)prefix_reason="disabled";
    else if(!wds_early_prefix_request_graph)prefix_reason="not_request_graph";
    else if(!ubatch.token||ubatch.embd||ubatch.is_mixed()||!ubatch.pos||
            ubatch.n_seqs_unq!=1||ubatch.n_tokens<=1||ubatch.n_tokens>128)prefix_reason="batch";
    else if(cparams.n_seq_max!=1)prefix_reason="n_seq_max";
    else if(!cparams.causal_attn)prefix_reason="noncausal";
    else if(!cparams.flash_attn)prefix_reason="flash_attn";
    else if(cparams.training||cparams.warmup||cparams.cb_eval)prefix_reason="context_mode";
    else if(t_cond||!loras||!loras->empty()||hdmd)prefix_reason="adapter";
    else if(prec_policy&&(!prec_policy->prec_acc.empty()||!prec_policy->prec_src1.empty()))prefix_reason="precision";
    else if(inp_attn->self_k_rot||inp_attn->self_v_rot)prefix_reason="kv_rotation";
    else if(inp_attn->mctx->type_k()!=GGML_TYPE_F16||inp_attn->mctx->type_v()!=GGML_TYPE_F16)prefix_reason="kv_type";
    else if(!res->t_inp_embd||res->t_inp_embd->op!=GGML_OP_NONE||
            !(res->t_inp_embd->flags&GGML_TENSOR_FLAG_INPUT)||
            hparams.f_embedding_scale!=0.0f||hparams.n_embd_inp()!=n_embd)prefix_reason="embedding";
    else if(!inp_attn->get_k_idxs()||!inp_attn->get_v_idxs()||
            inp_attn->get_k_idxs()->ne[0]!=ubatch.n_tokens||
            inp_attn->get_v_idxs()->ne[0]!=ubatch.n_tokens)prefix_reason="kv_index_shape";
    else {
        for(uint32_t i=0;i<ubatch.n_tokens;++i)
            if(ubatch.pos[i]!=int32_t(i)){prefix_reason="positions";break;}
        if(std::strcmp(prefix_reason,"accepted")==0&&!roots_prefix_fresh_mask(inp_attn->mctx,ubatch))
            prefix_reason="fresh_mask";
    }
    bool roots_prefix_active=std::strcmp(prefix_reason,"accepted")==0;
    if(prefix_requested&&ubatch.n_tokens>1)
        std::fprintf(stderr,"roots early prefix admission: tokens=%u selected=%d reason=%s request_graph=%d n_seq_max=%u kv=%u\n",
            ubatch.n_tokens,int(roots_prefix_active),prefix_reason,int(wds_early_prefix_request_graph),
            unsigned(cparams.n_seq_max),unsigned(inp_attn->mctx->get_n_kv()));
'@
    $s=Replace-One $s '        if(k[i]!=int64_t(i)||v[i]!=int64_t(i))return false;' @'
        if(k[i]!=int64_t(i)||v[i]!=int64_t(i)){
            std::fprintf(stderr,"roots early prefix fresh reject: reason=slots row=%zu k=%lld v=%lld\n",
                i,(long long)k[i],(long long)v[i]);
            return false;
        }
'@
    $s=Replace-One $s '            if(m[i*256+j]!=(j<=i?0.0f:-INFINITY))return false;' @'
            if(m[i*256+j]!=(j<=i?0.0f:-INFINITY)){
                std::fprintf(stderr,"roots early prefix fresh reject: reason=mask row=%zu col=%zu value=%.9g\n",i,j,double(m[i*256+j]));
                return false;
            }
'@
    $s=Replace-One $s '    if(!kv||kv->get_n_kv()!=256||!b.n_tokens||b.n_tokens>128)return false;' @'
    if(!kv||kv->get_n_kv()!=256||!b.n_tokens||b.n_tokens>128){
        std::fprintf(stderr,"roots early prefix fresh reject: reason=geometry kv=%u tokens=%u\n",
            kv?kv->get_n_kv():0,b.n_tokens);
        return false;
    }
'@
    $s=Replace-One $s '            roots_prefix_active=false; // no gaps in the prefix' @'
            if(cvec->tensor_for(il)!=nullptr)
                std::fprintf(stderr,"roots early prefix lookup: layer=%d selected=0 reason=control_vector\n",il);
            roots_prefix_active=false; // no gaps in the prefix
'@
    Replace-One $s "#include <algorithm>`nnamespace {" "#include <algorithm>`n#include <cstring>`nnamespace {"
}

# Compile the architecture consumer independently of generated unity files.
# This also forces CMake/MSBuild to rebuild the actual edited translation unit.
Edit-Source 'src/CMakeLists.txt' 'roots_early_prefix_standalone_v3' {
    param($s)
    $s+@'

if(WIN32 AND GGML_VULKAN AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    # roots_early_prefix_standalone_v3
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/models/mistral3.cpp"
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/models/mistral3.cpp"
        APPEND PROPERTY COMPILE_DEFINITIONS WDS_LLAMA_VULKAN_BAR=1)
endif()
'@
}
Edit-Source 'src/models/mistral3.cpp' 'roots_early_prefix_graph_entry_v3' {
    param($s)
    $s=Replace-One $s '#include "models.h"' @'
#include "models.h"
#include <cstdlib>
#include <cstdio>
'@
    Replace-One $s @'
    const int64_t n_embd_head = hparams.n_embd_head_v();
'@ @'
    // roots_early_prefix_graph_entry_v3: outside the feature guard so even
    // a consumer compiled without the backend define can be identified.
    if(std::getenv("WDS_NVME_EARLY_PREFIX_REUSE")){
#ifdef WDS_LLAMA_VULKAN_BAR
        std::fprintf(stderr,"roots early prefix graph entry: arch=mistral3 compiled=1 tokens=%u request_graph=%d\n",
            ubatch.n_tokens,int(wds_early_prefix_request_graph));
#else
        std::fprintf(stderr,"roots early prefix graph entry: arch=mistral3 compiled=0 tokens=%u request_graph=0\n",
            ubatch.n_tokens);
#endif
    }
    const int64_t n_embd_head = hparams.n_embd_head_v();
'@
}
Edit-Source 'src/llama-context.cpp' 'roots_early_prefix_dispatch_v3' {
    param($s)
    Replace-One $s @'
            } guard;
            gf = model.build_graph(gparams);
'@ @'
            } guard;
            if(std::getenv("WDS_NVME_EARLY_PREFIX_REUSE")&&ubatch.n_tokens>1)
                std::fprintf(stderr,"roots early prefix dispatch: arch=%d mistral3=%d tokens=%u request_graph=%d\n",
                    int(model.arch),int(model.arch==LLM_ARCH_MISTRAL3),ubatch.n_tokens,int(wds_early_prefix_request_graph));
            // roots_early_prefix_dispatch_v3
            gf = model.build_graph(gparams);
'@
}

# Compact the reused prefix: only the last boundary is consumed by the
# ordinary graph. Keep every K/V input and every ordinary cache write.
# Opt-in for A/B measurement; preserve the original path as a control.
Edit-Source 'src/models/mistral3.cpp' 'roots_early_prefix_compact_v4' {
    param($s)
    $s=Replace-One $s @'
    int layer=0;
    void set_input(const llama_ubatch* b) override {
'@ @'
    int layer=0;
    size_t activation_elements=0;
    bool compact=false;
    void set_input(const llama_ubatch* b) override {
'@
    $s=Replace-One $s @'
           rows.size()*sizeof(float)!=ggml_nbytes(out)||kv.size()*sizeof(float)!=ggml_nbytes(k)+ggml_nbytes(v))
'@ @'
           (out?(rows.size()!=activation_elements||rows.size()*sizeof(float)!=ggml_nbytes(out)):
                (!compact||!rows.empty()))||
           kv.size()*sizeof(float)!=ggml_nbytes(k)+ggml_nbytes(v))
'@
    $s=Replace-One $s @'
        ggml_backend_tensor_set(out,rows.data(),0,ggml_nbytes(out));
        std::fprintf(stderr,"roots early prefix reused: layer=%d tokens=%u elements=%zu kv_elements=%zu\n",
            layer,b->n_tokens,rows.size(),kv.size());
'@ @'
        if(out)ggml_backend_tensor_set(out,rows.data(),0,ggml_nbytes(out));
        std::fprintf(stderr,"roots early prefix reused: layer=%d tokens=%u elements=%zu kv_elements=%zu\n",
            layer,b->n_tokens,activation_elements,kv.size());
        if(compact)
            std::fprintf(stderr,"roots early prefix compact: layer=%d activation_bytes=%zu kv_bytes=%zu boundary=%d\n",
                layer,out?ggml_nbytes(out):size_t(0),kv.size()*sizeof(float),int(out!=nullptr));
'@
    $s=Replace-One $s @'
    bool roots_prefix_active=std::strcmp(prefix_reason,"accepted")==0;
'@ @'
    bool roots_prefix_active=std::strcmp(prefix_reason,"accepted")==0;
    // roots_early_prefix_compact_v4: keep only the last accepted boundary.
    const bool roots_prefix_compact=std::getenv("WDS_NVME_EARLY_PREFIX_COMPACT")!=nullptr;
    roots_early_prefix_reuse_v1* roots_prefix_boundary=nullptr;
'@
    $s=Replace-One $s @'
                input->out=ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,n_embd,n_tokens);
                for(auto* t:{input->k,input->v,input->out})ggml_set_input(t);
                if(il==0)ggml_build_forward_expand(gf,res->t_inp_embd);
                ggml_build_forward_expand(gf,inp_attn->mctx->cpy_k(ctx0,input->k,inp_attn->get_k_idxs(),il));
                ggml_build_forward_expand(gf,inp_attn->mctx->cpy_v(ctx0,input->v,inp_attn->get_v_idxs(),il));
                // Each supplied input must be allocated, even if the next layer
                // also uses a precomputed boundary.
                ggml_build_forward_expand(gf,input->out);
                inpL=input->out;
                cb(inpL,"l_out",il);
'@ @'
                input->activation_elements=input->rows.size();
                input->compact=roots_prefix_compact;
                ggml_set_input(input->k);
                ggml_set_input(input->v);
                if(il==0)ggml_build_forward_expand(gf,res->t_inp_embd);
                ggml_build_forward_expand(gf,inp_attn->mctx->cpy_k(ctx0,input->k,inp_attn->get_k_idxs(),il));
                ggml_build_forward_expand(gf,inp_attn->mctx->cpy_v(ctx0,input->v,inp_attn->get_v_idxs(),il));
                if(roots_prefix_compact){
                    // The prior boundary is no longer needed because the next
                    // layer was independently admitted. Its K/V input stays.
                    if(roots_prefix_boundary)
                        std::vector<float>().swap(roots_prefix_boundary->rows);
                    roots_prefix_boundary=input.get();
                }else{
                    input->out=ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,n_embd,n_tokens);
                    ggml_set_input(input->out);
                    ggml_build_forward_expand(gf,input->out);
                    inpL=input->out;
                    cb(inpL,"l_out",il);
                }
'@
    Replace-One $s @'
            roots_prefix_active=false; // no gaps in the prefix
        }
#endif
        ggml_tensor * inpSA = inpL;
'@ @'
            roots_prefix_active=false; // no gaps in the prefix
        }
        // First ordinary layer, including the last layer when every earlier
        // boundary was accepted. Allocate the only activation actually used.
        if(roots_prefix_boundary){
            auto* boundary=roots_prefix_boundary;
            boundary->out=ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,n_embd,n_tokens);
            ggml_set_input(boundary->out);
            ggml_build_forward_expand(gf,boundary->out);
            inpL=boundary->out;
            cb(inpL,"l_out",boundary->layer);
            roots_prefix_boundary=nullptr;
        }
#endif
        ggml_tensor * inpSA = inpL;
'@
}

# Mistral3 has no GDN, lightning indexer, DeepSeek HC or MoE top-k mask
# operations. Preserve the real Flash Attention capability probe and
# all ordinary worst-case graph allocation checks.
Edit-Source 'src/llama-context.cpp' 'roots_mistral3_reserve_fast_v1' {
    param($s)
    $s=Replace-One $s @'
    if (cparams.auto_fgdn) {
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
    // roots_mistral3_reserve_fast_v1: only the dense Mistral3 graph,
    // opt-in, inference-only, not a capability override for Flash Attention.
    if (model.arch == LLM_ARCH_MISTRAL3 && !cparams.training &&
        std::getenv("WDS_NVME_MISTRAL3_RESERVE_FAST")) {
        const int skipped = (cparams.auto_fgdn && cparams.fused_gdn_ar ? 1 : 0) +
                            (cparams.auto_fgdn && cparams.fused_gdn_ch ? 1 : 0) +
                            (cparams.auto_flid && cparams.fused_lid ? 1 : 0) +
                            (cparams.auto_fhc && cparams.fused_dsv4_hc_pre ? 1 : 0) +
                            (cparams.auto_fhc && cparams.fused_dsv4_hc_comb ? 1 : 0) +
                            (cparams.auto_fhc && cparams.fused_dsv4_hc_post ? 1 : 0) +
                            (cparams.auto_ftkm && cparams.fused_top_k_mask ? 1 : 0);
        cparams.auto_fgdn = false;
        cparams.auto_flid = false;
        cparams.auto_fhc = false;
        cparams.auto_ftkm = false;
        cparams.fused_gdn_ar = false;
        cparams.fused_gdn_ch = false;
        cparams.fused_lid = false;
        cparams.fused_dsv4_hc_pre = false;
        cparams.fused_dsv4_hc_comb = false;
        cparams.fused_dsv4_hc_post = false;
        cparams.fused_top_k_mask = false;
        std::fprintf(stderr,"roots mistral3 reserve fast: skipped=%d flash_attn=%d\n",
            skipped,int(cparams.flash_attn));
    }
#endif
    if (cparams.auto_fgdn) {
'@
    $s=Replace-One $s '    resolve_fused_ops(mctx.get(), n_seqs);' @'
#ifdef WDS_LLAMA_VULKAN_BAR
    const int64_t roots_reserve_probe_start=ggml_time_us();
#endif
    resolve_fused_ops(mctx.get(), n_seqs);
#ifdef WDS_LLAMA_VULKAN_BAR
    std::fprintf(stderr,"roots reserve phases: setup_ms=%.3f probe_ms=%.3f\n",
        (roots_reserve_probe_start-t_start_us)/1000.0,
        (ggml_time_us()-roots_reserve_probe_start)/1000.0);
#endif
'@
    Replace-One $s @'
    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
    std::fprintf(stderr,"roots reserve total: ms=%.3f no_alloc=%d\n",
        (t_end_us-t_start_us)/1000.0,int(model.no_alloc()));
#endif
    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
'@
}

# Storage publication -> selected final FFN and vocabulary projection.
# Compare against the ordinary request before using the experimental result.
Edit-Source 'src/llama-model.cpp' 'roots_early_first_logits_v1' {
    param($s)
    $s=Replace-One $s 'for(uint32_t i=1;i+1<hparams.n_layer();++i){' @'
for(uint32_t i=1;i<hparams.n_layer()&&(i+1<hparams.n_layer()||std::getenv("WDS_NVME_EARLY_FIRST_LOGITS"));++i){
'@
    $s=Replace-One $s '                            roots_parallel_host_scope_v1.early_chain.push_back(std::move(stage));' @'
                            if(i+1==hparams.n_layer()){
                                if(output_norm&&output&&!output_s){
                                    auto& f=roots_parallel_host_scope_v1.early_first_logits;
                                    f.layer=i;f.spec=std::move(stage);
                                    f.norm_weight=output_norm;f.output_weight=output;
                                }
                            }else roots_parallel_host_scope_v1.early_chain.push_back(std::move(stage));
'@
    Replace-One $s '    roots_parallel_host_scope_v1.publish_early_prompt(tok_embd);' @'
    // roots_early_first_logits_v1: all weight tails and postprocessing complete.
    roots_parallel_host_scope_v1.prepare_first_logits();
    roots_parallel_host_scope_v1.publish_early_prompt(tok_embd);
'@
}
Edit-Source 'src/llama-context.cpp' 'roots_early_first_logits_compare_v1' {
    param($s)
    Replace-One $s @'
    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
    // roots_early_first_logits_compare_v1
    if(std::getenv("WDS_NVME_EARLY_FIRST_LOGITS")&&!std::getenv("WDS_NVME_EARLY_FIRST_LOGITS_REUSE")&&
       model.arch==LLM_ARCH_MISTRAL3&&ubatch.token&&ubatch.output&&ubatch.n_tokens>1&&
       ubatch.output[ubatch.n_tokens-1]&&
       std::count_if(ubatch.output,ubatch.output+ubatch.n_tokens,[](int8_t v){return v!=0;})==1){
        ggml_backend_sched_synchronize(sched.get());
        wds_early_first_logits_compare(model.tok_embd,ubatch.token,ubatch.n_tokens,res->get_logits());
    }
#endif
    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(
'@
}
Edit-Source 'src/models/mistral3.cpp' 'roots_early_first_logits_input_v1' {
    param($s)
    $s=Replace-One $s 'class roots_early_prefix_reuse_v1 final : public llm_graph_input_i {' @'
class roots_early_first_logits_input_v1 final : public llm_graph_input_i {
public:
    std::vector<int32_t> tokens;
    wds_early_logits_result data;
    ggml_tensor * k=nullptr,*v=nullptr,*embd=nullptr,*logits=nullptr;
    void set_input(const llama_ubatch* b) override {
        if(!b->token||!b->pos||!b->output||b->embd||b->is_mixed()||b->n_seqs_unq!=1||
           tokens.size()!=b->n_tokens||!std::equal(tokens.begin(),tokens.end(),b->token)||
           data.embedding.size()*sizeof(float)!=ggml_nbytes(embd)||
           data.logits.size()*sizeof(float)!=ggml_nbytes(logits)||
           data.kv.size()*sizeof(float)!=ggml_nbytes(k)+ggml_nbytes(v))
            throw std::runtime_error("early first logits input mismatch");
        for(size_t i=0;i<tokens.size();++i)
            if(b->pos[i]!=int32_t(i)||bool(b->output[i])!=(i+1==tokens.size()))
                throw std::runtime_error("early first logits output position mismatch");
        ggml_backend_tensor_set(k,data.kv.data(),0,ggml_nbytes(k));
        ggml_backend_tensor_set(v,data.kv.data()+ggml_nbytes(k)/sizeof(float),0,ggml_nbytes(v));
        ggml_backend_tensor_set(embd,data.embedding.data(),0,ggml_nbytes(embd));
        ggml_backend_tensor_set(logits,data.logits.data(),0,ggml_nbytes(logits));
        std::fprintf(stderr,"roots early first logits reused: layer=%zu tokens=%u vocab=%zu kv_elements=%zu\n",
            data.layer,b->n_tokens,data.logits.size(),data.kv.size());
    }
    bool can_reuse(const llm_graph_params&) override {return false;}
};
class roots_early_prefix_reuse_v1 final : public llm_graph_input_i {
'@
    Replace-One $s @'
        // First ordinary layer, including the last layer when every earlier
'@ @'
        // An exact prompt, complete compact prefix, ordinary single last-row
        // sampling and the same final model weights are all required.
        if(roots_prefix_active&&roots_prefix_compact&&roots_prefix_boundary&&
           roots_prefix_boundary->layer==il-1&&il+1==n_layer&&
           std::getenv("WDS_NVME_EARLY_FIRST_LOGITS_REUSE")&&n_outputs==1&&
           ubatch.output&&ubatch.output[n_tokens-1]&&
           std::count_if(ubatch.output,ubatch.output+n_tokens,[](int8_t v){return v!=0;})==1&&
           !cparams.embeddings&&!cparams.embeddings_nextn&&
           std::none_of(cparams.embeddings_layer_inp.begin(),cparams.embeddings_layer_inp.end(),[](bool v){return v;})&&
           !model.output_s&&cvec->tensor_for(il)==nullptr){
            const auto& l=model.layers[il];
            wds_early_chain_spec actual;
            actual.qkv={l.attn_norm,l.wq,l.wk,l.wv};
            auto& a=actual.layer;
            a.weights={l.wo,l.ffn_norm,l.ffn_up,l.ffn_gate,l.ffn_down};
            if(auto* factors=model.get_rope_factors(cparams,il))a.weights.push_back(factors);
            a.head_dim=int(n_embd_head);a.heads=int(n_head);a.kv_heads=int(n_head_kv);
            a.ctx_orig=int(n_ctx_orig);a.eps=norm_rms_eps;a.base=freq_base;a.scale=freq_scale;
            a.ext_factor=ext_factor;a.attn_factor=attn_factor;a.beta_fast=beta_fast;a.beta_slow=beta_slow;
            a.kq_scale=kq_scale;a.temp_scale=hparams.f_attn_temp_scale;a.temp_offset=hparams.f_attn_temp_offset;
            a.temp_length=hparams.n_attn_temp_floor_scale;a.temp_pow=hparams.attn_temp_pow;
            auto input=std::make_unique<roots_early_first_logits_input_v1>();
            if(wds_early_first_logits_lookup(model.tok_embd,ubatch.token,ubatch.n_tokens,size_t(il),
                    actual,model.output_norm,model.output,&input->data)){
                std::vector<float>().swap(roots_prefix_boundary->rows);
                roots_prefix_boundary=nullptr;
                input->tokens.assign(ubatch.token,ubatch.token+ubatch.n_tokens);
                input->k=ggml_new_tensor_3d(ctx0,GGML_TYPE_F32,n_embd_head,n_head_kv,n_tokens);
                input->v=ggml_new_tensor_3d(ctx0,GGML_TYPE_F32,n_embd_head,n_head_kv,n_tokens);
                input->embd=ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,n_embd,1);
                input->logits=ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,input->data.logits.size(),1);
                for(auto* t:{input->k,input->v,input->embd,input->logits})ggml_set_input(t);
                ggml_build_forward_expand(gf,inp_pos);
                if(inp_attn_scale)ggml_build_forward_expand(gf,inp_attn_scale);
                if(inp_out_ids)ggml_build_forward_expand(gf,inp_out_ids);
                ggml_build_forward_expand(gf,inp_attn->mctx->cpy_k(ctx0,input->k,inp_attn->get_k_idxs(),il));
                ggml_build_forward_expand(gf,inp_attn->mctx->cpy_v(ctx0,input->v,inp_attn->get_v_idxs(),il));
                res->t_embd=ggml_dup(ctx0,input->embd);
                cb(res->t_embd,"result_norm",-1);
                ggml_build_forward_expand(gf,res->t_embd);
                res->t_logits=ggml_dup(ctx0,input->logits);
                cb(res->t_logits,"result_output",-1);
                ggml_build_forward_expand(gf,res->t_logits);
                res->add_input(std::move(input));
                return;
            }
        }
        // First ordinary layer, including the last layer when every earlier
'@
}

# Device-resident K/V: same-device graph inputs and normal cache writes.
Edit-Source 'src/models/mistral3.cpp' 'roots_early_resident_kv_v1' {
    param($s)
    $s=Replace-One $s '    std::vector<float> rows,kv;' @'
    std::vector<float> rows,kv;
    wds_early_kv_ptr resident_kv; // roots_early_resident_kv_v1
'@
    $s=Replace-One $s '           kv.size()*sizeof(float)!=ggml_nbytes(k)+ggml_nbytes(v))' '           wds_early_kv_elements(kv,resident_kv)*sizeof(float)!=ggml_nbytes(k)+ggml_nbytes(v))'
    $s=Replace-One $s @'
        ggml_backend_tensor_set(k,kv.data(),0,ggml_nbytes(k));
        ggml_backend_tensor_set(v,kv.data()+ggml_nbytes(k)/sizeof(float),0,ggml_nbytes(v));
'@ '        wds_early_kv_install(size_t(layer),kv,resident_kv,k,v);'
    $s=Replace-One $s 'layer,b->n_tokens,activation_elements,kv.size());' 'layer,b->n_tokens,activation_elements,wds_early_kv_elements(kv,resident_kv));'
    $s=Replace-One $s 'layer,out?ggml_nbytes(out):size_t(0),kv.size()*sizeof(float),int(out!=nullptr));' 'layer,out?ggml_nbytes(out):size_t(0),wds_early_kv_elements(kv,resident_kv)*sizeof(float),int(out!=nullptr));'
    $s=Replace-One $s 'actual,&input->rows,&input->kv)){' 'actual,&input->rows,&input->kv,&input->resident_kv)){'
    $s=Replace-One $s @'
                ggml_set_input(input->k);
                ggml_set_input(input->v);
'@ @'
                ggml_set_input(input->k);
                ggml_set_input(input->v);
                wds_early_kv_place(sched,input->resident_kv,input->k,input->v);
'@
    $s=Replace-One $s 'data.kv.size()*sizeof(float)!=ggml_nbytes(k)+ggml_nbytes(v))' 'wds_early_kv_elements(data.kv,data.resident_kv)*sizeof(float)!=ggml_nbytes(k)+ggml_nbytes(v))'
    $s=Replace-One $s @'
        ggml_backend_tensor_set(k,data.kv.data(),0,ggml_nbytes(k));
        ggml_backend_tensor_set(v,data.kv.data()+ggml_nbytes(k)/sizeof(float),0,ggml_nbytes(v));
'@ '        wds_early_kv_install(data.layer,data.kv,data.resident_kv,k,v);'
    $s=Replace-One $s 'data.layer,b->n_tokens,data.logits.size(),data.kv.size());' 'data.layer,b->n_tokens,data.logits.size(),wds_early_kv_elements(data.kv,data.resident_kv));'
    Replace-One $s '                for(auto* t:{input->k,input->v,input->embd,input->logits})ggml_set_input(t);' @'
                for(auto* t:{input->k,input->v,input->embd,input->logits})ggml_set_input(t);
                wds_early_kv_place(sched,input->data.resident_kv,input->k,input->v);
'@
}

# A dedicated startup client can explicitly opt into greedy first-token
# delivery over the private child-process pipe/log. Normal HTTP sampling
# still confirms the exact token and installs the complete cache.
Edit-Source 'src/llama-model.cpp' 'roots_early_delivery_v1' {
    param($s)
    Replace-One $s '    roots_parallel_host_scope_v1.prepare_first_logits();' @'
    roots_parallel_host_scope_v1.prepare_first_logits();
    // roots_early_delivery_v1: request nonce is scoped to the startup client.
    if(const char* nonce=std::getenv("WDS_NVME_EARLY_GREEDY_NONCE")){
        const auto& logits=roots_parallel_host_scope_v1.early_first_logits.logits;
        if(std::strlen(nonce)==32&&std::all_of(nonce,nonce+32,[](char ch){
                return (ch>='0'&&ch<='9')||(ch>='a'&&ch<='f');})&&
           std::getenv("WDS_NVME_EARLY_FIRST_LOGITS_REUSE")&&!logits.empty()){
            const auto it=std::max_element(logits.begin(),logits.end());
            const auto id=llama_token(it-logits.begin());
            if(std::count(logits.begin(),logits.end(),*it)==1&&!vocab.is_eog(id)&&!vocab.is_control(id)){
                const auto& piece=vocab.token_to_piece(id);
                if(!piece.empty()&&piece.size()<=128){
                    const char* digits="0123456789abcdef";
                    std::string hex;
                    for(unsigned char ch:piece){hex+=digits[ch>>4];hex+=digits[ch&15];}
                    std::fprintf(stderr,"roots early token event: request=%s id=%d hex=%s\n",nonce,int(id),hex.c_str());
                    std::fflush(stderr);
                }
            }
        }
    }
'@
}

# Keep compact GPU activation snapshots as part of the existing resident
# KV allocation. Only a real ordinary-layer fallback needs a host row.
Edit-Source 'src/models/mistral3.cpp' 'roots_early_deferred_activation_v1' {
    param($s)
    $s=Replace-One $s 'input->activation_elements=input->rows.size();' 'input->activation_elements=wds_early_activation_elements(input->rows,input->resident_kv); // roots_early_deferred_activation_v1'
    Replace-One $s @'
           (out?(rows.size()!=activation_elements||rows.size()*sizeof(float)!=ggml_nbytes(out)):
                (!compact||!rows.empty()))||
'@ @'
           (out?(wds_early_activation_elements(rows,resident_kv)!=activation_elements||
                 activation_elements*sizeof(float)!=ggml_nbytes(out)):
                (!compact||!rows.empty()))||
'@
}
Edit-Source 'src/models/mistral3.cpp' 'roots_early_deferred_activation_install_v1' {
    param($s)
    Replace-One $s '        if(out)ggml_backend_tensor_set(out,rows.data(),0,ggml_nbytes(out));' @'
        if(out){
            // roots_early_deferred_activation_install_v1: a partial hit
            // or comparison request must still receive the exact boundary.
            wds_early_activation_materialize(rows,resident_kv);
            ggml_backend_tensor_set(out,rows.data(),0,ggml_nbytes(out));
        }
'@
}

# Experimental Qwen2 prompt embedding only. Preserve all existing geometry,
# token-count and graph-input guards. Do not admit Qwen2 to the Mistral3 QKV chain.
Edit-Source 'src/llama-model.cpp' 'roots_qwen2_early_prompt_admission_v1' {
    param($s)
    Replace-One $s 'const bool supported=arch==LLM_ARCH_LLAMA || arch==LLM_ARCH_MISTRAL3;' @'
const bool supported=arch==LLM_ARCH_LLAMA || arch==LLM_ARCH_MISTRAL3 || arch==LLM_ARCH_QWEN2; // roots_qwen2_early_prompt_admission_v1
'@
}
Edit-Source 'src/llama-graph.cpp' 'roots_qwen2_early_prompt_graph_v1' {
    param($s)
    Replace-One $s 'const bool roots_early_prompt_graph_v2=(arch==LLM_ARCH_LLAMA || arch==LLM_ARCH_MISTRAL3) &&' @'
const bool roots_early_prompt_graph_v2=(arch==LLM_ARCH_LLAMA || arch==LLM_ARCH_MISTRAL3 || arch==LLM_ARCH_QWEN2) && // roots_qwen2_early_prompt_graph_v1
'@
}

# Qwen2 diagnostic only: prepare unbiased Q/K/V projections during ingress.
# The normal Qwen2 graph still evaluates its own projections and biases.
# Do not publish the raw QKV cache for live reuse or admit the layer chain.
Edit-Source 'src/llama-model.cpp' 'roots_qwen2_raw_qkv_probe_v1' {
    param($s)
    Replace-One $s '    // roots_early_qkv_v1: raw Mistral3 first-layer projections only.' @'
    // roots_qwen2_raw_qkv_probe_v1: pre-bias projections, diagnostic only.
    if (arch==LLM_ARCH_QWEN2 && std::getenv("WDS_NVME_EARLY_QKV") &&
        !std::getenv("WDS_NVME_EARLY_QKV_REUSE") && !std::getenv("WDS_NVME_EARLY_LAYER") &&
        !roots_parallel_host_scope_v1.early_prompt_tokens.empty() &&
        hparams.f_embedding_scale==0.0f && hparams.n_embd_inp()==hparams.n_embd &&
        hparams.f_clamp_kqv==0.0f && hparams.n_layer()>0) {
        auto& l=layers[0];
        if (l.attn_norm && l.wq && l.wk && l.wv && !l.wqkv &&
            !l.wq_s && !l.wk_s && !l.wv_s &&
            hdmd.weight_blocks.empty() && hdmd.inverse_blocks.empty() &&
            prec_policy.prec_src1.empty() && prec_policy.prec_acc.empty()) {
            roots_parallel_host_scope_v1.early_qkv_weights={l.attn_norm,l.wq,l.wk,l.wv};
            roots_parallel_host_scope_v1.early_qkv_eps=hparams.f_norm_rms_eps;
        }
    }
    // roots_early_qkv_v1: raw Mistral3 first-layer projections only.
'@
}

# Qwen2 can consume the exact pre-bias cache. Apply the architecture's
# ordinary 2D bias additions before reshaping to heads; do not admit the
# complete early layer/chain until its attention and FFN are qualified.
# The GPU comparison upgrade superseded the original inline reuse marker.
# Recover the marker on already-upgraded sources before replaying older edits.
$qwen2ModelPath=Join-Path $source 'src/llama-model.cpp'
$qwen2ModelBody=[IO.File]::ReadAllText($qwen2ModelPath).Replace([string][char]13,'')
if($qwen2ModelBody.Contains('roots_qwen2_gpu_layer_compare_v1') -and
   !$qwen2ModelBody.Contains('roots_qwen2_raw_qkv_reuse_v1')){
    $qwen2ModelBody=Replace-One $qwen2ModelBody '// roots_qwen2_gpu_layer_compare_v1' '// roots_qwen2_gpu_layer_compare_v1 roots_qwen2_raw_qkv_reuse_v1'
    [IO.File]::WriteAllText($qwen2ModelPath,$qwen2ModelBody,$utf8)
}
Edit-Source 'src/llama-model.cpp' 'roots_qwen2_raw_qkv_reuse_v1' {
    param($s)
    Replace-One $s '        !std::getenv("WDS_NVME_EARLY_QKV_REUSE") && !std::getenv("WDS_NVME_EARLY_LAYER") &&' @'
        !std::getenv("WDS_NVME_EARLY_LAYER") && // roots_qwen2_raw_qkv_reuse_v1
'@
}
Edit-Source 'src/llama-graph.cpp' 'roots_qwen2_qkv_consumer_v1' {
    param($s)
    $s=Replace-One $s @'
    if (arch==LLM_ARCH_MISTRAL3 && il==0 &&
        std::getenv("WDS_NVME_EARLY_QKV_REUSE")) {
        const char* reason="accepted"; // roots_qkv_no_layout_v4
'@ @'
    if ((arch==LLM_ARCH_MISTRAL3 || arch==LLM_ARCH_QWEN2) && il==0 &&
        std::getenv("WDS_NVME_EARLY_QKV_REUSE")) {
        const char* reason="accepted"; // roots_qkv_no_layout_v4
        // roots_qwen2_qkv_consumer_v1: raw projection cache, live biases.
'@
    $s=Replace-One $s '        else if (l.wq_b || l.wk_b || l.wv_b || l.wq_s || l.wk_s || l.wv_s) reason="bias_or_scale";' @'
        else if (l.wq_s || l.wk_s || l.wv_s ||
                 (arch!=LLM_ARCH_QWEN2 && (l.wq_b || l.wk_b || l.wv_b))) reason="bias_or_scale";
'@
    Replace-One $s @'
            cb(inp->q,"Qcur",il); cb(inp->k,"Kcur",il); cb(inp->v,"Vcur",il);
            llm_graph_qkv out={inp->q,inp->k,inp->v};
            res->add_input(std::move(inp));
            return out;
'@ @'
            cb(inp->q,"Qcur",il); cb(inp->k,"Kcur",il); cb(inp->v,"Vcur",il);
            llm_graph_qkv out={inp->q,inp->k,inp->v};
            if (arch==LLM_ARCH_QWEN2) {
                // Match ordinary build_qkv: add the flattened bias before
                // reshaping. Bias tensors remain live model dependencies.
                auto add_bias=[&](ggml_tensor* raw,ggml_tensor* bias,
                                  int64_t head_dim,int64_t heads,const char* name) {
                    if(!bias) return raw;
                    auto* flat=ggml_reshape_2d(ctx0,raw,head_dim*heads,n_tokens);
                    auto* biased=ggml_add(ctx0,flat,bias);
                    cb(biased,name,il);
                    return ggml_reshape_3d(ctx0,biased,head_dim,heads,n_tokens);
                };
                out={add_bias(inp->q,l.wq_b,n_embd_head_q,n_head_q,"Qcur"),
                     add_bias(inp->k,l.wk_b,n_embd_head_k,n_head_k,"Kcur"),
                     add_bias(inp->v,l.wv_b,n_embd_head_v,n_head_v,"Vcur")};
            }
            res->add_input(std::move(inp));
            return out;
'@
}

# First full Qwen2 layer is a CPU diagnostic only. Reuse raw QKV in the
# ordinary graph and compare its complete layer-zero output before allowing
# any activation or KV substitution. Biases participate in readiness.
Edit-Source 'src/llama-model.cpp' 'roots_qwen2_layer_compare_admission_v1' {
    param($s)
    $s=Replace-One $s '        !std::getenv("WDS_NVME_EARLY_LAYER") && // roots_qwen2_raw_qkv_reuse_v1' @'
        (!std::getenv("WDS_NVME_EARLY_LAYER") ||
         (std::getenv("WDS_NVME_EARLY_LAYER_COMPARE") &&
          !std::getenv("WDS_NVME_EARLY_LAYER_REUSE") &&
          !std::getenv("WDS_NVME_EARLY_CHAIN") &&
          !std::getenv("WDS_NVME_EARLY_GPU_LAYER") &&
          !std::getenv("WDS_NVME_EARLY_PREFIX_REUSE"))) && // roots_qwen2_raw_qkv_reuse_v1
'@
    Replace-One $s @'
            roots_parallel_host_scope_v1.early_qkv_eps=hparams.f_norm_rms_eps;
        }
    }
    // roots_early_qkv_v1: raw Mistral3 first-layer projections only.
'@ @'
            roots_parallel_host_scope_v1.early_qkv_eps=hparams.f_norm_rms_eps;
            // roots_qwen2_layer_compare_admission_v1
            if(std::getenv("WDS_NVME_EARLY_LAYER_COMPARE")){
                const bool rope_ok=hparams.rope_type==LLAMA_ROPE_TYPE_NEOX &&
                    (hparams.rope_scaling_type_train==LLAMA_ROPE_SCALING_TYPE_NONE ||
                     hparams.rope_scaling_type_train==LLAMA_ROPE_SCALING_TYPE_LINEAR) &&
                    hparams.yarn_ext_factor<=0.0f && !l.rope_long && !l.rope_short &&
                    std::isfinite(hparams.rope_freq_base_train) && hparams.rope_freq_base_train>0 &&
                    std::isfinite(hparams.rope_freq_scale_train) && hparams.rope_freq_scale_train>0;
                const bool dense_ok=l.wo && l.ffn_norm && l.ffn_up && l.ffn_gate && l.ffn_down &&
                    l.wq_b && l.wk_b && l.wv_b &&
                    !l.wo_b && !l.wo_s && !l.ffn_gate_inp && !l.ffn_norm_ada_down &&
                    !l.ffn_up_b && !l.ffn_gate_b && !l.ffn_down_b &&
                    !l.ffn_up_s && !l.ffn_gate_s && !l.ffn_down_s &&
                    hparams.swiglu_clamp_shexp[0]<=1e-6f;
                const bool attention_ok=hparams.causal_attn && hparams.n_swa==0 &&
                    hparams.f_attn_temp_scale==0.0f && hparams.f_max_alibi_bias==0.0f &&
                    !hparams.attn_soft_cap && hparams.n_embd_head_k()==hparams.n_embd_head_v() &&
                    hparams.n_rot()==hparams.n_embd_head_k();
                if(rope_ok && dense_ok && attention_ok){
                    auto& spec=roots_parallel_host_scope_v1.early_layer;
                    spec.weights={l.wo,l.ffn_norm,l.ffn_up,l.ffn_gate,l.ffn_down,l.wq_b,l.wk_b,l.wv_b};
                    spec.qwen2_biases=true;
                    spec.head_dim=hparams.n_embd_head_k();
                    spec.heads=hparams.n_head();
                    spec.kv_heads=hparams.n_head_kv();
                    spec.ctx_orig=hparams.n_ctx_orig_yarn?hparams.n_ctx_orig_yarn:hparams.n_ctx_train;
                    spec.eps=hparams.f_norm_rms_eps;
                    spec.base=hparams.rope_freq_base_train;
                    spec.scale=hparams.rope_scaling_type_train==LLAMA_ROPE_SCALING_TYPE_NONE?1.0f:hparams.rope_freq_scale_train;
                    spec.ext_factor=0.0f;
                    spec.attn_factor=hparams.yarn_attn_factor*hparams.rope_attn_factor;
                    spec.beta_fast=hparams.yarn_beta_fast;
                    spec.beta_slow=hparams.yarn_beta_slow;
                    spec.kq_scale=1.0f/std::sqrt(float(spec.head_dim));
                }else{
                    std::fprintf(stderr,"roots early layer unsupported: rope=%d dense=%d attention=%d\n",
                        int(rope_ok),int(dense_ok),int(attention_ok));
                }
            }
        }
    }
    // roots_early_qkv_v1: raw Mistral3 first-layer projections only.
'@
}
Edit-Source 'src/llama-context.cpp' 'roots_qwen2_layer_live_compare_v1' {
    param($s)
    Replace-One $s '    if(!std::getenv("WDS_NVME_EARLY_LAYER_COMPARE") || model.arch!=LLM_ARCH_MISTRAL3 ||' @'
    if(!std::getenv("WDS_NVME_EARLY_LAYER_COMPARE") ||
       (model.arch!=LLM_ARCH_MISTRAL3 && model.arch!=LLM_ARCH_QWEN2) || // roots_qwen2_layer_live_compare_v1
'@
}

# Qwen2 CPU-only chain comparison. Stop at the first unsupported or
# non-host layer. The native observer resolves every bias and matrix
# through the actual mixed-plan range dependencies before submission.
Edit-Source 'src/llama-model.cpp' 'roots_qwen2_cpu_chain_compare_v1' {
    param($s)
    $s=Replace-One $s @'
          !std::getenv("WDS_NVME_EARLY_CHAIN") &&
          !std::getenv("WDS_NVME_EARLY_GPU_LAYER") &&
'@ @'
          !std::getenv("WDS_NVME_EARLY_CHAIN_TRACE") &&
          !std::getenv("WDS_NVME_EARLY_GPU_LAYER") &&
'@
    Replace-One $s '                    spec.kq_scale=1.0f/std::sqrt(float(spec.head_dim));' @'
                    spec.kq_scale=1.0f/std::sqrt(float(spec.head_dim));
                    // roots_qwen2_cpu_chain_compare_v1: all metadata initialized.
                    if(std::getenv("WDS_NVME_EARLY_CHAIN")){
                        for(uint32_t i=1;i+1<hparams.n_layer();++i){
                            const auto& next=layers[i];
                            const bool supported=next.attn_norm&&next.wq&&next.wk&&next.wv&&!next.wqkv&&
                                next.wq_b&&next.wk_b&&next.wv_b&&!next.wq_s&&!next.wk_s&&!next.wv_s&&
                                next.wo&&next.ffn_norm&&next.ffn_up&&next.ffn_gate&&next.ffn_down&&
                                !next.wo_b&&!next.wo_s&&!next.ffn_gate_inp&&!next.ffn_norm_ada_down&&
                                !next.ffn_up_b&&!next.ffn_gate_b&&!next.ffn_down_b&&
                                !next.ffn_up_s&&!next.ffn_gate_s&&!next.ffn_down_s&&
                                !next.rope_long&&!next.rope_short&&!next.rope_freqs&&
                                hparams.swiglu_clamp_shexp[i]<=1e-6f&&
                                hparams.n_head(i)==hparams.n_head()&&hparams.n_head_kv(i)==hparams.n_head_kv()&&
                                hparams.n_embd_head_k(i)==hparams.n_embd_head_k()&&
                                hparams.n_embd_head_v(i)==hparams.n_embd_head_v()&&hparams.n_rot(i)==hparams.n_rot();
                            if(!supported){
                                std::fprintf(stderr,"roots early chain stop: layer=%u reason=configuration\n",i);
                                break;
                            }
                            wds_early_chain_spec stage;
                            stage.qkv={next.attn_norm,next.wq,next.wk,next.wv};
                            stage.layer=spec;
                            stage.layer.weights={next.wo,next.ffn_norm,next.ffn_up,next.ffn_gate,next.ffn_down,
                                                 next.wq_b,next.wk_b,next.wv_b};
                            roots_parallel_host_scope_v1.early_chain.push_back(std::move(stage));
                        }
                    }
'@
}

# Qwen2 CPU prefix reuse, separate from live layer comparison. No GPU
# early layer admission. Cache payloads are post-RoPE K and biased V.
Edit-Source 'src/llama-model.cpp' 'roots_qwen2_cpu_prefix_admission_v1' {
    param($s)
    $s=Replace-One $s @'
         (std::getenv("WDS_NVME_EARLY_LAYER_COMPARE") &&
          !std::getenv("WDS_NVME_EARLY_LAYER_REUSE") &&
          !std::getenv("WDS_NVME_EARLY_CHAIN_TRACE") &&
          !std::getenv("WDS_NVME_EARLY_GPU_LAYER") &&
          !std::getenv("WDS_NVME_EARLY_PREFIX_REUSE"))) && // roots_qwen2_raw_qkv_reuse_v1
'@ @'
         ((std::getenv("WDS_NVME_EARLY_LAYER_COMPARE") ||
           (std::getenv("WDS_NVME_EARLY_PREFIX_REUSE") && std::getenv("WDS_NVME_EARLY_CHAIN"))) &&
          !std::getenv("WDS_NVME_EARLY_LAYER_REUSE") &&
          !std::getenv("WDS_NVME_EARLY_CHAIN_TRACE") &&
          !std::getenv("WDS_NVME_EARLY_GPU_LAYER") &&
          !std::getenv("WDS_NVME_EARLY_GPU_CHAIN_REUSE"))) && // roots_qwen2_raw_qkv_reuse_v1
'@
    Replace-One $s @'
            // roots_qwen2_layer_compare_admission_v1
            if(std::getenv("WDS_NVME_EARLY_LAYER_COMPARE")){
'@ @'
            // roots_qwen2_layer_compare_admission_v1
            // roots_qwen2_cpu_prefix_admission_v1
            if(std::getenv("WDS_NVME_EARLY_LAYER_COMPARE") ||
               std::getenv("WDS_NVME_EARLY_PREFIX_REUSE")){
'@
}
Edit-Source 'src/models/qwen2.cpp' 'roots_qwen2_prefix_reuse_v1' {
    param($s)
    $s=Replace-One $s '#include "models.h"' @'
#include "models.h"
#ifdef WDS_LLAMA_VULKAN_BAR
#include "wds-vulkan-bar-loader.h"
#include "llama-kv-cache.h"
#include "llama-adapter.h"
#include "llama-batch.h"
#include "ggml-cpu.h"
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace {
class roots_qwen2_prefix_reuse_v1 final : public llm_graph_input_i {
public:
    std::vector<int32_t> tokens;
    std::vector<float> rows,kv;
    ggml_tensor * out=nullptr,*k=nullptr,*v=nullptr;
    int layer=0;
    void set_input(const llama_ubatch* b) override {
        if(!b->token||!b->pos||b->embd||b->is_mixed()||b->n_seqs_unq!=1||
           tokens.size()!=b->n_tokens||!std::equal(tokens.begin(),tokens.end(),b->token)||
           rows.size()*sizeof(float)!=ggml_nbytes(out)||kv.size()*sizeof(float)!=ggml_nbytes(k)+ggml_nbytes(v))
            throw std::runtime_error("early prefix input mismatch");
        for(size_t i=0;i<tokens.size();++i)
            if(b->pos[i]!=int32_t(i))throw std::runtime_error("early prefix position mismatch");
        ggml_backend_tensor_set(k,kv.data(),0,ggml_nbytes(k));
        ggml_backend_tensor_set(v,kv.data()+ggml_nbytes(k)/sizeof(float),0,ggml_nbytes(v));
        ggml_backend_tensor_set(out,rows.data(),0,ggml_nbytes(out));
        std::fprintf(stderr,"roots early prefix reused: layer=%d tokens=%u elements=%zu kv_elements=%zu\n",
            layer,b->n_tokens,rows.size(),kv.size());
    }
    bool can_reuse(const llm_graph_params&) override {return false;}
};
// Confirm the real applied cache has exactly the prompt's causal visibility
// and consecutive destination slots. This avoids stale-prefix reuse.
bool roots_qwen2_prefix_fresh_mask(const llama_kv_cache_context* kv,const llama_ubatch& b){
    if(!kv||kv->get_n_kv()!=256||!b.n_tokens||b.n_tokens>128)return false;
    ggml_context_ptr ctx(ggml_init({4*ggml_tensor_overhead()+1024,nullptr,true}));
    if(!ctx)return false;
    auto* mask=ggml_new_tensor_4d(ctx.get(),GGML_TYPE_F32,256,b.n_tokens,1,1);
    auto* idx=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_I64,b.n_tokens);
    auto* vi=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_I64,b.n_tokens);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(),ggml_backend_cpu_buffer_type()));
    if(!buffer)return false;
    kv->set_input_kq_mask(mask,&b,true);
    kv->set_input_k_idxs(idx,&b);
    kv->set_input_v_idxs(vi,&b);
    const auto* m=static_cast<const float*>(mask->data);
    const auto* k=static_cast<const int64_t*>(idx->data);
    const auto* v=static_cast<const int64_t*>(vi->data);
    for(size_t i=0;i<b.n_tokens;++i){
        if(k[i]!=int64_t(i)||v[i]!=int64_t(i))return false;
        for(size_t j=0;j<256;++j)
            if(m[i*256+j]!=(j<=i?0.0f:-INFINITY))return false;
    }
    return true;
}
}
#endif
'@
    Replace-One $s @'
    for (int il = 0; il < n_layer; ++il) {
        ggml_tensor * inpSA = inpL;
'@ @'
#ifdef WDS_LLAMA_VULKAN_BAR
    bool roots_prefix_active=wds_early_prefix_request_graph&&std::getenv("WDS_NVME_EARLY_PREFIX_REUSE")&&
        ubatch.token&&!ubatch.embd&&!ubatch.is_mixed()&&ubatch.pos&&ubatch.n_seqs_unq==1&&
        ubatch.n_tokens>1&&ubatch.n_tokens<=128&&cparams.n_seq_max==1&&cparams.causal_attn&&
        cparams.flash_attn&&!cparams.training&&!cparams.warmup&&!cparams.cb_eval&&
        !t_cond&&loras&&loras->empty()&&!hdmd&&
        rope_type==GGML_ROPE_TYPE_NEOX&&
        !std::getenv("WDS_NVME_EARLY_GPU_LAYER")&&
        !std::getenv("WDS_NVME_EARLY_GPU_CHAIN_REUSE")&&
        (!prec_policy||(prec_policy->prec_acc.empty()&&prec_policy->prec_src1.empty()))&&
        !inp_attn->self_k_rot&&!inp_attn->self_v_rot&&
        inp_attn->mctx->type_k()==GGML_TYPE_F16&&inp_attn->mctx->type_v()==GGML_TYPE_F16&&
        res->t_inp_embd&&res->t_inp_embd->op==GGML_OP_NONE&&
        (res->t_inp_embd->flags&GGML_TENSOR_FLAG_INPUT)&&
        hparams.f_embedding_scale==0.0f&&hparams.n_embd_inp()==n_embd&&
        inp_attn->get_k_idxs()&&inp_attn->get_v_idxs()&&
        inp_attn->get_k_idxs()->ne[0]==ubatch.n_tokens&&
        inp_attn->get_v_idxs()->ne[0]==ubatch.n_tokens;
    if(roots_prefix_active){
        for(uint32_t i=0;i<ubatch.n_tokens;++i)
            if(ubatch.pos[i]!=int32_t(i))roots_prefix_active=false;
        if(roots_prefix_active)roots_prefix_active=roots_qwen2_prefix_fresh_mask(inp_attn->mctx,ubatch);
    }
    if(std::getenv("WDS_NVME_EARLY_PREFIX_REUSE")&&ubatch.n_tokens>1)
        std::fprintf(stderr,"roots early prefix admission: tokens=%u selected=%d reason=%s request_graph=%d n_seq_max=%u kv=%u\n",
            ubatch.n_tokens,int(roots_prefix_active),roots_prefix_active?"accepted":"qwen2_guard",
            int(wds_early_prefix_request_graph),unsigned(cparams.n_seq_max),unsigned(inp_attn->mctx->get_n_kv()));
#endif
    for (int il = 0; il < n_layer; ++il) {
#ifdef WDS_LLAMA_VULKAN_BAR
        if(roots_prefix_active&&il+1<n_layer){
            const auto& l=model.layers[il];
            wds_early_chain_spec actual;
            actual.qkv={l.attn_norm,l.wq,l.wk,l.wv};
            auto& a=actual.layer;
            a.weights={l.wo,l.ffn_norm,l.ffn_up,l.ffn_gate,l.ffn_down,l.wq_b,l.wk_b,l.wv_b};
            a.qwen2_biases=true;
            a.head_dim=int(n_embd_head);a.heads=int(n_head);a.kv_heads=int(n_head_kv);
            a.ctx_orig=int(n_ctx_orig);a.eps=norm_rms_eps;a.base=freq_base;a.scale=freq_scale;
            a.ext_factor=ext_factor;a.attn_factor=attn_factor;a.beta_fast=beta_fast;a.beta_slow=beta_slow;
            a.kq_scale=1.0f/std::sqrt(float(n_embd_head));
            auto input=std::make_unique<roots_qwen2_prefix_reuse_v1>();
            if(cvec->tensor_for(il)==nullptr&&
               wds_early_prefix_lookup(model.tok_embd,ubatch.token,ubatch.n_tokens,size_t(il),actual,&input->rows,&input->kv)){
                input->layer=il;
                input->tokens.assign(ubatch.token,ubatch.token+ubatch.n_tokens);
                input->k=ggml_new_tensor_3d(ctx0,GGML_TYPE_F32,n_embd_head,n_head_kv,n_tokens);
                input->v=ggml_new_tensor_3d(ctx0,GGML_TYPE_F32,n_embd_head,n_head_kv,n_tokens);
                input->out=ggml_new_tensor_2d(ctx0,GGML_TYPE_F32,n_embd,n_tokens);
                for(auto* t:{input->k,input->v,input->out})ggml_set_input(t);
                if(il==0)ggml_build_forward_expand(gf,res->t_inp_embd);
                ggml_build_forward_expand(gf,inp_attn->mctx->cpy_k(ctx0,input->k,inp_attn->get_k_idxs(),il));
                ggml_build_forward_expand(gf,inp_attn->mctx->cpy_v(ctx0,input->v,inp_attn->get_v_idxs(),il));
                // Each supplied input must be allocated, even if the next layer
                // also uses a precomputed boundary.
                ggml_build_forward_expand(gf,input->out);
                inpL=input->out;
                cb(inpL,"l_out",il);
                res->add_input(std::move(input));
                continue;
            }
            roots_prefix_active=false; // no gaps in the prefix
        }
#endif
        ggml_tensor * inpSA = inpL;
'@
}

# Qwen2 has no conditioning tensor (t_cond is specific to other graph
# builders). Migrate already patched pinned sources as well as fresh builds.
Edit-Source 'src/models/qwen2.cpp' 'roots_qwen2_prefix_condition_guard_v2' {
    param($s)
    Replace-One $s @'
        !t_cond&&loras&&loras->empty()&&!hdmd&&
        rope_type==GGML_ROPE_TYPE_NEOX&&
'@ @'
        loras&&loras->empty()&&!hdmd&& // roots_qwen2_prefix_condition_guard_v2
        rope_type==GGML_ROPE_TYPE_NEOX&&
'@
}

Edit-Source 'src/CMakeLists.txt' 'roots_qwen2_prefix_standalone_v1' {
    param($s)
    $s+@'

if(WIN32 AND GGML_VULKAN AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    # roots_qwen2_prefix_standalone_v1
    set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/models/qwen2.cpp"
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/models/qwen2.cpp"
        APPEND PROPERTY COMPILE_DEFINITIONS WDS_LLAMA_VULKAN_BAR=1)
endif()
'@
}

# Permit the existing mixed-plan observer to run the first fully
# device-local Qwen2 layer, using the qualified CPU predecessor.
# Do not admit GPU prefix reuse, fused/resident execution or logits.
Edit-Source 'src/llama-model.cpp' 'roots_qwen2_gpu_layer_compare_v1' {
    param($s)
    Replace-One $s @'
          !std::getenv("WDS_NVME_EARLY_CHAIN_TRACE") &&
          !std::getenv("WDS_NVME_EARLY_GPU_LAYER") &&
          !std::getenv("WDS_NVME_EARLY_GPU_CHAIN_REUSE"))) && // roots_qwen2_raw_qkv_reuse_v1
'@ @'
          !std::getenv("WDS_NVME_EARLY_CHAIN_TRACE") &&
          (!std::getenv("WDS_NVME_EARLY_GPU_LAYER") ||
           (std::getenv("WDS_NVME_EARLY_LAYER_COMPARE") &&
            !std::getenv("WDS_NVME_EARLY_PREFIX_REUSE") &&
            !std::getenv("WDS_NVME_EARLY_GPU_FUSED") &&
            !std::getenv("WDS_NVME_EARLY_GPU_RESIDENT") &&
            !std::getenv("WDS_NVME_EARLY_GPU_CHAIN"))) &&
          !std::getenv("WDS_NVME_EARLY_GPU_CHAIN_REUSE"))) && // roots_qwen2_gpu_layer_compare_v1 roots_qwen2_raw_qkv_reuse_v1
'@
}

# Explicitly initialize architecture-specific bias mode on both sides of
# the Mistral3 prefix ABI. Retain the equality guard in the shared lookup.
Edit-Source 'src/llama-model.cpp' 'roots_mistral3_bias_mode_v2' {
    param($s)
    Replace-One $s '                    spec.weights={l.wo,l.ffn_norm,l.ffn_up,l.ffn_gate,l.ffn_down};' @'
                    spec.weights={l.wo,l.ffn_norm,l.ffn_up,l.ffn_gate,l.ffn_down};
                    spec.qwen2_biases=false; // roots_mistral3_bias_mode_v2
'@
}
Edit-Source 'src/models/mistral3.cpp' 'roots_mistral3_bias_mode_v2' {
    param($s)
    $anchor='            a.weights={l.wo,l.ffn_norm,l.ffn_up,l.ffn_gate,l.ffn_down};'
    if([regex]::Matches($s,[regex]::Escape($anchor)).Count -ne 2){throw 'Mistral3 prefix and final-logits bias mode anchors changed.'}
    $s.Replace($anchor,($anchor+[char]10+'            a.qwen2_biases=false; // roots_mistral3_bias_mode_v2'))
}

# RAX raw Gemma QKV probe: actual first-layer weights and real token IDs.
# The task is diagnostic, never substitutes the live Gemma graph.
Edit-Source 'src/llama-model.cpp' 'roots_rax_gemma_ingress_v1' {
    param($s)
    Replace-One $s '    wds_rootsmap_host_scope roots_parallel_host_scope_v1(ml,roots_host_contexts,use_mlock);' @'
    wds_rootsmap_host_scope roots_parallel_host_scope_v1(ml,roots_host_contexts,use_mlock);
    // roots_rax_gemma_ingress_v1
    if(arch==LLM_ARCH_GEMMA4 && roots_parallel_host_scope_v1.active() && hparams.n_layer()>0){
        const char* prompt=std::getenv("ROOTS_VK_RAX_INGRESS_PROMPT");
        if(prompt&&*prompt&&std::strlen(prompt)<=16384){
            auto tokens=vocab.tokenize(std::string(prompt),true,true);
            auto& l=layers[0];
            if(!tokens.empty()&&tok_embd&&l.attn_norm&&l.wq&&l.wk&&l.wv&&!l.wqkv&&
               !l.wq_b&&!l.wk_b&&!l.wv_b&&hparams.n_embd_inp()==hparams.n_embd&&
               std::isfinite(hparams.f_norm_rms_eps)&&hparams.f_norm_rms_eps>0){
                auto& scope=roots_parallel_host_scope_v1;
                // First real token is a one-column decode-shaped Q6 operation.
                scope.rax_ingress_tokens={tokens.front()};
                scope.rax_ingress_embedding=tok_embd;
                scope.rax_ingress_weights={l.attn_norm,l.wq,l.wk,l.wv};
                scope.rax_ingress_eps=hparams.f_norm_rms_eps;
                scope.rax_ingress_scale=std::sqrt(float(hparams.n_embd));
                std::fprintf(stderr,"rax_vk_ingress_model arch=gemma4 token=%d weights=%zu raw_projection=yes\n",
                    int(tokens.front()),scope.rax_ingress_weights.size());
            }
        }
    }
'@
}

# The MSVC unity and standalone source objects must agree on shared
# early-layer structs. Stamp each direct consumer with the header hash;
# a changed layout invalidates its translation unit even if incremental
# include tracking misses the copied header. Stable hashes do no writes.
$earlyAbiHash=(Get-FileHash -LiteralPath (Join-Path $source 'src/wds-vulkan-bar-loader.h') -Algorithm SHA256).Hash
$earlyAbiStamp='// roots early layer ABI header SHA256: '+$earlyAbiHash
foreach($relative in @('src/llama-model.cpp','src/llama-model-loader.cpp','src/llama-context.cpp','src/llama-graph.cpp','src/llama.cpp','src/models/mistral3.cpp','src/models/qwen2.cpp')){
    $path=Join-Path $source $relative
    $body=[IO.File]::ReadAllText($path).Replace([string][char]13,'')
    if(!$body.Contains('#include "wds-vulkan-bar-loader.h"')){throw "Missing early ABI include: $relative"}
    if(!$body.Contains($earlyAbiStamp)){
        $updated=[regex]::Replace($body,'(?m)^// roots early layer ABI header SHA256: [0-9A-Fa-f]+\n','')
        [IO.File]::WriteAllText($path,($earlyAbiStamp+[char]10+$updated),$utf8)
    }
}

# Overlap ring allocation/device preparation with hparams and vocabulary
# parsing, after the stock device selection and before any weight allocation.
Edit-Source 'src/llama.cpp' 'roots_startup_ingress_prepare_v1' {
    param($s)
    $s=Replace-One $s '        wds_init_scope.phase("model_devices");' @'
        wds_init_scope.phase("model_devices");
        // roots_startup_ingress_prepare_v1
        auto roots_ingress_prepare=(!params.no_alloc&&!params.vocab_only&&model->devices.size()==1)?
            wds_startup_prepare_ingress(model->devices.front().dev):std::future<int>{};
'@
    Replace-One $s '        if (!model->load_tensors(ml)) {' @'
#ifdef WDS_LLAMA_VULKAN_BAR
        wds_startup_join_ingress(roots_ingress_prepare);
#endif
        if (!model->load_tensors(ml)) {
'@
}

# The same graph kernels are used by ingress worker graphs and normal decoding.
& (Join-Path $PSScriptRoot 'Apply-LlamaVulkanRax.ps1') -SourceDir $source
