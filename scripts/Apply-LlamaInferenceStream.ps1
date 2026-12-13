param([Parameter(Mandatory=$true)][string]$SourceDir)
$ErrorActionPreference='Stop'
# Pinned b11960; independent opt-in host-weight path. Do not change the
# model loader ABI or bypass GGML's graph allocator / synchronization.
function Edit-Exact($Path,$Marker,$Old,$New){
    $p=Join-Path $SourceDir $Path
    # Normalize BOTH source and here-string literals. Git autocrlf can
    # otherwise make a valid multiline anchor impossible to match.
    $s=[IO.File]::ReadAllText($p).Replace("`r`n","`n")
    $Old=$Old.Replace("`r`n","`n")
    $New=$New.Replace("`r`n","`n")
    if($s.Contains($Marker)){return}
    $first=$s.IndexOf($Old,[StringComparison]::Ordinal)
    $last=$s.LastIndexOf($Old,[StringComparison]::Ordinal)
    if($first -lt 0 -or $first -ne $last){throw "Inference stream patch anchor mismatch: $Path (marker=$Marker first=$first last=$last)"}
    [IO.File]::WriteAllText($p,$s.Replace($Old,$New),[Text.UTF8Encoding]::new($false))
}
# Expose ONLY the explicit Vulkan host buffer, not every backend's host buffer.
Edit-Exact 'common/arg.cpp' 'roots-inference-host-override-v1' @'
            buft_list[ggml_backend_buft_name(buft)] = buft;
        }
    }

    for (const auto & override : string_split<std::string>(value, ',')) {
'@ @'
            buft_list[ggml_backend_buft_name(buft)] = buft;
        }
        // roots-inference-host-override-v1
        if (value.find("=Vulkan_Host") != std::string::npos && buft &&
            std::string(ggml_backend_buft_name(buft)).find("Vulkan") == 0) {
            auto * host = ggml_backend_dev_host_buffer_type(dev);
            if (host && std::string(ggml_backend_buft_name(host)) == "Vulkan_Host") {
                buft_list.emplace("Vulkan_Host", host);
            }
        }
    }

    for (const auto & override : string_split<std::string>(value, ',')) {
'@
# Preserve the explicitly selected pinned buffer with mmap enabled so
# the other weights can still use the existing fast NVMe loader.
Edit-Exact 'src/llama-model-loader.cpp' 'roots-inference-pinned-mmap-v1' @'
        if (use_mmap && buft_dev && buft == ggml_backend_dev_host_buffer_type(buft_dev)) {
'@ @'
        // roots-inference-pinned-mmap-v1
        const char * stream_host = getenv("WDS_NVME_INFERENCE_STREAM");
        const bool keep_stream_host = stream_host && strcmp(stream_host, "1") == 0 &&
            tensor_buft_overrides && std::string(ggml_backend_buft_name(buft)) == "Vulkan_Host";
        if (use_mmap && !keep_stream_host && buft_dev && buft == ggml_backend_dev_host_buffer_type(buft_dev)) {
'@
# Trace actual host-weight copies in the scheduler. Async means accepted
# by the backend, not independent hardware engine or proven overlap.
Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-inference-copy-trace-v1' @'
    if (!split_backend->iface.cpy_tensor_async || !split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy)) {
'@ @'
    // roots-inference-copy-trace-v1
    const bool copied_async = split_backend->iface.cpy_tensor_async &&
        split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy);
    const char * trace_stream = getenv("WDS_NVME_INFERENCE_TRACE");
    if (trace_stream && strcmp(trace_stream, "1") == 0 &&
        ggml_backend_sched_is_host_weight(input) &&
        strncmp(ggml_backend_name(split_backend), "Vulkan", 6) == 0) {
        GGML_LOG_INFO("roots inference weight copy: bytes=%zu async=%d%c", ggml_nbytes(input), int(copied_async), 10);
    }
    if (!copied_async) {
'@
Write-Host 'Applied opt-in pinned Vulkan inference weight streaming and copy telemetry.'

# Observe the real selected buffer and scheduler decision rather than
# assuming that a requested override implies pinned placement or GPU work.
Edit-Exact 'src/llama-model-loader.cpp' 'roots-inference-placement-trace-v2' @'
                    LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) buffer type overridden to %s\n",
'@ @'
                    // roots-inference-placement-trace-v2
                    const char * roots_trace = getenv("WDS_NVME_INFERENCE_TRACE");
                    if (roots_trace && strcmp(roots_trace, "1") == 0) {
                        fprintf(stderr, "roots inference override: tensor=%s buft=%s bytes=%zu\n",
                            tensor_name.c_str(), ggml_backend_buft_name(buft), ggml_nbytes(t_meta));
                        fflush(stderr);
                    }
                    LLAMA_LOG_DEBUG("tensor %s (%zu MiB %s) buffer type overridden to %s\n",
'@
Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-inference-route-trace-v2' @'
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
'@ @'
                // roots-inference-route-trace-v2
                const char * roots_trace = getenv("WDS_NVME_INFERENCE_TRACE");
                const bool trace_weight = roots_trace && strcmp(roots_trace, "1") == 0 &&
                    ggml_backend_buffer_is_host(src->buffer) && strstr(src->name, ".ffn_");
                if (trace_weight) {
                    fprintf(stderr, "roots inference route: tensor=%s buft=%s op=%s source=%s offload=%d\n",
                        src->name, ggml_backend_buffer_name(src->buffer), ggml_op_name(tensor->op),
                        src_backend_id >= 0 ? ggml_backend_name(sched->backends[src_backend_id]) : "none", int(sched->op_offload));
                    fflush(stderr);
                }
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
'@
Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-inference-offload-trace-v2' @'
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
'@ @'
                        // roots-inference-offload-trace-v2
                        const bool supported = ggml_backend_supports_op(sched->backends[b], tensor);
                        const bool wanted = supported && ggml_backend_offload_op(sched->backends[b], tensor);
                        if (trace_weight) {
                            fprintf(stderr, "roots inference offload: tensor=%s backend=%s supported=%d selected=%d\n",
                                src->name, ggml_backend_name(sched->backends[b]), int(supported), int(wanted));
                            fflush(stderr);
                        }
                        if (wanted) {
                            SET_CAUSE(tensor, "1.off");
'@
Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-inference-copy-stderr-v2' @'
        GGML_LOG_INFO("roots inference weight copy: bytes=%zu async=%d%c", ggml_nbytes(input), int(copied_async), 10);
'@ @'
        // roots-inference-copy-stderr-v2
        fprintf(stderr, "roots inference weight copy: bytes=%zu async=%d tensor=%s dst=%s\n",
            ggml_nbytes(input), int(copied_async), input->name, ggml_backend_name(split_backend));
        fflush(stderr);
'@
