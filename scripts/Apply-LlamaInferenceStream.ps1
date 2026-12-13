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

# One-split rolling lookahead. Move only the copy allocation, not the
# compute node or its graph dependencies. The allocator keeps it alive
# across the preceding split and recycles it after its real last use.
Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-split-v1' @'
    int inputs_capacity;
    // graph view of this split
'@ @'
    int inputs_capacity;
    bool roots_prefetch; // roots-lookahead-split-v1
    // graph view of this split
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-eligible-v1' @'
static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
'@ @'
// roots-lookahead-eligible-v1
static size_t roots_lookahead_budget() {
    const char * value = getenv("WDS_NVME_LOOKAHEAD_MIB");
    if (!value || !*value) return 0;
    char * end = nullptr;
    unsigned long n = strtoul(value, &end, 10);
    return end && !*end && n <= 1024 ? size_t(n)*1024*1024 : 0;
}

static bool roots_lookahead_weight(const ggml_tensor * t) {
    if (!t || !t->buffer || t->view_src || t->ne[2] != 1 || t->ne[3] != 1 ||
        (t->flags & GGML_TENSOR_FLAG_INPUT) ||
        ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        !ggml_backend_buffer_is_host(t->buffer) ||
        strcmp(ggml_backend_buffer_name(t->buffer), "Vulkan_Host") != 0) return false;
    const char * suffix = strstr(t->name, ".ffn_");
    return suffix && (!strcmp(suffix, ".ffn_gate.weight") || !strcmp(suffix, ".ffn_up.weight") ||
                      !strcmp(suffix, ".ffn_down.weight"));
}

using roots_prefetch_fn = bool (*)(ggml_backend_t, ggml_backend_t, const ggml_tensor *, ggml_tensor *);
static roots_prefetch_fn roots_lookahead_proc(ggml_backend_t backend) {
    if (strncmp(ggml_backend_name(backend), "Vulkan", 6) != 0) return nullptr;
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    return reg ? reinterpret_cast<roots_prefetch_fn>(
        ggml_backend_reg_get_proc_address(reg, "wds_vk_inference_prefetch_v1")) : nullptr;
}

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
'@
Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-plan-v1' @'
    int n_dep_nodes_added = 0;

    for (int i = 0; i < sched->n_splits; i++) {
'@ @'
    int n_dep_nodes_added = 0;

    // roots-lookahead-plan-v1: each selected group is at most one split
    // ahead. A bounded additional live interval, not an all-weight cache.
    const size_t roots_budget = roots_lookahead_budget();
    for (int i = 0; i < sched->n_splits; ++i) {
        auto & target = sched->splits[i];
        target.roots_prefetch = false;
        if (!roots_budget || i == 0 || sched->n_copies != 1 || sched->callback_eval ||
            target.backend_id != sched->splits[i-1].backend_id ||
            !roots_lookahead_proc(sched->backends[target.backend_id])) continue;
        size_t total = 0;
        bool has = false, valid = true;
        for (int j = 0; j < target.n_inputs; ++j) {
            auto * src = target.inputs[j];
            if (!src->buffer || !ggml_backend_buffer_is_host(src->buffer) ||
                ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) continue;
            if (!roots_lookahead_weight(src)) { valid = false; break; }
            auto * dst = tensor_copy(src, target.backend_id, sched->cur_copy);
            auto * buft = sched->bufts[target.backend_id];
            const size_t n = ggml_backend_buft_get_alloc_size(buft, dst);
            const size_t align = ggml_backend_buft_get_alignment(buft);
            if (!n || !align || n > roots_budget-total ||
                align-1 > roots_budget-total-n) { valid = false; break; }
            total += (n+align-1)/align*align;
            has = true;
        }
        target.roots_prefetch = valid && has;
    }

    for (int i = 0; i < sched->n_splits; i++) {
'@
Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-early-allocation-v1' @'
        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
'@ @'
        // roots-lookahead-early-allocation-v1: reserve upcoming copy
        // destinations BEFORE this split's allocator live interval.
        if (i+1 < sched->n_splits && sched->splits[i+1].roots_prefetch) {
            auto & next = sched->splits[i+1];
            for (int j = 0; j < next.n_inputs; ++j) {
                auto * src = next.inputs[j];
                if (!roots_lookahead_weight(src)) continue;
                assert(graph_copy->size > graph_copy->n_nodes);
                sched->node_backend_ids[graph_copy->n_nodes] = next.backend_id;
                graph_copy->nodes[graph_copy->n_nodes++] = tensor_copy(src, next.backend_id, sched->cur_copy);
            }
        }
        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
'@
Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-moved-copy-v1' @'
            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
'@ @'
            // roots-lookahead-moved-copy-v1: the earlier node replaces,
            // rather than duplicates, this allocation dependency.
            if (!(split->roots_prefetch && roots_lookahead_weight(input))) {
                sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
            }
'@
Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-execute-v1' @'
    int prev_backend_id = -1;

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
'@ @'
    int prev_backend_id = -1;

    // roots-lookahead-execute-v1. The previous split's older live ranges
    // must be retired before writing into the next reserved destination.
    // Track accepted copies per execution, never across graph reuse.
    std::vector<ggml_tensor *> roots_ready;
    size_t roots_issued = 0, roots_bytes = 0;

    for (int split_id = 0; split_id < sched->n_splits; split_id++) {
'@
Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-retire-v1' @'
        // ensure the previous split's async work has completed before we start
'@ @'
        // roots-lookahead-retire-v1: conservative lifetime fence before
        // the producer split, and before consuming prefetched inputs.
        const bool roots_next = !sched->callback_eval && split_id+1 < sched->n_splits &&
            sched->splits[split_id+1].roots_prefetch;
        if (roots_next || !roots_ready.empty()) ggml_backend_sched_synchronize(sched);
        // ensure the previous split's async work has completed before we start
'@
Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-consume-v1' @'
            if (ggml_backend_sched_is_host_weight(split->inputs[input_id])) {
                ggml_backend_sched_copy_input(sched, split, split->inputs[input_id]);
            }
        }

        if (!sched->callback_eval) {
'@ @'
            if (ggml_backend_sched_is_host_weight(split->inputs[input_id])) {
                // roots-lookahead-consume-v1: only skip a copy actually
                // submitted by the backend and fenced above.
                if (std::find(roots_ready.begin(), roots_ready.end(), split->inputs[input_id]) == roots_ready.end())
                    ggml_backend_sched_copy_input(sched, split, split->inputs[input_id]);
            }
        }
        roots_ready.clear();

        if (!sched->callback_eval) {
'@
Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-submit-v1' @'
        prev_backend_id = split_backend_id;
    }

    return GGML_STATUS_SUCCESS;
'@ @'
        // roots-lookahead-submit-v1: current graph has been submitted.
        // Its allocation interval overlaps next weight destinations by
        // construction, so they cannot alias. The Vulkan callback also
        // checks real buffer sharing and submits immediately.
        if (roots_next) {
            auto & next = sched->splits[split_id+1];
            auto issue = roots_lookahead_proc(split_backend);
            if (issue) for (int j = 0; j < next.n_inputs; ++j) {
                auto * src = next.inputs[j];
                if (!roots_lookahead_weight(src)) continue;
                auto * dst = tensor_copy(src, next.backend_id, sched->cur_copy);
                // Additional actual-range guard for current graph nodes
                // and their sources; allocator owns longer-lived ranges.
                auto overlaps = [&](const ggml_tensor * other) {
                    if (!other || !other->buffer || other->buffer != dst->buffer) return false;
                    const uintptr_t a = reinterpret_cast<uintptr_t>(dst->data);
                    const uintptr_t b = reinterpret_cast<uintptr_t>(other->data);
                    const size_t an = ggml_nbytes(dst), bn = ggml_nbytes(other);
                    return a <= b ? b-a < an : a-b < bn;
                };
                bool alias = !dst->buffer || !dst->data;
                for (int k = 0; !alias && k < split->graph.n_nodes; ++k) {
                    const auto * node = split->graph.nodes[k];
                    alias = overlaps(node);
                    for (int q = 0; !alias && q < GGML_MAX_SRC; ++q) alias = overlaps(node->src[q]);
                }
                if (!alias && issue(split_backend, ggml_backend_sched_get_tensor_backend(sched, src), src, dst)) {
                    roots_ready.push_back(src);
                    roots_issued++;
                    roots_bytes += ggml_nbytes(src);
                    const char * trace = getenv("WDS_NVME_INFERENCE_TRACE");
                    if (trace && !strcmp(trace, "1"))
                        fprintf(stderr, "roots inference weight copy: bytes=%zu async=1 tensor=%s dst=%s\n",
                                ggml_nbytes(src), src->name, ggml_backend_name(split_backend));
                }
            }
        }
        prev_backend_id = split_backend_id;
    }
    if (roots_issued) {
        fprintf(stderr, "roots inference lookahead: copies=%zu bytes=%zu\n", roots_issued, roots_bytes);
        fflush(stderr);
    }

    return GGML_STATUS_SUCCESS;
'@
Edit-Exact 'ggml/src/ggml-vulkan/ggml-vulkan-types.h' 'roots-lookahead-concurrent-field-v1' @'
    ~vk_buffer_struct() {
'@ @'
    // roots-lookahead-concurrent-field-v1
    bool roots_lookahead_concurrent = false;
    ~vk_buffer_struct() {
'@
Edit-Exact 'ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp' 'roots-lookahead-sharing-v1' @'
    vk::ExternalMemoryBufferCreateInfo external_memory_bci;
'@ @'
    // roots-lookahead-sharing-v1: actual transfer and compute family
    // ownership must be compatible for concurrent graph-copy buffers.
    uint32_t roots_families[2]{};
    const char * roots_window = getenv("WDS_NVME_LOOKAHEAD_MIB");
    if (roots_window && strtoul(roots_window, nullptr, 10) > 0 &&
        device->compute_queue && device->transfer_queue) {
        roots_families[0] = device->compute_queue->queue_family_index;
        roots_families[1] = device->transfer_queue->queue_family_index;
        if (roots_families[0] != roots_families[1]) {
            buffer_create_info.sharingMode = vk::SharingMode::eConcurrent;
            buffer_create_info.queueFamilyIndexCount = 2;
            buffer_create_info.pQueueFamilyIndices = roots_families;
            buf->roots_lookahead_concurrent = true;
        }
    }
    vk::ExternalMemoryBufferCreateInfo external_memory_bci;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-cpu-ffn-route-v1' @'
                        const bool wanted = supported && ggml_backend_offload_op(sched->backends[b], tensor);
'@ @'
                        // roots-cpu-ffn-route-v1: keep selected pinned FFN
                        // matrices on CPU; other host weights can still offload.
                        bool cpu_ffn = false;
                        const char * layers = getenv("WDS_NVME_CPU_FFN_LAYERS");
                        if (layers && *layers && tensor->op == GGML_OP_MUL_MAT &&
                            !strcmp(ggml_backend_buffer_name(src->buffer), "Vulkan_Host") &&
                            !strncmp(src->name, "blk.", 4)) {
                            char * end = nullptr;
                            const long layer = strtol(src->name+4, &end, 10);
                            if (end && (!strcmp(end, ".ffn_gate.weight") || !strcmp(end, ".ffn_up.weight") ||
                                        !strcmp(end, ".ffn_down.weight"))) {
                                for (const char * p = layers; *p;) {
                                    char * next = nullptr; long id = strtol(p, &next, 10);
                                    if (next == p || (*next && *next != ',')) break;
                                    if (id == layer) { cpu_ffn = true; break; }
                                    p = *next ? next+1 : next;
                                }
                            }
                        }
                        const bool wanted = supported && !cpu_ffn && ggml_backend_offload_op(sched->backends[b], tensor);
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-cross-cpu-plan-v1' @'
            target.backend_id != sched->splits[i-1].backend_id ||
            !roots_lookahead_proc(sched->backends[target.backend_id])) continue;
'@ @'
            !roots_lookahead_proc(sched->backends[target.backend_id])) continue;
        // roots-cross-cpu-plan-v1: CPU graph execution can overlap independent
        // immutable weights for the next Vulkan split. Opt-in, single copy.
        const int prev = sched->splits[i-1].backend_id;
        const char * cross = getenv("WDS_NVME_LOOKAHEAD_CPU");
        if (target.backend_id != prev &&
            !(cross && !strcmp(cross, "1") && prev == sched->n_backends-1)) continue;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-cross-cpu-counter-v1' @'
    size_t roots_issued = 0, roots_bytes = 0;
'@ @'
    size_t roots_issued = 0, roots_bytes = 0, roots_cpu_issued = 0; // roots-cross-cpu-counter-v1
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-cross-cpu-lookahead-v1' @'
        roots_ready.clear();

        if (!sched->callback_eval) {
'@ @'
        roots_ready.clear();

        const bool roots_cpu_producer = split_backend_id == sched->n_backends-1;
        auto roots_issue_next = [&]() {
            // roots-cross-cpu-lookahead-v1: selected next split's immutable weights.
            // Its allocation interval overlaps next weight destinations by
            // construction, so they cannot alias. The Vulkan callback also
            // checks real buffer sharing and submits immediately.
            if (roots_next) {
                auto & next = sched->splits[split_id+1];
                auto * target_backend = sched->backends[next.backend_id];
                auto issue = roots_lookahead_proc(target_backend);
                if (issue) for (int j = 0; j < next.n_inputs; ++j) {
                    auto * src = next.inputs[j];
                    if (!roots_lookahead_weight(src)) continue;
                    auto * dst = tensor_copy(src, next.backend_id, sched->cur_copy);
                    // Additional actual-range guard for current graph nodes
                    // and their sources; allocator owns longer-lived ranges.
                    auto overlaps = [&](const ggml_tensor * other) {
                        if (!other || !other->buffer || other->buffer != dst->buffer) return false;
                        const uintptr_t a = reinterpret_cast<uintptr_t>(dst->data);
                        const uintptr_t b = reinterpret_cast<uintptr_t>(other->data);
                        const size_t an = ggml_nbytes(dst), bn = ggml_nbytes(other);
                        return a <= b ? b-a < an : a-b < bn;
                    };
                    bool alias = !dst->buffer || !dst->data;
                    for (int k = 0; !alias && k < split->graph.n_nodes; ++k) {
                        const auto * node = split->graph.nodes[k];
                        alias = overlaps(node);
                        for (int q = 0; !alias && q < GGML_MAX_SRC; ++q) alias = overlaps(node->src[q]);
                    }
                    if (!alias && issue(target_backend, ggml_backend_sched_get_tensor_backend(sched, src), src, dst)) {
                        roots_ready.push_back(src);
                        roots_issued++;
                        if (roots_cpu_producer) roots_cpu_issued++;
                        roots_bytes += ggml_nbytes(src);
                        const char * trace = getenv("WDS_NVME_INFERENCE_TRACE");
                        if (trace && !strcmp(trace, "1"))
                            fprintf(stderr, "roots inference weight copy: bytes=%zu async=1 tensor=%s dst=%s\n",
                                    ggml_nbytes(src), src->name, ggml_backend_name(target_backend));
                    }
                }
            }
        };
        // For a CPU producer the transfer must be queued BEFORE synchronous
        // CPU compute. For Vulkan producers it follows graph submission.
        if (roots_cpu_producer) roots_issue_next();
        if (!sched->callback_eval) {
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-cross-cpu-submit-v1' @'
        // roots-lookahead-submit-v1: current graph has been submitted.
        // Its allocation interval overlaps next weight destinations by
        // construction, so they cannot alias. The Vulkan callback also
        // checks real buffer sharing and submits immediately.
        if (roots_next) {
            auto & next = sched->splits[split_id+1];
            auto issue = roots_lookahead_proc(split_backend);
            if (issue) for (int j = 0; j < next.n_inputs; ++j) {
                auto * src = next.inputs[j];
                if (!roots_lookahead_weight(src)) continue;
                auto * dst = tensor_copy(src, next.backend_id, sched->cur_copy);
                // Additional actual-range guard for current graph nodes
                // and their sources; allocator owns longer-lived ranges.
                auto overlaps = [&](const ggml_tensor * other) {
                    if (!other || !other->buffer || other->buffer != dst->buffer) return false;
                    const uintptr_t a = reinterpret_cast<uintptr_t>(dst->data);
                    const uintptr_t b = reinterpret_cast<uintptr_t>(other->data);
                    const size_t an = ggml_nbytes(dst), bn = ggml_nbytes(other);
                    return a <= b ? b-a < an : a-b < bn;
                };
                bool alias = !dst->buffer || !dst->data;
                for (int k = 0; !alias && k < split->graph.n_nodes; ++k) {
                    const auto * node = split->graph.nodes[k];
                    alias = overlaps(node);
                    for (int q = 0; !alias && q < GGML_MAX_SRC; ++q) alias = overlaps(node->src[q]);
                }
                if (!alias && issue(split_backend, ggml_backend_sched_get_tensor_backend(sched, src), src, dst)) {
                    roots_ready.push_back(src);
                    roots_issued++;
                    roots_bytes += ggml_nbytes(src);
                    const char * trace = getenv("WDS_NVME_INFERENCE_TRACE");
                    if (trace && !strcmp(trace, "1"))
                        fprintf(stderr, "roots inference weight copy: bytes=%zu async=1 tensor=%s dst=%s\n",
                                ggml_nbytes(src), src->name, ggml_backend_name(split_backend));
                }
            }
        }
'@ @'
        // roots-cross-cpu-submit-v1 (retains roots-lookahead-submit-v1)
        if (!roots_cpu_producer) roots_issue_next();
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-cross-cpu-failure-v1' @'
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
'@ @'
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ec != GGML_STATUS_SUCCESS) {
                // roots-cross-cpu-failure-v1: retire accepted early writes.
                if (!roots_ready.empty()) ggml_backend_sched_synchronize(sched);
                return ec;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-cross-cpu-report-v1' @'
        fprintf(stderr, "roots inference lookahead: copies=%zu bytes=%zu\n", roots_issued, roots_bytes);
'@ @'
        fprintf(stderr, "roots inference lookahead: copies=%zu bytes=%zu\n", roots_issued, roots_bytes);
        // roots-cross-cpu-report-v1
        fprintf(stderr, "roots inference cpu overlap submissions: copies=%zu\n", roots_cpu_issued);
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-group-v1' @'
        const bool roots_cpu_producer = split_backend_id == sched->n_backends-1;
        auto roots_issue_next = [&]() {
            // roots-cross-cpu-lookahead-v1: selected next split's immutable weights.
            // Its allocation interval overlaps next weight destinations by
            // construction, so they cannot alias. The Vulkan callback also
            // checks real buffer sharing and submits immediately.
            if (roots_next) {
                auto & next = sched->splits[split_id+1];
                auto * target_backend = sched->backends[next.backend_id];
                auto issue = roots_lookahead_proc(target_backend);
                if (issue) for (int j = 0; j < next.n_inputs; ++j) {
                    auto * src = next.inputs[j];
                    if (!roots_lookahead_weight(src)) continue;
                    auto * dst = tensor_copy(src, next.backend_id, sched->cur_copy);
                    // Additional actual-range guard for current graph nodes
                    // and their sources; allocator owns longer-lived ranges.
                    auto overlaps = [&](const ggml_tensor * other) {
                        if (!other || !other->buffer || other->buffer != dst->buffer) return false;
                        const uintptr_t a = reinterpret_cast<uintptr_t>(dst->data);
                        const uintptr_t b = reinterpret_cast<uintptr_t>(other->data);
                        const size_t an = ggml_nbytes(dst), bn = ggml_nbytes(other);
                        return a <= b ? b-a < an : a-b < bn;
                    };
                    bool alias = !dst->buffer || !dst->data;
                    for (int k = 0; !alias && k < split->graph.n_nodes; ++k) {
                        const auto * node = split->graph.nodes[k];
                        alias = overlaps(node);
                        for (int q = 0; !alias && q < GGML_MAX_SRC; ++q) alias = overlaps(node->src[q]);
                    }
                    if (!alias && issue(target_backend, ggml_backend_sched_get_tensor_backend(sched, src), src, dst)) {
                        roots_ready.push_back(src);
                        roots_issued++;
                        if (roots_cpu_producer) roots_cpu_issued++;
                        roots_bytes += ggml_nbytes(src);
                        const char * trace = getenv("WDS_NVME_INFERENCE_TRACE");
                        if (trace && !strcmp(trace, "1"))
                            fprintf(stderr, "roots inference weight copy: bytes=%zu async=1 tensor=%s dst=%s\n",
                                    ggml_nbytes(src), src->name, ggml_backend_name(target_backend));
                    }
                }
            }
        };
'@ @'
        const bool roots_cpu_producer = split_backend_id == sched->n_backends-1;
        auto roots_issue_next = [&]() {
            // roots-cross-cpu-lookahead-v1: selected next split's immutable weights.
            // Its allocation interval overlaps next weight destinations by
            // construction, so they cannot alias. The Vulkan callback also
            // checks real buffer sharing and submits immediately.
            if (roots_next) {
                auto & next = sched->splits[split_id+1];
                auto * target_backend = sched->backends[next.backend_id];
                auto issue = roots_lookahead_proc(target_backend);
                // roots-lookahead-group-v1
                std::vector<ggml_backend_t> sources;
                std::vector<const ggml_tensor *> srcs;
                std::vector<ggml_tensor *> dsts;
                if (issue) for (int j = 0; j < next.n_inputs; ++j) {
                    auto * src = next.inputs[j];
                    if (!roots_lookahead_weight(src)) continue;
                    auto * dst = tensor_copy(src, next.backend_id, sched->cur_copy);
                    // Additional actual-range guard for current graph nodes
                    // and their sources; allocator owns longer-lived ranges.
                    auto overlaps = [&](const ggml_tensor * other) {
                        if (!other || !other->buffer || other->buffer != dst->buffer) return false;
                        const uintptr_t a = reinterpret_cast<uintptr_t>(dst->data);
                        const uintptr_t b = reinterpret_cast<uintptr_t>(other->data);
                        const size_t an = ggml_nbytes(dst), bn = ggml_nbytes(other);
                        return a <= b ? b-a < an : a-b < bn;
                    };
                    bool alias = !dst->buffer || !dst->data;
                    for (int k = 0; !alias && k < split->graph.n_nodes; ++k) {
                        const auto * node = split->graph.nodes[k];
                        alias = overlaps(node);
                        for (int q = 0; !alias && q < GGML_MAX_SRC; ++q) alias = overlaps(node->src[q]);
                    }
                    for (auto * prior : dsts) if (overlaps(prior)) { alias=true; break; }
                    if (!alias) {
                        sources.push_back(ggml_backend_sched_get_tensor_backend(sched,src));
                        srcs.push_back(src);dsts.push_back(dst);
                    }
                }
                using roots_group_fn = size_t (*)(ggml_backend_t, ggml_backend_t *, const ggml_tensor * const *,
                                                   ggml_tensor * const *,size_t);
                roots_group_fn group=nullptr;
                const char * grouped=getenv("WDS_NVME_LOOKAHEAD_GROUP");
                if (grouped && !strcmp(grouped,"1") && srcs.size()>1) {
                    auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(target_backend));
                    if (reg) group=reinterpret_cast<roots_group_fn>(
                        ggml_backend_reg_get_proc_address(reg,"wds_vk_inference_prefetch_group_v1"));
                }
                size_t accepted=group?group(target_backend,sources.data(),srcs.data(),dsts.data(),srcs.size()):0;
                GGML_ASSERT(accepted<=srcs.size());
                if (accepted>1) fprintf(stderr,"roots inference grouped submission: copies=%zu\n",accepted);
                for (size_t j=0;j<srcs.size();++j) {
                    const auto * src=srcs[j];
                    if (j>=accepted && !issue(target_backend,sources[j],src,dsts[j])) continue;
                    roots_ready.push_back(const_cast<ggml_tensor *>(src));
                    roots_issued++;
                    if (roots_cpu_producer) roots_cpu_issued++;
                    roots_bytes+=ggml_nbytes(src);
                    const char * trace=getenv("WDS_NVME_INFERENCE_TRACE");
                    if (trace && !strcmp(trace,"1"))
                        fprintf(stderr,"roots inference weight copy: bytes=%zu async=1 tensor=%s dst=%s\n",
                                ggml_nbytes(src),src->name,ggml_backend_name(target_backend));
                }
            }
        };
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-horizon-field-v1' @'
    bool roots_prefetch; // roots-lookahead-split-v1
'@ @'
    bool roots_prefetch; // roots-lookahead-split-v1
    int roots_prefetch_from; // roots-lookahead-horizon-field-v1
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-horizon-plan-v1' @'
    // roots-lookahead-plan-v1: each selected group is at most one split
    // ahead. A bounded additional live interval, not an all-weight cache.
    const size_t roots_budget = roots_lookahead_budget();
    for (int i = 0; i < sched->n_splits; ++i) {
        auto & target = sched->splits[i];
        target.roots_prefetch = false;
        if (!roots_budget || i == 0 || sched->n_copies != 1 || sched->callback_eval ||
            !roots_lookahead_proc(sched->backends[target.backend_id])) continue;
        // roots-cross-cpu-plan-v1: CPU graph execution can overlap independent
        // immutable weights for the next Vulkan split. Opt-in, single copy.
        const int prev = sched->splits[i-1].backend_id;
        const char * cross = getenv("WDS_NVME_LOOKAHEAD_CPU");
        if (target.backend_id != prev &&
            !(cross && !strcmp(cross, "1") && prev == sched->n_backends-1)) continue;
        size_t total = 0;
        bool has = false, valid = true;
        for (int j = 0; j < target.n_inputs; ++j) {
            auto * src = target.inputs[j];
            if (!src->buffer || !ggml_backend_buffer_is_host(src->buffer) ||
                ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) continue;
            if (!roots_lookahead_weight(src)) { valid = false; break; }
            auto * dst = tensor_copy(src, target.backend_id, sched->cur_copy);
            auto * buft = sched->bufts[target.backend_id];
            const size_t n = ggml_backend_buft_get_alloc_size(buft, dst);
            const size_t align = ggml_backend_buft_get_alignment(buft);
            if (!n || !align || n > roots_budget-total ||
                align-1 > roots_budget-total-n) { valid = false; break; }
            total += (n+align-1)/align*align;
            has = true;
        }
        target.roots_prefetch = valid && has;
    }
'@ @'
    // roots-lookahead-plan-v1: each selected group is at most one split
    // ahead. A bounded additional live interval, not an all-weight cache.
    const size_t roots_budget = roots_lookahead_budget();
    // roots-lookahead-horizon-plan-v1: bound simultaneous early live
    // intervals, rather than multiplying the per-split budget.
    const char * horizon_value=getenv("WDS_NVME_LOOKAHEAD_SPLITS");
    char * horizon_end=nullptr;
    const long requested=horizon_value?strtol(horizon_value,&horizon_end,10):1;
    const int horizon=horizon_end&&!*horizon_end&&requested>=1&&requested<=4?int(requested):1;
    std::vector<size_t> roots_live(sched->n_splits,0);
    for (int i = 0; i < sched->n_splits; ++i) {
        auto & target = sched->splits[i];
        target.roots_prefetch = false;
        target.roots_prefetch_from = -1;
        if (!roots_budget || i == 0 || sched->n_copies != 1 || sched->callback_eval ||
            !roots_lookahead_proc(sched->backends[target.backend_id])) continue;
        // roots-cross-cpu-plan-v1: CPU graph execution can overlap independent
        // immutable weights for the next Vulkan split. Opt-in, single copy.
        const int prev = sched->splits[i-1].backend_id;
        const char * cross = getenv("WDS_NVME_LOOKAHEAD_CPU");
        if (target.backend_id != prev &&
            !(cross && !strcmp(cross, "1") && prev == sched->n_backends-1)) continue;
        size_t total = 0;
        bool has = false, valid = true;
        for (int j = 0; j < target.n_inputs; ++j) {
            auto * src = target.inputs[j];
            if (!src->buffer || !ggml_backend_buffer_is_host(src->buffer) ||
                ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) continue;
            if (!roots_lookahead_weight(src)) { valid = false; break; }
            auto * dst = tensor_copy(src, target.backend_id, sched->cur_copy);
            auto * buft = sched->bufts[target.backend_id];
            const size_t n = ggml_backend_buft_get_alloc_size(buft, dst);
            const size_t align = ggml_backend_buft_get_alignment(buft);
            if (!n || !align || n > roots_budget-total ||
                align-1 > roots_budget-total-n) { valid = false; break; }
            total += (n+align-1)/align*align;
            has = true;
        }
        if (!valid || !has) continue;
        // A copy shared by two splits may already have an allocation
        // dependency elsewhere. Keep its original one-split policy.
        bool unique=true;
        if (horizon>1) for (int j=0;unique && j<target.n_inputs;++j) {
            auto * src=target.inputs[j];
            if (!roots_lookahead_weight(src)) continue;
            for (int k=0;unique && k<sched->n_splits;++k) {
                if (k==i || sched->splits[k].backend_id!=target.backend_id) continue;
                for (int z=0;z<sched->splits[k].n_inputs;++z)
                    if (sched->splits[k].inputs[z]==src) { unique=false; break; }
            }
        }
        for (int producer=std::max(0,i-(unique?horizon:1));producer<i;++producer) {
            const int pb=sched->splits[producer].backend_id;
            if (pb!=target.backend_id && !(cross && !strcmp(cross,"1") && pb==sched->n_backends-1)) continue;
            bool fits=true;
            for (int k=producer;k<i;++k) {
                // Do not prefetch across an intervening backend boundary.
                if ((k!=producer && sched->splits[k].backend_id!=target.backend_id) ||
                    total>roots_budget-roots_live[k]) { fits=false; break; }
            }
            if (!fits) continue;
            for (int k=producer;k<i;++k) roots_live[k]+=total;
            target.roots_prefetch=true;target.roots_prefetch_from=producer;
            break;
        }
    }
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-horizon-alloc-v1' @'
        // roots-lookahead-early-allocation-v1: reserve upcoming copy
        // destinations BEFORE this split's allocator live interval.
        if (i+1 < sched->n_splits && sched->splits[i+1].roots_prefetch) {
            auto & next = sched->splits[i+1];
            for (int j = 0; j < next.n_inputs; ++j) {
                auto * src = next.inputs[j];
                if (!roots_lookahead_weight(src)) continue;
                assert(graph_copy->size > graph_copy->n_nodes);
                sched->node_backend_ids[graph_copy->n_nodes] = next.backend_id;
                graph_copy->nodes[graph_copy->n_nodes++] = tensor_copy(src, next.backend_id, sched->cur_copy);
            }
        }
'@ @'
        // roots-lookahead-early-allocation-v1: reserve upcoming copy
        // destinations BEFORE this split's allocator live interval.
        // roots-lookahead-horizon-alloc-v1
        for (int target_id=i+1;target_id<sched->n_splits && target_id<=i+4;++target_id) {
            auto & next=sched->splits[target_id];
            if (!next.roots_prefetch || next.roots_prefetch_from!=i) continue;
            for (int j = 0; j < next.n_inputs; ++j) {
                auto * src = next.inputs[j];
                if (!roots_lookahead_weight(src)) continue;
                assert(graph_copy->size > graph_copy->n_nodes);
                sched->node_backend_ids[graph_copy->n_nodes] = next.backend_id;
                graph_copy->nodes[graph_copy->n_nodes++] = tensor_copy(src, next.backend_id, sched->cur_copy);
            }
        }
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-horizon-ready-v1' @'
    std::vector<ggml_tensor *> roots_ready;
    size_t roots_issued = 0, roots_bytes = 0, roots_cpu_issued = 0; // roots-cross-cpu-counter-v1
'@ @'
    // roots-lookahead-horizon-ready-v1: ready state is per consumer split.
    std::vector<std::vector<ggml_tensor *>> roots_ready_by_split(sched->n_splits);
    std::vector<std::vector<int>> roots_targets(sched->n_splits);
    for (int k=0;k<sched->n_splits;++k) {
        const auto & target=sched->splits[k];
        if (target.roots_prefetch && target.roots_prefetch_from>=0 && target.roots_prefetch_from<k)
            roots_targets[target.roots_prefetch_from].push_back(k);
    }
    size_t roots_issued = 0, roots_bytes = 0, roots_cpu_issued = 0; // roots-cross-cpu-counter-v1
    int roots_max_distance=0;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-horizon-retire-v1' @'
        const bool roots_next = !sched->callback_eval && split_id+1 < sched->n_splits &&
            sched->splits[split_id+1].roots_prefetch;
        if (roots_next || !roots_ready.empty()) ggml_backend_sched_synchronize(sched);
'@ @'
        // roots-lookahead-horizon-retire-v1: keep conservative retirement
        // fences; no outstanding writes may cross an unsafe lifetime.
        auto & roots_ready=roots_ready_by_split[split_id];
        const bool roots_next=!sched->callback_eval && !roots_targets[split_id].empty();
        if (roots_next || !roots_ready.empty()) ggml_backend_sched_synchronize(sched);
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-horizon-execute-v1' @'
        const bool roots_cpu_producer = split_backend_id == sched->n_backends-1;
        auto roots_issue_next = [&]() {
            // roots-cross-cpu-lookahead-v1: selected next split's immutable weights.
            // Its allocation interval overlaps next weight destinations by
            // construction, so they cannot alias. The Vulkan callback also
            // checks real buffer sharing and submits immediately.
            if (roots_next) {
                auto & next = sched->splits[split_id+1];
                auto * target_backend = sched->backends[next.backend_id];
                auto issue = roots_lookahead_proc(target_backend);
                // roots-lookahead-group-v1
                std::vector<ggml_backend_t> sources;
                std::vector<const ggml_tensor *> srcs;
                std::vector<ggml_tensor *> dsts;
                if (issue) for (int j = 0; j < next.n_inputs; ++j) {
                    auto * src = next.inputs[j];
                    if (!roots_lookahead_weight(src)) continue;
                    auto * dst = tensor_copy(src, next.backend_id, sched->cur_copy);
                    // Additional actual-range guard for current graph nodes
                    // and their sources; allocator owns longer-lived ranges.
                    auto overlaps = [&](const ggml_tensor * other) {
                        if (!other || !other->buffer || other->buffer != dst->buffer) return false;
                        const uintptr_t a = reinterpret_cast<uintptr_t>(dst->data);
                        const uintptr_t b = reinterpret_cast<uintptr_t>(other->data);
                        const size_t an = ggml_nbytes(dst), bn = ggml_nbytes(other);
                        return a <= b ? b-a < an : a-b < bn;
                    };
                    bool alias = !dst->buffer || !dst->data;
                    for (int k = 0; !alias && k < split->graph.n_nodes; ++k) {
                        const auto * node = split->graph.nodes[k];
                        alias = overlaps(node);
                        for (int q = 0; !alias && q < GGML_MAX_SRC; ++q) alias = overlaps(node->src[q]);
                    }
                    for (auto * prior : dsts) if (overlaps(prior)) { alias=true; break; }
                    if (!alias) {
                        sources.push_back(ggml_backend_sched_get_tensor_backend(sched,src));
                        srcs.push_back(src);dsts.push_back(dst);
                    }
                }
                using roots_group_fn = size_t (*)(ggml_backend_t, ggml_backend_t *, const ggml_tensor * const *,
                                                   ggml_tensor * const *,size_t);
                roots_group_fn group=nullptr;
                const char * grouped=getenv("WDS_NVME_LOOKAHEAD_GROUP");
                if (grouped && !strcmp(grouped,"1") && srcs.size()>1) {
                    auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(target_backend));
                    if (reg) group=reinterpret_cast<roots_group_fn>(
                        ggml_backend_reg_get_proc_address(reg,"wds_vk_inference_prefetch_group_v1"));
                }
                size_t accepted=group?group(target_backend,sources.data(),srcs.data(),dsts.data(),srcs.size()):0;
                GGML_ASSERT(accepted<=srcs.size());
                if (accepted>1) fprintf(stderr,"roots inference grouped submission: copies=%zu\n",accepted);
                for (size_t j=0;j<srcs.size();++j) {
                    const auto * src=srcs[j];
                    if (j>=accepted && !issue(target_backend,sources[j],src,dsts[j])) continue;
                    roots_ready.push_back(const_cast<ggml_tensor *>(src));
                    roots_issued++;
                    if (roots_cpu_producer) roots_cpu_issued++;
                    roots_bytes+=ggml_nbytes(src);
                    const char * trace=getenv("WDS_NVME_INFERENCE_TRACE");
                    if (trace && !strcmp(trace,"1"))
                        fprintf(stderr,"roots inference weight copy: bytes=%zu async=1 tensor=%s dst=%s\n",
                                ggml_nbytes(src),src->name,ggml_backend_name(target_backend));
                }
            }
        };
'@ @'
        const bool roots_cpu_producer = split_backend_id == sched->n_backends-1;
        auto roots_issue_next = [&]() {
            // roots-cross-cpu-lookahead-v1: selected next split's immutable weights.
            // Its allocation interval overlaps next weight destinations by
            // construction, so they cannot alias. The Vulkan callback also
            // checks real buffer sharing and submits immediately.
            // roots-lookahead-horizon-execute-v1
            if (roots_next) for (int target_id:roots_targets[split_id]) {
                auto & next = sched->splits[target_id];
                auto * target_backend = sched->backends[next.backend_id];
                auto issue = roots_lookahead_proc(target_backend);
                // roots-lookahead-group-v1
                std::vector<ggml_backend_t> sources;
                std::vector<const ggml_tensor *> srcs;
                std::vector<ggml_tensor *> dsts;
                if (issue) for (int j = 0; j < next.n_inputs; ++j) {
                    auto * src = next.inputs[j];
                    if (!roots_lookahead_weight(src)) continue;
                    auto * dst = tensor_copy(src, next.backend_id, sched->cur_copy);
                    // Additional actual-range guard for current graph nodes
                    // and their sources; allocator owns longer-lived ranges.
                    auto overlaps = [&](const ggml_tensor * other) {
                        if (!other || !other->buffer || other->buffer != dst->buffer) return false;
                        const uintptr_t a = reinterpret_cast<uintptr_t>(dst->data);
                        const uintptr_t b = reinterpret_cast<uintptr_t>(other->data);
                        const size_t an = ggml_nbytes(dst), bn = ggml_nbytes(other);
                        return a <= b ? b-a < an : a-b < bn;
                    };
                    bool alias = !dst->buffer || !dst->data;
                    // Check every earlier live graph range, not only the
                    // immediate producer, before publishing a distant copy.
                    for (int g=split_id;!alias && g<target_id;++g) {
                        const auto & graph=sched->splits[g].graph;
                        for (int k=0;!alias && k<graph.n_nodes;++k) {
                            const auto * node=graph.nodes[k];
                            alias=overlaps(node);
                            for (int q=0;!alias && q<GGML_MAX_SRC;++q) alias=overlaps(node->src[q]);
                        }
                        for (int q=0;!alias && q<sched->splits[g].n_inputs;++q) {
                            auto & earlier=sched->splits[g];
                            alias=overlaps(tensor_copy(earlier.inputs[q],earlier.backend_id,sched->cur_copy));
                        }
                    }
                    // Also guard outstanding future weights admitted by
                    // earlier producers; no cross-target writes may alias.
                    for (int g=split_id+1;!alias && g<sched->n_splits;++g)
                        for (auto * ready:roots_ready_by_split[g]) {
                            if (overlaps(tensor_copy(ready,sched->splits[g].backend_id,sched->cur_copy))) { alias=true; break; }
                        }
                    for (auto * prior : dsts) if (overlaps(prior)) { alias=true; break; }
                    if (!alias) {
                        sources.push_back(ggml_backend_sched_get_tensor_backend(sched,src));
                        srcs.push_back(src);dsts.push_back(dst);
                    }
                }
                using roots_group_fn = size_t (*)(ggml_backend_t, ggml_backend_t *, const ggml_tensor * const *,
                                                   ggml_tensor * const *,size_t);
                roots_group_fn group=nullptr;
                const char * grouped=getenv("WDS_NVME_LOOKAHEAD_GROUP");
                if (grouped && !strcmp(grouped,"1") && srcs.size()>1) {
                    auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(target_backend));
                    if (reg) group=reinterpret_cast<roots_group_fn>(
                        ggml_backend_reg_get_proc_address(reg,"wds_vk_inference_prefetch_group_v1"));
                }
                size_t accepted=group?group(target_backend,sources.data(),srcs.data(),dsts.data(),srcs.size()):0;
                GGML_ASSERT(accepted<=srcs.size());
                if (accepted>1) fprintf(stderr,"roots inference grouped submission: copies=%zu\n",accepted);
                for (size_t j=0;j<srcs.size();++j) {
                    const auto * src=srcs[j];
                    if (j>=accepted && !issue(target_backend,sources[j],src,dsts[j])) continue;
                    roots_ready_by_split[target_id].push_back(const_cast<ggml_tensor *>(src));
                    roots_max_distance=std::max(roots_max_distance,target_id-split_id);
                    roots_issued++;
                    if (roots_cpu_producer) roots_cpu_issued++;
                    roots_bytes+=ggml_nbytes(src);
                    const char * trace=getenv("WDS_NVME_INFERENCE_TRACE");
                    if (trace && !strcmp(trace,"1"))
                        fprintf(stderr,"roots inference weight copy: bytes=%zu async=1 tensor=%s dst=%s\n",
                                ggml_nbytes(src),src->name,ggml_backend_name(target_backend));
                }
            }
        };
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-horizon-error-v1' @'
                if (!roots_ready.empty()) ggml_backend_sched_synchronize(sched);
                return ec;
'@ @'
                // roots-lookahead-horizon-error-v1: retire any future consumer's writes.
                if (roots_issued) ggml_backend_sched_synchronize(sched);
                return ec;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-lookahead-horizon-report-v1' @'
        fprintf(stderr, "roots inference cpu overlap submissions: copies=%zu\n", roots_cpu_issued);
'@ @'
        fprintf(stderr, "roots inference cpu overlap submissions: copies=%zu\n", roots_cpu_issued);
        // roots-lookahead-horizon-report-v1
        fprintf(stderr, "roots inference lookahead horizon: max_splits=%d\n", roots_max_distance);
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-execution-pool-field-v1' @'
    ggml_gallocr_t galloc;

    // hash map
'@ @'
    ggml_gallocr_t galloc;
    struct roots_execution_pool * roots_slots; // roots-execution-pool-field-v1

    // hash map
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-execution-pool-v1' @'
static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
'@ @'
// roots-execution-pool-v1: scheduler-owned buffers, not graph scratch.
// A slot's contents are never assumed valid across executions. Its backing
// allocation and retirement event survive graph rebuilds.
struct roots_execution_slot {
    ggml_backend_buffer_t buffer;
    ggml_backend_event_t retired;
    int backend_id;
    size_t capacity;
    int last_consumer;
    bool busy;
};
struct roots_execution_pool {
    std::vector<roots_execution_slot> slots;
    size_t bytes=0, budget=0;
    size_t waits=0;
};
static size_t roots_execution_budget() {
    const char * value=getenv("WDS_NVME_EXECUTION_SLOTS_MIB");
    char * end=nullptr;
    const long n=value?strtol(value,&end,10):0;
    return end && !*end && n>0 && n<=1024 ? size_t(n)*1024*1024 : 0;
}
static bool roots_independent_dma() {
    const char * v=getenv("WDS_NVME_INDEPENDENT_DMA");
    return v && !strcmp(v,"1");
}
static roots_execution_slot * roots_find_slot(ggml_backend_sched_t sched,const ggml_tensor * t) {
    if (!sched->roots_slots || !t || !t->buffer) return nullptr;
    for (auto & slot:sched->roots_slots->slots) if (slot.buffer==t->buffer) return &slot;
    return nullptr;
}
static void roots_wait_slot(ggml_backend_sched_t sched,const ggml_tensor * t) {
    auto * slot=roots_find_slot(sched,t);
    if (slot && slot->busy) {
        ggml_backend_event_synchronize(slot->retired);
        slot->busy=false;
        sched->roots_slots->waits++;
    }
}
static void roots_slots_replan(ggml_backend_sched_t sched) {
    if (!sched->roots_slots) return;
    // A new graph may have different tensor views and lifetimes. Retire all
    // old work before rebinding metadata to the existing backing buffers.
    ggml_backend_sched_synchronize(sched);
    for (auto & slot:sched->roots_slots->slots) {
        slot.last_consumer=-1;
        slot.busy=false;
    }
}
static bool roots_slot_bind(ggml_backend_sched_t sched,ggml_tensor * dst,int backend_id,int producer,int consumer) {
    const size_t budget=roots_execution_budget();
    if (!budget || sched->n_copies!=1 || sched->callback_eval || sched->callback_copy ||
        !dst || dst->buffer || dst->data || dst->view_src || dst->view_offs ||
        !ggml_is_contiguous(dst)) return false;
    auto * backend=sched->backends[backend_id];
    auto * dev=ggml_backend_get_device(backend);
    auto * reg=ggml_backend_dev_backend_reg(dev);
    if (!reg || !roots_lookahead_proc(backend)) return false;
    using alloc_fn=ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t,size_t);
    using local_fn=bool (*)(ggml_backend_buffer_t,const ggml_tensor *,size_t *);
    auto allocate=reinterpret_cast<alloc_fn>(ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_allocate_v1"));
    auto local=reinterpret_cast<local_fn>(ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_local_info_v1"));
    if (!allocate || !local) return false;
    auto * buft=sched->bufts[backend_id];
    if (buft!=ggml_backend_get_default_buffer_type(backend)) return false;
    const size_t size=ggml_backend_buft_get_alloc_size(buft,dst),alignment=ggml_backend_buft_get_alignment(buft);
    if (!size || !alignment || size>budget || alignment-1>budget-size) return false;
    const size_t needed=(size+alignment-1)/alignment*alignment;
    if (!sched->roots_slots) {
        sched->roots_slots=new roots_execution_pool;
        sched->roots_slots->budget=budget;
    }
    auto & pool=*sched->roots_slots;
    if (pool.budget!=budget) return false; // fixed for this scheduler's lifetime
    roots_execution_slot * chosen=nullptr;
    for (auto & slot:pool.slots)
        if (slot.backend_id==backend_id && slot.last_consumer<producer && slot.capacity>=needed &&
            (!chosen || slot.capacity<chosen->capacity)) chosen=&slot;
    if (!chosen) {
        if (pool.slots.size()>=16 || needed>pool.budget-pool.bytes) return false;
        auto event=ggml_backend_event_new(dev);
        if (!event) return false;
        auto buffer=allocate(buft,needed);
        size_t capacity=0;
        if (!buffer || !local(buffer,nullptr,&capacity) || capacity<needed || capacity>pool.budget-pool.bytes) {
            if (buffer) ggml_backend_buffer_free(buffer);
            ggml_backend_event_free(event);
            return false;
        }
        pool.slots.push_back({buffer,event,backend_id,capacity,-1,false});
        pool.bytes+=capacity;
        chosen=&pool.slots.back();
        fprintf(stderr,"roots inference execution pool: slots=%zu bytes=%zu\n",pool.slots.size(),pool.bytes);
    }
    if (ggml_backend_tensor_alloc(chosen->buffer,dst,ggml_backend_buffer_get_base(chosen->buffer))!=GGML_STATUS_SUCCESS) {
        dst->buffer=nullptr;dst->data=nullptr;
        return false;
    }
    chosen->last_consumer=consumer;
    return true;
}
static void roots_slots_free(ggml_backend_sched_t sched) {
    if (!sched->roots_slots) return;
    ggml_backend_sched_synchronize(sched);
    for (auto & slot:sched->roots_slots->slots) {
        ggml_backend_event_free(slot.retired);
        ggml_backend_buffer_free(slot.buffer);
    }
    delete sched->roots_slots;
    sched->roots_slots=nullptr;
}

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-execution-replan-v1' @'
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
'@ @'
void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    roots_slots_replan(sched); // roots-execution-replan-v1
    // reset splits
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-execution-bind-v1' @'
    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // roots-lookahead-early-allocation-v1: reserve upcoming copy
'@ @'
    // roots-execution-bind-v1: admit unique dense FFN consumer intervals
    // in producer order. Inspect actual node uses, not only split inputs:
    // upstream may share an input copy between multiple graph splits.
    if (roots_execution_budget() && sched->n_copies==1 && !sched->callback_eval && !sched->callback_copy) {
        size_t bound=0;
        for (int producer=0;producer<sched->n_splits;++producer) {
            for (int consumer=producer+1;consumer<sched->n_splits && consumer<=producer+4;++consumer) {
                auto & target=sched->splits[consumer];
                if (!target.roots_prefetch || target.roots_prefetch_from!=producer) continue;
                for (int j=0;j<target.n_inputs;++j) {
                    auto * src=target.inputs[j];
                    if (!roots_lookahead_weight(src)) continue;
                    auto * dst=tensor_copy(src,target.backend_id,sched->cur_copy);
                    bool valid=true,used=false;
                    for (int g=0;valid && g<sched->n_splits;++g) {
                        const auto & gr=sched->splits[g].graph;
                        for (int k=0;valid && k<gr.n_nodes;++k) {
                            auto * node=gr.nodes[k];
                            for (int z=0;valid && z<GGML_MAX_SRC;++z) {
                                auto * input=node->src[z];
                                auto * root=input;
                                while (root && root->view_src) root=root->view_src;
                                if (root!=dst) continue;
                                // Direct dense weight only; no derived view,
                                // indirect use or shared consumer elsewhere.
                                if (g!=consumer || input!=dst || z!=0 || node->op!=GGML_OP_MUL_MAT) valid=false;
                                else used=true;
                            }
                        }
                    }
                    if (valid && used && roots_slot_bind(sched,dst,target.backend_id,producer,consumer)) bound++;
                }
            }
        }
        if (bound) fprintf(stderr,"roots inference execution bindings: copies=%zu\n",bound);
    }

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // roots-lookahead-early-allocation-v1: reserve upcoming copy
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-execution-free-v1' @'
void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    for (int b = 0; b < sched->n_backends; b++) {
'@ @'
void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    roots_slots_free(sched); // roots-execution-free-v1
    for (int b = 0; b < sched->n_backends; b++) {
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-execution-account-v1' @'
    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
'@ @'
    size_t size=ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
    // roots-execution-account-v1: include persistent allocations in memory reporting.
    if (sched->roots_slots) for (const auto & slot:sched->roots_slots->slots)
        if (slot.backend_id==backend_index) size+=slot.capacity;
    return size;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-execution-wait-counter-v1' @'
    int roots_max_distance=0;
'@ @'
    int roots_max_distance=0;
    // roots-execution-wait-counter-v1
    const size_t roots_wait_start=sched->roots_slots?sched->roots_slots->waits:0;
    size_t roots_slot_copies=0,roots_independent_splits=0,roots_cross_groups=0;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-execution-fences-v1' @'
        if (roots_next || !roots_ready.empty()) ggml_backend_sched_synchronize(sched);
'@ @'
        // roots-execution-fences-v1: graph-owned copies retain their broad
        // fences. Dedicated destinations need only their retirement events
        // and the Vulkan backend's transfer->compute timeline wait.
        bool slot_only=roots_independent_dma() && sched->roots_slots && !sched->callback_eval && !sched->callback_copy;
        for (auto * src:roots_ready) if (!roots_find_slot(sched,tensor_copy(src,split_backend_id,sched->cur_copy))) slot_only=false;
        for (int target_id:roots_targets[split_id]) {
            auto & next=sched->splits[target_id];
            for (int j=0;j<next.n_inputs;++j)
                if (roots_lookahead_weight(next.inputs[j]) &&
                    !roots_find_slot(sched,tensor_copy(next.inputs[j],next.backend_id,sched->cur_copy))) slot_only=false;
        }
        if (roots_next || !roots_ready.empty()) {
            if (!slot_only) ggml_backend_sched_synchronize(sched);
            else roots_independent_splits++;
        }
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-execution-demand-v1' @'
                if (std::find(roots_ready.begin(), roots_ready.end(), split->inputs[input_id]) == roots_ready.end())
                    ggml_backend_sched_copy_input(sched, split, split->inputs[input_id]);
'@ @'
                if (std::find(roots_ready.begin(), roots_ready.end(), split->inputs[input_id]) == roots_ready.end()) {
                    // roots-execution-demand-v1: ordinary fallback still
                    // waits for the last consumer before overwriting a slot.
                    roots_wait_slot(sched,tensor_copy(split->inputs[input_id],split_backend_id,sched->cur_copy));
                    ggml_backend_sched_copy_input(sched, split, split->inputs[input_id]);
                }
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-cross-split-batch-v1' @'
        const bool roots_cpu_producer = split_backend_id == sched->n_backends-1;
        auto roots_issue_next = [&]() {
            // roots-cross-cpu-lookahead-v1: selected next split's immutable weights.
            // Its allocation interval overlaps next weight destinations by
            // construction, so they cannot alias. The Vulkan callback also
            // checks real buffer sharing and submits immediately.
            // roots-lookahead-horizon-execute-v1
            if (roots_next) for (int target_id:roots_targets[split_id]) {
                auto & next = sched->splits[target_id];
                auto * target_backend = sched->backends[next.backend_id];
                auto issue = roots_lookahead_proc(target_backend);
                // roots-lookahead-group-v1
                std::vector<ggml_backend_t> sources;
                std::vector<const ggml_tensor *> srcs;
                std::vector<ggml_tensor *> dsts;
                if (issue) for (int j = 0; j < next.n_inputs; ++j) {
                    auto * src = next.inputs[j];
                    if (!roots_lookahead_weight(src)) continue;
                    auto * dst = tensor_copy(src, next.backend_id, sched->cur_copy);
                    // Additional actual-range guard for current graph nodes
                    // and their sources; allocator owns longer-lived ranges.
                    auto overlaps = [&](const ggml_tensor * other) {
                        if (!other || !other->buffer || other->buffer != dst->buffer) return false;
                        const uintptr_t a = reinterpret_cast<uintptr_t>(dst->data);
                        const uintptr_t b = reinterpret_cast<uintptr_t>(other->data);
                        const size_t an = ggml_nbytes(dst), bn = ggml_nbytes(other);
                        return a <= b ? b-a < an : a-b < bn;
                    };
                    bool alias = !dst->buffer || !dst->data;
                    // Check every earlier live graph range, not only the
                    // immediate producer, before publishing a distant copy.
                    for (int g=split_id;!alias && g<target_id;++g) {
                        const auto & graph=sched->splits[g].graph;
                        for (int k=0;!alias && k<graph.n_nodes;++k) {
                            const auto * node=graph.nodes[k];
                            alias=overlaps(node);
                            for (int q=0;!alias && q<GGML_MAX_SRC;++q) alias=overlaps(node->src[q]);
                        }
                        for (int q=0;!alias && q<sched->splits[g].n_inputs;++q) {
                            auto & earlier=sched->splits[g];
                            alias=overlaps(tensor_copy(earlier.inputs[q],earlier.backend_id,sched->cur_copy));
                        }
                    }
                    // Also guard outstanding future weights admitted by
                    // earlier producers; no cross-target writes may alias.
                    for (int g=split_id+1;!alias && g<sched->n_splits;++g)
                        for (auto * ready:roots_ready_by_split[g]) {
                            if (overlaps(tensor_copy(ready,sched->splits[g].backend_id,sched->cur_copy))) { alias=true; break; }
                        }
                    for (auto * prior : dsts) if (overlaps(prior)) { alias=true; break; }
                    if (!alias) {
                        sources.push_back(ggml_backend_sched_get_tensor_backend(sched,src));
                        srcs.push_back(src);dsts.push_back(dst);
                    }
                }
                using roots_group_fn = size_t (*)(ggml_backend_t, ggml_backend_t *, const ggml_tensor * const *,
                                                   ggml_tensor * const *,size_t);
                roots_group_fn group=nullptr;
                const char * grouped=getenv("WDS_NVME_LOOKAHEAD_GROUP");
                if (grouped && !strcmp(grouped,"1") && srcs.size()>1) {
                    auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(target_backend));
                    if (reg) group=reinterpret_cast<roots_group_fn>(
                        ggml_backend_reg_get_proc_address(reg,"wds_vk_inference_prefetch_group_v1"));
                }
                size_t accepted=group?group(target_backend,sources.data(),srcs.data(),dsts.data(),srcs.size()):0;
                GGML_ASSERT(accepted<=srcs.size());
                if (accepted>1) fprintf(stderr,"roots inference grouped submission: copies=%zu\n",accepted);
                for (size_t j=0;j<srcs.size();++j) {
                    const auto * src=srcs[j];
                    if (j>=accepted && !issue(target_backend,sources[j],src,dsts[j])) continue;
                    roots_ready_by_split[target_id].push_back(const_cast<ggml_tensor *>(src));
                    roots_max_distance=std::max(roots_max_distance,target_id-split_id);
                    roots_issued++;
                    if (roots_cpu_producer) roots_cpu_issued++;
                    roots_bytes+=ggml_nbytes(src);
                    const char * trace=getenv("WDS_NVME_INFERENCE_TRACE");
                    if (trace && !strcmp(trace,"1"))
                        fprintf(stderr,"roots inference weight copy: bytes=%zu async=1 tensor=%s dst=%s\n",
                                ggml_nbytes(src),src->name,ggml_backend_name(target_backend));
                }
            }
        };
'@ @'
        const bool roots_cpu_producer = split_backend_id == sched->n_backends-1;
        auto roots_issue_next = [&]() {
            // roots-cross-split-batch-v1: collect all eligible destinations
            // for this producer and batch by target backend, not split.
            // roots-cross-cpu-lookahead-v1 roots-lookahead-horizon-execute-v1 roots-lookahead-group-v1
            if (!roots_next) return;
            const char * cross=getenv("WDS_NVME_CROSS_SPLIT_GROUP");
            const bool cross_group=cross && !strcmp(cross,"1");
            std::vector<ggml_backend_t> sources;
            std::vector<const ggml_tensor *> srcs;
            std::vector<ggml_tensor *> dsts;
            std::vector<int> consumers;
            ggml_backend_t target_backend=nullptr;
            auto flush=[&]() {
                if (srcs.empty()) return;
                auto issue=roots_lookahead_proc(target_backend);
                using group_fn=size_t (*)(ggml_backend_t,ggml_backend_t *,const ggml_tensor * const *,ggml_tensor * const *,size_t);
                group_fn group=nullptr;
                const char * grouped=getenv("WDS_NVME_LOOKAHEAD_GROUP");
                if (grouped && !strcmp(grouped,"1") && srcs.size()>1) {
                    auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(target_backend));
                    if (reg) group=reinterpret_cast<group_fn>(ggml_backend_reg_get_proc_address(reg,"wds_vk_inference_prefetch_group_v1"));
                }
                for (auto * dst:dsts) roots_wait_slot(sched,dst);
                const size_t accepted=group?group(target_backend,sources.data(),srcs.data(),dsts.data(),srcs.size()):0;
                GGML_ASSERT(accepted<=srcs.size());
                if (accepted>1) {
                    fprintf(stderr,"roots inference grouped submission: copies=%zu\n",accepted);
                    if (consumers[0]!=consumers[accepted-1]) roots_cross_groups++;
                }
                for (size_t k=0;k<srcs.size();++k) {
                    auto * src=srcs[k];
                    if (k>=accepted && (!issue || !issue(target_backend,sources[k],src,dsts[k]))) continue;
                    roots_ready_by_split[consumers[k]].push_back(const_cast<ggml_tensor *>(src));
                    roots_max_distance=std::max(roots_max_distance,consumers[k]-split_id);
                    roots_issued++;
                    if (roots_find_slot(sched,dsts[k])) roots_slot_copies++;
                    if (roots_cpu_producer) roots_cpu_issued++;
                    roots_bytes+=ggml_nbytes(src);
                    const char * trace=getenv("WDS_NVME_INFERENCE_TRACE");
                    if (trace && !strcmp(trace,"1"))
                        fprintf(stderr,"roots inference weight copy: bytes=%zu async=1 tensor=%s dst=%s\n",
                            ggml_nbytes(src),src->name,ggml_backend_name(target_backend));
                }
                sources.clear();srcs.clear();dsts.clear();consumers.clear();
            };
            for (int target_id:roots_targets[split_id]) {
                auto & next=sched->splits[target_id];
                auto * backend=sched->backends[next.backend_id];
                if (target_backend!=backend) { flush();target_backend=backend; }
                if (!roots_lookahead_proc(backend)) continue;
                for (int j=0;j<next.n_inputs;++j) {
                    auto * src=next.inputs[j];
                    if (!roots_lookahead_weight(src)) continue;
                    auto * dst=tensor_copy(src,next.backend_id,sched->cur_copy);
                    auto overlaps=[&](const ggml_tensor * other) {
                        if (!other || !other->buffer || other->buffer!=dst->buffer) return false;
                        const uintptr_t a=reinterpret_cast<uintptr_t>(dst->data),b=reinterpret_cast<uintptr_t>(other->data);
                        const size_t an=ggml_nbytes(dst),bn=ggml_nbytes(other);
                        return a<=b ? b-a<an : a-b<bn;
                    };
                    bool alias=!dst->buffer || !dst->data;
                    for (int g=split_id;!alias && g<target_id;++g) {
                        const auto & graph=sched->splits[g].graph;
                        for (int k=0;!alias && k<graph.n_nodes;++k) {
                            const auto * node=graph.nodes[k];
                            alias=overlaps(node);
                            for (int q=0;!alias && q<GGML_MAX_SRC;++q) alias=overlaps(node->src[q]);
                        }
                        for (int q=0;!alias && q<sched->splits[g].n_inputs;++q) {
                            auto & earlier=sched->splits[g];
                            alias=overlaps(tensor_copy(earlier.inputs[q],earlier.backend_id,sched->cur_copy));
                        }
                    }
                    for (int g=split_id+1;!alias && g<sched->n_splits;++g)
                        for (auto * ready:roots_ready_by_split[g])
                            if (overlaps(tensor_copy(ready,sched->splits[g].backend_id,sched->cur_copy))) { alias=true;break; }
                    for (auto * prior:dsts) if (overlaps(prior)) { alias=true;break; }
                    if (alias) continue;
                    sources.push_back(ggml_backend_sched_get_tensor_backend(sched,src));
                    srcs.push_back(src);dsts.push_back(dst);consumers.push_back(target_id);
                    if (srcs.size()==64) flush();
                }
                if (!cross_group) flush();
            }
            flush();
        };
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-execution-retire-v1' @'
        // roots-cross-cpu-submit-v1 (retains roots-lookahead-submit-v1)
        if (!roots_cpu_producer) roots_issue_next();
'@ @'
        // roots-execution-retire-v1: publish one compute completion per
        // consumed slot. No slot can be overwritten until this event retires.
        if (sched->roots_slots) for (int j=0;j<split->n_inputs;++j) {
            auto * slot=roots_find_slot(sched,tensor_copy(split->inputs[j],split_backend_id,sched->cur_copy));
            if (slot) {
                ggml_backend_event_record(slot->retired,split_backend);
                slot->busy=true;
            }
        }
        // roots-cross-cpu-submit-v1 (retains roots-lookahead-submit-v1)
        if (!roots_cpu_producer) roots_issue_next();
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-execution-error-v1' @'
                if (roots_issued) ggml_backend_sched_synchronize(sched);
                return ec;
'@ @'
                if (roots_issued || sched->roots_slots) ggml_backend_sched_synchronize(sched); // roots-execution-error-v1
                return ec;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-execution-report-v1' @'
        fprintf(stderr, "roots inference lookahead horizon: max_splits=%d\n", roots_max_distance);
'@ @'
        fprintf(stderr, "roots inference lookahead horizon: max_splits=%d\n", roots_max_distance);
        // roots-execution-report-v1
        fprintf(stderr,"roots inference execution: slot_copies=%zu retirement_waits=%zu independent_splits=%zu cross_groups=%zu\n",
            roots_slot_copies,sched->roots_slots?sched->roots_slots->waits-roots_wait_start:0,roots_independent_splits,roots_cross_groups);
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-ticket-state-v1' @'
    std::vector<std::vector<int>> roots_targets(sched->n_splits);
'@ @'
    std::vector<std::vector<int>> roots_targets(sched->n_splits);
    std::vector<uint64_t> roots_tickets(sched->n_splits,0); // roots-slot-ticket-state-v1
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-ticket-counter-v1' @'
    size_t roots_slot_copies=0,roots_independent_splits=0,roots_cross_groups=0;
'@ @'
    size_t roots_slot_copies=0,roots_independent_splits=0,roots_cross_groups=0;
    size_t roots_ticket_batches=0,roots_ticket_copies=0,roots_ticket_waits=0; // roots-slot-ticket-counter-v1
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-ticket-issue-v1' @'
                const size_t accepted=group?group(target_backend,sources.data(),srcs.data(),dsts.data(),srcs.size()):0;
                GGML_ASSERT(accepted<=srcs.size());
'@ @'
                // roots-slot-ticket-issue-v1: separate queue timeline only
                // for a batch whose destinations all belong to the slot pool.
                using ticket_fn=size_t (*)(ggml_backend_t,ggml_backend_t *,const ggml_tensor * const *,
                    ggml_tensor * const *,size_t,uint64_t *);
                ticket_fn ticket_issue=nullptr;
                bool all_slots=roots_independent_dma();
                for (auto * dst:dsts) if (!roots_find_slot(sched,dst)) all_slots=false;
                if (all_slots) {
                    auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(target_backend));
                    if (reg) ticket_issue=reinterpret_cast<ticket_fn>(
                        ggml_backend_reg_get_proc_address(reg,"wds_vk_slot_dma_issue_v1"));
                }
                uint64_t ticket=0;
                size_t accepted=ticket_issue?ticket_issue(target_backend,sources.data(),srcs.data(),dsts.data(),srcs.size(),&ticket):0;
                GGML_ASSERT(accepted<=srcs.size());
                if (accepted) {
                    GGML_ASSERT(ticket);
                    roots_ticket_batches++;roots_ticket_copies+=accepted;
                    for (size_t k=0;k<accepted;++k)
                        roots_tickets[consumers[k]]=std::max(roots_tickets[consumers[k]],ticket);
                } else if (group) {
                    accepted=group(target_backend,sources.data(),srcs.data(),dsts.data(),srcs.size());
                }
                GGML_ASSERT(accepted<=srcs.size());
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-ticket-consume-v1' @'
        roots_ready.clear();

        const bool roots_cpu_producer
'@ @'
        roots_ready.clear();
        // roots-slot-ticket-consume-v1: compute will wait on exactly this
        // consumer's independent transfer ticket (not the newest batch).
        if (roots_tickets[split_id]) {
            using consume_fn=bool (*)(ggml_backend_t,uint64_t);
            auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(split_backend));
            auto consume=reg?reinterpret_cast<consume_fn>(
                ggml_backend_reg_get_proc_address(reg,"wds_vk_slot_dma_consume_v1")):nullptr;
            GGML_ASSERT(consume && consume(split_backend,roots_tickets[split_id]));
            roots_ticket_waits++;
        }

        const bool roots_cpu_producer
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-ticket-report-v1' @'
            roots_slot_copies,sched->roots_slots?sched->roots_slots->waits-roots_wait_start:0,roots_independent_splits,roots_cross_groups);
'@ @'
            roots_slot_copies,sched->roots_slots?sched->roots_slots->waits-roots_wait_start:0,roots_independent_splits,roots_cross_groups);
        // roots-slot-ticket-report-v1
        fprintf(stderr,"roots inference slot DMA: batches=%zu copies=%zu consumer_waits=%zu\n",roots_ticket_batches,roots_ticket_copies,roots_ticket_waits);
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-configurable-budget-v1' @'
static size_t roots_lookahead_budget() {
    const char * value = getenv("WDS_NVME_LOOKAHEAD_MIB");
    if (!value || !*value) return 0;
    char * end = nullptr;
    unsigned long n = strtoul(value, &end, 10);
    return end && !*end && n <= 1024 ? size_t(n)*1024*1024 : 0;
}
'@ @'
// roots-configurable-budget-v1: parse arbitrary nonnegative decimal
// quantities, rejecting invalid input and overflow instead of silently
// disabling lookahead. Do not impose an artificial hardware budget.
static size_t roots_numeric_env(const char * name,size_t fallback) {
    const char * value=getenv(name);
    if (!value || !*value) return fallback;
    size_t n=0;
    for (const char * p=value;*p;++p) {
        if (*p<'0' || *p>'9' || n>(size_t(-1)-size_t(*p-'0'))/10)
            GGML_ABORT("invalid or overflowing %s: %s",name,value);
        n=n*10+size_t(*p-'0');
    }
    return n;
}
static size_t roots_mib_env(const char * name) {
    constexpr size_t mib=1024*1024;
    const size_t n=roots_numeric_env(name,0);
    if (n>size_t(-1)/mib) GGML_ABORT("MiB budget overflows size_t: %s",name);
    return n*mib;
}
static size_t roots_lookahead_budget() {
    return roots_mib_env("WDS_NVME_LOOKAHEAD_MIB");
}
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-configurable-execution-v1' @'
static size_t roots_execution_budget() {
    const char * value=getenv("WDS_NVME_EXECUTION_SLOTS_MIB");
    char * end=nullptr;
    const long n=value?strtol(value,&end,10):0;
    return end && !*end && n>0 && n<=1024 ? size_t(n)*1024*1024 : 0;
}
'@ @'
static size_t roots_execution_budget() {
    // roots-configurable-execution-v1
    return roots_mib_env("WDS_NVME_EXECUTION_SLOTS_MIB");
}
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-configurable-horizon-v1' @'
    const char * horizon_value=getenv("WDS_NVME_LOOKAHEAD_SPLITS");
    char * horizon_end=nullptr;
    const long requested=horizon_value?strtol(horizon_value,&horizon_end,10):1;
    const int horizon=horizon_end&&!*horizon_end&&requested>=1&&requested<=4?int(requested):1;
'@ @'
    // roots-configurable-horizon-v1: any positive requested horizon,
    // naturally bounded by the graph, not a fixed list of values.
    const size_t requested=roots_numeric_env("WDS_NVME_LOOKAHEAD_SPLITS",1);
    if (!requested) GGML_ABORT("WDS_NVME_LOOKAHEAD_SPLITS must be positive");
    const int horizon=int(std::min(requested,size_t(std::max(0,sched->n_splits-1))));
    if (roots_budget)
        fprintf(stderr,"roots inference tuning: lookahead_mib=%zu execution_mib=%zu requested_splits=%zu effective_splits=%d graph_splits=%d\n",
            roots_budget/(1024*1024),roots_execution_budget()/(1024*1024),requested,horizon,sched->n_splits);
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-configurable-early-loop-v1' @'
        for (int target_id=i+1;target_id<sched->n_splits && target_id<=i+4;++target_id) {
'@ @'
        // roots-configurable-early-loop-v1
        for (int target_id=i+1;target_id<sched->n_splits && target_id-i<=horizon;++target_id) {
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-configurable-slot-loop-v1' @'
            for (int consumer=producer+1;consumer<sched->n_splits && consumer<=producer+4;++consumer) {
'@ @'
            // roots-configurable-slot-loop-v1
            for (int consumer=producer+1;consumer<sched->n_splits && consumer-producer<=horizon;++consumer) {
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-configurable-slot-count-v1' @'
        if (pool.slots.size()>=16 || needed>pool.budget-pool.bytes) return false;
'@ @'
        // roots-configurable-slot-count-v1: byte budget and allocator decide.
        if (needed>pool.budget-pool.bytes) return false;
'@

Edit-Exact 'src/llama-context.cpp' 'roots-dense-slot-copy-callback-v1' @'
    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
'@ @'
    // roots-dense-slot-copy-callback-v1: only omit the expert-only
    // callback for opt-in slots on dense models without an MoE cache.
    const char * roots_slots=getenv("WDS_NVME_EXECUTION_SLOTS_MIB");
    const bool roots_dense_slots=roots_slots && *roots_slots &&
        strspn(roots_slots,"0")!=strlen(roots_slots) &&
        model.hparams.n_expert==0 && !moe_cache;
    if (!roots_dense_slots) {
        ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    } else {
        LLAMA_LOG_INFO("roots inference dense slot mode: expert callback omitted\n");
    }
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-admission-diagnostics-v1' @'
    if (roots_execution_budget() && sched->n_copies==1 && !sched->callback_eval && !sched->callback_copy) {
        size_t bound=0;
'@ @'
    // roots-slot-admission-diagnostics-v1
    if (roots_execution_budget()) {
        fprintf(stderr,"roots inference slot gate: budget_bytes=%zu copies=%d eval_callback=%d copy_callback=%d\n",
            roots_execution_budget(),sched->n_copies,int(sched->callback_eval!=nullptr),int(sched->callback_copy!=nullptr));
    }
    if (roots_execution_budget() && sched->n_copies==1 && !sched->callback_eval && !sched->callback_copy) {
        size_t bound=0,candidates=0,use_rejected=0,bind_rejected=0;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-candidate-diagnostics-v1' @'
                    if (valid && used && roots_slot_bind(sched,dst,target.backend_id,producer,consumer)) bound++;
'@ @'
                    // roots-slot-candidate-diagnostics-v1
                    candidates++;
                    if (!valid || !used) use_rejected++;
                    else if (roots_slot_bind(sched,dst,target.backend_id,producer,consumer)) bound++;
                    else bind_rejected++;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-binding-diagnostics-v1' @'
        if (bound) fprintf(stderr,"roots inference execution bindings: copies=%zu\n",bound);
'@ @'
        // roots-slot-binding-diagnostics-v1
        fprintf(stderr,"roots inference execution bindings: copies=%zu\n",bound);
        fprintf(stderr,"roots inference slot admission: candidates=%zu bound=%zu use_rejected=%zu bind_rejected=%zu\n",
            candidates,bound,use_rejected,bind_rejected);
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-alloc-diagnostics-v1' @'
            if (buffer) ggml_backend_buffer_free(buffer);
            ggml_backend_event_free(event);
            return false;
        }
        pool.slots.push_back
'@ @'
            // roots-slot-alloc-diagnostics-v1
            fprintf(stderr,"roots inference slot allocation rejected: requested=%zu allocated=%d local_capacity=%zu remaining=%zu\n",
                needed,int(buffer!=nullptr),capacity,pool.budget-pool.bytes);
            if (buffer) ggml_backend_buffer_free(buffer);
            ggml_backend_event_free(event);
            return false;
        }
        pool.slots.push_back
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-wait-time-field-v1' @'
    size_t waits=0;
};
static size_t roots_execution_budget()
'@ @'
    size_t waits=0;
    int64_t retirement_wait_us=0; // roots-slot-wait-time-field-v1
};
static size_t roots_execution_budget()
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-wait-time-v1' @'
        ggml_backend_event_synchronize(slot->retired);
        slot->busy=false;
'@ @'
        // roots-slot-wait-time-v1: measure host blocking, not GPU utilization.
        const int64_t start=ggml_time_us();
        ggml_backend_event_synchronize(slot->retired);
        sched->roots_slots->retirement_wait_us+=ggml_time_us()-start;
        slot->busy=false;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-wait-baseline-v1' @'
    const size_t roots_wait_start=sched->roots_slots?sched->roots_slots->waits:0;
'@ @'
    const size_t roots_wait_start=sched->roots_slots?sched->roots_slots->waits:0;
    // roots-slot-wait-baseline-v1
    const int64_t roots_wait_us_start=sched->roots_slots?sched->roots_slots->retirement_wait_us:0;
    int64_t roots_broad_wait_us=0;
    size_t roots_broad_waits=0;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-broad-wait-time-v1' @'
            if (!slot_only) ggml_backend_sched_synchronize(sched);
            else roots_independent_splits++;
'@ @'
            if (!slot_only) {
                // roots-slot-broad-wait-time-v1
                const int64_t start=ggml_time_us();
                ggml_backend_sched_synchronize(sched);
                roots_broad_wait_us+=ggml_time_us()-start;
                roots_broad_waits++;
            } else roots_independent_splits++;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-wait-time-report-v1' @'
        fprintf(stderr,"roots inference slot DMA: batches=%zu copies=%zu consumer_waits=%zu\n",roots_ticket_batches,roots_ticket_copies,roots_ticket_waits);
'@ @'
        fprintf(stderr,"roots inference slot DMA: batches=%zu copies=%zu consumer_waits=%zu\n",roots_ticket_batches,roots_ticket_copies,roots_ticket_waits);
        // roots-slot-wait-time-report-v1
        fprintf(stderr,"roots inference scheduler waits: retirement_us=%lld broad_us=%lld broad_calls=%zu\n",
            (long long)(sched->roots_slots?sched->roots_slots->retirement_wait_us-roots_wait_us_start:0),
            (long long)roots_broad_wait_us,roots_broad_waits);
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-retirement-ticket-field-v1' @'
    bool busy;
};
struct roots_execution_pool {
'@ @'
    bool busy;
    uint64_t retirement_ticket=0; // roots-slot-retirement-ticket-field-v1
};
struct roots_execution_pool {
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-retirement-opt-v1' @'
static roots_execution_slot * roots_find_slot
'@ @'
// roots-slot-retirement-opt-v1
static bool roots_gpu_retirement() {
    const char * value=getenv("WDS_NVME_GPU_RETIREMENT");
    return roots_independent_dma() && value && !strcmp(value,"1");
}
static roots_execution_slot * roots_find_slot
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-retirement-fallback-v1' @'
        ggml_backend_event_synchronize(slot->retired);
        sched->roots_slots->retirement_wait_us+=ggml_time_us()-start;
'@ @'
        // roots-slot-retirement-fallback-v1
        if (slot->retirement_ticket) {
            auto * backend=sched->backends[slot->backend_id];
            auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
            using wait_fn=bool (*)(ggml_backend_t,uint64_t);
            auto wait=reg?reinterpret_cast<wait_fn>(ggml_backend_reg_get_proc_address(reg,"wds_vk_slot_retire_wait_v1")):nullptr;
            GGML_ASSERT(wait && wait(backend,slot->retirement_ticket));
            slot->retirement_ticket=0;
        } else {
            ggml_backend_event_synchronize(slot->retired);
        }
        sched->roots_slots->retirement_wait_us+=ggml_time_us()-start;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-retirement-replan-v1' @'
        slot.last_consumer=-1;
        slot.busy=false;
'@ @'
        slot.last_consumer=-1;
        slot.busy=false;
        slot.retirement_ticket=0; // roots-slot-retirement-replan-v1
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-retirement-counters-v1' @'
    size_t roots_broad_waits=0;
'@ @'
    size_t roots_broad_waits=0;
    size_t roots_gpu_retire_signals=0,roots_gpu_retire_dependencies=0; // roots-slot-retirement-counters-v1
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-retirement-issue-v1' @'
                for (auto * dst:dsts) roots_wait_slot(sched,dst);
                // roots-slot-ticket-issue-v1: separate queue timeline only
                // for a batch whose destinations all belong to the slot pool.
                using ticket_fn=size_t (*)(ggml_backend_t,ggml_backend_t *,const ggml_tensor * const *,
                    ggml_tensor * const *,size_t,uint64_t *);
                ticket_fn ticket_issue=nullptr;
                bool all_slots=roots_independent_dma();
                for (auto * dst:dsts) if (!roots_find_slot(sched,dst)) all_slots=false;
                if (all_slots) {
                    auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(target_backend));
                    if (reg) ticket_issue=reinterpret_cast<ticket_fn>(
                        ggml_backend_reg_get_proc_address(reg,"wds_vk_slot_dma_issue_v1"));
                }
                uint64_t ticket=0;
                size_t accepted=ticket_issue?ticket_issue(target_backend,sources.data(),srcs.data(),dsts.data(),srcs.size(),&ticket):0;
                GGML_ASSERT(accepted<=srcs.size());
                if (accepted) {
'@ @'
                // roots-slot-ticket-issue-v1 roots-slot-retirement-issue-v1
                using ticket_fn=size_t (*)(ggml_backend_t,ggml_backend_t *,const ggml_tensor * const *,
                    ggml_tensor * const *,size_t,uint64_t *);
                using ticket_v2_fn=size_t (*)(ggml_backend_t,ggml_backend_t *,const ggml_tensor * const *,
                    ggml_tensor * const *,size_t,const uint64_t *,uint64_t *);
                ticket_fn ticket_issue=nullptr;
                ticket_v2_fn issue_v2=nullptr;
                bool all_slots=roots_independent_dma();
                for (auto * dst:dsts) if (!roots_find_slot(sched,dst)) all_slots=false;
                if (all_slots) {
                    auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(target_backend));
                    if (reg) {
                        ticket_issue=reinterpret_cast<ticket_fn>(ggml_backend_reg_get_proc_address(reg,"wds_vk_slot_dma_issue_v1"));
                        if (roots_gpu_retirement()) issue_v2=reinterpret_cast<ticket_v2_fn>(
                            ggml_backend_reg_get_proc_address(reg,"wds_vk_slot_dma_issue_v2"));
                    }
                }
                std::vector<uint64_t> retire(dsts.size(),0);
                for (size_t k=0;k<dsts.size();++k) {
                    auto * slot=roots_find_slot(sched,dsts[k]);
                    if (issue_v2 && slot && slot->busy && slot->retirement_ticket) retire[k]=slot->retirement_ticket;
                    else roots_wait_slot(sched,dsts[k]);
                }
                uint64_t ticket=0;
                size_t accepted=issue_v2?issue_v2(target_backend,sources.data(),srcs.data(),dsts.data(),srcs.size(),retire.data(),&ticket):
                    ticket_issue?ticket_issue(target_backend,sources.data(),srcs.data(),dsts.data(),srcs.size(),&ticket):0;
                GGML_ASSERT(accepted<=srcs.size());
                // Only the accepted prefix has a submitted GPU dependency.
                // Any rejected destination must be retired by the CPU before
                // ordinary copy fallback; never clear its busy flag early.
                for (size_t k=0;k<dsts.size();++k) {
                    if (k<accepted && retire[k]) {
                        auto * slot=roots_find_slot(sched,dsts[k]);
                        slot->busy=false;slot->retirement_ticket=0;
                        roots_gpu_retire_dependencies++;
                    } else if (k>=accepted) roots_wait_slot(sched,dsts[k]);
                }
                if (accepted) {
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-mixed-batch-v1' @'
                    if (alias) continue;
                    sources.push_back(ggml_backend_sched_get_tensor_backend(sched,src));
'@ @'
                    if (alias) continue;
                    // roots-slot-mixed-batch-v1: don't force an otherwise
                    // eligible private batch onto the shared transfer path.
                    if (roots_gpu_retirement() && !dsts.empty() &&
                        bool(roots_find_slot(sched,dsts.front()))!=bool(roots_find_slot(sched,dst))) flush();
                    sources.push_back(ggml_backend_sched_get_tensor_backend(sched,src));
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-retirement-signal-v1' @'
        if (sched->roots_slots) for (int j=0;j<split->n_inputs;++j) {
            auto * slot=roots_find_slot(sched,tensor_copy(split->inputs[j],split_backend_id,sched->cur_copy));
            if (slot) {
                ggml_backend_event_record(slot->retired,split_backend);
                slot->busy=true;
            }
        }
'@ @'
        // roots-slot-retirement-signal-v1: one timeline value per compute
        // split; same signal may retire several distinct slots.
        uint64_t retire_ticket=0;
        bool tried_retire=false;
        if (sched->roots_slots) for (int j=0;j<split->n_inputs;++j) {
            auto * slot=roots_find_slot(sched,tensor_copy(split->inputs[j],split_backend_id,sched->cur_copy));
            if (!slot) continue;
            if (roots_gpu_retirement() && !tried_retire) {
                tried_retire=true;
                auto * reg=ggml_backend_dev_backend_reg(ggml_backend_get_device(split_backend));
                using retire_fn=uint64_t (*)(ggml_backend_t);
                auto retire=reg?reinterpret_cast<retire_fn>(ggml_backend_reg_get_proc_address(reg,"wds_vk_slot_retire_v1")):nullptr;
                if (retire) retire_ticket=retire(split_backend);
                if (retire_ticket) roots_gpu_retire_signals++;
            }
            if (!retire_ticket) ggml_backend_event_record(slot->retired,split_backend);
            slot->retirement_ticket=retire_ticket;
            slot->busy=true;
        }
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-slot-retirement-report-v1' @'
            (long long)roots_broad_wait_us,roots_broad_waits);
'@ @'
            (long long)roots_broad_wait_us,roots_broad_waits);
        // roots-slot-retirement-report-v1
        fprintf(stderr,"roots inference GPU retirement: signals=%zu dependencies=%zu\n",roots_gpu_retire_signals,roots_gpu_retire_dependencies);
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-slot-fields-v1' @'
    uint64_t retirement_ticket=0; // roots-slot-retirement-ticket-field-v1
};
'@ @'
    uint64_t retirement_ticket=0; // roots-slot-retirement-ticket-field-v1
    // roots-retained-slot-fields-v1: immutable model tensor identity.
    // A reserved slot cannot be used as rolling scratch.
    const ggml_tensor * retained_src=nullptr;
    ggml_backend_buffer_t retained_buffer=nullptr;
    const void * retained_data=nullptr;
    size_t retained_bytes=0;
    uint64_t retained_ticket=0;
};
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-pool-budget-v1' @'
    size_t bytes=0, budget=0;
    size_t waits=0;
'@ @'
    size_t bytes=0, budget=0;
    size_t retained_budget=0, retained_capacity=0; // roots-retained-pool-budget-v1
    size_t waits=0;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-identity-v1' @'
static roots_execution_slot * roots_find_slot
'@ @'
// roots-retained-identity-v1: opt-in for immutable model weights only.
// The original model and its backing buffer must outlive this scheduler.
static size_t roots_retained_budget() {
    return roots_gpu_retirement()?roots_mib_env("WDS_NVME_RETAINED_WEIGHTS_MIB"):0;
}
static bool roots_retained_matches(const roots_execution_slot & slot,const ggml_tensor * src) {
    return src && slot.retained_src==src && slot.retained_buffer==src->buffer &&
        slot.retained_data==src->data && slot.retained_bytes==ggml_nbytes(src) &&
        roots_lookahead_weight(src);
}
static roots_execution_slot * roots_find_slot
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-bind-signature-v1' @'
static bool roots_slot_bind(ggml_backend_sched_t sched,ggml_tensor * dst,int backend_id,int producer,int consumer) {
'@ @'
static bool roots_slot_bind(ggml_backend_sched_t sched,ggml_tensor * dst,int backend_id,int producer,int consumer,const ggml_tensor * src) { // roots-retained-bind-signature-v1
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-budget-init-v1' @'
        sched->roots_slots->budget=budget;
    }
    auto & pool=*sched->roots_slots;
    if (pool.budget!=budget) return false; // fixed for this scheduler's lifetime
    roots_execution_slot * chosen=nullptr;
    for (auto & slot:pool.slots)
        if (slot.backend_id==backend_id && slot.last_consumer<producer && slot.capacity>=needed &&
            (!chosen || slot.capacity<chosen->capacity)) chosen=&slot;
    if (!chosen) {
        // roots-configurable-slot-count-v1: byte budget and allocator decide.
        if (needed>pool.budget-pool.bytes) return false;
'@ @'
        sched->roots_slots->budget=budget;
        sched->roots_slots->retained_budget=std::min(roots_retained_budget(),budget);
    }
    auto & pool=*sched->roots_slots;
    if (pool.budget!=budget || pool.retained_budget!=std::min(roots_retained_budget(),budget)) return false;
    // roots-retained-budget-init-v1: reserve cache and rolling portions
    // of the SAME pool. Never let an immutable slot alias rolling scratch.
    roots_execution_slot * chosen=nullptr;
    bool retain=false;
    if (pool.retained_budget && roots_lookahead_weight(src) && ggml_is_contiguous(src)) {
        for (auto & slot:pool.slots) {
            if (slot.backend_id==backend_id && slot.last_consumer==-1 && slot.capacity>=needed &&
                roots_retained_matches(slot,src)) { chosen=&slot;retain=true;break; }
        }
        if (!chosen && needed<=pool.retained_budget-pool.retained_capacity) retain=true;
    }
    if (!chosen && !retain) for (auto & slot:pool.slots)
        if (!slot.retained_src && slot.backend_id==backend_id && slot.last_consumer<producer &&
            slot.capacity>=needed && (!chosen || slot.capacity<chosen->capacity)) chosen=&slot;
    if (!chosen) {
        const size_t remaining=retain ? pool.retained_budget-pool.retained_capacity :
            (pool.budget-pool.retained_budget)-(pool.bytes-pool.retained_capacity);
        // roots-configurable-slot-count-v1: byte budget and allocator decide.
        if (needed>remaining || needed>pool.budget-pool.bytes) return false;
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-capacity-check-v1' @'
        if (!buffer || !local(buffer,nullptr,&capacity) || capacity<needed || capacity>pool.budget-pool.bytes) {
'@ @'
        if (!buffer || !local(buffer,nullptr,&capacity) || capacity<needed || capacity>remaining || capacity>pool.budget-pool.bytes) { // roots-retained-capacity-check-v1
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-reserve-v1' @'
        chosen=&pool.slots.back();
        fprintf(stderr,"roots inference execution pool: slots=%zu bytes=%zu\n",pool.slots.size(),pool.bytes);
'@ @'
        chosen=&pool.slots.back();
        // roots-retained-reserve-v1: retain only the exact source; no LRU
        // eviction, no reuse of a reserved buffer for other tensors.
        if (retain) {
            chosen->retained_src=src;
            chosen->retained_buffer=src->buffer;
            chosen->retained_data=src->data;
            chosen->retained_bytes=ggml_nbytes(src);
            pool.retained_capacity+=capacity;
            fprintf(stderr,"roots inference retained allocation: bytes=%zu total_bytes=%zu tensor=%s\n",
                capacity,pool.retained_capacity,src->name);
        }
        fprintf(stderr,"roots inference execution pool: slots=%zu bytes=%zu\n",pool.slots.size(),pool.bytes);
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-bind-source-v1' @'
                    else if (roots_slot_bind(sched,dst,target.backend_id,producer,consumer)) bound++;
'@ @'
                    else if (roots_slot_bind(sched,dst,target.backend_id,producer,consumer,src)) bound++; // roots-retained-bind-source-v1
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-counters-v1' @'
    size_t roots_gpu_retire_signals=0,roots_gpu_retire_dependencies=0; // roots-slot-retirement-counters-v1
'@ @'
    size_t roots_gpu_retire_signals=0,roots_gpu_retire_dependencies=0; // roots-slot-retirement-counters-v1
    size_t roots_retained_hits=0,roots_retained_saved=0,roots_retained_fills=0; // roots-retained-counters-v1
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-demand-v1' @'
                    roots_wait_slot(sched,tensor_copy(split->inputs[input_id],split_backend_id,sched->cur_copy));
                    ggml_backend_sched_copy_input(sched, split, split->inputs[input_id]);
'@ @'
                    auto * dst=tensor_copy(split->inputs[input_id],split_backend_id,sched->cur_copy);
                    roots_wait_slot(sched,dst);
                    // roots-retained-demand-v1: ordinary fallback is not
                    // ticketed, so it must never publish cache validity.
                    if (auto * slot=roots_find_slot(sched,dst)) slot->retained_ticket=0;
                    ggml_backend_sched_copy_input(sched, split, split->inputs[input_id]);
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-publish-v1' @'
                    for (size_t k=0;k<accepted;++k)
                        roots_tickets[consumers[k]]=std::max(roots_tickets[consumers[k]],ticket);
'@ @'
                    for (size_t k=0;k<accepted;++k) {
                        roots_tickets[consumers[k]]=std::max(roots_tickets[consumers[k]],ticket);
                        // roots-retained-publish-v1: a cache hit may depend
                        // on an in-flight fill, so retain the DMA ticket.
                        auto * slot=roots_find_slot(sched,dsts[k]);
                        if (slot && roots_retained_matches(*slot,srcs[k])) {
                            slot->retained_ticket=ticket;
                            roots_retained_fills++;
                        }
                    }
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-hit-v1' @'
                    if (alias) continue;
                    // roots-slot-mixed-batch-v1:
'@ @'
                    if (alias) continue;
                    // roots-retained-hit-v1: do not issue a second copy.
                    // The consumer still waits on the original fill ticket.
                    auto * retained=roots_find_slot(sched,dst);
                    if (retained && retained->retained_ticket && roots_retained_matches(*retained,src)) {
                        roots_ready_by_split[target_id].push_back(src);
                        roots_tickets[target_id]=std::max(roots_tickets[target_id],retained->retained_ticket);
                        roots_retained_hits++;
                        roots_retained_saved+=ggml_nbytes(src);
                        continue;
                    }
                    // roots-slot-mixed-batch-v1:
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-retained-report-v1' @'
    if (roots_issued) {
        fprintf(stderr, "roots inference lookahead: copies=%zu bytes=%zu\n", roots_issued, roots_bytes);
'@ @'
    if (roots_issued || roots_retained_hits) {
        // roots-retained-report-v1: saved bytes are never counted as DMA.
        fprintf(stderr,"roots inference retained weights: hits=%zu saved_bytes=%zu fills=%zu\n",
            roots_retained_hits,roots_retained_saved,roots_retained_fills);
        fprintf(stderr, "roots inference lookahead: copies=%zu bytes=%zu\n", roots_issued, roots_bytes);
'@


Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-auto-retained-backend-v1' @'
    size_t retained_budget=0, retained_capacity=0; // roots-retained-pool-budget-v1
'@ @'
    size_t retained_budget=0, retained_capacity=0; // roots-retained-pool-budget-v1
    int auto_backend=-1; // roots-auto-retained-backend-v1
'@

Edit-Exact 'ggml/src/ggml-backend.cpp' 'roots-auto-retained-budget-v1' @'
        sched->roots_slots->budget=budget;
        sched->roots_slots->retained_budget=std::min(roots_retained_budget(),budget);
    }
    auto & pool=*sched->roots_slots;
    if (pool.budget!=budget || pool.retained_budget!=std::min(roots_retained_budget(),budget)) return false;
'@ @'
        sched->roots_slots->budget=budget;
        sched->roots_slots->retained_budget=std::min(roots_retained_budget(),budget);
        // roots-auto-retained-budget-v1: freeze an admission snapshot for
        // the scheduler lifetime; never resize buffers under a live graph.
        const char * automatic=getenv("WDS_NVME_AUTO_RETAINED");
        if (automatic && strcmp(automatic,"1")==0 && roots_gpu_retirement()) {
            using headroom_fn=bool (*)(ggml_backend_t,size_t *);
            auto headroom=reinterpret_cast<headroom_fn>(ggml_backend_reg_get_proc_address(reg,"wds_vk_local_headroom_v1"));
            size_t free_bytes=0;
            const size_t reserve_mib=roots_numeric_env("WDS_NVME_VRAM_RESERVE_MIB",1024);
            const size_t rolling_mib=roots_numeric_env("WDS_NVME_AUTO_ROLLING_MIB",768);
            const size_t mib=1024*1024;
            const size_t reserve=reserve_mib>SIZE_MAX/mib?SIZE_MAX:reserve_mib*mib;
            const size_t rolling=rolling_mib>SIZE_MAX/mib?SIZE_MAX:rolling_mib*mib;
            auto & auto_pool=*sched->roots_slots;
            auto_pool.auto_backend=backend_id;
            const bool known=headroom && headroom(backend,&free_bytes);
            auto_pool.budget=known && free_bytes>reserve?std::min(budget,free_bytes-reserve):0;
            const size_t room=auto_pool.budget>rolling?auto_pool.budget-rolling:0;
            const size_t cap=roots_retained_budget();
            auto_pool.retained_budget=cap?std::min(cap,room):room;
            fprintf(stderr,"roots inference auto budget: known=%d free_bytes=%zu reserve_bytes=%zu rolling_bytes=%zu pool_bytes=%zu retained_bytes=%zu\n",
                int(known),free_bytes,reserve,rolling,auto_pool.budget,auto_pool.retained_budget);
        }
    }
    auto & pool=*sched->roots_slots;
    if (pool.auto_backend>=0) {
        if (pool.auto_backend!=backend_id || !pool.budget) return false;
    } else if (pool.budget!=budget || pool.retained_budget!=std::min(roots_retained_budget(),budget)) return false;
'@
