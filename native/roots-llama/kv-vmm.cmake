# Generate a private copy of the pinned cache implementation. No edits to
# the external llama checkout. Only the paged RAX owner opts into VMM.
set(original_kv "${ROOTS_LLAMA_SOURCE}/src/llama-kv-cache.cpp")
file(READ "${original_kv}" kv_source)
set(alloc_old [=[        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");]=])
set(alloc_new [=[        roots_kv_vmm_allocation_scope roots_scope(
            !no_alloc && !other && !v_trans && n_stream == 1 &&
            !ggml_is_quantized(type_k) && !ggml_is_quantized(type_v));
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");]=])
set(grow_old [=[    return result;
}

ggml_tensor * llama_kv_cache::get_k(]=])
set(grow_new [=[    // Actual batch application, after cache slots are assigned; unlike
    // init_full(), this is not a maximum-context graph sizing probe.
    for (const auto & layer : layers) {
        if (!roots_kv_vmm_prepare_tensor(layer.k, result) ||
            !roots_kv_vmm_prepare_tensor(layer.v, result)) {
            throw std::runtime_error("Roots KV physical page commitment failed");
        }
    }
    return result;
}

ggml_tensor * llama_kv_cache::get_k(]=])
set(restore_old [=[    auto & cells = v_cells[strm];

    // batch the scatter reads per contiguous run of destination indices]=])
set(restore_new [=[    auto & cells = v_cells[strm];
    for (const auto & layer : layers) {
        if (!roots_kv_vmm_prepare_tensor(layer.k, cells.used_max_p1()) ||
            !roots_kv_vmm_prepare_tensor(layer.v, cells.used_max_p1())) {
            return false;
        }
    }

    // batch the scatter reads per contiguous run of destination indices]=])
set(shift_old [=[    if (do_shift) {
        if (!get_can_shift()) {]=])
set(shift_new [=[    if (do_shift) {
        // Stock shift kernels can traverse the full logical K tensor.
        // Commit conservatively before allowing this exceptional path.
        for (const auto & layer : layers) {
            if (!roots_kv_vmm_prepare_tensor(layer.k, get_size()) ||
                !roots_kv_vmm_prepare_tensor(layer.v, get_size())) {
                throw std::runtime_error("Roots KV shift page commitment failed");
            }
        }
        if (!get_can_shift()) {]=])
foreach(anchor IN ITEMS alloc grow restore shift)
  string(FIND "${kv_source}" "${${anchor}_old}" found)
  if(found EQUAL -1)
    message(FATAL_ERROR "Pinned llama KV VMM anchor changed: ${anchor}")
  endif()
  string(REPLACE "${${anchor}_old}" "${${anchor}_new}" kv_source "${kv_source}")
endforeach()
string(PREPEND kv_source "#include \"roots-kv-vmm.h\"\n")
set(generated_kv "${CMAKE_CURRENT_BINARY_DIR}/roots-llama-kv-cache.cpp")
file(WRITE "${generated_kv}.tmp" "${kv_source}")
configure_file("${generated_kv}.tmp" "${generated_kv}" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original_kv}")
set_source_files_properties("${original_kv}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${generated_kv}")
target_include_directories(llama PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${ROOTS_LLAMA_SOURCE}/src")
