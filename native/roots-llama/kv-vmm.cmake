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
    // get_n_kv is called after actual context apply, not speculative
    // prepare() or init_full(). Record only supported physical rows.
    if (roots_kv_vmm_index_enabled() && !other && !v_trans && n_stream == 1 && !layers.empty()) {
        for (const auto & layer : layers) {
            roots_kv_vmm_index_layer(this, layer.il, layer.k, layer.v, hparams.n_head(layer.il), hparams.n_head_kv(layer.il));
        }
        if (roots_kv_vmm_index_recover(this, layers.front().k)) {
            const auto & active_cells = v_cells[0];
            for (uint32_t cell = 0; cell < active_cells.used_max_p1(); ++cell) {
                if (!active_cells.is_empty(cell)) {
                    roots_kv_vmm_index_stage(this, layers.front().k, cell, active_cells.pos_get(cell));
                }
            }
        }
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const auto & cells = v_cells[sinfo.strm[s]];
            for (auto cell : sinfo.idxs[s]) {
                if (!cells.is_empty(cell)) {
                    roots_kv_vmm_index_stage(this, layers.front().k, cell, cells.pos_get(cell));
                }
            }
        }
        roots_kv_vmm_index_publish(this, layers.front().k);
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
        if (roots_kv_vmm_index_enabled() && !layers.empty()) roots_kv_vmm_index_invalidate(this, layers.front().k);
        // Stock shift kernels can traverse the full logical K tensor.
        // Commit conservatively before allowing this exceptional path.
        for (const auto & layer : layers) {
            if (!roots_kv_vmm_prepare_tensor(layer.k, get_size()) ||
                !roots_kv_vmm_prepare_tensor(layer.v, get_size())) {
                throw std::runtime_error("Roots KV shift page commitment failed");
            }
        }
        if (!get_can_shift()) {]=])
# Conservatively invalidate affected cache-group metadata on sequence
# edits, including speculative SWA eviction and restore. Never expose
# stale rows; restored prefixes remain unindexed until verified import.
foreach(signature IN ITEMS
    "void llama_kv_cache::clear(bool data) {"
    "bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {"
    "void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {"
    "void llama_kv_cache::seq_keep(llama_seq_id seq_id) {"
    "void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {"
    "void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {"
    "bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {")
  string(FIND "${kv_source}" "${signature}" found)
  if(found EQUAL -1)
    message(FATAL_ERROR "Pinned llama KV index mutation anchor changed: ${signature}")
  endif()
  string(REPLACE "${signature}" "${signature}\n    if (roots_kv_vmm_index_enabled() && !layers.empty()) roots_kv_vmm_index_invalidate(this, layers.front().k);" kv_source "${kv_source}")
endforeach()
foreach(anchor IN ITEMS alloc grow restore shift)
  string(FIND "${kv_source}" "${${anchor}_old}" found)
  if(found EQUAL -1)
    message(FATAL_ERROR "Pinned llama KV VMM anchor changed: ${anchor}")
  endif()
  string(REPLACE "${${anchor}_old}" "${${anchor}_new}" kv_source "${kv_source}")
endforeach()
# Stage restored cells only on the successful exit of the actual scatter.
# The caller retires these rows after the full sequence restore synchronizes.
set(restore_signature "bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {")
string(FIND "${kv_source}" "${restore_signature}" restore_start)
if(restore_start LESS 0)
  message(FATAL_ERROR "Pinned KV restore function changed")
endif()
string(SUBSTRING "${kv_source}" ${restore_start} -1 restore_tail)
string(FIND "${restore_tail}" "\n}\n" restore_end)
if(restore_end LESS 0)
  message(FATAL_ERROR "Pinned KV restore function boundary changed")
endif()
string(SUBSTRING "${restore_tail}" 0 ${restore_end} restore_body)
string(FIND "${restore_body}" "\n    return true;" restore_success REVERSE)
if(restore_success LESS 0)
  message(FATAL_ERROR "Pinned KV restore successful return changed")
endif()
string(SUBSTRING "${restore_body}" 0 ${restore_success} restore_prefix)
string(SUBSTRING "${restore_body}" ${restore_success} -1 restore_suffix)
set(restore_publish [=[
    if (roots_kv_vmm_index_enabled() && !other && !v_trans && n_stream == 1 && !layers.empty()) {
        for (const auto & layer : layers) {
            roots_kv_vmm_index_layer(this, layer.il, layer.k, layer.v, hparams.n_head(layer.il), hparams.n_head_kv(layer.il));
        }
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const auto & restored_cells = v_cells[sinfo.strm[s]];
            for (auto cell : sinfo.idxs[s]) {
                if (!restored_cells.is_empty(cell)) {
                    roots_kv_vmm_index_stage(this, layers.front().k, cell, restored_cells.pos_get(cell));
                }
            }
        }
    }
]=])
math(EXPR restore_absolute_end "${restore_start}+${restore_end}")
string(SUBSTRING "${kv_source}" 0 ${restore_start} kv_before_restore)
string(SUBSTRING "${kv_source}" ${restore_absolute_end} -1 kv_after_restore)
set(kv_source "${kv_before_restore}${restore_prefix}${restore_publish}${restore_suffix}${kv_after_restore}")
string(PREPEND kv_source "#include \"roots-kv-vmm.h\"\n")
set(generated_kv "${CMAKE_CURRENT_BINARY_DIR}/roots-llama-kv-cache.cpp")
file(WRITE "${generated_kv}.tmp" "${kv_source}")
configure_file("${generated_kv}.tmp" "${generated_kv}" COPYONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original_kv}")
set_source_files_properties("${original_kv}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${generated_kv}")
target_include_directories(llama PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${ROOTS_LLAMA_SOURCE}/src")
