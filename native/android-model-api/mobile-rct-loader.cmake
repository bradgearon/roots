# CPU mmap variant of the existing RCT omission interface. No CUDA
# dependencies or changes to the fetched upstream checkout.
set(roots_native "${CMAKE_CURRENT_LIST_DIR}/../roots-llama")
set(loader "${ROOTS_MOBILE_LLAMA_SOURCE}/src/llama-model-loader.cpp")
set(model "${ROOTS_MOBILE_LLAMA_SOURCE}/src/llama-model.cpp")
file(READ "${loader}" text)
function(mobile_replace old new)
    string(FIND "${text}" "${old}" pos)
    if(pos EQUAL -1)
        message(FATAL_ERROR "Pinned mobile RCT anchor missing: ${old}")
    endif()
    string(REPLACE "${old}" "${new}" text "${text}")
    set(text "${text}" PARENT_SCOPE)
endfunction()
set(old [=[    ggml_context * ctx = ctx_for_buft(buft);

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one]=])
set(new [=[    bool roots_omit = false;
    if (auto * state = roots_rct_omit_current()) {
        auto it = state->weights.find(tn.str());
        if (it != state->weights.end()) {
            const auto & spec = it->second;
            auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!cpu || !use_mmap || no_alloc || is_lazy ||
                spec.experts != 1 || spec.ops != 1 ||
                t_meta.ne[0] != int64_t(spec.cols) || t_meta.ne[1] != int64_t(spec.rows) ||
                t_meta.ne[2] != 1 || t_meta.ne[3] != 1 || int(t_meta.type) != spec.type ||
                ggml_nbytes(&t_meta) != spec.bytes) {
                throw std::runtime_error("mobile RCT selected weight geometry or placement");
            }
            buft = ggml_backend_dev_buffer_type(cpu);
            roots_omit = true;
        }
    }
    ggml_context * ctx = ctx_for_buft(buft);

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one]=])
mobile_replace("${old}" "${new}")
set(old [=[    ggml_set_name(tensor, ggml_get_name(&t_meta));

    if (duplicated) {]=])
set(new [=[    ggml_set_name(tensor, ggml_get_name(&t_meta));
    if (roots_omit) tensor->flags |= ROOTS_RCT_OMITTED;

    if (duplicated) {]=])
mobile_replace("${old}" "${new}")
# Disable eager full-file fault-in for the RCT model. Retain read-only
# virtual mappings as tensor metadata/placeholders, not dense allocations.
mobile_replace("const size_t prefetch_size = prefetch && use_mmap ? -1 : 0;"
    "const size_t prefetch_size = prefetch && use_mmap && !roots_rct_omit_current() ? -1 : 0;")
set(old [=[            if (check_tensors) {
                validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {]=])
set(new [=[            if (roots_rct_omitted(cur)) {
                auto * state = roots_rct_omit_current();
                if (!state || !buf_mmap || cur->data || cur->buffer ||
                    !ggml_backend_buffer_is_host(buf_mmap) || check_tensors || lmlocks) {
                    throw std::runtime_error("mobile RCT requires a noncopying CPU mapping");
                }
                if (ggml_backend_tensor_alloc(buf_mmap, cur, data) != GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("mobile RCT virtual tensor registration");
                }
                auto & mmap_used = mmaps_used[weight->idx];
                mmap_used.first = std::min(mmap_used.first, weight->offs);
                mmap_used.second = std::max(mmap_used.second, weight->offs + n_size);
                ++state->skipped;
                state->skipped_bytes += n_size;
                size_done += n_size;
                continue;
            }
            if (check_tensors) {
                validation_result.emplace_back(std::async(std::launch::async, [cur, data, n_size] {]=])
mobile_replace("${old}" "${new}")
set(prefix [=[#include "roots-rct-omit.h"
static thread_local roots_rct_omit_state * mobile_omit = nullptr;
extern "C" roots_rct_omit_state * roots_rct_omit_set(roots_rct_omit_state * state) noexcept {
    auto * old = mobile_omit; mobile_omit = state; return old;
}
extern "C" roots_rct_omit_state * roots_rct_omit_current() noexcept { return mobile_omit; }
]=])
set(gen "${CMAKE_CURRENT_BINARY_DIR}/mobile-rct-model-loader.cpp")
file(WRITE "${gen}.tmp" "${prefix}\n${text}")
configure_file("${gen}.tmp" "${gen}" COPYONLY)
set_source_files_properties("${loader}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${gen}")
# A post-load Hadamard transform can read selected weights outside scheduler.
# Reject those architectures in this reference route.
file(READ "${model}" text)
mobile_replace("    ml.init_mappings(true, use_mlock ? &pimpl->mlock_mmaps : nullptr);"
[=[    if (roots_rct_omit_current() && (!ml.use_mmap || use_mlock ||
        !hdmd.weight_blocks.empty() || !hdmd.inverse_blocks.empty() || ml.files.size() != 1)) {
        throw std::runtime_error("mobile RCT requires a single non-transformed mapped GGUF");
    }
    ml.init_mappings(true, use_mlock ? &pimpl->mlock_mmaps : nullptr);]=])
set(gen_model "${CMAKE_CURRENT_BINARY_DIR}/mobile-rct-model.cpp")
file(WRITE "${gen_model}.tmp" "#include \"roots-rct-omit.h\"\n${text}")
configure_file("${gen_model}.tmp" "${gen_model}" COPYONLY)
set_source_files_properties("${model}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${gen_model}")
target_include_directories(llama PRIVATE "${roots_native}" "${ROOTS_MOBILE_LLAMA_SOURCE}/src")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${loader}" "${model}")
# Reuse the exact same fail-closed scheduler as the current native RCT/RAX host.
set(ROOTS_LLAMA_SOURCE "${ROOTS_MOBILE_LLAMA_SOURCE}")
include("${roots_native}/live-graph.cmake")
