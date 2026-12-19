# Private pinned model-loader replacement; never mutate the source checkout.
set(loader "${ROOTS_LLAMA_SOURCE}/src/llama-model-loader.cpp")
set(model "${ROOTS_LLAMA_SOURCE}/src/llama-model.cpp")
# RootsMap may already have registered a generated model-loader replacement
# in a merged checkout. Compose its changes with RCT instead of compiling
# two complete definitions of llama_model_loader. Only use the mapped
# file when it is actually registered in this configure (not a stale file).
set(roots_mapped_loader "${CMAKE_CURRENT_BINARY_DIR}/roots-mapped-llama-model-loader.cpp")
get_target_property(roots_loader_sources llama SOURCES)
list(FIND roots_loader_sources "${roots_mapped_loader}" roots_mapped_loader_index)
if(NOT roots_mapped_loader_index EQUAL -1)
  file(READ "${roots_mapped_loader}" source)
  set_source_files_properties("${roots_mapped_loader}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
  message(STATUS "Roots loader: composing RootsMap and RCT into one translation unit")
else()
  file(READ "${loader}" source)
endif()
set(old [=[    ggml_context * ctx = ctx_for_buft(buft);

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one]=])
set(new [=[    bool roots_omit = false;
    if (auto * state = roots_rct_omit_current()) {
        auto it = state->weights.find(tn.str());
        if (it != state->weights.end()) {
            const auto & spec = it->second;
            if (no_alloc || use_mmap || is_lazy || t_meta.ne[0] != int64_t(spec.cols) ||
                t_meta.ne[1] != int64_t(spec.rows) || t_meta.ne[2] != int64_t(spec.experts) || t_meta.ne[3] != 1 ||
                !spec.experts || spec.experts > 1024 ||
                (spec.experts != 1 && (spec.ops != 4 ||
                    (spec.type != GGML_TYPE_Q4_K && spec.type != GGML_TYPE_Q5_K &&
                     spec.type != GGML_TYPE_Q6_K && spec.type != GGML_TYPE_Q8_0 && spec.type != GGML_TYPE_Q5_0))) ||
                (spec.experts == 1 && (spec.ops & 4)) ||
                int(t_meta.type) != spec.type || ggml_nbytes(&t_meta) != spec.bytes) {
                throw std::runtime_error("RCT omitted tensor metadata mismatch");
            }
            auto * dev = ggml_backend_dev_by_name("CUDA0");
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                throw std::runtime_error("RCT CUDA0 unavailable");
            }
            buft = ggml_backend_dev_buffer_type(dev);
            roots_omit = true;
        }
    }
    ggml_context * ctx = ctx_for_buft(buft);

    // if duplicated, check if the original tensor was allocated in the same buffer type context and avoid creating a new one]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT pinned tensor creation anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(old [=[    ggml_set_name(tensor, ggml_get_name(&t_meta));

    if (duplicated) {]=])
set(new [=[    ggml_set_name(tensor, ggml_get_name(&t_meta));
    if (roots_omit) tensor->flags |= ROOTS_RCT_OMITTED;

    if (duplicated) {]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT pinned tensor flag anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(old [=[        size_t n_size = ggml_nbytes(cur);

        const bool from_mapping]=])
set(new [=[        size_t n_size = ggml_nbytes(cur);
        if (roots_rct_omitted(cur)) {
            auto * state = roots_rct_omit_current();
            if (!state || !cur->buffer || !cur->data || roots_cuda_weight_vmm_backed(cur->buffer) != 0) {
                throw std::runtime_error("RCT omitted tensor unexpectedly backed");
            }
            ++state->skipped;
            state->skipped_bytes += n_size;
            size_done += n_size;
            continue; // no file read, staging allocation, upload or mmap
        }

        const bool from_mapping]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT pinned loader read anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")

# Only the RPK2 executable supplies an already verified read-only view.
# Keep all original tensor layout, CUDA backend events and transfer APIs.
set(old [=[    constexpr size_t n_buffers = 4;]=])
set(new [=[    auto * roots_state = roots_rct_omit_current();
    const bool roots_verified = roots_state && roots_state->verified_base;
    if (roots_verified && (files.size() != 1 || use_mmap || check_tensors)) {
        throw std::runtime_error("RCT verified read path requires a single eager GGUF");
    }
    auto roots_read = [&](void * dst, size_t offset, size_t bytes) {
        if (!roots_verified || offset > roots_state->verified_bytes ||
            bytes > roots_state->verified_bytes - offset) {
            throw std::runtime_error("RCT verified read outside file");
        }
        if (roots_state->verified_read) roots_state->verified_read(roots_state->verified_user,dst,offset,bytes);
        else std::memcpy(dst, roots_state->verified_base + offset, bytes);
        roots_state->verified_read_bytes += bytes;
        ++roots_state->verified_read_calls;
    };
    if (roots_verified && (!roots_state->upload_depth || roots_state->upload_depth > 32 ||
        !roots_state->upload_bytes || roots_state->upload_bytes > 64ull*1024*1024 ||
        roots_state->upload_bytes * roots_state->upload_depth > 2ull*1024*1024*1024)) {
        throw std::runtime_error("RCT startup upload budget");
    }
    const size_t n_buffers = roots_verified ? roots_state->upload_depth : 4;]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT pinned upload staging anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(old [=[    const size_t buffer_size = alignment != 1 ? LLAMA_DIRECT_IO_BUFFER_SIZE + 2 * alignment : 1 * 1024 * 1024;]=])
set(new [=[    const size_t buffer_size = roots_verified ? size_t(roots_state->upload_bytes) :
        (alignment != 1 ? LLAMA_DIRECT_IO_BUFFER_SIZE + 2 * alignment : 1 * 1024 * 1024);]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT pinned buffer size anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(old [=[                file->seek(weight->offs, SEEK_SET);
                file->read_raw(cur->data, n_size);]=])
set(new [=[                if (roots_verified) roots_read(cur->data, weight->offs, n_size);
                else {
                    file->seek(weight->offs, SEEK_SET);
                    file->read_raw(cur->data, n_size);
                }]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT pinned host read anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(old [=[                    alignment = file->read_alignment();]=])
set(new [=[                    alignment = roots_verified ? 1 : file->read_alignment();]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT pinned read alignment anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(old [=[                    file->seek(aligned_offset, SEEK_SET);]=])
set(new [=[                    if (!roots_verified) file->seek(aligned_offset, SEEK_SET);]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT pinned seek anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(old [=[                        file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), read_size);]=])
set(new [=[                        if (roots_verified) roots_read(reinterpret_cast<void *>(ptr_dest_aligned), aligned_offset + bytes_read, read_size);
                        else file->read_raw_unsafe(reinterpret_cast<void *>(ptr_dest_aligned), read_size);]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT pinned upload read anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(old [=[                    file->seek(weight->offs, SEEK_SET);
                    file->read_raw(read_buf.data(), n_size);]=])
set(new [=[                    if (roots_verified) roots_read(read_buf.data(), weight->offs, n_size);
                    else {
                        file->seek(weight->offs, SEEK_SET);
                        file->read_raw(read_buf.data(), n_size);
                    }]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT pinned fallback read anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")



set(old [=[        for (size_t idx = 0; idx < n_buffers; ++idx) {]=])
set(new [=[        for (size_t idx = 0; idx < ((roots_verified && roots_state->upload_direct) ? 0 : n_buffers); ++idx) {]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT direct window staging anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(old [=[                if (upload_backend) {
                    size_t offset = weight->offs;]=])
set(new [=[                if (upload_backend && roots_verified && roots_state->upload_direct) {
                    roots_state->upload_direct(roots_state->verified_user,upload_backend,cur,weight->offs,n_size);
                    roots_state->direct_upload_bytes += n_size;
                    roots_state->verified_read_bytes += n_size;
                    ++roots_state->verified_read_calls;
                } else if (upload_backend) {
                    size_t offset = weight->offs;]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT direct upload anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
# In the direct path the usual events array is empty. Always retire the
# backend's stream before freeing the backend, including cancellation
# or a verification exception, so the window lease cannot outlive it.
set(old [=[    if (upload_backend) {
        LLAMA_LOG_DEBUG]=])
set(new [=[    struct roots_upload_cleanup {
        ggml_backend_t backend;
        std::vector<ggml_backend_buffer_t>& buffers;
        std::vector<ggml_backend_event_t>& events;
        ~roots_upload_cleanup() {
            if (backend) ggml_backend_synchronize(backend);
            for (auto * event : events) {
                ggml_backend_event_synchronize(event);
                ggml_backend_event_free(event);
            }
            for (auto * buf : buffers) ggml_backend_buffer_free(buf);
            if (backend) ggml_backend_free(backend);
        }
    } roots_cleanup{upload_backend,host_buffers,events};
    if (upload_backend) {
        LLAMA_LOG_DEBUG]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT upload cleanup anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")
set(old [=[    // free temporary resources used for async uploads
    for (auto * event : events) {
        ggml_backend_event_synchronize(event);
        ggml_backend_event_free(event);
    }
    for (auto * buf : host_buffers) {
        ggml_backend_buffer_free(buf);
    }
    ggml_backend_free(upload_backend);]=])
set(new [=[    // Retire all asynchronous data before validation/progress. The
    // scope guard frees resources also on cancellation and exceptions.
    if (upload_backend) ggml_backend_synchronize(upload_backend);]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT upload retirement anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")

# Read planned payloads in logical file order rather than largest-first
# when a bounded authenticated lookahead provider is attached. This
# prefetches actual upcoming data, not synthetic storage traffic.
set(old [=[    for (struct ggml_tensor * cur : tensors) {
        const auto * weight = get_weight(ggml_get_name(cur));]=])
set(new [=[    if (roots_verified && roots_state->prepare_ranges) {
        std::stable_sort(tensors.begin(), tensors.end(), [&](const ggml_tensor * a, const ggml_tensor * b) {
            const auto * wa = get_weight(ggml_get_name(a));
            const auto * wb = get_weight(ggml_get_name(b));
            if (!wa || !wb) return wa && !wb;
            if (wa->idx != wb->idx) return wa->idx < wb->idx;
            return wa->offs < wb->offs;
        });
        // The model builds one global consumer schedule before this call.
    }
    for (struct ggml_tensor * cur : tensors) {
        const auto * weight = get_weight(ggml_get_name(cur));]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT pinned tensor plan anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")

set(prefix [=[#include "roots-rct-omit.h"
static thread_local roots_rct_omit_state * rct_omit_state = nullptr;
extern "C" roots_rct_omit_state* roots_rct_omit_set(roots_rct_omit_state* next) noexcept {
    auto * old = rct_omit_state; rct_omit_state = next; return old;
}
extern "C" roots_rct_omit_state* roots_rct_omit_current() noexcept { return rct_omit_state; }
]=])
set(generated "${CMAKE_CURRENT_BINARY_DIR}/roots-rct-model-loader.cpp")
file(WRITE "${generated}.tmp" "${prefix}\n${source}")
configure_file("${generated}.tmp" "${generated}" COPYONLY)
set_source_files_properties("${loader}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${generated}")
file(READ "${model}" source)
set(old [=[        if ((ml.use_mmap || is_lazy_mapped) && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft) {]=])
set(new [=[        std::vector<ggml_tensor *> roots_ordinary, roots_omitted;
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            (roots_rct_omitted(t) ? roots_omitted : roots_ordinary).push_back(t);
        }
        if (!roots_omitted.empty()) {
            auto * state = roots_rct_omit_current();
            if (!state || ml.no_alloc || ml.use_mmap || is_lazy_mapped || use_mlock) {
                throw std::runtime_error("RCT omitted allocation requires non-mmap eager load");
            }
            for (auto * t : roots_omitted) {
                auto bytes = ggml_nbytes(t);
                auto * buf = roots_cuda_rct_reserve(buft, bytes);
                if (!buf) throw std::runtime_error("RCT unbacked virtual reserve failed");
                bufs.emplace_back(buf);
                // Metadata-only tensor. Do not call the CUDA init_tensor
                // routine: it may zero quantized padding in unmapped pages.
                t->buffer = buf;
                t->data = ggml_backend_buffer_get_base(buf);
                if (!t->data || roots_cuda_weight_vmm_backed(buf) != 0) {
                    throw std::runtime_error("RCT unexpected physical backing");
                }
                ++state->allocations;
                state->omitted_bytes += bytes;
                state->reserved_bytes += roots_cuda_weight_vmm_size(buft, bytes);
            }
            if (!roots_ordinary.empty()) {
                auto * buf = ggml_backend_buft_alloc_buffer_n(buft, roots_ordinary.data(), int(roots_ordinary.size()));
                if (!buf) throw std::runtime_error("RCT ordinary tensor allocation failed");
                bufs.emplace_back(buf);
            }
        } else if ((ml.use_mmap || is_lazy_mapped) && use_mmap_buffer && buffer_from_host_ptr_supported && is_default_buft) {]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT pinned model allocation anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")

# Preserve context visitation order and sort within each context exactly
# as load_all_data does. Count repeated ranges rather than deduplicating
# tensor names: the tied embedding has multiple destination consumers.
set(old [=[    // load tensor data
    for (auto & [ctx, bufs] : ctx_bufs) {]=])
set(new [=[    if (auto * state = roots_rct_omit_current(); state && state->defer_weights) {
        // The model owns all allocations, but no weight payload is read
        // until the external authenticated producer starts. No lazy views,
        // derived/merged experts or post-load Hadamard transformations.
        if (!state->verified_base || !state->prepare_ranges || !state->upload_direct ||
            ml.files.size() != 1 || ml.use_mmap || ml.no_alloc || use_mlock ||
            !hdmd.weight_blocks.empty() || !hdmd.inverse_blocks.empty())
            throw std::runtime_error("CUDA streaming model allocation unsupported");
        for (auto & entry : ctx_bufs) {
            for (auto * t = ggml_get_first_tensor(entry.first); t; t = ggml_get_next_tensor(entry.first,t)) {
                auto * w = ml.get_weight(ggml_get_name(t));
                if (!w || w->idx != 0 || t->view_src || !t->buffer || !t->data || ml.lazy.has(t))
                    throw std::runtime_error("CUDA streaming requires explicit eager tensor destinations");
                if (roots_rct_omitted(t)) {
                    ++state->skipped;
                    state->skipped_bytes += ggml_nbytes(t);
                } else {
                    state->deferred.push_back({t,uint64_t(w->offs),uint64_t(ggml_nbytes(t))});
                }
            }
        }
        if (state->deferred.empty()) throw std::runtime_error("CUDA streaming no ordinary tensors");
        return true;
    }
    if (auto * state = roots_rct_omit_current(); state && state->prepare_ranges) {
        std::vector<roots_rct_load_range> ranges;
        for (auto & entry : ctx_bufs) {
            std::vector<ggml_tensor*> tensors;
            for (auto * t = ggml_get_first_tensor(entry.first); t; t = ggml_get_next_tensor(entry.first,t)) {
                if (!roots_rct_omitted(t) && ml.get_weight(ggml_get_name(t))) tensors.push_back(t);
            }
            std::stable_sort(tensors.begin(),tensors.end(),[&](const ggml_tensor* a,const ggml_tensor* b) {
                const auto * wa=ml.get_weight(ggml_get_name(a)),*wb=ml.get_weight(ggml_get_name(b));
                if(wa->idx!=wb->idx)return wa->idx<wb->idx;
                return wa->offs<wb->offs;
            });
            for(auto* t:tensors) {
                const auto* w=ml.get_weight(ggml_get_name(t));
                ranges.push_back({uint64_t(w->offs),uint64_t(ggml_nbytes(t))});
            }
        }
        state->prepare_ranges(state->verified_user,ranges.data(),ranges.size());
    }
    // load tensor data
    for (auto & [ctx, bufs] : ctx_bufs) {]=])
string(FIND "${source}" "${old}" found)
if(found EQUAL -1)
  message(FATAL_ERROR "RCT global consumer plan anchor changed")
endif()
string(REPLACE "${old}" "${new}" source "${source}")

set(generated "${CMAKE_CURRENT_BINARY_DIR}/roots-rct-model.cpp")
file(WRITE "${generated}.tmp" "#include \"roots-rct-omit.h\"\n${source}")
configure_file("${generated}.tmp" "${generated}" COPYONLY)
set_source_files_properties("${model}" TARGET_DIRECTORY llama PROPERTIES HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${generated}")
target_include_directories(llama PRIVATE "${ROOTS_LLAMA_SOURCE}/src" "${CMAKE_CURRENT_SOURCE_DIR}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${loader}" "${model}")
