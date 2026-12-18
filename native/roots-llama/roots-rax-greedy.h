#pragma once
#include "ggml-backend.h"
#include <cstdint>
// Owner-thread mode. The compact result replaces only the first word of
// the existing pinned host output row, and only for an admitted single
// output. Full-logits consumers never enable this scope.
extern "C" bool roots_rax_greedy_set(bool enabled) noexcept;
extern "C" bool roots_rax_greedy_compact_result() noexcept;
extern "C" bool roots_rax_greedy_submit(ggml_backend_t backend,const ggml_tensor* logits,
    float* host_output,int outputs,std::int64_t vocab);
