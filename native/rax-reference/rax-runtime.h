#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

// Prepared, borrowed-buffer CUDA executor. No model loading, allocation,
// synchronization, or host activation copy inside submit. This is a C++
// API, not a serialized plan or stable binary ABI.
namespace roots::rax2::runtime {
enum class Route : std::uint32_t { fp32=0, digit8=1, digit8_residual=2, q8_1_compat=3, q8_1_ordered=4 };
struct Plan {
    std::uint32_t type{}, rows{}, cols{}, experts{};
    Route route{};
    std::uint32_t group_width{}, group_count{}, packed_words{};
    std::size_t expert_bytes{}, weight_bytes{}, workspace_bytes{};
    std::size_t high_offset{}, low_offset{}, scale_offset{};
    bool operator==(const Plan&) const = default;
};
// Supported GGML types: 2,3,6,7,8,12,13,14. Contiguous rows and experts.
// q8_1_compat is a separately qualified numerical policy for types
// 6,8,12,13,14; 32 activation codes plus half-rounded scale and sum.
// q8_1_ordered additionally follows the pinned NVIDIA generic MMVQ
// partial-dot and reduction schedule. Not a portable bitwise guarantee.
// Explicit route: FP32 inputs are never silently quantized.
bool prepare(Plan& out, std::uint32_t type, std::uint32_t rows,
             std::uint32_t cols, std::uint32_t experts, Route route) noexcept;
// All pointers must be device-accessible in the current CUDA context.
// weights and input are read-only; output and scratch are exclusive to
// the launch until its stream retires. Buffers may be reused in order on
// the same stream. Caller checks asynchronous completion and owns lifetime.
// expert selects one contiguous matrix. No transfer or implicit wait.
// Lengths are bytes, including activation/output. FP32 output.
cudaError_t submit(const Plan& plan, unsigned expert,
                   const void* weights, std::size_t weight_bytes,
                   const float* input, std::size_t input_bytes,
                   float* output, std::size_t output_bytes,
                   void* workspace, std::size_t workspace_bytes,
                   cudaStream_t stream) noexcept;
} // namespace roots::rax2::runtime
