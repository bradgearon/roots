#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include "generic-operation-memo.h"
#include "rax-plan.h"

// Prepared, borrowed-buffer CUDA executor. No model loading, allocation,
// synchronization, or host activation copy inside submit. This is a C++
// API, not a serialized plan or stable binary ABI.
namespace roots::rax2::runtime {
// Monotonic executable publication/admission generation and pending audit.
std::uint64_t native_cache_revision() noexcept;
bool native_cache_needs_direct() noexcept;
void native_compute_report() noexcept;
// Diagnostic: return and clear the last admitted executable on this host thread.
// Borrowed key remains valid while the executable cache entry lives.
const char* native_cache_take_executable() noexcept;
// Route and Plan are defined only in rax-plan.h.
// Activation layout is independent of model architecture, weight type
// and row count. These are the only ordered routes with reusable scratch.
constexpr unsigned prepared_layout(Route route) noexcept {
    return route==Route::q8_1_ordered?1u:
        (route==Route::q8_1_shared||route==Route::q8_1_paired)?2u:0u;
}
inline bool prepared_compatible(const Plan& a,const Plan& b) noexcept {
    return prepared_layout(a.route)!=0&&prepared_layout(a.route)==prepared_layout(b.route)&&
        a.cols==b.cols&&a.workspace_bytes==b.workspace_bytes&&a.high_offset==b.high_offset&&
        a.low_offset==b.low_offset&&a.scale_offset==b.scale_offset&&a.group_width==b.group_width&&
        a.group_count==b.group_count&&a.packed_words==b.packed_words;
}
static_assert(prepared_layout(Route::q8_1_ordered)==1&&prepared_layout(Route::q8_1_paired)==2&&
    prepared_layout(Route::q8_1_shared)==2&&prepared_layout(Route::q8_1_compat)==0&&prepared_layout(Route::fp32)==0);
// Supported GGML types: 2,3,6,7,8,12,13,14. Contiguous rows and experts.
// q8_1_compat is a separately qualified numerical policy for types
// 6,8,12,13,14; 32 activation codes plus half-rounded scale and sum.
// q8_1_ordered additionally follows the pinned NVIDIA generic MMVQ
// partial-dot and reduction schedule. Not a portable bitwise guarantee.
// q8_1_shared (Q4_K/Q5_K only) adds four int16 partial sums per 32
// activation codes, preserving ordered's floating-point schedule.
// q8_1_paired adds shared aligned packed-word reads for those formats;
// weight address must be 4-byte aligned. Workspace ABI is identical.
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
// Guarantees materialized activation scratch on success, rather than
// allowing a fused executable to bypass preparation. Use only for routes
// with nonempty scratch. Lifetime proof for submit_prepared is unchanged.
cudaError_t submit_materialized(const Plan& plan, unsigned expert,
                   const void* weights, std::size_t weight_bytes,
                   const float* input, std::size_t input_bytes,
                   float* output, std::size_t output_bytes,
                   void* workspace, std::size_t workspace_bytes,
                   cudaStream_t stream) noexcept;
// Exact sparse temporal Q6_K projection. Cache the prepared activation
// blocks and each row's ordered FMA operands, not a rounded output delta.
// Cache is per immutable tensor and stream, zero-initialized by owner.
struct SparseQ6Stats {
    std::uint64_t changed=0,reused=0,exceptional=0;
    std::uint64_t delta_words=0,reused_words=0,recomputed_words=0;
};
std::size_t sparse_q6_cache_bytes(const Plan& p) noexcept;
cudaError_t submit_sparse_q6(const Plan& p,const void* weights,std::size_t weight_bytes,
    const float* input,std::size_t input_bytes,float* output,std::size_t output_bytes,
    void* workspace,std::size_t workspace_bytes,void* cache,std::size_t cache_bytes,
    cudaStream_t stream,generic_memo::View memo={},unsigned tensor=0) noexcept;
// Fused attention producer group. All two/three matrices use the same
// input and quantization layout; the canonical ordered row arithmetic
// is preserved. The original GGML graph still owns norm/RoPE/KV writes.
struct QkvProjection{
    Plan plan{};
    const void* weights=nullptr;
    float* output=nullptr;
};
cudaError_t submit_qkv_group(const QkvProjection* projections,unsigned count,
    const float* input,void* scratch,std::size_t scratch_bytes,cudaStream_t stream) noexcept;
// Experimental persisted homogeneous two-projection GLU program.
// Returns false when no exact qualified group image is available;
// caller retains the ordinary projection/GLU route. All buffers borrowed.
bool try_submit_glu_pair(const Plan& plan,const void* gate,const void* up,
    const float* input,float* output,void* scratch,std::size_t scratch_bytes,
    unsigned activation,cudaStream_t stream,bool stock_math=false) noexcept;
// Exact single-vector memo for audited ordered/paired dense projections.
// Owner must bind a stable tensor ID and retain a stream-exclusive view.
cudaError_t submit_memo(const Plan& plan,const void* weights,std::size_t weight_bytes,
                   const float* input,std::size_t input_bytes,float* output,std::size_t output_bytes,
                   void* workspace,std::size_t workspace_bytes,cudaStream_t stream,
                   generic_memo::View view,unsigned tensor) noexcept;
// Ordered/shared routes, or Q8_0 q8_1_compat/digit8/digit8_residual:
// reuse workspace from submit. Output rows may differ.
// For ordered/shared routes use prepared_compatible to compare producer and consumer.
// For legacy Q8_0 compat/digit routes use the identical route.
// For shared routes, reuse the workspace produced by a successful submit
// of q8_1_shared or q8_1_paired with the same input address, contents,
// columns and stream. Both routes use the same workspace representation.
// Rows, weight type (12/13), weights and expert may differ. Caller must
// prove the input/workspace lifetime and absence of intervening writes.
// This API validates geometry, not the contents or freshness of scratch.
cudaError_t submit_prepared(const Plan& plan, unsigned expert,
                   const void* weights, std::size_t weight_bytes,
                   const float* input, std::size_t input_bytes,
                   float* output, std::size_t output_bytes,
                   void* workspace, std::size_t workspace_bytes,
                   cudaStream_t stream) noexcept;
// Resident, single-token routed projection. Ordered Q5_0/Q8_0/Q6_K and
// ordered/shared/paired Q4_K/Q5_K use the same canonical executor. Device IDs select expert
// matrices in routing order, not weight order. One input broadcasts
// across all slots; otherwise input_vectors == slots. Output and status
// have one row-vector and one uint32 per slot. Status 0=valid ID,
// 1=out of range (that slot receives NaNs, no expert memory read).
// No host ID copy, allocation, synchronization, expert paging or top-k.
// This is an experimental primitive, not a GGML MUL_MAT_ID adapter.
struct RoutedPlan {
    Plan matrix{};
    std::uint32_t slots{},input_vectors{};
    std::size_t input_bytes{},output_bytes{},id_bytes{},status_bytes{},workspace_bytes{};
    bool operator==(const RoutedPlan& p) const noexcept {
        return matrix==p.matrix&&slots==p.slots&&input_vectors==p.input_vectors&&
            input_bytes==p.input_bytes&&output_bytes==p.output_bytes&&id_bytes==p.id_bytes&&
            status_bytes==p.status_bytes&&workspace_bytes==p.workspace_bytes;
    }
    bool operator!=(const RoutedPlan& p) const noexcept {return !(*this==p);}
};
bool prepare_routed(RoutedPlan& out,std::uint32_t type,std::uint32_t rows,
    std::uint32_t cols,std::uint32_t experts,std::uint32_t slots,
    std::uint32_t input_vectors,Route route) noexcept;
// Explicit offline executable preparation. These results describe persisted
// machine code, not numerical qualification or runtime admission.
enum class ComputeCompileResult { compiled, disk_hit, failed, unavailable };
ComputeCompileResult compile_compute_kernel(const RoutedPlan& plan,bool indirect,
    bool dense,bool stock_glu_math,unsigned sm) noexcept;
cudaError_t submit_routed(const RoutedPlan& plan,
    const void* weights,std::size_t weight_bytes,
    const float* input,std::size_t input_bytes,
    const std::int32_t* ids,std::size_t id_bytes,
    float* output,std::size_t output_bytes,
    std::uint32_t* status,std::size_t status_bytes,
    void* workspace,std::size_t workspace_bytes,cudaStream_t stream) noexcept;
// Indirect resident projection. The device table is indexed by ORIGINAL
// expert ID, not by execution slot; it has matrix.experts entries.
// Missing entries are zero. Each published entry is a borrowed immutable
// device range of at least expert_bytes, aligned to four bytes.
// The trusted owner must prove actual allocation extent, context, lifetime,
// nonaliasing with writable spans and publication before submit. The API
// cannot authenticate device pointer values or detect stale allocations.
// Status: 0=success, 1=invalid ID, 2=missing/malformed region. Invalid
// entries write NaNs without reading weights. IDs and table remain
// immutable until the stream retires. No allocation, transfer or wait.
struct alignas(8) ExpertRegion {
    std::uint64_t address{},length{};
};
static_assert(sizeof(ExpertRegion)==16&&alignof(ExpertRegion)==8);
// Caller may reuse a materialized, unchanged input on the same ordered
// stream. A fused launch does not promise that scratch was populated.
struct RoutedPreparation {
    bool reuse=false,materialized=false,reused=false;
};
cudaError_t submit_routed_indirect(const RoutedPlan& plan,
    const ExpertRegion* table,std::size_t table_bytes,
    const float* input,std::size_t input_bytes,
    const std::int32_t* ids,std::size_t id_bytes,
    float* output,std::size_t output_bytes,
    std::uint32_t* status,std::size_t status_bytes,
    void* workspace,std::size_t workspace_bytes,cudaStream_t stream,RoutedPreparation* preparation=nullptr) noexcept;
// Optional tier-2/3 exact integer partial-dot cache. One zero-initialized
// device allocation per immutable projection; reuse survives route reordering
// and relocation of the same expert bytes, but never crosses tensor identity.
std::size_t routed_partial_memo_bytes(const RoutedPlan& plan) noexcept;
struct RoutedPartialMemo {void* data=nullptr;std::size_t bytes=0;};
cudaError_t submit_routed_indirect_partial(const RoutedPlan& plan,
    const ExpertRegion* table,std::size_t table_bytes,
    const float* input,std::size_t input_bytes,const std::int32_t* ids,std::size_t id_bytes,
    float* output,std::size_t output_bytes,std::uint32_t* status,std::size_t status_bytes,
    void* workspace,std::size_t workspace_bytes,RoutedPartialMemo cache,cudaStream_t stream) noexcept;
// Optional lossless RCT-ready RCP1 source materialization. Same raw
// arithmetic as submit_routed_indirect, no new quantization. Owner
// validates packed bytes on CPU before publication. error is an
// initialized device uint32, set nonzero on malformed source.
cudaError_t expand_ready_rcp1(ExpertRegion source,void* output,std::size_t logical_bytes,
    std::uint32_t* error,cudaStream_t stream) noexcept;
cudaError_t submit_routed_indirect_compact(const RoutedPlan& plan,
    const ExpertRegion* table,std::size_t table_bytes,
    const float* input,std::size_t input_bytes,const std::int32_t* ids,std::size_t id_bytes,
    float* output,std::size_t output_bytes,std::uint32_t* status,std::size_t status_bytes,
    void* workspace,std::size_t workspace_bytes,ExpertRegion* materialized_table,
    std::size_t materialized_table_bytes,void* materialized_weights,std::size_t materialized_bytes,
    std::uint32_t* error,cudaStream_t stream,RoutedPreparation* preparation=nullptr) noexcept;
// Optional exact routed-result memo. Records belong to one immutable
// model tensor and one canonical operation geometry. Caller initializes
// them to zero; no sharing across models/layers or concurrent streams.
// state is two device uint32 words (hit, selected record). error is
// another device uint32. Optional materialization buffers are supplied
// together when the source table contains compact RCP1 entries.
struct OperationMemoView{
    std::uint32_t* records=nullptr;
    std::size_t bytes=0;
    unsigned slots=0;
    // Optional zero-initialized per-slot device-local retention scores.
    std::uint32_t* reuse_scores=nullptr;
    // 0: legacy unconditional admission; 1: ranked replacement;
    // 2: preserve all records, bounded overflow probing, empty-only.
    std::uint32_t admission_priority=0;
    // Optional GPU-local directory, derived from the exact record header.
    // It only filters candidates; the complete key is still verified.
    std::uint32_t* fingerprints=nullptr;
    // Optional padded physical record stride; each operation still
    // compares and returns its own canonical key/output extents.
    std::size_t stride_words=0;
};
cudaError_t submit_routed_indirect_memo(const RoutedPlan& plan,
    const ExpertRegion* table,std::size_t table_bytes,
    const float* input,std::size_t input_bytes,const std::int32_t* ids,std::size_t id_bytes,
    float* output,std::size_t output_bytes,std::uint32_t* status,std::size_t status_bytes,
    void* workspace,std::size_t workspace_bytes,OperationMemoView memo,std::uint32_t* state,
    ExpertRegion* materialized_table,std::size_t materialized_table_bytes,
    void* materialized_weights,std::size_t materialized_bytes,std::uint32_t* error,cudaStream_t stream,
    RoutedPartialMemo partial={},RoutedPreparation* preparation=nullptr) noexcept;
} // namespace roots::rax2::runtime
