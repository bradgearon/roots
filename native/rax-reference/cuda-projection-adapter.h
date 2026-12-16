#pragma once
// Optional CUDA binding for the common adapter. Borrow the existing RAX
// runtime and memo; no CUDA allocation, copy, synchronization or extra cache.
#include "projection-adapter.h"
#include "rax-runtime.h"
namespace roots::rax2::projection {
// The stock callback must return cudaError_t and enqueue on the same stream.
// The owner supplies a stream-exclusive view, or leaves it empty. A default
// CUDA stream is valid; its exclusivity is an owner decision, not inferred
// from a non-null pointer. All buffers are device-accessible and live until
// completion. Never reuse a tensor ID for a different immutable operation.
template<class Stock>
cudaError_t submit_cuda(const Binding& b,const Call& c,cudaStream_t stream,
                        const generic_memo::View& memo,bool exclusive_memo,Stock&& stock) {
    return dispatch(choose(b,c,memo,exclusive_memo),stock,[&](bool use_memo){
        if(use_memo)return runtime::submit_memo(b.plan,b.weights,b.weight_bytes,
            c.input,c.input_bytes,c.output,c.output_bytes,c.workspace,c.workspace_bytes,
            stream,memo,b.tensor_id);
        return runtime::submit(b.plan,0,b.weights,b.weight_bytes,c.input,c.input_bytes,
            c.output,c.output_bytes,c.workspace,c.workspace_bytes,stream);
    });
}
} // namespace roots::rax2::projection
