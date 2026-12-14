#pragma once
// Opt-in header: requires the existing CUDA driver backend and its link flags.
#include "roots/runtime.hpp"
#include "tensor-cuda-executor.h"
namespace roots::runtime {
// Reuses the caller's existing executor, owner, module loader and JIT cache.
// AOT mode alone is not a strict no-JIT guarantee: the existing backend
// can fall back to PTX. Explicit reference mode is not device execution.
inline isa::cuda_stats execute_cuda(isa::cuda_executor& executor,
        roots::memory::fabric& fabric, const CompiledProgram& program,
        const std::vector<isa::cuda_binding>& bindings,
        isa::execution_options options={}) {
    if(program.options().mode==CompilationMode::reference)
        throw std::invalid_argument("reference program cannot dispatch through CUDA facade");
    return executor.execute(fabric,program.assembly(),bindings,
        isa::cuda_route::automatic,program.options().fuse,options);
}
}
