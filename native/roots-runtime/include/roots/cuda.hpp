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
 // The existing CUDA executor owns compilation, device dispatch and RAX.
 // Capability admission is supplied by the trusted owner, not inferred.
 class MixedCudaProvider final : public mixed::TensorProvider {
     isa::cuda_executor& executor_;
     isa::execution_options options_;
     std::function<bool(const mixed::Tensor&,const std::vector<mixed::Binding>&)> qualified_;
 public:
     MixedCudaProvider(isa::cuda_executor& executor,isa::execution_options options,
             std::function<bool(const mixed::Tensor&,const std::vector<mixed::Binding>&)> qualified)
         :executor_(executor),options_(options),qualified_(std::move(qualified)){}
     bool supports(const mixed::Tensor& t,const std::vector<mixed::Binding>& b) const override {
         return qualified_&&std::all_of(b.begin(),b.end(),[](auto& x){return x.base.space==roots::memory::address_space::device_memory;})&&qualified_(t,b);
     }
     void execute(roots::memory::fabric& f,const mixed::Tensor& t,const std::vector<mixed::Binding>& b) override {
         std::vector<isa::cuda_binding> native;
         for(auto& x:b)native.push_back({x.object,x.base,x.extent,x.writable});
         executor_.execute(f,t.program,native,isa::cuda_route::automatic,t.fuse,options_);
     }
 };
}
