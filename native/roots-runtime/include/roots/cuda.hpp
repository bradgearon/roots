#pragma once
// Opt-in header: requires the existing CUDA driver backend and its link flags.
#include "roots/runtime.hpp"
#include "tensor-cuda-executor.h"
namespace roots::runtime {
// Reuses the caller's existing executor, owner, module loader and JIT cache.
// Module policy is fixed per existing executor/cache. Strict AOT and JIT
// reject incompatible executors before submitting device work.
inline isa::cuda_stats execute_cuda(isa::cuda_executor& executor,
        roots::memory::fabric& fabric, const CompiledProgram& program,
        const std::vector<isa::cuda_binding>& bindings,
        isa::execution_options options={}) {
    if(program.options().mode==CompilationMode::reference)
        throw std::invalid_argument("reference program cannot dispatch through CUDA facade");
    auto mode=program.options().mode;
    if((mode==CompilationMode::aot&&executor.module_policy()!=isa::module_load_policy::aot_only)||
       (mode==CompilationMode::jit&&executor.module_policy()!=isa::module_load_policy::jit_only))
        throw std::invalid_argument("compilation mode requires matching CUDA executor module policy");
    return executor.execute(fabric,program.assembly(),bindings,
        mode==CompilationMode::jit?isa::cuda_route::compiled:isa::cuda_route::automatic,program.options().fuse,options);
}
 // The existing CUDA executor owns compilation, device dispatch and RAX.
 // Capability admission is supplied by the trusted owner, not inferred.
 class MixedCudaProvider final : public mixed::TensorProvider {
     isa::cuda_executor& executor_;
     isa::execution_options options_;
     isa::cuda_route route_;
     std::function<bool(const mixed::Tensor&,const std::vector<mixed::Binding>&)> qualified_;
 public:
     MixedCudaProvider(isa::cuda_executor& executor,isa::execution_options options,
             std::function<bool(const mixed::Tensor&,const std::vector<mixed::Binding>&)> qualified,
             isa::cuda_route route=isa::cuda_route::automatic)
         :executor_(executor),options_(options),route_(route),qualified_(std::move(qualified)){}
     bool supports(const mixed::Tensor& t,const std::vector<mixed::Binding>& b) const override {
         return qualified_&&std::all_of(b.begin(),b.end(),[](auto& x){return x.base.space==roots::memory::address_space::device_memory;})&&qualified_(t,b);
     }
     void execute(roots::memory::fabric& f,const mixed::Tensor& t,const std::vector<mixed::Binding>& b) override {
         std::vector<isa::cuda_binding> native;
         for(auto& x:b)native.push_back({x.object,x.base,x.extent,x.writable});
         executor_.execute(f,t.program,native,route_,t.fuse,options_);
     }
 };
}
