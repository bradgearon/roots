#pragma once
#include "affine-archive.h"
#include "affine-program-cuda.cuh"
namespace roots::memory::affine::archive {
struct streamed_execution {
    program::gpu_execution result;
    u64 weight_upload_bytes=0,peak_weight_bytes=0,logical_peak_bytes=0;
};
inline streamed_execution execute_streamed(reader& package,const device_tensor& input,u64 budget,cudaStream_t stream){
    const auto& plan=package.schedule();
    if(input.count()!=plan.input())throw std::invalid_argument("RAX1 input shape");
    streamed_execution out;const device_tensor* previous=&input;
    std::unique_ptr<device_tensor> resident;
    for(const auto& s:plan.stages()){
        // Require a prepared schedule; avoid hidden calibration/replay
        // allocations in the budgeted streaming path.
        if(s.min_exponent!=s.max_exponent||s.backend==program::route::automatic)
            throw std::invalid_argument("RAX1 streaming requires specialized schedule");
        const u64 base=input.resident_bytes()+(resident?resident->resident_bytes():0)+output_upper(s.rows);
        if(base>budget)throw std::invalid_argument("RAX1 intermediate budget exceeded");
        // Only one compressed weight lives on the CPU and GPU at a time.
        // Validation and upload finish before host staging is destroyed.
        auto weight=[&](){
            auto host=package.next(budget-base);
            return device_tensor(host,stream);
        }();
        const u64 bytes=weight.resident_bytes();
        out.weight_upload_bytes+=bytes;out.peak_weight_bytes=std::max(out.peak_weight_bytes,bytes);
        out.logical_peak_bytes=std::max(out.logical_peak_bytes,base+bytes);
        program::session stage(program::plan(s.k,{s}));
        auto run=stage.execute({&weight},*previous,stream,false);
        if(run.stages.size()!=1||run.stages[0].attempts!=1)throw std::runtime_error("RAX1 specialized execution");
        out.result.stages.push_back(run.stages[0]);
        resident=std::move(run.output);previous=resident.get();
    }
    package.finish();out.result.output=std::move(resident);return out;
}
}
