#pragma once
// Pure placement planner: the pinned loader counts the output layer in
// n_gpu_layers, but transformer blocks are accounted independently here.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace roots::rax2::dense_placement {
// Allocation headroom is bounded by both CUDA and the current owner's
// WDDM local budget. Missing WDDM telemetry leaves CUDA authoritative.
constexpr std::uint64_t effective_free(std::uint64_t cuda_free,bool local_valid,
        std::uint64_t local_budget,std::uint64_t local_usage) noexcept {
    return local_valid?std::min(cuda_free,local_budget>local_usage?local_budget-local_usage:0):cuda_free;
}
constexpr bool runtime_fits(unsigned blocks,std::uint64_t weights,std::uint64_t cap,
        std::uint64_t free,std::uint64_t floor,std::uint64_t workspace) noexcept {
    return weights<=cap&&(!blocks?weights==0:(free>=floor&&free-floor>=workspace));
}
// A model-wide logical GPU schedule is not a physical VRAM commitment.
// Include bytes already resident when sizing an elastic page budget.
constexpr std::uint64_t worker_pool_budget(std::uint64_t free,std::uint64_t resident,
        std::uint64_t core,std::uint64_t cap,std::uint64_t floor,std::uint64_t workspace) noexcept {
    const auto add=[](std::uint64_t a,std::uint64_t b){return b>UINT64_MAX-a?UINT64_MAX:a+b;};
    const auto total=add(free,resident),reserve=add(floor,workspace);
    return std::min(total>reserve?total-reserve:0,cap>core?cap-core:0);
}
struct Fit {
    unsigned blocks=0;
    std::uint64_t weights=0,kv=0,available=0,weight_cap=0;
};
inline Fit fit(const std::vector<std::uint64_t>& layers,std::uint64_t output,
        std::uint64_t kv_per_block,std::uint64_t free_bytes,std::uint64_t floor,
        std::uint64_t workspace,std::uint64_t weight_cap,unsigned max_blocks){
    Fit r;r.weight_cap=weight_cap;
    if(free_bytes<=floor||free_bytes-floor<=workspace)return r;
    r.available=free_bytes-floor-workspace;
    if(!output||output>std::min(r.available,weight_cap))return r;
    r.weights=output;
    const auto n=std::min(layers.size(),std::size_t(max_blocks));
    for(std::size_t i=0;i<n;++i){
        const auto charge=layers[layers.size()-1-i];
        if(!charge||charge>weight_cap-r.weights||charge>r.available-r.weights-r.kv||
           kv_per_block>r.available-r.weights-r.kv-charge)break;
        r.weights+=charge;r.kv+=kv_per_block;++r.blocks;
    }
    return r;
}
}
