#pragma once
// Pure placement planner: the pinned loader counts the output layer in
// n_gpu_layers, but transformer blocks are accounted independently here.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace roots::rax2::dense_placement {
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
