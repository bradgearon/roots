#pragma once
#include "tensor-assembly.h"
#include <algorithm>
namespace roots::memory::compute::tensor {
// The full program is bounded independently from individual kernel launches.
enum class projection_policy { automatic, generic, tiled, tensor_fp16, tiled8, tiled16, tensor_shared, specialized_gemv };
enum class projection_route { generic, specialized_gemv, tiled, tensor_fp16 };
struct execution_options {
    projection_policy projection=projection_policy::automatic;
    uint64_t launch_mac_budget=max_work;
    bool parallel_rows=true;
    bool fast_gemv=false,shared_readonly=false,fuse_epilogues=false;
    bool vector_gemv=false,multi_row_gemv=false,dynamic_attention=false;
    bool graph=false;
    bool fuse_graph=false;
    bool fuse_attention=true;
    bool multi_attention=true;
    bool wide_auto=true;
    bool fuse_projection_activation=true;
    bool grouped_warp_reduction=false;
    bool grouped_compact_decode=false;
    bool grouped_pair_values=false;
    bool tune_gemv=false;
    bool group_contiguous_q8=false; // opt-in symbolic grouping before JIT/graph compilation
    bool audio_f32_tiles=false;

    size_t graph_cache_limit=16;
};
struct projection_chunk {uint32_t first,blocks;};
struct projection_plan {
    projection_route route;
    uint32_t token_tile,output_tile,threads;
    std::vector<projection_chunk> chunks;
};
inline projection_plan plan_projection(q4_geometry s,dtype type,execution_options opts={},bool tensor_capable=false,bool wide_capable=false){
    (void)format_of(type);
    if(!s.m||!s.n||!s.k||s.k%format_of(type).values||
        uint64_t(s.m)*s.n>max_work||uint64_t(s.m)*s.k>max_work||
        uint64_t(s.n)*s.k>max_work||!opts.launch_mac_budget||opts.launch_mac_budget>max_work)
        throw std::invalid_argument("packed projection geometry or launch budget");
    projection_plan p{projection_route::generic,1,1,128,{}};
    if(opts.projection==projection_policy::tensor_fp16||opts.projection==projection_policy::tensor_shared){
        if(!tensor_capable||s.m%16||s.n%16||s.k%16)
            throw std::invalid_argument("explicit FP16 Tensor Core projection requires 16-aligned dimensions and WMMA");
        const bool shared=opts.projection==projection_policy::tensor_shared;
        if(shared&&s.m%32)throw std::invalid_argument("shared WMMA requires M divisible by 32");
        p={projection_route::tensor_fp16,shared?32u:16u,16,shared?64u:32u,{}};
    }else if(opts.projection==projection_policy::specialized_gemv||(opts.projection==projection_policy::automatic&&s.m==1&&(type==dtype::q4_k||type==dtype::q6_k))){
        if(s.m!=1||(type!=dtype::q4_k&&type!=dtype::q6_k))throw std::invalid_argument("specialized GEMV geometry/format");
        p={projection_route::specialized_gemv,1,1,256,{}};
    }else if(opts.projection==projection_policy::tiled8||opts.projection==projection_policy::tiled16){
        p={projection_route::tiled,opts.projection==projection_policy::tiled8?8u:16u,1,128,{}};
    }else if(opts.projection==projection_policy::tiled||(opts.projection==projection_policy::automatic&&s.m>=4&&uint64_t(s.k)*4<=opts.launch_mac_budget)){
        uint32_t tile=4;
        if(opts.projection==projection_policy::automatic&&opts.wide_auto&&wide_capable){
            // Conservative initial policy from the measured RTX 5080 runs.
            // Explicit policies and validated tuning profiles can override it.
            if(s.m>=16&&s.m<=32&&uint64_t(s.k)*16<=opts.launch_mac_budget)tile=16;
            else if(s.m>=8&&uint64_t(s.k)*8<=opts.launch_mac_budget)tile=8;
        }
        p={projection_route::tiled,tile,1,128,{}};
    }else if(opts.projection!=projection_policy::automatic&&opts.projection!=projection_policy::generic)
        throw std::invalid_argument("unknown projection policy");
    uint64_t cost=uint64_t(p.token_tile)*p.output_tile*s.k;
    if(cost>opts.launch_mac_budget)throw std::length_error("one projection tile exceeds launch budget");
    uint64_t blocks=(uint64_t(s.m)+p.token_tile-1)/p.token_tile*((uint64_t(s.n)+p.output_tile-1)/p.output_tile);
    uint64_t per=std::min<uint64_t>(opts.launch_mac_budget/cost,1u<<20);
    if((blocks+per-1)/per>65536)throw std::length_error("projection partition count");
    for(uint64_t at=0;at<blocks;at+=per)p.chunks.push_back({uint32_t(at),uint32_t(std::min(per,blocks-at))});
    return p;
}
}
