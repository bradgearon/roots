#pragma once
#include "tensor-assembly.h"
#include <algorithm>
#include <string_view>
#include <charconv>
namespace roots::memory::compute::tensor {
// The full program is bounded independently from individual kernel launches.
enum class projection_policy { automatic, generic, tiled, tensor_fp16, tiled8, tiled16, tensor_shared, specialized_gemv };
enum class projection_route { generic, specialized_gemv, tiled, tensor_fp16 };
// A numerical policy, separate from geometry/launch planning. Selecting
// packed activations is explicit: it must never silently change FP32 input
// semantics. The native RAX runtime supplies the actual kernel implementation.
enum class rax_projection_policy { off, fp32, digit8, digit8_residual, q8_1_compat, q8_1_ordered };
inline const char* rax_projection_name(rax_projection_policy p){
    switch(p){
        case rax_projection_policy::off:return "off";
        case rax_projection_policy::fp32:return "fp32";
        case rax_projection_policy::digit8:return "digit8";
        case rax_projection_policy::digit8_residual:return "digit8_residual";
        case rax_projection_policy::q8_1_compat:return "q8_1_compat";
        case rax_projection_policy::q8_1_ordered:return "q8_1_ordered";
    }
    throw std::invalid_argument("unknown RAX projection policy");
}
inline rax_projection_policy parse_rax_projection(std::string_view name){
    for(auto p:{rax_projection_policy::off,rax_projection_policy::fp32,rax_projection_policy::digit8,
                rax_projection_policy::digit8_residual,rax_projection_policy::q8_1_compat,rax_projection_policy::q8_1_ordered})
        if(name==rax_projection_name(p))return p;
    throw std::invalid_argument("unknown RAX projection policy");
}
inline bool rax_q8_eligible(q4_geometry s,dtype type,rax_projection_policy policy,uint64_t budget){
    return policy!=rax_projection_policy::off&&type==dtype::q8_0&&s.m==1&&s.n&&s.n<=65536&&
           s.k&&s.k<=65536&&s.k%32==0&&uint64_t(s.n)*s.k<=budget;
}
// Exact shape overrides are explicit, not automatically promoted by a
// synthetic benchmark. N x K denotes output rows by input columns.
struct rax_shape_rule { uint32_t n,k; rax_projection_policy policy; };
inline std::vector<rax_shape_rule> parse_rax_shape_rules(std::string_view input){
    std::vector<rax_shape_rule> rules;
    auto number=[](std::string_view s){
        uint32_t n=0;auto r=std::from_chars(s.data(),s.data()+s.size(),n);
        if(s.empty()||r.ec!=std::errc{}||r.ptr!=s.data()+s.size()||!n||n>65536)
            throw std::invalid_argument("RAX shape dimension");
        return n;
    };
    while(!input.empty()){
        auto end=input.find(',');auto item=input.substr(0,end);
        auto x=item.find('x'),eq=item.find('=');
        if(x==std::string_view::npos||eq==std::string_view::npos||x>=eq||rules.size()>=256)
            throw std::invalid_argument("RAX rule expects NxK=route");
        rax_shape_rule rule{number(item.substr(0,x)),number(item.substr(x+1,eq-x-1)),parse_rax_projection(item.substr(eq+1))};
        if(rule.k%32)throw std::invalid_argument("RAX Q8 input columns must be block aligned");
        for(auto r:rules)if(r.n==rule.n&&r.k==rule.k)throw std::invalid_argument("duplicate RAX shape rule");
        rules.push_back(rule);
        if(end==std::string_view::npos)break;
        input.remove_prefix(end+1);
        if(input.empty())throw std::invalid_argument("trailing RAX rule delimiter");
    }
    return rules;
}
inline rax_projection_policy select_rax_projection(q4_geometry s,dtype type,rax_projection_policy fallback,
        const std::vector<rax_shape_rule>& rules){
    if(type!=dtype::q8_0||s.m!=1)return rax_projection_policy::off;
    for(auto r:rules)if(r.n==s.n&&r.k==s.k)return r.policy;
    return fallback;
}
inline bool rax_reusable_activation(rax_projection_policy p){
    return p==rax_projection_policy::digit8||p==rax_projection_policy::digit8_residual||
           p==rax_projection_policy::q8_1_compat||p==rax_projection_policy::q8_1_ordered;
}
// Output dimensions may differ; every candidate must commute with EVERY
// earlier group member. The input view and its contents remain unchanged.
inline bool rax_group_compatible(const program& p,const instruction& a,const instruction& b){
    if(!quantized_matmul(a.code)||!quantized_matmul(b.code)||
       reg(p,a.b).type!=dtype::q8_0||reg(p,b.b).type!=dtype::q8_0||
       !same_view(reg(p,a.a),reg(p,b.a)))return false;
    const auto x=quant_geometry(p,a),y=quant_geometry(p,b);
    if(x.m!=1||y.m!=1||x.k!=y.k)return false;
    for(auto u:accesses(p,a))for(auto v:accesses(p,b))
        if((u.mode!=access::read||v.mode!=access::read)&&overlaps(u.address,v.address))return false;
    return true;
}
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
    rax_projection_policy rax_projection=rax_projection_policy::off;
    std::vector<rax_shape_rule> rax_shape_rules;
    unsigned rax_group_limit=8;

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
