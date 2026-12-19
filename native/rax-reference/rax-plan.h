#pragma once
// Hardware-neutral geometry/route contract of the current RAX runner.
// Device submission and workspace ownership remain backend-specific.
#include <cstdint>
#include <cstddef>
#include <limits>
namespace roots::rax2::runtime {
enum class Route : std::uint32_t { fp32=0, digit8=1, digit8_residual=2, q8_1_compat=3, q8_1_ordered=4, q8_1_shared=5, q8_1_paired=6 };
struct Plan {
    std::uint32_t type{}, rows{}, cols{}, experts{};
    Route route{};
    std::uint32_t group_width{}, group_count{}, packed_words{};
    std::size_t expert_bytes{}, weight_bytes{}, workspace_bytes{};
    std::size_t high_offset{}, low_offset{}, scale_offset{};
    bool operator==(const Plan& p) const noexcept {
        return type==p.type&&rows==p.rows&&cols==p.cols&&experts==p.experts&&
            route==p.route&&group_width==p.group_width&&group_count==p.group_count&&
            packed_words==p.packed_words&&expert_bytes==p.expert_bytes&&
            weight_bytes==p.weight_bytes&&workspace_bytes==p.workspace_bytes&&
            high_offset==p.high_offset&&low_offset==p.low_offset&&scale_offset==p.scale_offset;
    }
    bool operator!=(const Plan& p) const noexcept {return !(*this==p);}
};

// Expert IDs are signed int32 on the GGML graph. CUDA's grid Y
// dimension limits simultaneously dispatched slots, not the number
// of experts in an immutable bank or projections in a model.
inline constexpr std::uint32_t max_routed_experts=std::uint32_t(INT32_MAX);
inline constexpr std::uint32_t max_routed_slots=65535u;
// Common arithmetic capability; live layout and backend ownership
// remain independent admission checks.
inline constexpr bool routed_quant_supported(std::uint32_t type) noexcept {
    return type==6||type==8||type==12||type==13||type==14;
}
inline constexpr Route routed_quant_route(std::uint32_t type) noexcept {
    return type==12||type==13?Route::q8_1_shared:Route::q8_1_ordered;
}
inline constexpr bool plan_shared_policy(Route r){return r==Route::q8_1_shared||r==Route::q8_1_paired;}
inline constexpr bool plan_q8_policy(Route r){return r==Route::q8_1_compat||r==Route::q8_1_ordered||plan_shared_policy(r);}
inline bool prepare_plan(Plan& out,std::uint32_t type,std::uint32_t rows,std::uint32_t cols,std::uint32_t experts,Route route) noexcept {
    out={};
    unsigned block=32,stride=0,gw=32;
    switch(type){
        case 2:stride=18;break;case 3:stride=20;break;case 6:stride=22;break;
        case 7:stride=24;break;case 8:stride=34;break;
        case 12:block=256;stride=144;break;case 13:block=256;stride=176;break;
        case 14:block=256;stride=210;gw=16;break;default:return false;
    }
    if(!rows||rows>(experts==1?262144u:65536u)||!cols||cols>65536||cols%block||!experts||experts>max_routed_experts||
       (route!=Route::fp32&&route!=Route::digit8&&route!=Route::digit8_residual&&!plan_q8_policy(route)))return false;
    if(plan_shared_policy(route)&&type!=12&&type!=13)return false;
    if(plan_q8_policy(route)){
        if(!routed_quant_supported(type))return false;
        gw=32;
    }
    std::uint64_t one=std::uint64_t(rows)*(cols/block)*stride;
    if(one>std::numeric_limits<std::size_t>::max()/experts)return false;
    out.type=type;out.rows=rows;out.cols=cols;out.experts=experts;out.route=route;
    out.group_width=gw;out.group_count=cols/gw;out.packed_words=cols/4;
    out.expert_bytes=std::size_t(one);out.weight_bytes=out.expert_bytes*experts;
    if(plan_q8_policy(route)){
        out.scale_offset=cols;
        out.workspace_bytes=std::size_t(cols)+std::size_t(cols/32)*(2*sizeof(float));
        if(plan_shared_policy(route))out.workspace_bytes+=std::size_t(cols/32)*4*sizeof(std::int16_t);
    }else if(route!=Route::fp32){
        out.low_offset=route==Route::digit8_residual?cols:0;
        out.scale_offset=std::size_t(cols)*(route==Route::digit8_residual?2:1);
        out.workspace_bytes=out.scale_offset+std::size_t(out.group_count)*sizeof(float);
    }
    return true;
}
}
