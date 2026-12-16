#pragma once
// Shared model metadata, distinct from actual kernel eligibility.
#include "gguf.h"
#include <cstdint>
#include <string>
#include <string_view>
namespace roots::model {
enum class Topology { dense_candidate, routed, unknown };
inline constexpr Topology classify(bool valid,unsigned experts,bool routed) noexcept {
    return !valid?Topology::unknown:experts||routed?Topology::routed:Topology::dense_candidate;
}
static_assert(classify(true,0,false)==Topology::dense_candidate);
static_assert(classify(true,8,false)==Topology::routed);
static_assert(classify(true,0,true)==Topology::routed);
static_assert(classify(false,0,false)==Topology::unknown);
struct Structure {
    std::string architecture;
    unsigned blocks=0,experts=0;
    Topology topology=Topology::unknown;
};
inline Structure describe(const gguf_context* meta){
    Structure s;
    const auto arch=gguf_find_key(meta,"general.architecture");
    if(arch<0||gguf_get_kv_type(meta,arch)!=GGUF_TYPE_STRING)return s;
    s.architecture=gguf_get_val_str(meta,arch);
    const auto key=gguf_find_key(meta,(s.architecture+".block_count").c_str());
    if(key>=0&&gguf_get_kv_type(meta,key)==GGUF_TYPE_UINT32)s.blocks=gguf_get_val_u32(meta,key);
    const auto ex=gguf_find_key(meta,(s.architecture+".expert_count").c_str());
    const bool valid=ex<0||gguf_get_kv_type(meta,ex)==GGUF_TYPE_UINT32;
    if(ex>=0&&valid)s.experts=gguf_get_val_u32(meta,ex);
    bool routed=false;
    for(int64_t i=0;i<gguf_get_n_tensors(meta);++i){
        const std::string_view name=gguf_get_tensor_name(meta,i);
        if(name.find("_exps")!=std::string_view::npos||name.find("expert")!=std::string_view::npos||
           name.find("ffn_gate_inp")!=std::string_view::npos)routed=true;
    }
    s.topology=classify(valid,s.experts,routed);return s;
}
}
