#pragma once
// The pageable kernel contract is defined by metadata and tensor geometry,
// not the name of an architecture. Keep unsupported types fully backed.
#include "gguf.h"
#include "../rax-plan.h"
#include "../routed-projection-inventory.h"
#include <string>
#include <string_view>
namespace roots::rax2::routed_connector {
inline constexpr unsigned max_experts=runtime::max_routed_experts,max_active_experts=runtime::max_routed_slots;
inline unsigned route_slots(const gguf_context* meta){
    const auto a=gguf_find_key(meta,"general.architecture");
    if(a<0||gguf_get_kv_type(meta,a)!=GGUF_TYPE_STRING)return 0;
    const auto k=gguf_find_key(meta,(std::string(gguf_get_val_str(meta,a))+".expert_used_count").c_str());
    return k>=0&&gguf_get_kv_type(meta,k)==GGUF_TYPE_UINT32?gguf_get_val_u32(meta,k):0;
}
inline bool projection_name(std::string_view name){
    const auto r=routed_inventory::role(name);
    return r!=routed_inventory::Role::other&&r!=routed_inventory::Role::down;
}
inline bool accepts(const gguf_context* meta,int64_t index,bool extended=false){
    if(index<0)return false;
    const auto* ne=gguf_get_tensor_ne(meta,index);
    const auto type=gguf_get_tensor_type(meta,index);
    const auto slots=route_slots(meta);
    const auto name=std::string_view(gguf_get_tensor_name(meta,index));
    const auto role=routed_inventory::role(name);
    const bool name_ok=extended?role!=routed_inventory::Role::other:projection_name(name);
    const bool type_ok=extended?runtime::routed_quant_supported(unsigned(type)):
        (type==GGML_TYPE_Q4_K||type==GGML_TYPE_Q5_K);
    const unsigned block=(type==GGML_TYPE_Q4_K||type==GGML_TYPE_Q5_K||type==GGML_TYPE_Q6_K)?256:32;
    return name_ok&&ne&&type_ok&&ne[0]>0&&ne[0]<=65536&&ne[0]%block==0&&
        ne[1]>0&&ne[1]<=65536&&ne[2]>0&&ne[2]<=1024&&ne[3]==1&&
        slots&&slots<=max_active_experts&&slots<=ne[2];
}
inline std::string gate_up_name(unsigned layer){
    return "blk."+std::to_string(layer)+".ffn_gate_up_exps.weight";
}
}
