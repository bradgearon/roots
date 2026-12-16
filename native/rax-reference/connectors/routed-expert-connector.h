#pragma once
// Routed model connector: the engine does not guess a model's expert
// storage or scheduling semantics. This is the qualified Gemma gate/up
// contract; unsupported routed tensors retain the fixed-resident adapter.
#include "gguf.h"
#include <string>
namespace roots::rax2::routed_connector {
inline constexpr unsigned active_experts=8;
inline constexpr unsigned expert_count=128;
inline constexpr unsigned input_columns=2816;
inline constexpr unsigned output_rows=1408;
inline bool accepts(const gguf_context* meta,int64_t index){
    if(index<0)return false;
    const auto* ne=gguf_get_tensor_ne(meta,index);
    return ne&&gguf_get_tensor_type(meta,index)==GGML_TYPE_Q4_K&&
        ne[0]==input_columns&&ne[1]==output_rows&&ne[2]==expert_count&&ne[3]==1;
}
inline std::string gate_up_name(unsigned layer){
    return "blk."+std::to_string(layer)+".ffn_gate_up_exps.weight";
}
}
