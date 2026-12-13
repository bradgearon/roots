#pragma once
#include "tensor-subgraph.h"
namespace roots::memory::compute::tensor {
// GGML b11960 metadata; owner supplies authorized resident byte ranges.
inline dtype ggml_dtype(int type){
    switch(type){
    case 0:return dtype::f32;case 1:return dtype::f16;
    case 2:return dtype::q4_0;case 3:return dtype::q4_1;
    case 6:return dtype::q5_0;case 7:return dtype::q5_1;
    case 8:return dtype::q8_0;case 10:return dtype::q2_k;
    case 11:return dtype::q3_k;case 12:return dtype::q4_k;
    case 13:return dtype::q5_k;case 14:return dtype::q6_k;
    default:throw std::invalid_argument("unsupported GGML type");
    }
}
struct ggml_tensor_metadata {int type;std::array<int64_t,4> ne;std::array<uint64_t,4> nb;range resident;};
inline view lower_ggml_view(const ggml_tensor_metadata& x){
    auto type=ggml_dtype(x.type);
    if(x.ne[0]<=0||x.ne[1]<=0||x.ne[2]!=1||x.ne[3]!=1)
        throw std::invalid_argument("GGML lowering requires rank-2 geometry");
    uint64_t cols=uint64_t(x.ne[0]),rows=uint64_t(x.ne[1]);
    if(cols>max_work||rows>max_work/cols)throw std::length_error("GGML tensor extent");
    uint64_t unit=is_quantized(type)?format_of(type).bytes:element_bytes(type);
    if(x.nb[0]!=unit||x.nb[1]!=storage_bytes(type,cols))
        throw std::invalid_argument("GGML padded or strided view unsupported");
    view v{x.resident,type,2,{rows,cols,0,0}};(void)v.elements();return v;
}
enum class ggml_node_kind {mul_mat,add,mul,sub,div,scale,rms_norm,softmax,silu,relu,copy,gelu,tanh};
struct ggml_node {ggml_node_kind kind;uint16_t dst,src0,src1=none;float param=0;};
inline instruction lower_ggml_node(const program& p,const ggml_node& n){
    switch(n.kind){
    case ggml_node_kind::mul_mat:{
        const auto& w=reg(p,n.src0);const auto& a=reg(p,n.src1);
        if(a.type!=dtype::f32)throw std::invalid_argument("GGML activation type");
        if(is_quantized(w.type))return {op::matmul_quantized,n.dst,n.src1,n.src0};
        if(w.type==dtype::f32)return {op::matmul_f32_t,n.dst,n.src1,n.src0};
        throw std::invalid_argument("GGML mixed dense projection unsupported");
    }
    case ggml_node_kind::add:return {op::add,n.dst,n.src0,n.src1};
    case ggml_node_kind::mul:return {op::mul,n.dst,n.src0,n.src1};
    case ggml_node_kind::sub:return {op::sub,n.dst,n.src0,n.src1};
    case ggml_node_kind::div:return {op::div,n.dst,n.src0,n.src1};
    case ggml_node_kind::scale:return {op::scale,n.dst,n.src0,none,n.param};
    case ggml_node_kind::rms_norm:return {op::rmsnorm,n.dst,n.src0,none,n.param};
    case ggml_node_kind::softmax:return {op::softmax,n.dst,n.src0};
    case ggml_node_kind::gelu:return {op::gelu,n.dst,n.src0};
    case ggml_node_kind::tanh:return {op::tanh,n.dst,n.src0};
    case ggml_node_kind::silu:return {op::silu,n.dst,n.src0};
    case ggml_node_kind::relu:return {op::relu,n.dst,n.src0};
    case ggml_node_kind::copy:return {op::copy,n.dst,n.src0};
    }
    throw std::invalid_argument("unsupported GGML node");
}
inline program lower_ggml_subgraph(const std::vector<ggml_tensor_metadata>& tensors,
        const std::vector<ggml_node>& nodes,uint64_t budget=max_work){
    if(tensors.size()>max_registers||nodes.size()>max_instructions)throw std::length_error("GGML graph size");
    program p;p.work_budget=budget;
    for(const auto& t:tensors)p.registers.push_back(lower_ggml_view(t));
    for(const auto& n:nodes)p.code.push_back(lower_ggml_node(p,n));
    (void)validate(p);return p;
}
}
