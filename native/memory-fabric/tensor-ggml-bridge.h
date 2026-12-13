#pragma once
// Optional actual GGML tensor adapter. Caller selects a supported,
 // topologically ordered subgraph and resolves its authorized Fabric ranges.
#include "tensor-ggml-lowering.h"
#include <ggml.h>
#include <map>
namespace roots::memory::compute::tensor {
static_assert(GGML_TYPE_Q2_K==10&&GGML_TYPE_Q4_K==12&&GGML_TYPE_Q6_K==14&&GGML_TYPE_Q8_0==8,"GGML type IDs changed");
template<class Resolve> program lower_native_ggml_nodes(const std::vector<const ggml_tensor*>& nodes,
        Resolve resolve,uint64_t budget=max_work){
    if(nodes.size()>max_instructions)throw std::length_error("GGML graph node count");
    std::map<const ggml_tensor*,uint16_t> ids;
    std::map<const ggml_tensor*,size_t> positions;
    for(size_t j=0;j<nodes.size();++j)
        if(!nodes[j]||!positions.emplace(nodes[j],j).second)throw std::invalid_argument("duplicate GGML node");
    std::vector<ggml_tensor_metadata> tensors;std::vector<ggml_node> operations;
    auto get=[&](const ggml_tensor* t){
        if(!t)throw std::invalid_argument("missing GGML source");
        auto found=ids.find(t);if(found!=ids.end())return found->second;
        if(tensors.size()>=max_registers)throw std::length_error("GGML tensor register limit");
        ggml_tensor_metadata m{};m.type=int(t->type);m.resident=resolve(*t);
        for(unsigned i=0;i<4;++i){m.ne[i]=t->ne[i];m.nb[i]=t->nb[i];}
        auto index=uint16_t(tensors.size());tensors.push_back(m);ids.emplace(t,index);return index;
    };
    for(size_t j=0;j<nodes.size();++j){
        auto* t=nodes[j];if(t->op==GGML_OP_NONE)continue;
        auto source=[&](unsigned i){
            auto* a=t->src[i];auto it=positions.find(a);
            if(it!=positions.end()&&it->second>=j)throw std::invalid_argument("GGML graph order");
            return get(a);
        };
        auto param=[&](unsigned i){float f;std::memcpy(&f,&t->op_params[i],4);return f;};
        ggml_node n{};n.dst=get(t);n.src0=source(0);
        switch(t->op){
        case GGML_OP_MUL_MAT:
            if(t->op_params[0]!=GGML_PREC_DEFAULT&&t->op_params[0]!=GGML_PREC_F32)
                throw std::invalid_argument("GGML precision policy unsupported");
            n.kind=ggml_node_kind::mul_mat;n.src1=source(1);break;
        case GGML_OP_ADD:n.kind=ggml_node_kind::add;n.src1=source(1);break;
        case GGML_OP_MUL:n.kind=ggml_node_kind::mul;n.src1=source(1);break;
        case GGML_OP_SUB:n.kind=ggml_node_kind::sub;n.src1=source(1);break;
        case GGML_OP_DIV:n.kind=ggml_node_kind::div;n.src1=source(1);break;
        case GGML_OP_SCALE:
            if(param(1)!=0)throw std::invalid_argument("GGML scale bias unsupported");
            n.kind=ggml_node_kind::scale;n.param=param(0);break;
        case GGML_OP_RMS_NORM:n.kind=ggml_node_kind::rms_norm;n.param=param(0);break;
        case GGML_OP_SOFT_MAX:
            if(t->src[1]||param(0)!=1||param(1)!=0)throw std::invalid_argument("GGML extended softmax unsupported");
            n.kind=ggml_node_kind::softmax;break;
        case GGML_OP_UNARY:
            if(t->op_params[0]==GGML_UNARY_OP_SILU)n.kind=ggml_node_kind::silu;
            else if(t->op_params[0]==GGML_UNARY_OP_GELU)n.kind=ggml_node_kind::gelu;
            else if(t->op_params[0]==GGML_UNARY_OP_TANH)n.kind=ggml_node_kind::tanh;
            else if(t->op_params[0]==GGML_UNARY_OP_RELU)n.kind=ggml_node_kind::relu;
            else throw std::invalid_argument("GGML unary unsupported");
            break;
        case GGML_OP_DUP:n.kind=ggml_node_kind::copy;break;
        default:throw std::invalid_argument("unsupported GGML graph node");
        }
        operations.push_back(n);
    }
    return lower_ggml_subgraph(tensors,operations,budget);
}
}
