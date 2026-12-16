#pragma once
#include "tensor-matrix-plan.h"
namespace roots::memory::compute::tensor {
// AOT/JIT shared symbolic lowering. Adjacent independent single-token
// Q8 projections can become one projection when both packed weights and
// output rows are contiguous views of the same respective allocations.
// No copies, arithmetic conversion, pointer identities or new storage.
// The owning loader may arrange these layouts before compilation.
struct projection_group_result {program graph;size_t groups=0,removed=0;};
// Optional route-aware mode: only coalesce when all constituent shapes
// AND the resulting packed shape select the identical RAX arithmetic.
// Native fused gate/up and explicit mixed-shape overrides stay intact.
inline projection_group_result lower_contiguous_q8_groups(const program& p,bool preserve_gated=false,
        const execution_options* rax=nullptr){
    (void)validate(p);
    projection_group_result result{p};auto& out=result.graph;
    out.code.clear();
    for(size_t i=0;i<p.code.size();){
        const auto first=p.code[i];
        if(first.code!=op::matmul_quantized||reg(p,first.b).type!=dtype::q8_0||
           reg(p,first.a).shape[0]!=1){
            out.code.push_back(first);++i;continue;
        }
        // Preserve the two-projection + SiLU + multiply pattern for the
        // executor's existing fused gate kernel instead of merging it away.
        if(preserve_gated&&i+3<p.code.size()){
            const auto& up=p.code[i+1];const auto& silu=p.code[i+2];const auto& mul=p.code[i+3];
            if(quantized_matmul(up.code)&&same_view(reg(p,first.a),reg(p,up.a))&&
               same_shape(reg(p,first.dst),reg(p,up.dst))&&silu.code==op::silu&&
               silu.dst==first.dst&&silu.a==first.dst&&mul.code==op::mul&&
               mul.dst==first.dst&&mul.a==first.dst&&mul.b==up.dst){
                out.code.insert(out.code.end(),p.code.begin()+i,p.code.begin()+i+4);i+=4;continue;
            }
        }
        auto w=reg(p,first.b),d=reg(p,first.dst);size_t end=i+1;
        auto input=reg(p,first.a);
        while(end<p.code.size()&&end-i<(rax?std::min(rax->rax_group_limit,8u):8u)){
            auto next=p.code[end];
            if(next.code!=first.code||next.matrix!=first.matrix||next.imm!=first.imm||
               !same_view(input,reg(p,next.a)))break;
            auto nw=reg(p,next.b),nd=reg(p,next.dst);
            if(nw.type!=w.type||nw.shape[1]!=w.shape[1]||nd.shape[0]!=1||
               nw.address.object!=w.address.object||nd.address.object!=d.address.object||
               nw.address.offset!=w.address.offset+w.address.bytes||
               nd.address.offset!=d.address.offset+d.address.bytes||
               overlaps(nd.address,input.address)||overlaps(nd.address,w.address)||
               overlaps(d.address,nw.address)||
               nw.elements()>max_work-w.elements())break;
            if(rax){
                auto shape=quant_geometry(p,first),other=quant_geometry(p,next);
                auto policy=select_rax_projection(shape,w.type,rax->rax_projection,rax->rax_shape_rules);
                auto combined=shape;combined.n=uint32_t(w.shape[0]+nw.shape[0]);
                if(!rax_reusable_activation(policy)||
                   select_rax_projection(other,nw.type,rax->rax_projection,rax->rax_shape_rules)!=policy||
                   select_rax_projection(combined,w.type,rax->rax_projection,rax->rax_shape_rules)!=policy||
                   !rax_q8_eligible(combined,w.type,policy,rax->launch_mac_budget))break;
            }
            w.address.bytes+=nw.address.bytes;w.shape[0]+=nw.shape[0];
            d.address.bytes+=nd.address.bytes;d.shape[1]+=nd.shape[1];++end;
        }
        if(end-i<2||out.registers.size()+2>out.register_budget||
           out.registers.size()+2>=none){out.code.push_back(first);++i;continue;}
        auto wi=uint16_t(out.registers.size());out.registers.push_back(w);
        auto di=uint16_t(out.registers.size());out.registers.push_back(d);
        auto merged=first;merged.b=wi;merged.dst=di;out.code.push_back(merged);
        ++result.groups;result.removed+=end-i-1;i=end;
    }
    (void)validate(out);return result;
}
}
