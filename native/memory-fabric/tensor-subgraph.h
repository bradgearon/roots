#pragma once
#include "tensor-assembly.h"
#include <algorithm>
#include <map>
#include <set>
namespace roots::memory::compute::tensor {
// Dependency graph over compiled passes. Edges preserve RAW, WAR, WAW
// hazards on actual byte intervals, even between different register IDs.
struct graph_node {pass instructions;std::vector<operand> ranges;std::vector<size_t> predecessors;size_t wave=0;};
struct subgraph {std::vector<graph_node> nodes;std::vector<std::vector<size_t>> waves;uint64_t work=0;};
inline bool conflict(const operand& a,const operand& b){
    return (a.mode!=access::read||b.mode!=access::read)&&overlaps(a.address,b.address);
}
// Shared byte-range dependency builder for tensor and mixed assembly nodes.
inline void append_dependency_node(subgraph& g,std::map<uint64_t,std::vector<size_t>>& history,graph_node node){
        std::set<size_t> candidates;
        for(auto a:node.ranges){auto h=history.find(a.address.object);if(h!=history.end())candidates.insert(h->second.begin(),h->second.end());}
        for(auto j:candidates){
            bool hazard=false;
            for(auto a:node.ranges)for(auto b:g.nodes[j].ranges)if(conflict(a,b))hazard=true;
            if(hazard){node.predecessors.push_back(j);node.wave=std::max(node.wave,g.nodes[j].wave+1);}
        }
        for(auto a:node.ranges){auto& h=history[a.address.object];if(h.empty()||h.back()!=g.nodes.size())h.push_back(g.nodes.size());}
        if(g.waves.size()<=node.wave)g.waves.resize(node.wave+1);
        g.waves[node.wave].push_back(g.nodes.size());g.nodes.push_back(std::move(node));
}
inline subgraph plan_subgraph(const program& p,bool fuse=true){
    auto compiled=compile(p,fuse);subgraph g;g.work=compiled.work;
    // Bound graph construction cost and dependency storage; large programs
    // continue to execute via the existing linear plan.
    if(compiled.passes.size()>(p.register_budget>max_registers?max_instructions:1024))throw std::length_error("subgraph pass limit");
    std::map<uint64_t,std::vector<size_t>> history;
    for(auto pass:compiled.passes){
        graph_node node;node.instructions=pass;
        for(size_t i=pass.first;i<pass.first+pass.count;++i){
            for(auto item:accesses(p,p.code[i])){
                bool found=false;
                for(auto& prior:node.ranges)if(prior.address.object==item.address.object&&
                    prior.address.offset==item.address.offset&&prior.address.bytes==item.address.bytes){
                    if(prior.mode!=item.mode)prior.mode=access::read_write;
                    found=true;break;
                }
                if(!found)node.ranges.push_back(item);
            }
        }
        append_dependency_node(g,history,std::move(node));
    }
    return g;
}
// Preserve each pass internally while scheduling independent passes by wave.
// The current executor consumes this linearized program on one stream.
// Waves are ready sets, not a claim of concurrent execution.
inline program schedule_subgraph(const program& p,bool fuse=true){
    auto g=plan_subgraph(p,fuse);
    program out;out.registers=p.registers;out.work_budget=p.work_budget;out.register_budget=p.register_budget;out.code.reserve(p.code.size());
    for(const auto& wave:g.waves)for(auto id:wave){
        const auto s=g.nodes[id].instructions;
        out.code.insert(out.code.end(),p.code.begin()+s.first,p.code.begin()+s.first+s.count);
    }
    (void)validate(out);return out;
}
inline void disjoint_scratch(const program& p,const std::vector<uint16_t>& read,const std::vector<uint16_t>& write){
    for(size_t i=0;i<write.size();++i){
        const auto& a=reg(p,write[i]);
        for(auto r:read)if(r!=none&&overlaps(a.address,reg(p,r).address))
            throw std::invalid_argument("subgraph scratch overlaps input");
        for(size_t j=0;j<i;++j)if(overlaps(a.address,reg(p,write[j]).address))
            throw std::invalid_argument("subgraph scratch overlaps another output");
    }
}
// A single resident feed-forward subgraph: normalized input, two independent
// quantized projections, SiLU gate, product, output projection, residual.
// All views are supplied by the owner; no implicit allocation or upload.
struct feed_forward_registers {uint16_t input,norm,gate_weight,up_weight,down_weight,gate,up,projected,output,norm_weight=none;};
inline void append_feed_forward(program& p,feed_forward_registers r,float epsilon=1e-5f){
    disjoint_scratch(p,{r.input,r.gate_weight,r.up_weight,r.down_weight,r.norm_weight},
        {r.norm,r.gate,r.up,r.projected,r.output});
    auto extra=std::vector<instruction>{
        {op::rmsnorm,r.norm,r.input,r.norm_weight,epsilon},
        {op::matmul_quantized,r.gate,r.norm,r.gate_weight},
        {op::matmul_quantized,r.up,r.norm,r.up_weight},
        {op::silu,r.gate,r.gate},
        {op::mul,r.gate,r.gate,r.up},
        {op::matmul_quantized,r.projected,r.gate,r.down_weight},
        {op::add,r.output,r.input,r.projected}};
    auto candidate=p;candidate.code.insert(candidate.code.end(),extra.begin(),extra.end());
    (void)validate(candidate);p=std::move(candidate);
}
// One head, explicit full score matrix, optional additive caller-provided mask.
// Q and K may already be rotated; V/K may be views into a resident KV cache.
// No hidden causal mask, head broadcasting, cache ownership or FlashAttention.
struct attention_registers {uint16_t q,k,v,scores,output,mask=none;};
inline void append_attention(program& p,attention_registers r){
    disjoint_scratch(p,{r.q,r.k,r.v,r.mask},{r.scores,r.output});
    auto& q=reg(p,r.q);
    if(q.rank!=2||!q.shape[1])throw std::invalid_argument("attention query shape");
    auto candidate=p;
    candidate.code.push_back({op::matmul_f32_t,r.scores,r.q,r.k});
    candidate.code.push_back({op::scale,r.scores,r.scores,none,1.0f/std::sqrt(float(q.shape[1]))});
    if(r.mask!=none)candidate.code.push_back({op::add,r.scores,r.scores,r.mask});
    candidate.code.push_back({op::softmax,r.scores,r.scores});
    candidate.code.push_back({op::matmul_f32,r.output,r.scores,r.v});
    (void)validate(candidate);p=std::move(candidate);
}
}
