#pragma once
#include "cognition-trace.h"
#include "ggml.h"

namespace roots::rax2::cognition {
// Inspect symbolic graph ancestry, not inferred execution or physical
// memory addresses. Iterative traversal avoids recursion depth limits.
// All IDs belong to the final prompt token, exactly like Event slots.
inline void capture_topology(Trace& trace,const ggml_tensor* root) {
    if(!trace.intervention.scan||!trace.prompt_tokens||trace.position!=trace.prompt_tokens-1||!root)return;
    constexpr std::size_t cap=8192;
    std::vector<const ggml_tensor*> pending{root};
    while(!pending.empty()){
        const auto* t=pending.back();pending.pop_back();
        const auto id=trace.tensor(t);
        if(!id){trace.graph_truncated=true;continue;}
        if(trace.graph_seen.find(id)!=trace.graph_seen.end())continue;
        if(trace.graph_nodes.size()>=cap){trace.graph_truncated=true;return;}
        trace.graph_seen.insert(id);
        Trace::GraphNode n;
        n.slot=id;n.op=unsigned(t->op);n.type=unsigned(t->type);n.name=t->name;
        const char* op=ggml_op_name(t->op);n.operation=op?op:"unknown";
        for(unsigned j=0;j<4;++j){n.shape[j]=t->ne[j];n.strides[j]=t->nb[j];}
        n.view_source=trace.tensor(t->view_src);n.view_offset=t->view_offs;
        auto parent=[&](const ggml_tensor* p){
            if(!p||p==t)return;
            const auto k=trace.tensor(p);
            if(!k){trace.graph_truncated=true;return;}
            n.parents.push_back(k);
            if(trace.graph_seen.find(k)==trace.graph_seen.end())pending.push_back(p);
        };
        for(int j=0;j<GGML_MAX_SRC;++j){
            n.source_slots.push_back(trace.tensor(t->src[j]));parent(t->src[j]);
        }
        // View ancestry may not appear as a normal source on every graph.
        if(t->view_src){
            bool found=false;
            for(int j=0;j<GGML_MAX_SRC;++j)found|=t->src[j]==t->view_src;
            if(!found)parent(t->view_src);
        }
        trace.graph_nodes.push_back(std::move(n));
    }
}
}
