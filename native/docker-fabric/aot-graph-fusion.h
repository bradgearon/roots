#pragma once
#include "execution-graph.h"

namespace roots::memory::container_assembly {
struct fusion_stats {size_t commands_removed=0,stages_removed=0;};
struct dead_stats {size_t commands_removed=0;};
// All checks, reductions, register observations and lifetime operations remain.
// Exact adjacent overwrites need no alias inference; a source-validated identity
// transform has no observable memory effect. Keep source expanded counts.
inline dead_stats eliminate_dead(plan& p){
    dead_stats stats;std::vector<command> out;out.reserve(p.commands.size());
    for(auto& c:p.commands){
        if(c.code==op::exec){auto f=affine_coefficients(c);if(f.mul==1&&!f.add){++stats.commands_removed;continue;}}
        while(c.code==op::fill&&!out.empty()){
            const auto& q=out.back();
            if((q.code==op::fill||q.code==op::exec)&&q.x==c.x&&q.offset==c.offset&&q.size==c.size&&q.chain==c.chain&&q.batch==c.batch){out.pop_back();++stats.commands_removed;}
            else break;
        }
        out.push_back(std::move(c));
    }
    p.commands=std::move(out);return stats;
}
// Within a graph, fuse adjacent transforms on exactly the same logical
// span. No observer, register dependency, allocation or assertion is crossed.
// Preserve source stage order and all bounds/ownership checks. The first
// command's stage can safely retire the combined transform because there
// was no intervening command; subsequent stage numbers may have gaps.
inline size_t graph_stages(const plan& p){
    size_t n=0,chain=0,stage=0;
    for(const auto& c:p.commands){
        if(c.chain&&(c.chain!=chain||c.stage!=stage))++n;
        chain=c.chain;stage=c.stage;
    }
    return n;
}
inline fusion_stats fuse_graphs(plan& p){
    fusion_stats stats;const auto old_stages=graph_stages(p);
    std::vector<command> out;out.reserve(p.commands.size());
    for(auto& c:p.commands){
        if(!out.empty()&&c.chain&&c.code==op::exec){
            auto& prev=out.back();
            if(prev.chain==c.chain&&prev.x==c.x&&prev.offset==c.offset&&prev.size==c.size&&
               prev.descriptor_count==c.descriptor_count&&(prev.code==op::exec||prev.code==op::fill)){
                const auto f=affine_coefficients(c);
                if(prev.code==op::fill)prev.value=f.apply(static_cast<uint32_t>(prev.value));
                else {
                    const auto g=affine_coefficients(prev);
                    prev.aot_instruction_count=instruction_count(prev)+instruction_count(c);
                    prev.aot_affine={uint32_t(g.mul*f.mul),uint32_t(g.add*f.mul+f.add)};
                    prev.instructions.clear();
                }
                ++stats.commands_removed;continue;
            }
        }
        out.push_back(std::move(c));
    }
    p.commands=std::move(out);stats.stages_removed=old_stages-graph_stages(p);return stats;
}
 // Mark, rather than delete, the reduction. The existing serial path
 // remains a correct fallback and the dependency plan retains both accesses.
 inline size_t mark_affine_reductions(plan& p){
     size_t count=0;
     for(size_t i=0;i+1<p.commands.size();++i){
         auto& a=p.commands[i];const auto& b=p.commands[i+1];
         if(a.code!=op::exec||b.code!=op::reduce_reg||!a.chain||a.chain!=b.chain||
            a.stage>=b.stage||a.x!=b.x||a.offset!=b.offset||a.size!=b.size||
            a.descriptor_count!=b.descriptor_count)continue;
         // Require each stage to contain only this command; no sibling
         // operation can be moved or share the destination register.
         if(i&&p.commands[i-1].chain==a.chain&&p.commands[i-1].stage==a.stage)continue;
         if(i+2<p.commands.size()&&p.commands[i+2].chain==b.chain&&p.commands[i+2].stage==b.stage)continue;
         a.aot_reduce_pair=true;++count;
     }
     return count;
 }
}
