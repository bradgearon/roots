#pragma once
#include "container-assembly.h"

namespace roots::memory::container_assembly {
// Conservative barrier waves. This is a dependency plan, not asynchronous
// dispatch. Keep allocation/free order globally to preserve the byte budget.
struct access_span {std::string object;uint64_t offset,length;bool write;};
inline std::vector<access_span> accesses(const command& c){
    switch(c.code){
    case op::acquire_write:case op::commit:case op::alloc:case op::free:case op::acquire:case op::release:case op::publish:case op::destroy:return {{c.x,0,UINT64_MAX,true}};
    case op::fill:case op::exec:return {{c.x,c.offset,c.size,true}};
    case op::check:case op::sum:return {{c.x,c.offset,c.size,false}};
    case op::reduce_reg:return {{c.x,c.offset,c.size,false},{"$reg"+std::to_string(c.rd),0,8,true}};
    case op::reg_add:return {{"$reg"+std::to_string(c.ra),0,8,false},{"$reg"+std::to_string(c.rb),0,8,false},{"$reg"+std::to_string(c.rd),0,8,true}};
    case op::exec_reg:return {{c.x,c.offset,c.size,true},{"$reg"+std::to_string(c.ra),0,8,false}};
    case op::return_reg:case op::check_reg:return {{"$reg"+std::to_string(c.ra),0,8,false}};
    case op::gemm:return {{c.x,0,c.shape.a_bytes(),false},{c.y,0,c.shape.b_bytes(),false},{c.z,0,c.shape.c_bytes(),true}};
    }
    throw std::invalid_argument("invalid command");
}
inline bool conflicts(const access_span& a,const access_span& b){
    if(a.object!=b.object||(!a.write&&!b.write))return false;
    return a.offset<=b.offset?b.offset-a.offset<a.length:a.offset-b.offset<b.length;
}
struct graph_plan {std::vector<std::size_t> wave;std::size_t waves=0,max_width=0;};
inline graph_plan graph(const plan& p){
    if(p.commands.size()>max_commands)throw std::length_error("graph command limit");
    graph_plan g;g.wave.reserve(p.commands.size());
    std::vector<std::vector<access_span>> spans;spans.reserve(p.commands.size());
    std::vector<std::size_t> widths;
    std::size_t lifecycle=0;bool has_lifecycle=false;
    for(std::size_t i=0;i<p.commands.size();++i){
        auto current=accesses(p.commands[i]);std::size_t w=0;
        const auto code=p.commands[i].code;
        const bool life=code==op::acquire_write||code==op::commit||code==op::alloc||code==op::free||code==op::acquire||code==op::release||code==op::publish||code==op::destroy;
        if((code==op::commit||code==op::publish||code==op::destroy)&&!widths.empty())w=widths.size();
        if(life&&has_lifecycle)w=std::max(w,lifecycle+1);
        for(std::size_t j=0;j<i;++j){
            bool hazard=false;
            for(const auto& a:current)for(const auto& b:spans[j])if(conflicts(a,b))hazard=true;
            if(hazard)w=std::max(w,g.wave[j]+1);
        }
        if(life){lifecycle=w;has_lifecycle=true;}
        g.wave.push_back(w);spans.push_back(std::move(current));
        if(widths.size()<=w)widths.resize(w+1);
        g.max_width=std::max(g.max_width,++widths[w]);
    }
    g.waves=widths.size();return g;
}
}
