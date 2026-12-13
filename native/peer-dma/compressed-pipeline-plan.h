#pragma once
#include "compressed-route-plan.h"

namespace roots::peer_dma::compressed {
// Bounded plan for streaming one immutable logical range through a
// ring of explicitly reserved endpoint ranges. This is a serial-engine
// cost model and dependency DAG, NOT an asynchronous DMA executor.
inline constexpr size_t no_event=(std::numeric_limits<size_t>::max)();
enum class event_kind {transfer,verify_publish,execute};
struct slot {
    size_t destination;
    std::vector<size_t> relays;
};
struct pipeline_policy {
    uint64_t chunk_bytes=0;
    size_t resource_count=0;
    // Each qualified directional edge belongs to a resource. Edges
    // sharing a disk, copy engine or other bottleneck must share an ID.
    std::vector<size_t> link_resource;
    size_t verify_resource=0,compute_resource=0;
    double verify_fixed_us=0,verify_us_per_byte=0;
    double compute_fixed_us=0,compute_us_per_byte=0;
};
struct scheduled_event {
    event_kind kind;
    size_t chunk,slot_index,resource,edge;
    uint64_t source_delta,bytes;
    double start_us,end_us;
    std::vector<size_t> dependencies;
};
struct pipeline_plan {
    std::vector<scheduled_event> events;
    double makespan_us=0,serial_work_us=0;
    uint64_t useful_bytes=0,moved_bytes=0,host_boundary_bytes=0,dma_bytes=0;
    size_t chunks=0;
};
namespace pipeline_detail {
struct resource_state {
    std::vector<double> available;
    std::vector<size_t> last;
    explicit resource_state(size_t n):available(n,0),last(n,no_event){}
};
inline void add_dep(std::vector<size_t>& deps,size_t e){
    if(e!=no_event&&std::find(deps.begin(),deps.end(),e)==deps.end())deps.push_back(e);
}
struct trial {
    resource_state resources;
    std::vector<scheduled_event> events;
    path route;
    size_t selected=0,finish_id=no_event;
    double finish=0;
    explicit trial(const resource_state& r):resources(r){}
};
inline double finish_time(size_t id,const std::vector<scheduled_event>& previous,const std::vector<scheduled_event>& local){
    return id<previous.size()?previous[id].end_us:local.at(id-previous.size()).end_us;
}
inline size_t append(trial& t,const std::vector<scheduled_event>& previous,scheduled_event e,double duration,size_t dependency){
    if(!std::isfinite(duration)||duration<0)throw std::invalid_argument("compressed pipeline duration");
    add_dep(e.dependencies,dependency);
    add_dep(e.dependencies,t.resources.last.at(e.resource));
    e.start_us=t.resources.available.at(e.resource);
    for(size_t d:e.dependencies)e.start_us=std::max(e.start_us,finish_time(d,previous,t.events));
    e.end_us=e.start_us+duration;
    if(!std::isfinite(e.end_us))throw std::invalid_argument("compressed pipeline makespan");
    const size_t id=previous.size()+t.events.size();
    t.resources.available[e.resource]=e.end_us;t.resources.last[e.resource]=id;
    t.events.push_back(std::move(e));return id;
}
}
inline pipeline_plan plan_pipeline(const topology& t,size_t source,uint64_t total,
                                   const std::vector<slot>& slots,const pipeline_policy& policy){
    const auto n=t.size();
    if(source>=n||!total||total>max_transfer||!policy.chunk_bytes||
       policy.chunk_bytes>max_transfer||slots.empty()||slots.size()>8||
       !policy.resource_count||policy.resource_count>64||
       policy.link_resource.size()!=t.link_count()||
       policy.verify_resource>=policy.resource_count||policy.compute_resource>=policy.resource_count)
        throw std::invalid_argument("compressed pipeline geometry");
    for(auto r:policy.link_resource)if(r>=policy.resource_count)throw std::invalid_argument("compressed pipeline resource");
    for(double cost:{policy.verify_fixed_us,policy.verify_us_per_byte,policy.compute_fixed_us,policy.compute_us_per_byte})
        if(!std::isfinite(cost)||cost<0)throw std::invalid_argument("compressed pipeline cost");
    const auto& src=t.node(source);
    if(!contains(src.storage,src.location(),total,false))throw std::invalid_argument("compressed pipeline source extent");
    const auto window=std::min(total,policy.chunk_bytes);
    const auto count=1+(total-1)/policy.chunk_bytes;
    if(count>4096)throw std::invalid_argument("compressed pipeline chunk limit");
    std::vector<size_t> reservations;
    std::vector<std::vector<bool>> masks;
    for(const auto& s:slots){
        if(s.destination>=n||s.destination==source||
           (t.node(s.destination).storage.space!=address_space::device_memory&&
            t.node(s.destination).storage.space!=address_space::system_memory))
            throw std::invalid_argument("compressed pipeline execution endpoint");
        std::vector<bool> mask(n,false);
        auto reserve=[&](size_t i){
            if(i>=n||i==source)throw std::invalid_argument("compressed pipeline reservation");
            const auto& p=t.node(i);
            if(!contains(p.storage,p.location(),window,true)||!contains(p.storage,p.location(),window,false)||
               ranges_overlap(src.location(),total,p.location(),window))
                throw std::invalid_argument("compressed pipeline reserved range");
            for(size_t other:reservations)
                if(ranges_overlap(p.location(),window,t.node(other).location(),window))
                    throw std::invalid_argument("compressed pipeline aliased slots");
            reservations.push_back(i);
        };
        reserve(s.destination);
        for(size_t i:s.relays){
            if(i>=n||!t.node(i).relay)throw std::invalid_argument("compressed pipeline unreserved relay");
            reserve(i);mask[i]=true;
        }
        masks.push_back(std::move(mask));
    }
    using namespace pipeline_detail;
    pipeline_plan out;
    resource_state state(policy.resource_count);
    std::vector<size_t> last_consumer(slots.size(),no_event);
    size_t prior_compute=no_event;
    for(uint64_t offset=0;offset<total;){
        const uint64_t bytes=std::min(policy.chunk_bytes,total-offset);
        std::optional<trial> best;
        for(size_t j=0;j<slots.size();++j){
            auto p=t.plan({source,slots[j].destination,bytes,offset,0},&masks[j]);
            if(!p||p->links.empty())continue;
            trial q(state);q.selected=j;q.route=std::move(*p);
            size_t dependency=last_consumer[j];
            for(size_t e:q.route.links){
                const auto& link=t.edge(e);
                const double duration=link.setup_us+link.queue_us+double(bytes)/link.bytes_per_second*1e6;
                dependency=append(q,out.events,{event_kind::transfer,out.chunks,j,policy.link_resource[e],e,offset,bytes,0,0,{}},duration,dependency);
            }
            dependency=append(q,out.events,{event_kind::verify_publish,out.chunks,j,policy.verify_resource,no_event,offset,bytes,0,0,{}},
                              policy.verify_fixed_us+double(bytes)*policy.verify_us_per_byte,dependency);
            scheduled_event execution{event_kind::execute,out.chunks,j,policy.compute_resource,no_event,offset,bytes,0,0,{}};
            // Preserve the logical chunk execution order. This is needed
            // when chunks accumulate into a shared output tensor.
            add_dep(execution.dependencies,prior_compute);
            q.finish_id=append(q,out.events,std::move(execution),
                               policy.compute_fixed_us+double(bytes)*policy.compute_us_per_byte,dependency);
            q.finish=q.events.back().end_us;
            if(!best||q.finish<best->finish||(q.finish==best->finish&&q.selected<best->selected))best=std::move(q);
        }
        if(!best)throw std::invalid_argument("compressed pipeline no eligible reserved route");
        state=std::move(best->resources);
        prior_compute=last_consumer[best->selected]=best->finish_id;
        out.makespan_us=std::max(out.makespan_us,best->finish);
        out.moved_bytes+=best->route.moved_bytes;
        out.host_boundary_bytes+=best->route.host_boundary_bytes;
        out.dma_bytes+=best->route.dma_bytes;
        for(auto& e:best->events){
            out.serial_work_us+=e.end_us-e.start_us;
            out.events.push_back(std::move(e));
        }
        out.useful_bytes+=bytes;++out.chunks;offset+=bytes;
    }
    return out;
}
}
