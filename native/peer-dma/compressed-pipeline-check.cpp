#include "compressed-pipeline-plan.h"
#include <iostream>
namespace p=roots::peer_dma;
namespace c=p::compressed;
static void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
template<class F>static void reject(F f){bool ok=false;try{f();}catch(const std::invalid_argument&){ok=true;}require(ok,"expected pipeline rejection");}
int main()try{
    using S=p::address_space;using K=c::link_kind;
    constexpr uint64_t MiB=1024*1024,chunk=16*MiB,total=11*chunk+3*MiB;
    std::vector<c::endpoint> nodes{
        {{"nvme",S::storage_extent,1,1,total+4096,true,false},4096,false},
        {{"host",S::system_memory,2,9,2*chunk,true,true},0,true},
        {{"host",S::system_memory,2,9,2*chunk,true,true},chunk,true},
        {{"gpu",S::device_memory,3,7,2*chunk,true,true},0,false},
        {{"gpu",S::device_memory,3,7,2*chunk,true,true},chunk,false}
    };
    p::capabilities staged{true,true,false,false,false,true};
    p::capabilities not_qualified{true,true,true,true,false,true};
    std::vector<c::link> links{
        {0,1,K::host_dma,staged,7e9,10,0,true},
        {0,2,K::host_dma,staged,7e9,10,0,true},
        {1,3,K::host_dma,staged,12e9,5,0,true},
        {2,4,K::host_dma,staged,12e9,5,0,true},
        {0,3,K::peer_dma,not_qualified,50e9,1,0,true},
        {0,4,K::peer_dma,not_qualified,50e9,1,0,true}
    };
    c::topology topology(nodes,links);
    const std::vector<c::slot> slots{{3,{1}},{4,{2}}};
    c::pipeline_policy policy{chunk,4,{0,0,1,1,1,1},2,3,5,0,10,1.0/30000};
    require(!topology.plan({0,3,total}),"full range cannot fit ring slot");
    require(bool(topology.plan({0,3,chunk,0,0})),"first aligned chunk");
    require(bool(topology.plan({0,3,3*MiB,total-3*MiB,0})),"tail range");
    require(!topology.plan({0,3,3*MiB,total-3*MiB+1,0}),"source range overflow");
    const auto serial=c::plan_pipeline(topology,0,total,{slots.front()},policy);
    const auto pipelined=c::plan_pipeline(topology,0,total,slots,policy);
    require(serial.chunks==12&&pipelined.chunks==12&&pipelined.useful_bytes==total,"pipeline useful extent");
    require(pipelined.moved_bytes==2*total&&pipelined.host_boundary_bytes==2*total,"pipeline staged counters");
    require(pipelined.makespan_us<serial.makespan_us&&pipelined.serial_work_us>pipelined.makespan_us,"pipeline overlap");
    std::vector<double> resource_end(4,0),slot_end(2,0);
    size_t executed=0;uint64_t bytes=0;
    for(size_t i=0;i<pipelined.events.size();++i){
        const auto& e=pipelined.events[i];
        require(e.start_us>=resource_end[e.resource],"resource serialization");
        for(size_t d:e.dependencies)require(d<i&&pipelined.events[d].end_us<=e.start_us,"completion dependency");
        resource_end[e.resource]=e.end_us;
        if(e.kind==c::event_kind::transfer){
            require(e.start_us>=slot_end[e.slot_index],"premature ring reuse");
            require(e.edge<4,"unqualified peer route never chosen");
        }
        if(e.kind==c::event_kind::execute){
            require(e.chunk==executed++,"ordered execution");
            slot_end[e.slot_index]=e.end_us;bytes+=e.bytes;
            require(!e.dependencies.empty(),"execution publication dependency");
            bool verified=false;
            for(auto d:e.dependencies)verified|=pipelined.events[d].kind==c::event_kind::verify_publish;
            require(verified,"verified before execute");
        }
    }
    require(executed==12&&bytes==total,"tail execution coverage");
    reject([&]{(void)c::plan_pipeline(topology,0,total,{{3,{1}},{4,{1}}},policy);});
    reject([&]{(void)c::plan_pipeline(topology,0,total+1,slots,policy);});
    auto qualified=links;
    for(size_t i:{4u,5u})qualified[i].caps.physical_transfer_qualified=true;
    const c::topology peer(nodes,qualified);
    const auto direct=c::plan_pipeline(peer,0,total,slots,policy);
    require(direct.moved_bytes==total&&direct.host_boundary_bytes==0,"qualified peer byte accounting");
    require(direct.makespan_us<pipelined.makespan_us,"direct path modeled benefit");
    // The resource model must not fabricate overlap when every stage
    // shares one physical engine.
    auto single=policy;single.resource_count=1;single.link_resource.assign(links.size(),0);
    single.verify_resource=single.compute_resource=0;
    const auto contended=c::plan_pipeline(topology,0,total,slots,single);
    require(std::abs(contended.makespan_us-contended.serial_work_us)<1e-5,"shared engine contention");
    std::cout<<"compressed_pipeline_contract=yes chunks="<<pipelined.chunks<<" useful_bytes="<<total
             <<" staged_bytes="<<pipelined.moved_bytes<<" serial_us="<<serial.makespan_us
             <<" pipelined_us="<<pipelined.makespan_us<<" qualified_direct_us="<<direct.makespan_us
             <<" overlap_speedup="<<serial.makespan_us/pipelined.makespan_us
             <<" synthetic_costs=yes completion_dependencies=yes validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
