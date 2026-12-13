#include "compressed-route-plan.h"
#include <iostream>
namespace r=roots::peer_dma;
namespace c=r::compressed;
static void require(bool v,const char* why){if(!v)throw std::runtime_error(why);}
int main()try{
    using S=r::address_space;using K=c::link_kind;
    constexpr uint64_t MiB=1024*1024,n=64*MiB;
    std::vector<c::endpoint> nodes{
        {{"disk",S::storage_extent,1,1,n,true,false},0,false},
        {{"pinned",S::system_memory,2,1,n,true,true},0,true},
        {{"gpu0",S::device_memory,3,1,n,true,true},0,false},
        {{"gpu1",S::device_memory,4,1,n,true,true},0,false},
        {{"nic",S::network_stream,5,1,n,true,false},0,false},
        {{"cpu-only",S::system_memory,6,1,n,true,false},0,false}
    };
    const r::capabilities staged{true,true,false,false,false,true};
    const r::capabilities unqualified{true,true,true,true,false,true};
    const r::capabilities qualified{true,true,true,true,true,true};
    std::vector<c::link> links{
        {0,1,K::host_dma,staged,7e9,10,0,true},
        {1,2,K::host_dma,staged,24e9,5,0,true},
        {2,1,K::host_dma,staged,24e9,5,0,true},
        {1,3,K::host_dma,staged,12e9,5,0,true},
        {0,2,K::peer_dma,unqualified,100e9,1,0,true},
        {2,3,K::peer_dma,unqualified,100e9,1,0,true},
        {4,1,K::host_dma,staged,1e9,15,0,true}
    };
    c::topology t(nodes,links);
    auto p=t.plan({0,2,n});
    require(p&&p->links==std::vector<size_t>({0,1})&&p->moved_bytes==2*n&&p->host_boundary_bytes==2*n,"staged path accounting");
    require(t.plan({2,3,n})->links.size()==2,"unqualified GPU peer fallback");
    require(t.plan({4,2,n})->links.size()==2,"network through registered RAM");
    require(!t.plan({0,2,n+1}),"range rejection");
    require(!t.plan({2,5,n}),"read-only destination");
    require(t.plan({5,5,n})->moved_bytes==0,"local immutable read");
    auto direct=links;direct[4].caps=qualified;direct[5].caps=qualified;
    c::topology td(nodes,direct);
    auto d=td.plan({0,2,n});
    require(d&&d->links.size()==1&&d->host_boundary_bytes==0&&d->moved_bytes==n,"qualified direct route");
    require(td.plan({2,3,n})->links.size()==1,"qualified peer route");
    direct[4].measured=false;
    require(c::topology(nodes,direct).plan({0,2,n})->links.size()==2,"unmeasured route disabled");
    auto no_relay=nodes;no_relay[1].relay=false;
    require(!c::topology(no_relay,links).plan({0,2,n}),"unreserved relay rejected");
    std::vector<c::candidate> choices{
        {"CPU packed",c::codec::rvq,{{1,1,n}},n,n,1500,true,true,true},
        {"GPU cold",c::codec::rvq,{{1,2,n}},n,n,300,true,true,true},
        {"GPU hot",c::codec::rvq,{{2,2,n}},n,n,300,true,true,true},
        {"Unvalidated precision",c::codec::rac1,{},0,n,1,true,false,true},
        {"Over budget",c::codec::rac1,{},n+1,n,1,true,true,true}
    };
    require(c::choose(t,choices)->candidate_index==2,"resident GPU wins");
    choices[2].supported=false;
    require(c::choose(t,choices)->candidate_index==0,"CPU avoids cold migration");
    choices[0].supported=false;
    require(c::choose(t,choices)->candidate_index==1,"qualified cold GPU fallback");
    choices[1].supported=false;
    require(!c::choose(t,choices),"no eligible execution");
    std::cout<<"compressed_dma_route_contract=yes staged_bytes="<<p->moved_bytes
             <<" direct_bytes="<<d->moved_bytes<<" modeled_staged_us="<<p->serial_us
             <<" modeled_direct_us="<<d->serial_us<<" cpu_residency_selection=yes validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
