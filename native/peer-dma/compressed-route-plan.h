#pragma once
#include "transfer-address.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace roots::peer_dma::compressed {
// Planning only. The owner must supply actual reserved ranges, live
// generations, qualified provider links and measured costs. No physical
// address escapes the provider; plans never grant DMA access.
inline constexpr uint64_t max_transfer=uint64_t(1)<<40;
enum class link_kind {host_copy,host_dma,local_device,peer_dma};
struct endpoint {
    region storage;
    uint64_t offset=0;
    bool relay=false; // explicitly reserved read/write scratch
    address location()const{
        return {storage.hardware_id,storage.space,storage.registration_id,storage.generation,offset};
    }
};
struct link {
    size_t from,to;
    link_kind kind;
    capabilities caps;
    double bytes_per_second=0,setup_us=0,queue_us=0;
    bool measured=false;
};
struct movement {
    size_t from,to;uint64_t bytes;
    uint64_t source_delta=0,destination_delta=0;
};
inline bool same_registration(const address& a,const address& b)noexcept{
    return a.hardware_id==b.hardware_id&&a.space==b.space&&a.registration_id==b.registration_id&&a.generation==b.generation;
}
// Offsets have already passed their enclosing region's extent check.
inline bool ranges_overlap(const address& a,uint64_t na,const address& b,uint64_t nb)noexcept{
    return same_registration(a,b)&&(a.offset<=b.offset?b.offset-a.offset<na:a.offset-b.offset<nb);
}
struct path {
    std::vector<size_t> links;
    double serial_us=0;
    uint64_t moved_bytes=0,host_boundary_bytes=0,dma_bytes=0;
};
inline bool host(const endpoint& p){return p.storage.space==address_space::system_memory;}
class topology {
    std::vector<endpoint> nodes_;
    std::vector<link> links_;
    bool eligible(const link& l)const{
        if(!l.measured||!l.caps.source_registered||!l.caps.destination_registered)return false;
        const auto& a=nodes_[l.from];const auto& b=nodes_[l.to];
        switch(l.kind){
            case link_kind::host_copy:return host(a)&&host(b)&&l.caps.staged_available;
            case link_kind::host_dma:return host(a)!=host(b)&&l.caps.staged_available;
            case link_kind::local_device:
                return a.storage.space==address_space::device_memory&&b.storage.space==address_space::device_memory&&
                       a.storage.hardware_id==b.storage.hardware_id&&l.caps.physical_transfer_qualified;
            case link_kind::peer_dma:
                return !host(a)&&!host(b)&&select_route(l.caps)==route::qualified_peer_dma;
        }
        return false;
    }
public:
    topology(std::vector<endpoint> nodes,std::vector<link> links):nodes_(std::move(nodes)),links_(std::move(links)){
        if(nodes_.empty()||nodes_.size()>64||links_.size()>4096)throw std::invalid_argument("compressed route topology size");
        for(const auto& n:nodes_){
            const auto& r=n.storage;
            if(r.hardware_id.empty()||!r.registration_id||!r.generation||!r.length||n.offset>=r.length||
               (n.relay&&(!r.readable||!r.writable||(r.space!=address_space::system_memory&&r.space!=address_space::device_memory))))
                throw std::invalid_argument("compressed route endpoint");
        }
        for(size_t i=0;i<nodes_.size();++i)for(size_t j=0;j<i;++j){
            const auto a=nodes_[i].location(),b=nodes_[j].location();
            if(a.hardware_id==b.hardware_id&&a.space==b.space&&a.registration_id==b.registration_id&&
               a.generation==b.generation&&a.offset==b.offset)
                throw std::invalid_argument("compressed route duplicate address");
        }
        for(const auto& l:links_)
            if(l.from>=nodes_.size()||l.to>=nodes_.size()||l.from==l.to||
               !std::isfinite(l.bytes_per_second)||l.bytes_per_second<=0||
               !std::isfinite(l.setup_us)||l.setup_us<0||!std::isfinite(l.queue_us)||l.queue_us<0)
                throw std::invalid_argument("compressed route link");
    }
    size_t size()const{return nodes_.size();}
    const link& edge(size_t i)const{return links_.at(i);}
    size_t link_count()const{return links_.size();}
    const endpoint& node(size_t i)const{return nodes_.at(i);}
    // Optional relay mask restricts a route to one owner's reserved
    // ring slot. Source/destination byte offsets may vary per chunk.
    std::optional<path> plan(movement m,const std::vector<bool>* relay_mask=nullptr)const{
        if(m.from>=nodes_.size()||m.to>=nodes_.size()||!m.bytes||m.bytes>max_transfer)
            throw std::invalid_argument("compressed route request");
        const auto& src=nodes_[m.from];const auto& dst=nodes_[m.to];
        if(relay_mask&&relay_mask->size()!=nodes_.size())throw std::invalid_argument("compressed route relay mask");
        auto sa=src.location(),da=dst.location();
        if(m.source_delta>src.storage.length-src.offset||m.destination_delta>dst.storage.length-dst.offset)return {};
        sa.offset+=m.source_delta;da.offset+=m.destination_delta;
        if(!contains(src.storage,sa,m.bytes,false))return {};
        // Identical live range is a read lease, not a write or copy.
        if(same_registration(sa,da)&&sa.offset==da.offset)return path{};
        if(m.from==m.to||!contains(dst.storage,da,m.bytes,true)||ranges_overlap(sa,m.bytes,da,m.bytes))return {};
        const auto location=[&](size_t node){
            return node==m.from?sa:node==m.to?da:nodes_[node].location();
        };
        const auto n=nodes_.size();
        const double inf=(std::numeric_limits<double>::infinity)();
        const size_t none=(std::numeric_limits<size_t>::max)();
        std::vector<double> dist(n,inf);
        std::vector<size_t> parent(n,none);
        std::vector<bool> done(n,false);
        dist[m.from]=0;
        for(size_t i=0;i<n;++i){
            size_t u=none;
            for(size_t v=0;v<n;++v)if(!done[v]&&dist[v]<inf&&(u==none||dist[v]<dist[u]))u=v;
            if(u==none)break;
            if(u==m.to)break;
            done[u]=true;
            for(size_t e=0;e<links_.size();++e){
                const auto& l=links_[e];
                if(l.from!=u||done[l.to]||(l.to!=m.to&&(!nodes_[l.to].relay||(relay_mask&&!(*relay_mask)[l.to])))||!eligible(l))continue;
                const auto& a=nodes_[u];const auto& b=nodes_[l.to];
                const auto x=location(u),y=location(l.to);
                if(!validate({x,y,m.bytes},a.storage,b.storage)||ranges_overlap(x,m.bytes,y,m.bytes))continue;
                const double cost=l.setup_us+l.queue_us+double(m.bytes)/l.bytes_per_second*1e6;
                if(std::isfinite(cost)&&dist[u]+cost<dist[l.to]){
                    dist[l.to]=dist[u]+cost;parent[l.to]=e;
                }
            }
        }
        if(parent[m.to]==none)return {};
        path p;p.serial_us=dist[m.to];
        for(size_t v=m.to;v!=m.from;){
            const size_t e=parent[v];const auto& l=links_[e];
            p.links.push_back(e);p.moved_bytes+=m.bytes;
            if(host(nodes_[l.from])!=host(nodes_[l.to]))p.host_boundary_bytes+=m.bytes;
            if(l.kind!=link_kind::host_copy)p.dma_bytes+=m.bytes;
            v=l.from;
        }
        std::reverse(p.links.begin(),p.links.end());return p;
    }
};
enum class codec {rcp1,rvq,rac1};
struct candidate {
    std::string name;
    codec representation;
    std::vector<movement> movements; // weight, input, output, metadata
    uint64_t reserved_bytes=0,available_bytes=0;
    double compute_us=0;
    bool supported=false,precision_validated=false,measured=false;
};
struct decision {size_t candidate_index=0;double serial_us=0;std::vector<path> paths;};
// Compare end-to-end serial costs, not nominal device FLOPS. The caller
// includes required output migration and all physical scratch in admission.
// Shared links are not assumed independent; overlap needs a separate
// event/resource scheduler. No representation conversion is implicit.
inline std::optional<decision> choose(const topology& t,const std::vector<candidate>& candidates){
    if(candidates.size()>128)throw std::invalid_argument("compressed execution candidates");
    std::optional<decision> best;
    for(size_t i=0;i<candidates.size();++i){
        const auto& c=candidates[i];
        if(c.movements.size()>128||!std::isfinite(c.compute_us)||c.compute_us<0)
            throw std::invalid_argument("compressed execution cost");
        if(!c.supported||!c.precision_validated||!c.measured||c.reserved_bytes>c.available_bytes)continue;
        decision d{i,c.compute_us,{}};bool valid=true;
        for(auto m:c.movements){
            auto p=t.plan(m);if(!p){valid=false;break;}
            d.serial_us+=p->serial_us;d.paths.push_back(std::move(*p));
        }
        if(valid&&std::isfinite(d.serial_us)&&(!best||d.serial_us<best->serial_us))best=std::move(d);
    }
    return best;
}
}
