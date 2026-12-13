#pragma once
// Windows striped model -> shared Vulkan host ring -> native queue copies.
// This is a two-hop host-staged route, not physical NVMe peer DMA.
#include "striped-storage.h"
#include "vulkan-host-ingress.h"
#include <iterator>
namespace roots::memory::striped {
class vulkan_striped_ingress {
    layout map_;
    std::vector<std::unique_ptr<file>> files_;
    vulkan_host_ingress ring_;
    VkDevice device_;
    size_t chunk_;
public:
    vulkan_striped_ingress(layout m,VkPhysicalDevice p,VkDevice d,VkQueue q,uint32_t family,
                           size_t chunk,size_t slots,bytes budget=256*mib)
        :map_(std::move(m)),ring_(p,d,q,family,chunk,slots,budget,false,true),device_(d),chunk_(chunk){
        auto sizes=validate(map_);
        for(size_t i=0;i<map_.files.size();++i){
            if(!fs::is_regular_file(map_.files[i])||fs::file_size(map_.files[i])!=sizes[i])
                throw std::runtime_error("striped GPU source missing or wrong length");
            files_.push_back(std::make_unique<file>(map_.files[i],false));
            LARGE_INTEGER n{};
            if(!GetFileSizeEx(files_.back()->buffered_handle(),&n)||n.QuadPart<0||bytes(n.QuadPart)!=sizes[i])
                throw std::runtime_error("striped GPU opened source length changed");
        }
    }
    bytes host_committed_bytes()const noexcept{return ring_.host_committed_bytes();}
    gpu_ingress_result prewarm(fabric& f,const address& dest,bytes length){
        gpu_ingress_result result(dest);
        f.with_allocation(dest,length,[&](allocation& owner,bytes offset,bytes n){
            std::vector<vulkan_host_ingress::native_range> ranges;
            owner.visit_spans(offset,n,[&](allocation& part,bytes local,bytes k){
                auto* v=dynamic_cast<vulkan_allocation*>(&backing_allocation(part,local));
                if(!v||v->device()!=device_||!k||k%4||local%4)throw std::runtime_error("prewarm span");
                ranges.push_back({0,v->buffer(),local,k});
            });
            result=ring_.prewarm_native_ranges(ranges,true);result.location=dest;
        });
        return result;
    }
    // Caller owns one live, unused destination. Repeated calls reuse the
    // same host ring, file handles and device allocation. No readback.
    gpu_ingress_result load_into(fabric& f,const address& dest,bytes offset,bytes length){
        check_range(map_.size,offset,length);
        if(!length||length%4||dest.space!=address_space::device_memory)
            throw std::invalid_argument("striped native GPU destination requires 4-byte aligned length");
        gpu_ingress_result result(dest);
        f.with_allocation(dest,length,[&](allocation& owner,bytes base,bytes n){
            struct span{bytes start,end;VkBuffer buffer;bytes local;};
            std::vector<span> spans;bytes cursor=0;
            owner.visit_spans(base,n,[&](allocation& part,bytes local,bytes k){
                auto* v=dynamic_cast<vulkan_allocation*>(&backing_allocation(part,local));
                if(!v||v->device()!=device_||!k||k>n-cursor||local%4||k%4)
                    throw std::runtime_error("striped GPU destination span");
                spans.push_back({cursor,cursor+k,v->buffer(),local});cursor+=k;
            });
            if(cursor!=n)throw std::runtime_error("incomplete native GPU spans");
            using request=vulkan_host_ingress::native_source_range;
            std::vector<std::vector<request>> lanes(files_.size());
            size_t count=0;
            auto append=[&](size_t lane,bytes src,VkBuffer buffer,bytes dst,bytes length,bool raw){
                auto& in=*files_[lane];
                while(length){
                    const auto k=std::min<bytes>(chunk_,length);
                    if(++count>1048576)throw std::length_error("striped native GPU request limit");
                    lanes[lane].push_back({raw?in.unbuffered_handle():in.buffered_handle(),
                        raw?in.alignment():size_t(1),{src,buffer,dst,k},lane});
                    src+=k;dst+=k;length-=k;
                }
            };
            for(const auto& r:map_.regions){
                const bytes begin=std::max(offset,r.logical),end=std::min(offset+length,r.logical+r.length);
                for(bytes p=begin;p<end;){
                    const auto rel=p-offset;
                    auto s=std::lower_bound(spans.begin(),spans.end(),rel,[](const span& x,bytes v){return x.end<=v;});
                    if(s==spans.end()||rel<s->start)throw std::runtime_error("native GPU span lookup");
                    const auto k=std::min(end-p,s->end-rel);
                    const auto src=r.physical+p-r.logical,dst=s->local+rel-s->start;
                    if(dst%4||k%4)throw std::invalid_argument("striped GPU range crosses non-four-byte boundary");
                    const auto align=files_[r.lane]->alignment();
                    const bool raw=align>=4&&align<=65536&&chunk_%align==0&&src%4==0;
                    const bytes head=raw?std::min(k,(align-src%align)%align):k;
                    const bytes middle=raw?(k-head)/align*align:0;
                    append(r.lane,src,s->buffer,dst,head,false);
                    append(r.lane,src+head,s->buffer,dst+head,middle,true);
                    append(r.lane,src+head+middle,s->buffer,dst+head+middle,k-head-middle,false);
                    p+=k;
                }
            }
            // Each round takes one chunk from every nonempty physical lane.
            // When a lane exhausts its work its slots become available to
            // the other lanes. One queue owner serializes Vulkan submission,
            // but IO is simultaneously outstanding on many file handles.
            std::vector<request> ordered;ordered.reserve(count);
            for(size_t i=0;ordered.size()<count;++i)
                for(auto& lane:lanes)if(i<lane.size())ordered.push_back(lane[i]);
            result=ring_.load_native_sources(ordered);result.location=dest;
        });
        if(result.gpu_bytes!=length)throw std::runtime_error("striped native GPU byte count");
        return result;
    }
};
}
