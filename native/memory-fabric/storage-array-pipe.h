#pragma once
#include "rootsmap-reader.h"
#include "publication-gate.h"
#include "memory-rpc.h"
#include <atomic>
#include <functional>
#include <numeric>

namespace roots::memory::array_pipe {
// Source and destination refer to logical objects, never physical pointers
// supplied by a peer. read returns only after the requested bytes are present.
// Concurrent calls must be supported or serialized by the source adapter.
struct source {
    bytes length=0;
    std::function<void(bytes,void*,size_t)> read;
};
using verifier=std::function<void(bytes,const void*,size_t)>;
inline void check_source(const source& s){if(!s.length||!s.read)throw std::invalid_argument("array source");}
inline source from_fabric(fabric& f,address a,bytes n){
    check_range(f.remaining(a),0,n);
    return {n,[&f,a,n](bytes at,void* dst,size_t count){
        check_range(n,at,count);f.download(fabric::offset(a,at),dst,count);
    }};
}
// Lease and authenticated transport belong to the caller; it owns close.
// Serializes exchanges even when several storage workers request ranges.
inline source from_peer(bytes lease,rpc::exchange exchange,bytes max_object){
    if(!exchange||!max_object)throw std::invalid_argument("array peer source");
    const auto n=rpc::checked_response(exchange(rpc::request(rpc::op::describe,lease)),0);
    if(!n||n>max_object)throw std::length_error("array peer object extent");
    auto lock=std::make_shared<std::mutex>();
    return {n,[lease,n,exchange=std::move(exchange),lock](bytes at,void* dst,size_t count){
        check_range(n,at,count);std::lock_guard<std::mutex> guard(*lock);
        auto* out=static_cast<unsigned char*>(dst);
        for(bytes done=0;done<count;){
            const auto k=std::min<bytes>(rpc::max_chunk,count-done);
            auto p=exchange(rpc::request(rpc::op::read,lease,at+done,k));
            if(rpc::checked_response(p,k)!=k)throw std::runtime_error("array peer range length");
            std::memcpy(out+host_size(done),p.data()+rpc::response_size,host_size(k));done+=k;
        }
    }};
}
inline source from_file(const std::filesystem::path& path){
    const auto n=std::filesystem::file_size(path);
    auto file=std::make_shared<striped::file>(path,false);
    auto lock=std::make_shared<std::mutex>();
    return {n,[file,lock,n](bytes at,void* dst,size_t count){
        check_range(n,at,count);std::lock_guard<std::mutex> guard(*lock);
        auto* out=static_cast<unsigned char*>(dst);
        for(bytes done=0;done<count;){
            const auto k=std::min<bytes>(striped::mib*64,count-done);
            file->read(at+done,out+host_size(done),host_size(k));done+=k;
        }
    }};
}
inline source from_array(const std::filesystem::path& manifest,size_t depth=8,size_t chunk=8*striped::mib){
    std::ifstream in(manifest,std::ios::binary);std::string tag;
    if(!(in>>tag))throw std::runtime_error("array manifest");
    in.close();
    striped::layout m;bytes block=0;
    std::vector<unsigned char> mask;
    if(tag=="ROOTS_PACKED_1"){
        auto p=striped::read_packed_map(manifest);m=std::move(p.logical);block=p.block;mask=std::move(p.zeros);
    }else if(tag=="ROOTS_STRIPE_1")m=striped::read_map(manifest);
    else throw std::runtime_error("array manifest format");
#ifndef _WIN32
    depth=1;
#endif
    const auto n=m.size;
    auto reader=std::make_shared<rootsmap_reader>(std::move(m),true,true,depth,chunk,block,mask);
    return {n,[reader,mask=std::move(mask),block,n](bytes at,void* dst,size_t count){
        check_range(n,at,count);
        auto* out=static_cast<unsigned char*>(dst);
        if(block)for(bytes done=0;done<count;){
            const auto k=std::min<bytes>(count-done,block-(at+done)%block);
            if(mask.at(host_size((at+done)/block)))std::memset(out+host_size(done),0,host_size(k));
            done+=k;
        }
        reader->read_at(at,dst,count,nullptr,nullptr,mask.empty()?nullptr:mask.data(),block,mask.size());
    }};
}
// Authentication policy belongs to the immutable object manifest. The
// verifier must support requested range geometries and concurrent calls.
// An exception aborts publication; no partially written map is exposed.
inline striped::io_stats store(const source& src,const std::filesystem::path& manifest,
        const std::vector<striped::channel>& endpoints,const verifier& verify,
        bytes stripe=64*striped::mib,bytes budget=256*striped::mib){
    check_source(src);if(!verify)throw std::invalid_argument("array verifier required");
    return striped::prepare_from(src.length,manifest,endpoints,
        [&](size_t,bytes at,void* dst,size_t n){src.read(at,dst,n);verify(at,dst,n);return false;},
        []{},stripe,budget);
}
struct range {bytes source_offset,destination_offset,length;uint64_t rank;};
struct sink {
    bool host=true;
    // Synchronous consumption of borrowed bytes. GPU adapters must retire
    // the transfer before returning; no borrowed pointer survives the call.
    std::function<void(bytes,const void*,size_t)> write;
    // Required for GPU sinks: establish actual compute visibility for this
    // entire logical range, including any required transform/fence.
    std::function<void(size_t,const range&)> acquire;
};
inline sink to_fabric(fabric& f,address a,bytes n){
    check_range(f.remaining(a),0,n);
    // Fabric's synchronous upload alone is not proof of GPU compute visibility.
    // Generic adapter is deliberately restricted to ordinary host memory.
    if(a.space!=address_space::system_memory)throw std::invalid_argument("GPU sink requires backend visibility adapter");
    return {true,[&f,a,n](bytes at,const void* p,size_t k){
        check_range(n,at,k);f.upload(fabric::offset(a,at),p,k);
    },{}};
}
// Caller runs the producer on its loader worker and consumers independently.
// IDs are original plan indices, never reordered. Priority can be updated
// by the graph through a thread-safe callback between range admissions.
// Two bounded staging buffers overlap verification/read with consumption.
class pipe {
    source source_;
    sink sink_;
    verifier verify_;
    std::vector<range> ranges_;
    publication_gate gate_;
    std::atomic<bool> started_{false},cancelled_{false};
    bytes chunk_;
    static std::vector<bool> hosts(size_t n,bool host){return std::vector<bool>(n,host);}
public:
    pipe(source src,sink dst,verifier verify,std::vector<range> ranges,bytes chunk=8*striped::mib)
        :source_(std::move(src)),sink_(std::move(dst)),verify_(std::move(verify)),ranges_(std::move(ranges)),
         gate_(hosts(ranges_.size(),sink_.host)),chunk_(chunk){
        check_source(source_);
        if(!sink_.write||(!sink_.host&&!sink_.acquire)||!verify_||ranges_.empty()||ranges_.size()>1000000||
           !chunk_||chunk_>64*striped::mib)throw std::invalid_argument("array pipe configuration");
        // Overlapping source dependencies are legal. Overlapping destination
        // ranges are not: publishing one must never mutate a visible range.
        std::vector<std::pair<bytes,bytes>> spans;spans.reserve(ranges_.size());
        for(auto r:ranges_){
            if(!r.length||r.length>UINT64_MAX-r.destination_offset)throw std::invalid_argument("array pipe range");
            check_range(source_.length,r.source_offset,r.length);
            spans.emplace_back(r.destination_offset,r.destination_offset+r.length);
        }
        std::sort(spans.begin(),spans.end());
        for(size_t i=1;i<spans.size();++i)if(spans[i].first<spans[i-1].second)throw std::invalid_argument("array pipe overlapping destination");
    }
    bool ready(const std::vector<size_t>& ids)const{return gate_.ready(ids);}
    bool wait(const std::vector<size_t>& ids){return gate_.wait(ids);}
    template<class Rep,class Period>
    bool wait_for(const std::vector<size_t>& ids,const std::chrono::duration<Rep,Period>& limit){return gate_.wait_for(ids,limit);}
    void cancel(){cancelled_=true;gate_.fail();}
    publication_gate::counts snapshot()const{return gate_.snapshot();}
    void run(const std::function<uint64_t(size_t,const range&)>& priority={}){
        if(started_.exchange(true))throw std::logic_error("array pipe is single use");
        try{
            std::vector<size_t> pending(ranges_.size());std::iota(pending.begin(),pending.end(),0);
            striped::scratch buffers[2]={striped::scratch(chunk_),striped::scratch(chunk_)};
            while(!pending.empty()){
                if(cancelled_)throw std::runtime_error("array pipe cancelled");
                // Evaluate dynamic rank once per candidate, not in a sort comparator.
                size_t best=0;uint64_t rank=UINT64_MAX;
                for(size_t i=0;i<pending.size();++i){
                    const auto id=pending[i],v=priority?priority(id,ranges_[id]):ranges_[id].rank;
                    if(i==0||v<rank){best=i;rank=v;}
                }
                const auto id=pending[best];pending.erase(pending.begin()+best);
                const auto& r=ranges_[id];
                auto read=[&](bytes done,size_t slot){
                    const auto n=host_size(std::min(chunk_,r.length-done));
                    source_.read(r.source_offset+done,buffers[slot].data(),n);
                    verify_(r.source_offset+done,buffers[slot].data(),n);
                };
                bytes at=0;size_t slot=0;read(0,slot);
                while(at<r.length){
                    if(cancelled_)throw std::runtime_error("array pipe cancelled");
                    const auto n=std::min(chunk_,r.length-at),next=at+n;
                    std::future<void> job;
                    if(next<r.length)job=std::async(std::launch::async,read,next,1-slot);
                    // std::async future joins on exception before the borrowed
                    // range and buffers can be destroyed.
                    sink_.write(r.destination_offset+at,buffers[slot].data(),host_size(n));
                    if(job.valid())job.get();
                    at=next;slot=1-slot;
                }
                if(cancelled_)throw std::runtime_error("array pipe cancelled");
                gate_.retire(id,sink_.host);
                if(!sink_.host){sink_.acquire(id,r);gate_.acquire(id);}
            }
        }catch(...){gate_.fail();throw;}
    }
};
}
