#pragma once
// Owner-leased asynchronous CUDA transfer at the page publication boundary.
// The attention kernel receives local operands, not an unchecked peer pointer.
#include "kv-page.h"
#include <cuda_runtime_api.h>
#include <memory>
#include <climits>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace roots::rax2::kv::transfer {
inline void check(cudaError_t s,const char* what){
    if(s!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(s));
}
class DeviceScope {
    int prior_;
public:
    explicit DeviceScope(int device){check(cudaGetDevice(&prior_),"get CUDA device");check(cudaSetDevice(device),"set CUDA device");}
    ~DeviceScope(){(void)cudaSetDevice(prior_);}
    DeviceScope(const DeviceScope&)=delete;
};
// The actual residency owner supplies the range, verifies physical
// commitment and retains it via this lease. Pointer attributes do not prove
// range extent or generation. The caller may not manufacture a lease.
struct BorrowedRegion {
    Region region{};
    std::shared_ptr<const void> lease;
};
enum class Route { local_copy, peer_copy };
inline void validate(const BorrowedRegion& x){
    if(!x.lease||!x.region.valid()||
       (x.region.tier!=Tier::local_gpu&&x.region.tier!=Tier::peer_gpu)||
       x.region.device>static_cast<unsigned>(INT_MAX))
        throw std::invalid_argument("KV transfer requires a live GPU region lease");
    cudaPointerAttributes a{};
    check(cudaPointerGetAttributes(&a,reinterpret_cast<const void*>(x.region.address)),"KV pointer attributes");
    if(a.type!=cudaMemoryTypeDevice||a.device!=static_cast<int>(x.region.device))
        throw std::invalid_argument("KV transfer device ownership mismatch");
}
// A ticket keeps source and destination alive until all work submitted to
// the destination stream (including the consumer) retires. Never destroy a
// ticket on the token hot path; retire at the owning request boundary.
class Ticket {
    BorrowedRegion source_,destination_;
    cudaStream_t stream_=nullptr;
    Route route_=Route::local_copy;
    bool active_=false;
    Ticket(BorrowedRegion src,BorrowedRegion dst,cudaStream_t stream,Route route):
        source_(std::move(src)),destination_(std::move(dst)),stream_(stream),route_(route),active_(true){}
public:
    Ticket(const Ticket&)=delete;
    Ticket& operator=(const Ticket&)=delete;
    Ticket(Ticket&& other)noexcept:
        source_(std::move(other.source_)),destination_(std::move(other.destination_)),
        stream_(other.stream_),route_(other.route_),active_(std::exchange(other.active_,false)){}
    Ticket& operator=(Ticket&&)=delete;
    ~Ticket(){
        // Fail closed if the owner violates the explicit retirement contract.
        // Do not release memory when synchronization fails.
        if(active_){
            try{retire();}
            catch(...){std::terminate();}
        }
    }
    Route route()const noexcept{return route_;}
    std::uint64_t bytes()const noexcept{return destination_.region.bytes;}
    void retire(){
        if(!active_)return;
        DeviceScope scope(static_cast<int>(destination_.region.device));
        check(cudaStreamSynchronize(stream_),"KV transfer/consumer retirement");
        active_=false;source_.lease.reset();destination_.lease.reset();
    }
    // peer_admitted is supplied only after owner capability checks and peer
    // setup. This is a CUDA peer-copy API route, not evidence of physical
    // PCIe/NVLink traffic. Unsupported peers must use the existing Fabric
    // staged transfer or stock fallback BEFORE calling enqueue.
    static Ticket enqueue(BorrowedRegion src,BorrowedRegion dst,
                          cudaEvent_t source_ready,cudaStream_t destination_stream,
                          bool peer_admitted){
        if(!source_ready||!destination_stream||src.region.bytes!=dst.region.bytes||
           src.region.bytes>SIZE_MAX)
            throw std::invalid_argument("KV transfer extent or ordering");
        const int sd=static_cast<int>(src.region.device),dd=static_cast<int>(dst.region.device);
        DeviceScope scope(dd);validate(src);validate(dst);
        if(sd==dd&&(src.region.address<dst.region.address+dst.region.bytes&&
                    dst.region.address<src.region.address+src.region.bytes))
            throw std::invalid_argument("overlapping KV transfer ranges");
        cudaStreamCaptureStatus capture{};
        check(cudaStreamIsCapturing(destination_stream,&capture),"KV stream capture state");
        if(capture!=cudaStreamCaptureStatusNone)
            throw std::invalid_argument("dynamic KV transfer requires an uncaptured publication boundary");
        if(sd!=dd){
            int available=0;check(cudaDeviceCanAccessPeer(&available,dd,sd),"KV peer capability");
            if(!peer_admitted||!available)throw std::invalid_argument("KV peer route not admitted");
        }
        Ticket t(std::move(src),std::move(dst),destination_stream,sd==dd?Route::local_copy:Route::peer_copy);
        check(cudaStreamWaitEvent(destination_stream,source_ready,0),"KV producer readiness");
        auto* d=reinterpret_cast<void*>(t.destination_.region.address);
        auto* s=reinterpret_cast<const void*>(t.source_.region.address);
        auto n=static_cast<std::size_t>(t.destination_.region.bytes);
        if(sd==dd)check(cudaMemcpyAsync(d,s,n,cudaMemcpyDeviceToDevice,destination_stream),"KV local copy");
        else check(cudaMemcpyPeerAsync(d,dd,s,sd,n,destination_stream),"KV peer copy");
        return t;
    }
};
}
