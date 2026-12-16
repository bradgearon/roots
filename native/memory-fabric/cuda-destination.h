#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace roots::memory {
inline void cuda_destination_check(cudaError_t status,const char* action){
    if(status!=cudaSuccess)
        throw std::runtime_error(std::string(action)+": "+cudaGetErrorString(status));
}
// One immutable destination range, potentially filled by multiple pieces.
// The caller owns the device allocation, transfer stream and pinned host
// sources. Every source stays alive and unchanged until its transfer retires.
// No CUDA symbols are required by the default Vulkan/CPU build.
class cuda_destination {
public:
    cuda_destination(void* device_base,std::size_t capacity,cudaStream_t transfer)
        : base_(static_cast<unsigned char*>(device_base)), capacity_(capacity), transfer_(transfer) {
        if(!base_ || !capacity_ || !transfer_)
            throw std::invalid_argument("CUDA destination needs allocation and explicit transfer stream");
        cuda_destination_check(cudaGetDevice(&device_),"CUDA destination device");
        cuda_destination_check(cudaEventCreateWithFlags(&event_,cudaEventDisableTiming),"CUDA destination event");
    }
    cuda_destination(const cuda_destination&)=delete;
    cuda_destination& operator=(const cuda_destination&)=delete;
    ~cuda_destination() noexcept {
        // On cancellation, never destroy our event before submitted work has
        // retired. Caller must preserve its stream and destination until here.
        int previous=-1;
        if(cudaGetDevice(&previous)!=cudaSuccess)return;
        if(previous!=device_ && cudaSetDevice(device_)!=cudaSuccess)return;
        if(sealed_) (void)cudaEventSynchronize(event_);
        else if(submitted_) (void)cudaStreamSynchronize(transfer_);
        (void)cudaEventDestroy(event_);
        if(previous!=device_)(void)cudaSetDevice(previous);
    }
    // Pieces must arrive in ascending destination order for this range.
    // Independent ranges may be fed in any order by the storage scheduler.
    void append(const void* pinned_source,std::size_t offset,std::size_t bytes){
        check_device();
        if(sealed_ || !pinned_source || !bytes || offset!=filled_ || bytes>capacity_-filled_)
            throw std::invalid_argument("CUDA destination piece bounds/order");
        // Mark in-flight before the call: even a failed submission can
        // expose an earlier asynchronous error. Destructor drains safely.
        submitted_=true;
        cuda_destination_check(cudaMemcpyAsync(base_+offset,pinned_source,bytes,
            cudaMemcpyHostToDevice,transfer_),"CUDA destination copy");
        filled_+=bytes;
    }
    void seal(){
        check_device();
        if(sealed_ || filled_!=capacity_)throw std::logic_error("incomplete CUDA destination");
        cuda_destination_check(cudaEventRecord(event_,transfer_),"CUDA destination record");
        sealed_=true;
    }
    bool retired() const {
        check_device();
        if(!sealed_)return false;
        const auto status=cudaEventQuery(event_);
        if(status==cudaErrorNotReady)return false;
        cuda_destination_check(status,"CUDA destination query");
        return true;
    }
    void synchronize() const {
        check_device();
        if(!sealed_)throw std::logic_error("unsealed CUDA destination");
        cuda_destination_check(cudaEventSynchronize(event_),"CUDA destination synchronize");
    }
    // Enqueue the actual producer->consumer dependency, not a CPU-side
    // polling barrier. Subsequent work on this consumer stream is ordered.
    // This does not declare global visibility to unrelated streams.
    void wait_on(cudaStream_t consumer) const {
        check_device();
        if(!sealed_ || !consumer)throw std::logic_error("CUDA destination consumer admission");
        cuda_destination_check(cudaStreamWaitEvent(consumer,event_,0),"CUDA destination wait");
    }
    std::size_t filled() const noexcept { return filled_; }
private:
    void check_device() const {
        int current=-1;
        cuda_destination_check(cudaGetDevice(&current),"CUDA current device");
        if(current!=device_)throw std::logic_error("CUDA destination wrong device");
    }
    unsigned char* base_;
    std::size_t capacity_,filled_=0;
    cudaStream_t transfer_;
    cudaEvent_t event_=nullptr;
    int device_=-1;
    bool submitted_=false,sealed_=false;
};
}
