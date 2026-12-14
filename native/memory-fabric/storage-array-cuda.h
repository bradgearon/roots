#pragma once
#include "storage-array-pipe.h"
#include "cuda-destination.h"

namespace roots::memory::array_pipe {
// Borrow an existing CUDA allocation and two explicit streams on one device.
// The pipe owns neither. Keep them alive through producer/consumer shutdown.
// The caller serializes compute stream submission with its graph scheduler.
// Bounded pinned staging is reused only after its DMA event retires.
class cuda_sink_state {
    unsigned char* base_;
    bytes capacity_,chunk_;
    cudaStream_t transfer_,compute_;
    int device_;
    std::shared_ptr<std::mutex> submission_;
    void* staging_=nullptr;
    cudaEvent_t event_=nullptr;
    bool failed_=false,submitted_=false;
    struct device_scope {
        int previous=-1;
        explicit device_scope(int device){
            cuda_destination_check(cudaGetDevice(&previous),"array CUDA current device");
            if(previous!=device)cuda_destination_check(cudaSetDevice(device),"array CUDA device");
        }
        ~device_scope(){if(previous>=0)(void)cudaSetDevice(previous);}
    };
    void cleanup()noexcept{
        int previous=-1;if(cudaGetDevice(&previous)!=cudaSuccess||cudaSetDevice(device_)!=cudaSuccess)return;
        if(submitted_)(void)cudaStreamSynchronize(transfer_);
        if(event_)(void)cudaEventDestroy(event_);
        if(staging_)(void)cudaFreeHost(staging_);
        if(previous!=device_)(void)cudaSetDevice(previous);
    }
public:
    cuda_sink_state(void* base,bytes capacity,cudaStream_t transfer,cudaStream_t compute,
                    int device,std::shared_ptr<std::mutex> submission,bytes chunk)
        :base_(static_cast<unsigned char*>(base)),capacity_(capacity),chunk_(chunk),transfer_(transfer),compute_(compute),
         device_(device),submission_(std::move(submission)){
        if(!base_||!capacity_||!transfer_||!compute_||!submission_||!chunk_||chunk_>64*striped::mib)
            throw std::invalid_argument("CUDA array sink");
        device_scope current(device_);
        try{
            cudaPointerAttributes attributes{};
            cuda_destination_check(cudaPointerGetAttributes(&attributes,base_),"array CUDA destination pointer");
            if(attributes.type!=cudaMemoryTypeDevice||attributes.device!=device_)
                throw std::invalid_argument("array CUDA destination must belong to selected device");
            cuda_destination_check(cudaMallocHost(&staging_,host_size(chunk_)),"array CUDA pinned staging");
            cuda_destination_check(cudaEventCreateWithFlags(&event_,cudaEventDisableTiming),"array CUDA publication event");
        }catch(...){cleanup();throw;}
    }
    cuda_sink_state(const cuda_sink_state&)=delete;
    ~cuda_sink_state(){cleanup();}
    void write(bytes at,const void* p,size_t n){
        check_range(capacity_,at,n);
        if(failed_||!p||!n||n>chunk_)throw std::invalid_argument("array CUDA write");
        device_scope current(device_);
        try{
            std::memcpy(staging_,p,n);
            submitted_=true;
            cuda_destination_check(cudaMemcpyAsync(base_+host_size(at),staging_,n,cudaMemcpyHostToDevice,transfer_),"array CUDA upload");
            cuda_destination_check(cudaEventRecord(event_,transfer_),"array CUDA publication record");
            cuda_destination_check(cudaEventSynchronize(event_),"array CUDA staging retirement");
            submitted_=false;
        }catch(...){failed_=true;if(submitted_)(void)cudaStreamSynchronize(transfer_);throw;}
    }
    void acquire(const range& r){
        check_range(capacity_,r.destination_offset,r.length);
        if(failed_)throw std::logic_error("array CUDA sink failed");
        device_scope current(device_);
        std::lock_guard<std::mutex> lock(*submission_);
        // The event represents all preceding chunks on this transfer stream.
        // CUDA wait captures the event record at enqueue time, so subsequent
        // producer records cannot retarget this already-enqueued dependency.
        cuda_destination_check(cudaStreamWaitEvent(compute_,event_,0),"array CUDA compute acquire");
    }
};
inline sink to_cuda(void* device_base,bytes capacity,cudaStream_t transfer,cudaStream_t compute,
                    int device,std::shared_ptr<std::mutex> compute_submission,bytes chunk=8*striped::mib){
    auto s=std::make_shared<cuda_sink_state>(device_base,capacity,transfer,compute,device,std::move(compute_submission),chunk);
    return {false,[s](bytes at,const void* p,size_t n){s->write(at,p,n);},
                  [s](size_t,const range& r){s->acquire(r);}};
}
}
