#pragma once
#include "storage-array-pipe.h"
#include "cuda-destination.h"

namespace roots::memory::array_pipe {
// Borrow an existing CUDA allocation and two explicit streams on one device.
// The pipe owns neither. Keep them alive through producer/consumer shutdown.
// The caller serializes compute stream submission with its graph scheduler.
// This baseline retires each staging copy before returning the borrowed RAM.
inline sink to_cuda(void* device_base,bytes capacity,cudaStream_t transfer,cudaStream_t compute,
                    int device,std::shared_ptr<std::mutex> compute_submission){
    if(!device_base||!capacity||!transfer||!compute||!compute_submission)
        throw std::invalid_argument("CUDA array sink");
    struct state {
        unsigned char* base;
        bytes length;
        cudaStream_t transfer,compute;
        int device;
        std::shared_ptr<std::mutex> lock;
        void select()const{cuda_destination_check(cudaSetDevice(device),"array CUDA device");}
    };
    auto s=std::make_shared<state>(state{static_cast<unsigned char*>(device_base),capacity,transfer,compute,device,std::move(compute_submission)});
    return {false,[s](bytes at,const void* p,size_t n){
        check_range(s->length,at,n);s->select();
        cuda_destination piece(s->base+host_size(at),n,s->transfer);
        piece.append(p,0,n);piece.seal();piece.synchronize();
    },[s](size_t,const range& r){
        check_range(s->length,r.destination_offset,r.length);s->select();
        std::lock_guard<std::mutex> lock(*s->lock);
        cudaEvent_t event=nullptr;
        cuda_destination_check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming),"array CUDA publication event");
        try{
            cuda_destination_check(cudaEventRecord(event,s->transfer),"array CUDA publication record");
            cuda_destination_check(cudaStreamWaitEvent(s->compute,event,0),"array CUDA compute acquire");
            // The event can be destroyed after enqueue; CUDA retains it
            // until pending waits complete. Only this stream is admitted.
        }catch(...){(void)cudaEventDestroy(event);throw;}
        cuda_destination_check(cudaEventDestroy(event),"array CUDA publication event destroy");
    }};
}
}
