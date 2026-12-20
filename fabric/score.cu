#include "record.h"
#include <cuda_runtime.h>
#include <cstring>
namespace fabric {
__device__ bool matches(const Record& r,unsigned i,const char* w,unsigned n) {
    if(i+n>r.length) return false;
    for(unsigned j=0;j<n;j++) if(r.text[i+j]!=w[j]) return false;
    return true;
}
__global__ void score_kernel(const Record* records,Result* results,unsigned n) {
    unsigned warp=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    unsigned lane=threadIdx.x%32;
    if(warp>=n) return;
    const Record& r=records[warp]; unsigned score=0;
    for(unsigned i=lane;i<r.length;i+=32) {
        score+=matches(r,i,"gpu",3)+matches(r,i,"cuda",4)+
               matches(r,i,"vulkan",6)+matches(r,i,"model",5)+matches(r,i,"kernel",6);
    }
    for(int d=16;d;d/=2) score+=__shfl_down_sync(0xffffffffu,score,d);
    if(lane==0) { results[warp].score=score; results[warp].sequence=r.sequence; }
}
__global__ void resume_kernel(const Continuation* in,Completion* out,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) { out[i].sequence=in[i].sequence; out[i].value=resume_value(in[i]); }
}
template<class In,class Out> struct Buffers {
    In *host_in=nullptr,*device_in=nullptr;
    Out *host_out=nullptr,*device_out=nullptr;
    cudaStream_t stream=nullptr;
    cudaEvent_t event=nullptr;
    bool initialized=false;
    bool pending=false;
    unsigned count=0;
    Buffers() {
        initialized=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess &&
            cudaEventCreateWithFlags(&event,cudaEventDisableTiming|cudaEventBlockingSync)==cudaSuccess &&
            cudaMallocHost(&host_in,sizeof(In)*batch_size)==cudaSuccess &&
            cudaMallocHost(&host_out,sizeof(Out)*batch_size)==cudaSuccess &&
            cudaMalloc(&device_in,sizeof(In)*batch_size)==cudaSuccess &&
            cudaMalloc(&device_out,sizeof(Out)*batch_size)==cudaSuccess;
    }
    ~Buffers() {
        if(stream) cudaStreamSynchronize(stream);
        if(device_in) cudaFree(device_in);
        if(device_out) cudaFree(device_out);
        if(host_in) cudaFreeHost(host_in);
        if(host_out) cudaFreeHost(host_out);
        if(event) cudaEventDestroy(event);
        if(stream) cudaStreamDestroy(stream);
    }
    bool fail() {
        if(stream) cudaStreamSynchronize(stream);
        pending=false; initialized=false; return false;
    }
    bool upload(const In* input,unsigned n) {
        if(!initialized || pending || n>batch_size || !n) return false;
        std::memcpy(host_in,input,n*sizeof(In));
        if(cudaMemcpyAsync(device_in,host_in,n*sizeof(In),cudaMemcpyHostToDevice,stream)!=cudaSuccess) return fail();
        count=n; return true;
    }
    bool publish() {
        if(cudaGetLastError()!=cudaSuccess ||
           cudaMemcpyAsync(host_out,device_out,count*sizeof(Out),cudaMemcpyDeviceToHost,stream)!=cudaSuccess ||
           cudaEventRecord(event,stream)!=cudaSuccess) return fail();
        pending=true; return true;
    }
    bool collect(Out* output,unsigned n) {
        if(!pending || n!=count) return false;
        if(cudaEventSynchronize(event)!=cudaSuccess) return fail();
        std::memcpy(output,host_out,n*sizeof(Out)); pending=false; return true;
    }
};
static Buffers<Record,Result>* score_slot(unsigned slot) {
    // One submitting/collecting host worker owns these slots.
    static Buffers<Record,Result> slots[max_slots];
    return slot<max_slots ? &slots[slot] : nullptr;
}
bool gpu_submit(unsigned slot,const Record* input,unsigned n) {
    auto* b=score_slot(slot);
    if(!b || !b->upload(input,n)) return false;
    score_kernel<<<(n+3)/4,128,0,b->stream>>>(b->device_in,b->device_out,n);
    return b->publish();
}
bool gpu_collect(unsigned slot,Result* output,unsigned n) {
    auto* b=score_slot(slot);
    return b && b->collect(output,n);
}
bool gpu_resume(const Continuation* input,Completion* output,unsigned n) {
    // Independent CPU-return worker, with its own stream and staging buffers.
    static Buffers<Continuation,Completion> b;
    if(!b.upload(input,n)) return false;
    resume_kernel<<<(n+127)/128,128,0,b.stream>>>(b.device_in,b.device_out,n);
    return b.publish() && b.collect(output,n);
}
}
