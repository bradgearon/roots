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
    if(lane==0) results[warp].score=score;
}
struct Buffers {
    Record *host_in=nullptr,*device_in=nullptr;
    Result *host_out=nullptr,*device_out=nullptr;
    cudaStream_t stream=nullptr;
    bool initialized=false;
    Buffers() {
        initialized=cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess &&
            cudaMallocHost(&host_in,sizeof(Record)*batch_size)==cudaSuccess &&
            cudaMallocHost(&host_out,sizeof(Result)*batch_size)==cudaSuccess &&
            cudaMalloc(&device_in,sizeof(Record)*batch_size)==cudaSuccess &&
            cudaMalloc(&device_out,sizeof(Result)*batch_size)==cudaSuccess;
    }
    ~Buffers() {
        if(stream) cudaStreamSynchronize(stream);
        if(device_in) cudaFree(device_in);
        if(device_out) cudaFree(device_out);
        if(host_in) cudaFreeHost(host_in);
        if(host_out) cudaFreeHost(host_out);
        if(stream) cudaStreamDestroy(stream);
    }
};
bool gpu_score(const Record* input,Result* output,unsigned n) {
    static Buffers b;
    if(!b.initialized || n>batch_size || n==0) return false;
    std::memcpy(b.host_in,input,n*sizeof(Record));
    if(cudaMemcpyAsync(b.device_in,b.host_in,n*sizeof(Record),cudaMemcpyHostToDevice,b.stream)!=cudaSuccess) return false;
    score_kernel<<<(n+3)/4,128,0,b.stream>>>(b.device_in,b.device_out,n);
    if(cudaGetLastError()!=cudaSuccess) return false;
    if(cudaMemcpyAsync(b.host_out,b.device_out,n*sizeof(Result),cudaMemcpyDeviceToHost,b.stream)!=cudaSuccess) return false;
    if(cudaStreamSynchronize(b.stream)!=cudaSuccess) return false;
    std::memcpy(output,b.host_out,n*sizeof(Result));
    return true;
}
}
