#pragma once
#include "generic-operation-memo.h"
#include "operation-memo-layout.h"
#include <cuda_runtime.h>
namespace roots::rax2::generic_memo {
// All calls on a single ordered stream; no host round trip, allocation,
// or synchronization. Fully checked exact keys, not hash-only hits.
static __device__ __forceinline__ unsigned block_xor(unsigned h,unsigned* scratch){
    const unsigned lane=threadIdx.x&31u,warp=threadIdx.x>>5;
    for(unsigned d=16;d;d>>=1)h^=__shfl_down_sync(0xffffffffu,h,d);
    if(!lane)scratch[warp]=h;
    __syncthreads();
    if(warp==0){
        h=lane<8?scratch[lane]:0;
        for(unsigned d=16;d;d>>=1)h^=__shfl_down_sync(0xffffffffu,h,d);
        if(!lane)scratch[0]=h;
    }
    __syncthreads();
    return scratch[0];
}
static __global__ void find_record(View v,unsigned tensor,unsigned op,
    const std::uint32_t* x,unsigned nx,std::uint32_t* y,unsigned ny){
    __shared__ unsigned hashes[256],first,width,mask,bad,selected,fp,empty;
    const unsigned tid=threadIdx.x;
    if(v.enabled&&!*v.enabled){if(!tid){v.state[0]=0;v.state[1]=v.slots;}return;}
    unsigned h=0;
    for(unsigned i=tid;i<nx;i+=256)h^=operation_memo::mix(x[i],i);
    h=block_xor(h,hashes);
    if(!tid){
        h=hashes[0]^operation_memo::mix(tensor,nx)^operation_memo::mix(op,nx+1)^
            operation_memo::mix(ny,nx+2)^operation_memo::mix(nx,nx+3);
        // Retained partitions have at most 32 entries. Search the full
        // tensor-local window, not an undersized hash bucket.
        const auto b=v.retain?operation_memo::Bucket{0,v.slots}:operation_memo::bucket(h,v.slots);
        first=b.first;width=b.width;fp=h?h:1;mask=bad=0;empty=v.slots;
        for(unsigned w=0;w<width;++w){
            const auto* r=v.records+std::size_t(first+w)*v.stride;
            const auto fingerprint=v.fingerprints?v.fingerprints[first+w]:r[0];
            if(!fingerprint&&empty==v.slots)empty=first+w;
            if(fingerprint==fp&&r[0]==fp&&r[1]==tensor&&r[2]==op&&r[3]==nx&&r[4]==ny)mask|=1u<<w;
        }
        hashes[0]=h;
    }
    __syncthreads();
    for(unsigned w=0;w<width;++w)if(mask&(1u<<w)){
        const auto* r=v.records+std::size_t(first+w)*v.stride+header_words;
        for(unsigned i=tid;i<nx;i+=256)if(r[i]!=x[i]){atomicOr(&bad,1u<<w);break;}
    }
    __syncthreads();
    if(!tid){
        const auto hits=mask&~bad;
        selected=hits?first+unsigned(__ffs(int(hits))-1):
            empty<v.slots?empty:v.retain?v.slots:operation_memo::victim(hashes[0],{first,width});
        if(v.priority_retention&&v.scores){
            const auto priority=operation_memo::key_priority(fp);
            if(hits)operation_memo::priority_reward(v.scores,selected,priority);
            else{
                if(empty==v.slots)selected=v.preserve_on_full?v.slots:
                    operation_memo::admission_slot(hashes[0],{first,width},v.scores,priority,v.slots);
                if(selected<v.slots)v.scores[selected]=operation_memo::admitted_priority(priority);
            }
        }
        v.state[0]=hits!=0;v.state[1]=selected;
        if(v.device_local)v.state[2]=fp;
        ++v.counters[0];if(hits)++v.counters[1];
        if(!v.device_local)__threadfence_system();
    }
    __syncthreads();
    if(mask&~bad){
        const auto* r=v.records+std::size_t(selected)*v.stride+header_words+nx;
        for(unsigned i=tid;i<ny;i+=256)y[i]=r[i];
    }
}
// Adaptive retained tables use the same record ABI and exact comparison,
// but do not constrain a tensor to the legacy 32-bit candidate mask.
static __global__ void find_adaptive_record(View v,unsigned tensor,unsigned op,
    const std::uint32_t* x,unsigned nx,std::uint32_t* y,unsigned ny){
    __shared__ unsigned hashes[256],fp,candidate,empty,begin,bad,selected,hit;
    const unsigned tid=threadIdx.x;
    if(v.enabled&&!*v.enabled){if(!tid){v.state[0]=0;v.state[1]=v.slots;}return;}
    unsigned h=0;
    for(unsigned i=tid;i<nx;i+=256)h^=operation_memo::mix(x[i],i);
    h=block_xor(h,hashes);
    if(!tid){
        h=hashes[0]^operation_memo::mix(tensor,nx)^operation_memo::mix(op,nx+1)^
            operation_memo::mix(ny,nx+2)^operation_memo::mix(nx,nx+3);
        hashes[0]=h;fp=h?h:1;begin=0;empty=v.slots;selected=v.slots;hit=0;
    }
    __syncthreads();
    for(;;){
        if(!tid){candidate=v.slots;bad=0;}
        __syncthreads();
        unsigned local=v.slots,free=v.slots;
        for(unsigned k=begin+tid;k<v.slots;k+=256){
            const auto f=v.fingerprints[k];
            if(!f&&k<free)free=k;
            if(f!=fp)continue;
            const auto* r=v.records+std::size_t(k)*v.stride;
            if(r[0]==fp&&r[1]==tensor&&r[2]==op&&r[3]==nx&&r[4]==ny&&k<local)local=k;
        }
        // Reduce within each warp before touching shared directory minima.
        for(unsigned delta=16;delta;delta>>=1){
            local=min(local,__shfl_down_sync(0xffffffffu,local,delta));
            free=min(free,__shfl_down_sync(0xffffffffu,free,delta));
        }
        if(!(tid&31)){
            if(local<v.slots)atomicMin(&candidate,local);
            if(free<v.slots)atomicMin(&empty,free);
        }
        __syncthreads();
        if(candidate==v.slots)break;
        const auto* r=v.records+std::size_t(candidate)*v.stride+header_words;
        for(unsigned i=tid;i<nx;i+=256)if(r[i]!=x[i]){atomicOr(&bad,1u);break;}
        __syncthreads();
        if(!bad){if(!tid){selected=candidate;hit=1;}break;}
        if(!tid)begin=candidate+1;
        __syncthreads();
    }
    __syncthreads();
    if(!tid){
        if(v.priority_retention&&v.scores){
            const auto priority=operation_memo::key_priority(fp);
            if(hit)operation_memo::priority_reward(v.scores,selected,priority);
            else{
                selected=empty<v.slots?empty:v.preserve_on_full?v.slots:
                    operation_memo::admission_slot(hashes[0],{0,v.slots},v.scores,priority,v.slots);
                if(selected<v.slots)v.scores[selected]=operation_memo::admitted_priority(priority);
            }
        }else{
            if(hit)operation_memo::reward(v.scores,selected);
            else if(empty<v.slots)selected=empty;
            else selected=operation_memo::retained_victim(hashes[0],{0,v.slots},v.scores);
            if(!hit&&v.scores)v.scores[selected]=1;
        }
        v.state[0]=hit;v.state[1]=selected;
        if(v.device_local)v.state[2]=fp;
        ++v.counters[0];if(hit)++v.counters[1];
        if(!v.device_local)__threadfence_system();
    }
    __syncthreads();
    if(hit){
        const auto* r=v.records+std::size_t(selected)*v.stride+header_words+nx;
        for(unsigned i=tid;i<ny;i+=256)y[i]=r[i];
    }
}
static __global__ void save_record(View v,unsigned tensor,unsigned op,
    const std::uint32_t* x,unsigned nx,const std::uint32_t* y,unsigned ny){
    if(v.state[0]||v.state[1]>=v.slots)return;
    const unsigned tid=threadIdx.x,k=v.state[1];
    __shared__ unsigned hashes[256];
    unsigned h=0;
    if(v.device_local)h=v.state[2];
    else{
        for(unsigned i=tid;i<nx;i+=256)h^=operation_memo::mix(x[i],i);
        h=block_xor(h,hashes);
    }
    auto* r=v.records+std::size_t(k)*v.stride;
    if(!tid){r[0]=0;r[1]=tensor;r[2]=op;r[3]=nx;r[4]=ny;}
    __syncthreads();
    for(unsigned i=tid;i<nx;i+=256)r[header_words+i]=x[i];
    for(unsigned i=tid;i<ny;i+=256)r[header_words+nx+i]=y[i];
    // Padding never retains another tensor's older result.
    for(unsigned i=header_words+nx+ny+tid;i<v.stride;i+=256)r[i]=0;
    if(!v.device_local)__threadfence_system();
    __syncthreads();
    if(!tid){
        if(!v.device_local)h=hashes[0]^operation_memo::mix(tensor,nx)^operation_memo::mix(op,nx+1)^
            operation_memo::mix(ny,nx+2)^operation_memo::mix(nx,nx+3);
        r[0]=h?h:1;
        if(!v.device_local)__threadfence_system();
        v.dirty[k]=1;
        if(!v.device_local)__threadfence_system();
        if(v.fingerprints)v.fingerprints[k]=h?h:1;
    }
}
inline cudaError_t lookup(View v,unsigned tensor,unsigned op,const float* x,unsigned nx,
                          float* y,unsigned ny,cudaStream_t stream){
    if(!v.eligible(nx,ny))return cudaErrorInvalidValue;
    if(v.retain&&v.scores&&v.fingerprints&&(!v.priority_retention||v.slots>32))
        find_adaptive_record<<<1,256,0,stream>>>(v,tensor,op,reinterpret_cast<const std::uint32_t*>(x),nx,
            reinterpret_cast<std::uint32_t*>(y),ny);
    else {
        if(v.retain&&v.slots>32)return cudaErrorInvalidValue;
        find_record<<<1,256,0,stream>>>(v,tensor,op,reinterpret_cast<const std::uint32_t*>(x),nx,
            reinterpret_cast<std::uint32_t*>(y),ny);
    }
    return cudaPeekAtLastError();
}
inline cudaError_t save(View v,unsigned tensor,unsigned op,const float* x,unsigned nx,
                        const float* y,unsigned ny,cudaStream_t stream){
    save_record<<<1,256,0,stream>>>(v,tensor,op,reinterpret_cast<const std::uint32_t*>(x),nx,
        reinterpret_cast<const std::uint32_t*>(y),ny);
    return cudaPeekAtLastError();
}
} // namespace roots::rax2::generic_memo
