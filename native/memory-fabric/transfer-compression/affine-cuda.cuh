#pragma once
#include "affine-assembly.h"
#include "compression-cuda.cuh"
#include <cub/device/device_reduce.cuh>
#include "affine-repack.cuh"
namespace roots::memory::affine {
namespace gpu=compression::gpu;
namespace kernels {
inline constexpr word threads=128,warps=threads/32;
static __device__ integer warp_dot(const descriptor* ad,const word* ap,word ai,metadata ma,
                                   const descriptor* bd,const word* bp,word bi,metadata mb,word n){
    const word lane=threadIdx.x%32;
    const auto a=ad[ai],b=bd[bi];word sa=0,sb=0,cross=0;
    for(word j=lane;j<(n+3)/4;j+=32){
        const word x=lanes(ap,a,j),y=lanes(bp,b,j);
        sa=__dp4a(x,0x01010101u,sa);
        sb=__dp4a(y,0x01010101u,sb);
        cross=__dp4a(x,y,cross);
    }
    for(int k=16;k;k/=2){
        sa+=__shfl_down_sync(0xffffffffu,sa,k);
        sb+=__shfl_down_sync(0xffffffffu,sb,k);
        cross+=__shfl_down_sync(0xffffffffu,cross,k);
    }
    return lane==0?correct_dot(a,b,ma,mb,n,sa,sb,cross):0;
}
static __global__ void dot_partials(const descriptor* ad,const word* ap,metadata ma,
                                   const descriptor* bd,const word* bp,metadata mb,
                                   word n,word nb,integer* out){
    const word b=blockIdx.x*warps+threadIdx.x/32;
    if(b>=nb)return;
    const word remain=n-b*block_words,len=remain<block_words?remain:block_words;
    const integer v=warp_dot(ad,ap,b,ma,bd,bp,b,mb,len);
    if(threadIdx.x%32==0)out[b]=v;
}
static __global__ void matrix(const descriptor* ad,const word* ap,metadata ma,
                              const descriptor* xd,const word* xp,metadata mx,
                              word k,word nb,integer* out){
    const word r=blockIdx.x,w=threadIdx.x/32;
    integer partial=0;
    for(word b=w;b<nb;b+=warps){
        const word remain=k-b*block_words,len=remain<block_words?remain:block_words;
        partial+=warp_dot(ad,ap,r*nb+b,ma,xd,xp,b,mx,len);
    }
    __shared__ integer shared[warps];
    if(threadIdx.x%32==0)shared[w]=partial;
    __syncthreads();
    if(threadIdx.x==0){
        integer total=0;for(word i=0;i<warps;++i)total+=shared[i];out[r]=total;
    }
}
}
struct device_result {
    gpu::buffer<integer> grid;word count;int exponent;int device=-1;bool exact=false;
};
// CPU reference packing + one upload; all subsequent math is GPU-resident.
// Owner serializes calls, keeps current device/stream alive, and retains
// results until retirement. No raw pointers or untrusted format import.
class device_tensor {
    word n_;int device_=-1;
    state state_;
    gpu::buffer<descriptor> desc_;
    gpu::buffer<word> data_;
    u64 bytes_;
    device_tensor(word n,int device,repacked_device&& p)
      :n_(n),device_(device),state_(p.transform),desc_(std::move(p.desc)),data_(std::move(p.payload)),
       bytes_(u64(blocks(n))*sizeof(descriptor)+u64(p.data_words)*4){}
    void current()const{
        int d=-1;gpu::check(cudaGetDevice(&d),"RAC1 current device");
        if(d!=device_)throw std::invalid_argument("RAC1 device mismatch");
    }
public:
    device_tensor(const image& src,cudaStream_t stream)
      :n_(src.count()),state_(src.transform()),desc_(src.descriptors().size()),
       data_(src.payload().size()),bytes_(src.resident_bytes()){
        gpu::check(cudaGetDevice(&device_),"RAC1 device");
        try{
            gpu::check(cudaMemcpyAsync(desc_.get(),src.descriptors().data(),src.descriptors().size()*sizeof(descriptor),cudaMemcpyHostToDevice,stream),"RAC1 descriptor upload");
            if(!src.payload().empty())gpu::check(cudaMemcpyAsync(data_.get(),src.payload().data(),src.payload().size()*4,cudaMemcpyHostToDevice,stream),"RAC1 lane upload");
            gpu::check(cudaStreamSynchronize(stream),"RAC1 upload retired");
        }catch(...){gpu::retire_on_error(stream);throw;}
    }
    device_tensor(const device_tensor&)=delete;
    device_tensor& operator=(const device_tensor&)=delete;
    static device_tensor repack_exact(const device_result& r,repack_op op,cudaStream_t stream){
        int d=-1;gpu::check(cudaGetDevice(&d),"RAC1 graph device");
        if(d!=r.device||!r.exact)throw std::invalid_argument("RAC1 exact result provenance or device");
        return device_tensor(r.count,d,repack_accumulator(r.grid.get(),r.count,r.exponent,op,stream));
    }
    word count()const{return n_;}
    u64 resident_bytes()const{return bytes_;}
    // No device writes, kernel launches, or payload copies for these operations.
    void add_grid(integer b){state_.add_grid(b);}
    void add_float(float b){state_.add_grid(float_grid(b,state_.get().exponent,true));}
    void mul_grid(integer a){state_.mul_grid(a);}
    void shift_exponent(int e){state_.shift_exponent(e);}
    void mul_dyadic(integer a,int e){state_.mul_dyadic(a,e);}
    device_result dot(const device_tensor& b,cudaStream_t stream)const{
        current();b.current();
        if(n_!=b.n_)throw std::invalid_argument("RAC1 GPU dot extent");
        const auto astate=state_.get(),bstate=b.state_.get();
        dot_bound(astate,bstate,n_);
        const word nb=blocks(n_);
        gpu::buffer<integer> partial(nb);
        device_result out{gpu::buffer<integer>(1),1,astate.exponent+bstate.exponent,device_,state_.error_bound()==0&&b.state_.error_bound()==0};
        gpu::buffer<unsigned char> scratch;
        try{
            kernels::dot_partials<<<(nb+kernels::warps-1)/kernels::warps,kernels::threads,0,stream>>>(desc_.get(),data_.get(),astate,b.desc_.get(),b.data_.get(),bstate,n_,nb,partial.get());
            gpu::check(cudaGetLastError(),"RAC1 dot partials");
            size_t size=0;
            gpu::check(cub::DeviceReduce::Sum(nullptr,size,partial.get(),out.grid.get(),int(nb),stream),"RAC1 reduce size");
            scratch=gpu::buffer<unsigned char>(size);
            gpu::check(cub::DeviceReduce::Sum(scratch.get(),size,partial.get(),out.grid.get(),int(nb),stream),"RAC1 reduce");
            gpu::check(cudaStreamSynchronize(stream),"RAC1 dot retired");
        }catch(...){gpu::retire_on_error(stream);throw;}
        return out;
    }
    device_result matvec(word rows,word k,const device_tensor& x,cudaStream_t stream)const{
        current();x.current();matrix_geometry(n_,rows,k,x.n_);
        const auto ma=state_.get(),mx=x.state_.get();
        dot_bound(ma,mx,k);
        device_result out{gpu::buffer<integer>(rows),rows,ma.exponent+mx.exponent,device_,state_.error_bound()==0&&x.state_.error_bound()==0};
        try{
            kernels::matrix<<<rows,kernels::threads,0,stream>>>(desc_.get(),data_.get(),ma,x.desc_.get(),x.data_.get(),mx,k,blocks(k),out.grid.get());
            gpu::check(cudaGetLastError(),"RAC1 matvec");
            gpu::check(cudaStreamSynchronize(stream),"RAC1 matvec retired");
        }catch(...){gpu::retire_on_error(stream);throw;}
        return out;
    }
};
}
