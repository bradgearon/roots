#include "moe-q8-cpu-order.h"
#include "../memory-fabric/transfer-compression/compression-cuda.cuh"
#include <cuda_fp16.h>
#include <cstring>
#include <vector>
#include <cmath>
#include "../rax-reference/rax-reference.hpp"
namespace roots::q8_cpu_order {
namespace g=roots::memory::compression::gpu;
using u64=std::uint64_t;
using u32=std::uint32_t;
using u16=std::uint16_t;
constexpr unsigned native_block=34,block_cols=32;
static void require(bool b,const char* why){if(!b)throw std::invalid_argument(why);}
static int device(){
    int count=0;g::check(cudaGetDeviceCount(&count),"Q8 ordered CUDA devices");
    for(int i=0;i<count;++i){
        cudaDeviceProp p{};g::check(cudaGetDeviceProperties(&p,i),"Q8 ordered CUDA props");
        if(p.major==12&&p.minor==0&&std::string(p.name).find("RTX 5080")!=std::string::npos)return i;
    }
    throw std::runtime_error("Q8 ordered RTX 5080 unavailable");
}
struct scoped_device {
    int old=-1;
    explicit scoped_device(int d){g::check(cudaGetDevice(&old),"Q8 current device");g::check(cudaSetDevice(d),"Q8 device");}
    ~scoped_device(){if(cudaSetDevice(old)!=cudaSuccess)std::abort();}
};
struct stream {
    cudaStream_t value=nullptr;
    stream(){g::check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking),"Q8 stream");}
    ~stream(){if(value)(void)cudaStreamDestroy(value);}
    stream(const stream&)=delete;
};
// Native Q8_0 is 2-byte half scale + 32 signed codes. Separate the
// scales from aligned groups of four codes, preserving every bit.
static void split(const unsigned char* source,size_t blocks,std::vector<u16>& scales,std::vector<u32>& codes,bool activation){
    require(source&&blocks,"Q8 split extent");
    scales.resize(blocks);codes.resize(blocks*8);
    for(size_t i=0;i<blocks;++i){
        const auto* p=source+i*native_block;
        std::memcpy(&scales[i],p,2);
        require((scales[i]&0x7c00u)!=0x7c00u,"Q8 nonfinite scale");
        std::memcpy(codes.data()+i*8,p+2,32);
        if(activation)for(unsigned j=0;j<32;++j)
            require(p[2+j]!=0x80,"Q8 activation outside stock quantizer range");
    }
}
// RAX2 Words keeps exact raw bit patterns or canonical dictionary IDs.
// The CUDA reader consumes packed IDs directly; no expanded GPU field
// or dense weight buffer. The host validated every ID and tail bit.
template<class T> struct field_view {
    const unsigned char* data;
    const T* dictionary;
    unsigned bits;
    __device__ T at(size_t i)const{
        if(!dictionary)return reinterpret_cast<const T*>(data)[i];
        if(!bits)return dictionary[0];
        const size_t bit=i*bits,p=bit/8;
        const unsigned shift=unsigned(bit%8),n=(shift+bits+7)/8;
        u32 v=0;
        for(unsigned j=0;j<n;++j)v|=u32(data[p+j])<<(8*j);
        return dictionary[(v>>shift)&((1u<<bits)-1u)];
    }
};
template<class T> struct field {
    g::buffer<unsigned char> data;
    g::buffer<T> dictionary;
    u64 bytes=0,archive_bytes=0;
    unsigned bits=0;
    bool packed=false;
    void upload(const std::vector<T>& raw,bool reference){
        require(!raw.empty(),"RAX2 Q8 field empty");
        if(reference){
            namespace r=roots::rax2;
            std::vector<r::U> values(raw.begin(),raw.end());
            // Existing RAX2 compiler and checked RNR2 archive, not a
            // second independently invented dictionary representation.
            const auto encoded=r::encode(values,sizeof(T));
            const auto archive=r::archive(encoded);
            const auto decoded=r::parse(archive);
            for(size_t i=0;i<raw.size();++i)
                require(decoded.at(i)==r::U(raw[i]),"RAX2 Q8 exact field roundtrip");
            archive_bytes=archive.size();
            if(decoded.packed()){
                packed=true;bits=decoded.bits;
                std::vector<T> dict(decoded.dict.begin(),decoded.dict.end());
                bytes=decoded.data.size()+dict.size()*sizeof(T);
                require(bytes<raw.size()*sizeof(T),"RAX2 dictionary larger than source");
                data=g::buffer<unsigned char>(decoded.data.size());
                dictionary=g::buffer<T>(dict.size());
                if(!decoded.data.empty())
                    g::check(cudaMemcpy(data.get(),decoded.data.data(),decoded.data.size(),cudaMemcpyHostToDevice),"RAX2 packed IDs");
                g::check(cudaMemcpy(dictionary.get(),dict.data(),dict.size()*sizeof(T),cudaMemcpyHostToDevice),"RAX2 dictionary");
                return;
            }
        }
        bytes=raw.size()*sizeof(T);
        data=g::buffer<unsigned char>(size_t(bytes));
        g::check(cudaMemcpy(data.get(),raw.data(),size_t(bytes),cudaMemcpyHostToDevice),"Q8 literal field");
    }
    field_view<T> view()const{return {data.get(),dictionary.get(),bits};}
};
template<bool Reference> static __global__ void dot_rows(field_view<u16> ws,field_view<u32> wq,const u16* xs,const u32* xq,
                                unsigned rows,unsigned nb,float* out){
    const unsigned lane=threadIdx.x%32,group=lane%8;
    const unsigned row=blockIdx.x*(blockDim.x/8)+threadIdx.x/8;
    const unsigned mask=__ballot_sync(0xffffffffu,row<rows);
    if(row>=rows)return;
    float acc=0.0f;
    // Same eight four-product groups as pinned AVX2/VNNI vec_dot.
    // Each group's FMA is performed in the original block order.
    for(unsigned b=0;b<nb;++b){
        const size_t i=size_t(row)*nb+b;
        u32 code;u16 scale;
        if constexpr(Reference){code=wq.at(i*8+group);scale=ws.at(i);}
        else{code=reinterpret_cast<const u32*>(wq.data)[i*8+group];scale=reinterpret_cast<const u16*>(ws.data)[i];}
        const int q=__dp4a(static_cast<int>(code),static_cast<int>(xq[b*8+group]),0);
        const float d=__fmul_rn(__half2float(__ushort_as_half(scale)),__half2float(__ushort_as_half(xs[b])));
        acc=__fmaf_rn(d,float(q),acc);
    }
    // AVX2 hsum: add upper/lower 128-bit halves, then high/low
    // pairs, then the first two lanes. Do not reassociate.
    acc=__fadd_rn(acc,__shfl_xor_sync(mask,acc,4,8));
    acc=__fadd_rn(acc,__shfl_xor_sync(mask,acc,2,8));
    acc=__fadd_rn(acc,__shfl_xor_sync(mask,acc,1,8));
    if(!group)out[row]=acc;
}
struct session::impl {
    int dev;
    unsigned rows,cols,nb;
    u64 reserve,weight_bytes,activation_total=0;
    stream queue;
    field<u16> ws;
    field<u32> wq;
    g::buffer<u16> xs;
    g::buffer<u32> xq;
    g::buffer<float> y;
    std::vector<u16> host_scales;
    std::vector<u32> host_codes;
    impl(int d,unsigned r,unsigned k,u64 budget):dev(d),rows(r),cols(k),nb(k/32),
        reserve(budget),weight_bytes(0),xs(nb),xq(size_t(nb)*8),y(r){}
};
u64 session::required(unsigned rows,unsigned cols){
    require(rows&&rows<=8192&&cols&&cols<=8192&&cols%32==0&&u64(rows)*cols<=8u*1024u*1024u,"Q8 ordered shape");
    return u64(rows+1)*(cols/32)*native_block+u64(rows)*sizeof(float);
}
session::session(unsigned rows,unsigned cols,const unsigned char* source,size_t bytes,u64 budget,bool reference_fields){
    const auto needed=required(rows,cols),blocks=size_t(rows)*(cols/32);
    require(needed<=budget&&bytes==blocks*native_block&&source,"Q8 ordered admission");
    const auto dev=device();scoped_device use(dev);
    auto next=std::make_unique<impl>(dev,rows,cols,needed);
    std::vector<u16> scales;std::vector<u32> codes;split(source,blocks,scales,codes,false);
    next->ws.upload(scales,reference_fields);
    next->wq.upload(codes,reference_fields);
    next->weight_bytes=next->ws.bytes+next->wq.bytes;
    next->reserve=next->weight_bytes+u64(next->nb)*native_block+u64(rows)*sizeof(float);
    require(next->reserve<=needed&&next->reserve<=budget,"Q8 RAX2 resident extent");
    p_=std::move(next);
}
session::~session(){
    if(p_){scoped_device use(p_->dev);g::retire_on_error(p_->queue.value);p_.reset();}
}
void session::compute(const unsigned char* activation,size_t bytes,float* output){
    require(bytes==size_t(p_->nb)*native_block&&activation&&output,"Q8 ordered activation extent");
    split(activation,p_->nb,p_->host_scales,p_->host_codes,true);
    scoped_device use(p_->dev);auto q=p_->queue.value;
    try{
        g::check(cudaMemcpyAsync(p_->xs.get(),p_->host_scales.data(),p_->nb*2,cudaMemcpyHostToDevice,q),"Q8 ordered input scales");
        g::check(cudaMemcpyAsync(p_->xq.get(),p_->host_codes.data(),p_->nb*32,cudaMemcpyHostToDevice,q),"Q8 ordered input codes");
        if(reference_fields())
            dot_rows<true><<<(p_->rows+15)/16,128,0,q>>>(p_->ws.view(),p_->wq.view(),p_->xs.get(),p_->xq.get(),p_->rows,p_->nb,p_->y.get());
        else
            dot_rows<false><<<(p_->rows+15)/16,128,0,q>>>(p_->ws.view(),p_->wq.view(),p_->xs.get(),p_->xq.get(),p_->rows,p_->nb,p_->y.get());
        g::check(cudaGetLastError(),"Q8 ordered DP4A");
        g::check(cudaMemcpyAsync(output,p_->y.get(),p_->rows*4,cudaMemcpyDeviceToHost,q),"Q8 ordered result");
        g::check(cudaStreamSynchronize(q),"Q8 ordered retirement");
    }catch(...){g::retire_on_error(q);throw;}
    for(unsigned r=0;r<p_->rows;++r)if(!std::isfinite(output[r]))throw std::overflow_error("Q8 ordered nonfinite output");
    p_->activation_total+=bytes;
}
u64 session::reserved_bytes()const{return p_->reserve;}
u64 session::weight_upload_bytes()const{return p_->weight_bytes;}
u64 session::activation_bytes()const{return p_->activation_total;}
bool session::reference_fields()const{return p_->ws.packed||p_->wq.packed;}
unsigned session::packed_field_count()const{return unsigned(p_->ws.packed)+unsigned(p_->wq.packed);}
u64 session::reference_archive_bytes()const{return p_->ws.archive_bytes+p_->wq.archive_bytes;}
}
