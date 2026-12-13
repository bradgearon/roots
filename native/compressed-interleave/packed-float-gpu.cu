#include "packed-float-gpu.h"
#include "../memory-fabric/transfer-compression/compression-cuda.cuh"
#include <cstdlib>
namespace roots::packed_float_gpu {
namespace g=roots::memory::compression::gpu;
using a::word;using a::u64;using a::descriptor;
static int find_device(){
    int count=0;g::check(cudaGetDeviceCount(&count),"packed FP32 devices");
    for(int i=0;i<count;++i){
        cudaDeviceProp p{};g::check(cudaGetDeviceProperties(&p,i),"packed FP32 device properties");
        if(p.major==12&&p.minor==0&&std::string(p.name).find("RTX 5080")!=std::string::npos)return i;
    }
    throw std::runtime_error("packed FP32 RTX 5080 missing");
}
struct device_scope {
    int previous=-1;
    explicit device_scope(int device){
        g::check(cudaGetDevice(&previous),"packed FP32 current device");
        g::check(cudaSetDevice(device),"packed FP32 select device");
    }
    ~device_scope(){if(cudaSetDevice(previous)!=cudaSuccess)std::abort();}
};
struct stream {
    cudaStream_t value=nullptr;
    stream(){g::check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking),"packed FP32 stream");}
    ~stream(){if(value)(void)cudaStreamDestroy(value);}
    stream(const stream&)=delete;stream& operator=(const stream&)=delete;
};
// One warp per row, four rows per CTA. Decode unsigned lane codes
// into registers and evaluate the affine weight in FP32. No activation
// quantization, FP64 GPU dependency, or global dense weight buffer.
static __global__ void project(const descriptor* desc,const word* packed,const int* exp,
                               const float* x,word rows,word nb,float* y){
    const word row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    if(row>=rows)return;
    const int e=exp[row];
    float total=0;
    for(word b=0;b<nb;++b){
        const auto d=desc[row*nb+b];
        const float base=ldexpf(float(d.base),e),stride=ldexpf(float(d.stride),e);
        for(word j=lane;j<64;j+=32){
            word q=a::lanes(packed,d,j,256);
            const word at=b*256+4*j;
            #pragma unroll
            for(word i=0;i<4;++i){
                const float w=fmaf(float(q&255u),stride,base);
                total=fmaf(w,x[at+i],total);q>>=8;
            }
        }
    }
    for(int offset=16;offset;offset>>=1)total+=__shfl_down_sync(0xffffffffu,total,offset);
    if(!lane)y[row]=total;
}
struct session::impl {
    int device;
    word rows,cols;
    u64 reserved=0,weights=0,uploaded=0,downloaded=0;
    stream queue;
    g::buffer<descriptor> desc;
    g::buffer<word> packed;
    g::buffer<int> exponents;
    g::buffer<float> x,y;
    impl(int d,word r,word k):device(d),rows(r),cols(k){}
};
session::session(const std::vector<tile_view>& tiles,word rows,word cols,u64 budget){
    if(!rows||rows>8192||!cols||cols>8192||cols%256||u64(rows)*cols>8u*1024u*1024u||
       tiles.empty()||tiles.size()>8192)
        throw std::invalid_argument("packed FP32 shape");
    word first=0;u64 payload=0;
    for(auto t:tiles){
        if(!t.weights||t.first!=first||!t.rows||t.rows>rows-first||
           t.weights->count()!=t.rows*cols)
            throw std::invalid_argument("packed FP32 tile sequence");
        const auto m=t.weights->transform().get();
        if(m.gain!=1||m.bias!=0)throw std::invalid_argument("packed FP32 immutable affine weights required");
        // Reject FP32-overflowing reconstruction before submission.
        if(!std::isfinite(std::ldexp(float(m.bound),m.exponent)))
            throw std::invalid_argument("packed FP32 weight range");
        payload+=t.weights->payload().size();first+=t.rows;
    }
    if(first!=rows||payload>u64(rows)*cols/4)throw std::invalid_argument("packed FP32 coverage");
    const u64 nd=u64(rows)*(cols/256);
    const u64 weights=nd*sizeof(descriptor)+payload*sizeof(word)+u64(rows)*sizeof(int);
    const u64 reserved=weights+u64(rows+cols)*sizeof(float);
    if(reserved>budget)throw std::invalid_argument("packed FP32 device budget");
    const int dev=find_device();device_scope use(dev);
    auto next=std::make_unique<impl>(dev,rows,cols);
    next->weights=weights;next->reserved=reserved;
    next->desc=g::buffer<descriptor>(size_t(nd));
    next->packed=g::buffer<word>(size_t(payload));
    next->exponents=g::buffer<int>(rows);
    next->x=g::buffer<float>(cols);next->y=g::buffer<float>(rows);
    // Upload bounded packed row tiles and rebase their descriptor offsets.
    // Synchronous setup: no host staging lifetime escapes this loop.
    size_t pos=0,desc_pos=0;
    for(auto t:tiles){
        auto descriptors=t.weights->descriptors();
        for(auto& d:descriptors)d.offset+=word(pos);
        std::vector<int> exponents(t.rows,t.weights->transform().get().exponent);
        g::check(cudaMemcpy(next->desc.get()+desc_pos,descriptors.data(),descriptors.size()*sizeof(descriptor),cudaMemcpyHostToDevice),"packed FP32 descriptors");
        if(!t.weights->payload().empty())
            g::check(cudaMemcpy(next->packed.get()+pos,t.weights->payload().data(),t.weights->payload().size()*sizeof(word),cudaMemcpyHostToDevice),"packed FP32 lanes");
        g::check(cudaMemcpy(next->exponents.get()+t.first,exponents.data(),exponents.size()*sizeof(int),cudaMemcpyHostToDevice),"packed FP32 exponents");
        pos+=t.weights->payload().size();desc_pos+=descriptors.size();
    }
    p_=std::move(next);
}
session::~session(){
    if(p_){
        device_scope use(p_->device);
        g::retire_on_error(p_->queue.value);p_.reset();
    }
}
std::vector<float> session::compute(const std::vector<float>& input){
    if(input.size()!=p_->cols)throw std::invalid_argument("packed FP32 input extent");
    for(float v:input)if(!std::isfinite(v))throw std::invalid_argument("packed FP32 input finite");
    device_scope use(p_->device);
    std::vector<float> output(p_->rows);
    auto q=p_->queue.value;
    try{
        g::check(cudaMemcpyAsync(p_->x.get(),input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice,q),"packed FP32 activation");
        project<<<(p_->rows+3)/4,128,0,q>>>(p_->desc.get(),p_->packed.get(),p_->exponents.get(),p_->x.get(),p_->rows,p_->cols/256,p_->y.get());
        g::check(cudaGetLastError(),"packed FP32 kernel");
        g::check(cudaMemcpyAsync(output.data(),p_->y.get(),output.size()*sizeof(float),cudaMemcpyDeviceToHost,q),"packed FP32 output");
        g::check(cudaStreamSynchronize(q),"packed FP32 retire");
    }catch(...){g::retire_on_error(q);throw;}
    for(float v:output)if(!std::isfinite(v))throw std::overflow_error("packed FP32 output finite");
    p_->uploaded+=input.size()*sizeof(float);p_->downloaded+=output.size()*sizeof(float);
    return output;
}
u64 session::reserved_bytes()const{return p_->reserved;}
u64 session::weight_upload_bytes()const{return p_->weights;}
u64 session::activation_upload_bytes()const{return p_->uploaded;}
u64 session::output_download_bytes()const{return p_->downloaded;}
}
