#pragma once
// Optional native NVIDIA driver provider. No Vulkan, CUDA runtime, nvcc,
// or cuBLAS dependency. Logical addresses remain owned by fabric.
#include "tiered-residency.h"
#include "fabric-assembly.h"
#include <cuda.h>
#include <cstdlib>

namespace roots::memory {
inline void native_cuda_check(CUresult status,const char* action){
    if(status==CUDA_SUCCESS)return;
    const char* name=nullptr;cuGetErrorName(status,&name);
    throw std::runtime_error(std::string(action)+": "+(name?name:std::to_string(int(status))));
}
// Share one retained primary context with all owned buffers and streams.
// Preserve whatever context the calling thread previously had.
class native_cuda_context {
    CUdevice device_{};
    CUcontext ctx_=nullptr;
public:
    explicit native_cuda_context(int ordinal=0){
        native_cuda_check(cuInit(0),"cuInit");
        native_cuda_check(cuDeviceGet(&device_,ordinal),"cuDeviceGet");
        native_cuda_check(cuDevicePrimaryCtxRetain(&ctx_,device_),"retain primary context");
    }
    ~native_cuda_context(){if(ctx_)(void)cuDevicePrimaryCtxRelease(device_);}
    native_cuda_context(const native_cuda_context&)=delete;
    native_cuda_context& operator=(const native_cuda_context&)=delete;
    struct scope {
        explicit scope(const native_cuda_context& c){native_cuda_check(cuCtxPushCurrent(c.ctx_),"push CUDA context");}
        ~scope(){CUcontext old=nullptr;if(cuCtxPopCurrent(&old)!=CUDA_SUCCESS)std::abort();}
        scope(const scope&)=delete;
        scope& operator=(const scope&)=delete;
    };
};
class native_cuda_ram final:public allocation {
    std::shared_ptr<native_cuda_context> ctx_;
    void* ptr_=nullptr;bytes length_;
public:
    native_cuda_ram(std::shared_ptr<native_cuda_context> c,bytes n):ctx_(std::move(c)),length_(n){
        if(!ctx_||!n)throw std::invalid_argument("pinned RAM allocation");
        native_cuda_context::scope scope(*ctx_);
        native_cuda_check(cuMemAllocHost(&ptr_,host_size(n)),"pinned host allocate");
    }
    ~native_cuda_ram()override{
        try{native_cuda_context::scope scope(*ctx_);if(ptr_)(void)cuMemFreeHost(ptr_);}catch(...){std::abort();}
    }
    native_cuda_context* context()const noexcept{return ctx_.get();}
    void* mapped_write(bytes o,bytes n)override{check_range(length_,o,n);return static_cast<unsigned char*>(ptr_)+host_size(o);}
    // Do not opt into unbuffered disk I/O on CUDA-pinned pages.
    void read(bytes o,void* p,size_t n)override{if(n)std::memcpy(p,mapped_write(o,n),n);}
    void write(bytes o,const void* p,size_t n)override{if(n)std::memcpy(mapped_write(o,n),p,n);}
};
class native_cuda_buffer final:public allocation {
    std::shared_ptr<native_cuda_context> ctx_;
    CUdeviceptr ptr_=0;bytes length_;
public:
    native_cuda_buffer(std::shared_ptr<native_cuda_context> c,bytes n):ctx_(std::move(c)),length_(n){
        if(!ctx_||!n)throw std::invalid_argument("CUDA allocation");
        native_cuda_context::scope scope(*ctx_);
        native_cuda_check(cuMemAlloc(&ptr_,host_size(n)),"device allocate");
    }
    ~native_cuda_buffer()override{
        try{native_cuda_context::scope scope(*ctx_);if(ptr_)(void)cuMemFree(ptr_);}catch(...){std::abort();}
    }
    native_cuda_context* context()const noexcept{return ctx_.get();}
    // Trusted adapter only, inside a fabric callback.
    CUdeviceptr native_range(bytes o,bytes n)const{check_range(length_,o,n);return ptr_+o;}
    void read(bytes o,void* p,size_t n)override{
        if(!n)return;native_cuda_context::scope scope(*ctx_);
        native_cuda_check(cuMemcpyDtoH(p,native_range(o,n),n),"device read");
    }
    void write(bytes o,const void* p,size_t n)override{
        if(!n)return;native_cuda_context::scope scope(*ctx_);
        native_cuda_check(cuMemcpyHtoD(native_range(o,n),p,n),"device write");
    }
};
class native_cuda_provider final:public provider {
    std::shared_ptr<native_cuda_context> ctx_;bool host_;
public:
    native_cuda_provider(std::shared_ptr<native_cuda_context> c,bool host):ctx_(std::move(c)),host_(host){
        if(!ctx_)throw std::invalid_argument("native CUDA provider context");
    }
    address_space space()const noexcept override{return host_?address_space::system_memory:address_space::device_memory;}
    std::unique_ptr<allocation> allocate(bytes n)override{
        if(host_)return std::make_unique<native_cuda_ram>(ctx_,n);
        return std::make_unique<native_cuda_buffer>(ctx_,n);
    }
};
// Dedicated nonblocking transfer stream, persistent event and cached PTX
// execution module. Every public operation drains before returning to the
// current synchronous fabric owner. Separate streams are a prerequisite
// for overlap, not evidence of overlap with this owner queue.
class native_cuda_engine {
public:
    struct metrics {bytes promoted=0,transfers=0,kernels=0;double transfer_ms=0,compute_ms=0;};
private:
    using clock=std::chrono::steady_clock;
    static double ms(clock::time_point t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();}
    std::shared_ptr<native_cuda_context> ctx_;
    CUstream transfer_=nullptr,compute_=nullptr;
    CUevent ready_=nullptr;
    CUmodule module_=nullptr;
    CUfunction sum_=nullptr;
    CUdeviceptr scalar_=0;
    mutable std::mutex mutex_;
    metrics m_{};
    bool failed_=false;
    void cleanup()noexcept{
        if(compute_)(void)cuStreamSynchronize(compute_);
        if(transfer_)(void)cuStreamSynchronize(transfer_);
        if(scalar_)(void)cuMemFree(scalar_);
        if(module_)(void)cuModuleUnload(module_);
        if(ready_)(void)cuEventDestroy(ready_);
        if(compute_)(void)cuStreamDestroy(compute_);
        if(transfer_)(void)cuStreamDestroy(transfer_);
    }
    void fail(CUstream stream)noexcept{
        failed_=true;
        // If the driver cannot establish retirement, fail closed rather
        // than permit the owner to release buffers that may still be live.
        if(cuStreamSynchronize(stream)!=CUDA_SUCCESS)std::abort();
    }
    void init_sum(){
        if(sum_)return;
        static const char ptx[]=R"PTX(
.version 7.0
.target sm_52
.address_size 64
.visible .entry sum_words(.param .u64 data,.param .u32 count,.param .u64 output) {
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<12>;
    .shared .align 8 .b8 scratch[2048];
    ld.param.u64 %rd1,[data];
    ld.param.u32 %r1,[count];
    ld.param.u64 %rd2,[output];
    mov.u32 %r2,%tid.x;
    mov.u32 %r3,%ctaid.x;
    mov.u32 %r4,%ntid.x;
    mov.u32 %r5,%nctaid.x;
    mad.lo.u32 %r6,%r3,%r4,%r2;
    mul.lo.u32 %r7,%r5,%r4;
    mov.u64 %rd3,0;
LOOP:
    setp.ge.u32 %p0,%r6,%r1;
    @%p0 bra STORE;
    mul.wide.u32 %rd4,%r6,4;
    add.u64 %rd5,%rd1,%rd4;
    ld.global.u32 %r8,[%rd5];
    cvt.u64.u32 %rd6,%r8;
    add.u64 %rd3,%rd3,%rd6;
    add.u32 %r6,%r6,%r7;
    bra LOOP;
STORE:
    mov.u64 %rd7,scratch;
    mul.wide.u32 %rd8,%r2,8;
    add.u64 %rd9,%rd7,%rd8;
    st.shared.u64 [%rd9],%rd3;
    bar.sync 0;
    mov.u32 %r9,128;
REDUCE:
    setp.ge.u32 %p1,%r2,%r9;
    @%p1 bra BARRIER;
    add.u32 %r10,%r2,%r9;
    mul.wide.u32 %rd10,%r10,8;
    add.u64 %rd11,%rd7,%rd10;
    ld.shared.u64 %rd5,[%rd9];
    ld.shared.u64 %rd6,[%rd11];
    add.u64 %rd5,%rd5,%rd6;
    st.shared.u64 [%rd9],%rd5;
BARRIER:
    bar.sync 0;
    shr.u32 %r9,%r9,1;
    setp.ne.u32 %p2,%r9,0;
    @%p2 bra REDUCE;
    setp.ne.u32 %p3,%r2,0;
    @%p3 bra DONE;
    ld.shared.u64 %rd5,[%rd9];
    atom.global.add.u64 %rd6,[%rd2],%rd5;
DONE:
    ret;
}
)PTX";
        CUmodule module=nullptr;CUfunction kernel=nullptr;CUdeviceptr scalar=0;
        native_cuda_check(cuModuleLoadData(&module,ptx),"load sum PTX");
        try{
            native_cuda_check(cuModuleGetFunction(&kernel,module,"sum_words"),"resolve sum kernel");
            native_cuda_check(cuMemAlloc(&scalar,sizeof(uint64_t)),"allocate scalar");
        }catch(...){if(scalar)(void)cuMemFree(scalar);(void)cuModuleUnload(module);throw;}
        module_=module;sum_=kernel;scalar_=scalar;
    }
public:
    explicit native_cuda_engine(std::shared_ptr<native_cuda_context> c):ctx_(std::move(c)){
        if(!ctx_)throw std::invalid_argument("native CUDA engine");
        native_cuda_context::scope scope(*ctx_);
        try{
            native_cuda_check(cuStreamCreate(&transfer_,CU_STREAM_NON_BLOCKING),"transfer stream");
            native_cuda_check(cuStreamCreate(&compute_,CU_STREAM_NON_BLOCKING),"compute stream");
            native_cuda_check(cuEventCreate(&ready_,CU_EVENT_DISABLE_TIMING),"transfer event");
        }catch(...){cleanup();throw;}
    }
    ~native_cuda_engine(){try{native_cuda_context::scope scope(*ctx_);cleanup();}catch(...){std::abort();}}
    native_cuda_engine(const native_cuda_engine&)=delete;
    native_cuda_engine& operator=(const native_cuda_engine&)=delete;
    metrics stats()const{std::lock_guard<std::mutex> lock(mutex_);return m_;}
    transfer_result promote(fabric& f,const address& src,const address& dst,bytes n){
        if(src.space!=address_space::system_memory||dst.space!=address_space::device_memory)
            throw std::invalid_argument("native CUDA promotion route");
        f.with_pair(src,dst,n,[&](allocation& a,bytes so,allocation& b,bytes to,bytes length){
            auto* host=dynamic_cast<native_cuda_ram*>(&a);auto* gpu=dynamic_cast<native_cuda_buffer*>(&b);
            if(!host||!gpu||host->context()!=ctx_.get()||gpu->context()!=ctx_.get())
                throw std::invalid_argument("native CUDA promotion providers");
            std::lock_guard<std::mutex> lock(mutex_);
            if(failed_)throw std::runtime_error("native CUDA engine failed");
            native_cuda_context::scope scope(*ctx_);
            auto begin=clock::now();
            try{
                native_cuda_check(cuMemcpyHtoDAsync(gpu->native_range(to,length),host->mapped_write(so,length),
                    host_size(length),transfer_),"native RAM-to-device copy");
                native_cuda_check(cuEventRecord(ready_,transfer_),"record transfer retirement");
                native_cuda_check(cuEventSynchronize(ready_),"retire transfer");
                m_.promoted+=length;++m_.transfers;m_.transfer_ms+=ms(begin);
            }catch(...){fail(transfer_);throw;}
        });
        return {n,true};
    }
    // Example of address-based execution: read-only reduction directly
    // on VRAM. Only an eight-byte result comes back, not the weight region.
    uint64_t sum_u32(fabric& f,const address& src,bytes n){
        if(src.space!=address_space::device_memory||src.offset%4||n%4||!n||n/4>UINT32_MAX-262144ull)
            throw std::invalid_argument("native sum geometry");
        uint64_t result=0;
        f.with_allocation(src,n,[&](allocation& a,bytes o,bytes length){
            auto* gpu=dynamic_cast<native_cuda_buffer*>(&a);
            if(!gpu||gpu->context()!=ctx_.get())throw std::invalid_argument("native sum provider");
            std::lock_guard<std::mutex> lock(mutex_);
            if(failed_)throw std::runtime_error("native CUDA engine failed");
            native_cuda_context::scope scope(*ctx_);
            init_sum();
            auto ptr=gpu->native_range(o,length);uint32_t count=static_cast<uint32_t>(length/4);
            void* args[]={&ptr,&count,&scalar_};
            auto blocks=static_cast<unsigned>(std::min<uint64_t>(1024,(uint64_t(count)+255)/256));
            auto start=clock::now();
            try{
                native_cuda_check(cuMemsetD8Async(scalar_,0,sizeof(uint64_t),compute_),"zero reduction");
                native_cuda_check(cuLaunchKernel(sum_,blocks,1,1,256,1,1,0,compute_,args,nullptr),"native sum dispatch");
                native_cuda_check(cuStreamSynchronize(compute_),"retire native sum");
                native_cuda_check(cuMemcpyDtoH(&result,scalar_,sizeof(result)),"read scalar");
                ++m_.kernels;m_.compute_ms+=ms(start);
            }catch(...){fail(compute_);throw;}
        });
        return result;
    }
};
}
