#pragma once
// Demo-local CUDA provider shared by the router and runtime tests.
#include "linux-execution-router.h"
#include <dlfcn.h>
#include <iostream>
#include <string>
#include <vector>
#include <memory>
using namespace roots::memory;
namespace {
using context=void*; using deviceptr=unsigned long long; using result=int;
void cuda_check(result r){if(r)throw std::runtime_error("CUDA status "+std::to_string(r));}
struct cuda_api {
    void* lib=nullptr; context ctx=nullptr;
    void* increment_module=nullptr; void* increment_kernel=nullptr;
    result(*set)(context)=nullptr;
    result(*alloc)(deviceptr*,size_t)=nullptr;
    result(*free_mem)(deviceptr)=nullptr;
    result(*upload)(deviceptr,const void*,size_t)=nullptr;
    result(*download)(void*,deviceptr,size_t)=nullptr;
    result(*destroy)(context)=nullptr;
    template<class T> T symbol(const char* name){auto p=dlsym(lib,name);if(!p)throw std::runtime_error(name);return reinterpret_cast<T>(p);}
    cuda_api(){
        lib=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
        if(!lib)lib=dlopen("/usr/lib/wsl/lib/libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
        if(!lib)throw std::runtime_error("CUDA library unavailable");
        try{
            set=symbol<decltype(set)>("cuCtxSetCurrent");
            alloc=symbol<decltype(alloc)>("cuMemAlloc_v2");
            free_mem=symbol<decltype(free_mem)>("cuMemFree_v2");
            upload=symbol<decltype(upload)>("cuMemcpyHtoD_v2");
            download=symbol<decltype(download)>("cuMemcpyDtoH_v2");
            destroy=symbol<decltype(destroy)>("cuCtxDestroy_v2");
            cuda_check(symbol<result(*)(unsigned)>("cuInit")(0));
            int dev=0;cuda_check(symbol<result(*)(int*,int)>("cuDeviceGet")(&dev,0));
            cuda_check(symbol<result(*)(context*,unsigned,int)>("cuCtxCreate_v2")(&ctx,0,dev));
            cuda_check(set(nullptr));
        }catch(...){if(ctx)destroy(ctx);dlclose(lib);throw;}
    }
    ~cuda_api(){if(ctx)destroy(ctx);if(lib)dlclose(lib);} // context owns cached module lifetime
    cuda_api(const cuda_api&)=delete;cuda_api& operator=(const cuda_api&)=delete;
    struct scope{
        cuda_api& a;
        explicit scope(cuda_api& api):a(api){cuda_check(a.set(a.ctx));}
        ~scope(){if(a.set(nullptr)!=0)std::abort();}
    };
};
class cuda_allocation final:public allocation{
    std::shared_ptr<cuda_api> api_;deviceptr ptr_=0;bytes n_;
public:
    cuda_allocation(std::shared_ptr<cuda_api> api,bytes n):api_(std::move(api)),n_(n){cuda_api::scope s(*api_);cuda_check(api_->alloc(&ptr_,host_size(n)));}
    ~cuda_allocation() override {if(api_->set(api_->ctx)!=0)std::abort();if(api_->free_mem(ptr_)!=0)std::abort();if(api_->set(nullptr)!=0)std::abort();}
    void read(bytes o,void* p,size_t n) override {check_range(n_,o,n);cuda_api::scope s(*api_);cuda_check(api_->download(p,ptr_+o,n));}
    void write(bytes o,const void* p,size_t n) override {check_range(n_,o,n);cuda_api::scope s(*api_);cuda_check(api_->upload(ptr_+o,p,n));}
    struct execution {double setup_ms=0, kernel_ms=0;bool cache_hit=false;};
    execution increment(bytes off,bytes n,unsigned rounds){
        check_range(n_,off,n);
        if(off%4||n%4||!n||n/4>UINT32_MAX||!rounds)throw std::invalid_argument("kernel geometry");
        using clock=std::chrono::steady_clock;
        auto ms=[](auto t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();};
        cuda_api::scope s(*api_);
        auto load=api_->symbol<result(*)(void**,const void*)>("cuModuleLoadData");
        auto get=api_->symbol<result(*)(void**,void*,const char*)>("cuModuleGetFunction");
        auto unload=api_->symbol<result(*)(void*)>("cuModuleUnload");
        auto launch=api_->symbol<result(*)(void*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,void*,void**,void**)>("cuLaunchKernel");
        auto sync=api_->symbol<result(*)()>("cuCtxSynchronize");
        static const char ptx[]=R"PTX(
.version 7.0
.target sm_52
.address_size 64
.visible .entry increment_words(.param .u64 data,.param .u32 count) {
    .reg .pred %p;
    .reg .b32 %r<6>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1,[data];
    ld.param.u32 %r1,[count];
    mov.u32 %r2,%ctaid.x;
    mov.u32 %r3,%ntid.x;
    mov.u32 %r4,%tid.x;
    mad.lo.u32 %r5,%r2,%r3,%r4;
    setp.ge.u32 %p,%r5,%r1;
    @%p bra DONE;
    mul.wide.u32 %rd2,%r5,4;
    add.u64 %rd3,%rd1,%rd2;
    ld.global.u32 %r2,[%rd3];
    add.u32 %r2,%r2,1;
    st.global.u32 [%rd3],%r2;
DONE:
    ret;
}
)PTX";
        auto begin=clock::now();
        execution out;out.cache_hit=api_->increment_module!=nullptr;
        if(!out.cache_hit){
            void* module=nullptr;void* kernel=nullptr;
            cuda_check(load(&module,ptx));
            try{cuda_check(get(&kernel,module,"increment_words"));}
            catch(...){if(unload(module)!=0)std::abort();throw;}
            api_->increment_module=module;api_->increment_kernel=kernel;
        }
        out.setup_ms=ms(begin);
        try {
            deviceptr address=ptr_+off;
            uint32_t count=static_cast<uint32_t>(n/4);
            void* args[]={&address,&count};
            begin=clock::now();
            for(unsigned k=0;k<rounds;++k)
                cuda_check(launch(api_->increment_kernel,static_cast<unsigned>((uint64_t(count)+255)/256),1,1,256,1,1,0,nullptr,args,nullptr));
            cuda_check(sync());out.kernel_ms=ms(begin);
            return out;
        }catch(...){
            // Drain submissions before the Fabric scope is released.
            if(sync()!=0)std::abort();
            throw;
        }
    }
};
class cuda_provider final:public provider{
    std::shared_ptr<cuda_api> api_=std::make_shared<cuda_api>();
public:
    address_space space() const noexcept override{return address_space::device_memory;}
    std::unique_ptr<allocation> allocate(bytes n) override{return std::make_unique<cuda_allocation>(api_,n);}
};
}



