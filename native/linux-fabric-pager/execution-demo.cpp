// Full-buffer GPU execution on a heap allocation, compared with native CPU.
#include "linux-fabric-heap.h"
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
    ~cuda_api(){if(ctx)destroy(ctx);if(lib)dlclose(lib);}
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
    struct execution {double setup_ms=0, kernel_ms=0;};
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
        void* module=nullptr;
        void* kernel=nullptr;
        auto begin=clock::now();
        cuda_check(load(&module,ptx));
        try {
            cuda_check(get(&kernel,module,"increment_words"));
            execution out;out.setup_ms=ms(begin);
            deviceptr address=ptr_+off;
            uint32_t count=static_cast<uint32_t>(n/4);
            void* args[]={&address,&count};
            begin=clock::now();
            for(unsigned k=0;k<rounds;++k)
                cuda_check(launch(kernel,static_cast<unsigned>((uint64_t(count)+255)/256),1,1,256,1,1,0,nullptr,args,nullptr));
            cuda_check(sync());out.kernel_ms=ms(begin);
            auto status=unload(module);module=nullptr;cuda_check(status);
            return out;
        }catch(...){
            // Drain submissions before the Fabric scope is released.
            if(sync()!=0)std::abort();
            if(module&&unload(module)!=0)std::abort();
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


int main(int argc,char** argv){try{
    size_t mib=64;unsigned rounds=16;
    for(int i=1;i<argc;++i){
        std::string s=argv[i];
        if((s=="--mib"||s=="--rounds")&&i+1<argc){
            auto x=std::stoull(argv[++i]);
            if(s=="--mib"){if(!x||x>1024)throw std::invalid_argument("MiB range 1..1024");mib=static_cast<size_t>(x);}
            else {if(!x||x>1000)throw std::invalid_argument("rounds range 1..1000");rounds=static_cast<unsigned>(x);}
        }else throw std::invalid_argument("unknown argument "+s);
    }
    const size_t n=mib*1024*1024;
    using clock=std::chrono::steady_clock;
    auto ms=[](auto t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();};
    auto read_word=[](const unsigned char* p){uint32_t v;std::memcpy(&v,p,4);return v;};
    auto write_word=[](unsigned char* p,uint32_t v){std::memcpy(p,&v,4);};
    fabric f;f.add_device("cuda0",std::make_shared<cuda_provider>(),n);
    linux_fabric_heap::options opt;
    opt.preferred_device="cuda0";
    opt.pager.prepare=linux_fabric_pager::preparation::populate;
    opt.pager.lookahead=true;
    linux_fabric_heap heap(f,opt);
    auto begin=clock::now();
    auto* gpu=heap.allocate(n);
    const double gpu_alloc_ms=ms(begin);
    begin=clock::now();
    auto* cpu=heap.allocate(n,linux_fabric_heap::placement::cpu);
    const double cpu_alloc_ms=ms(begin);
    bool ok=heap.is_paged(gpu)&&!heap.is_paged(cpu)&&heap.stats().cached_host==0;
    cuda_allocation::execution execution{};
    begin=clock::now();
    const auto initial_writeback=heap.with_backing_quiescent(gpu,[&](allocation& a,bytes off,bytes count){
        execution=dynamic_cast<cuda_allocation&>(a).increment(off,count,rounds);
    });
    const double gpu_total_ms=ms(begin);
    const auto host_after_kernel=heap.stats().cached_host;
    ok=ok&&initial_writeback==0&&host_after_kernel==0;
    // Compiler-optimizable single-thread CPU loop; unsigned wrap is defined.
    begin=clock::now();
    for(unsigned k=0;k<rounds;++k)
        for(size_t j=0;j<n;j+=4)write_word(cpu+j,read_word(cpu+j)+1u);
    const double cpu_ms=ms(begin);
    std::cout<<"mib="<<mib<<" rounds="<<rounds<<" gpu_alloc_ms="<<gpu_alloc_ms<<" cpu_alloc_ms="<<cpu_alloc_ms
             <<" gpu_setup_ms="<<execution.setup_ms<<" gpu_kernel_ms="<<execution.kernel_ms
             <<" gpu_operation_ms="<<gpu_total_ms<<" cpu_work_ms="<<cpu_ms
             <<" gpu_logical_GBps="<<(2.0*n*rounds/execution.kernel_ms/1e6)
             <<" cpu_logical_GBps="<<(2.0*n*rounds/cpu_ms/1e6)
             <<" initial_writeback_bytes="<<initial_writeback<<" host_after_kernel="<<host_after_kernel<<std::endl;
    // Full result verification is timed separately from GPU execution.
    begin=clock::now();
    bool kernel_valid=true;
    for(size_t j=0;j<n;j+=4)if(read_word(gpu+j)!=rounds||read_word(cpu+j)!=rounds)kernel_valid=false;
    ok=ok&&kernel_valid;
    std::cout<<"verify_and_materialize_ms="<<ms(begin)<<" kernel_validated="<<(kernel_valid?"yes":"no")
             <<" host_after_verify="<<heap.stats().cached_host<<std::endl;
    // CPU writes -> explicit handoff -> GPU update -> CPU refault.
    write_word(gpu,100);write_word(gpu+n-4,200);
    begin=clock::now();
    const auto writeback=heap.with_backing_quiescent(gpu,[&](allocation& a,bytes off,bytes count){
        dynamic_cast<cuda_allocation&>(a).increment(off,count,1);
    });
    const double handoff_ms=ms(begin);
    const auto cache=heap.stats().cached_host;
    bool handoff_valid=writeback==n&&cache==0&&read_word(gpu)==101&&read_word(gpu+n-4)==201&&read_word(gpu+4)==rounds+1;
    ok=ok&&handoff_valid;
    std::cout<<"handoff_ms="<<handoff_ms<<" writeback_bytes="<<writeback<<" host_after_handoff="<<cache
             <<" handoff_validated="<<(handoff_valid?"yes":"no")<<std::endl;
    heap.free_quiescent(cpu);heap.free_quiescent(gpu);
    const auto released=f.stats("cuda0").allocated;
    ok=ok&&released==0&&heap.stats().allocations==0;
    std::cout<<"released_fabric_bytes="<<released<<" validated="<<(ok?"yes":"no")<<std::endl;
    return ok?0:1;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
