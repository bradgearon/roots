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
};
class cuda_provider final:public provider{
    std::shared_ptr<cuda_api> api_=std::make_shared<cuda_api>();
public:
    address_space space() const noexcept override{return address_space::device_memory;}
    std::unique_ptr<allocation> allocate(bytes n) override{return std::make_unique<cuda_allocation>(api_,n);}
};
}

int main(int argc,char** argv){try{
    size_t mib=64,stride=512,cache_mib=0;bool ram=false,native=false,dense=false;
    for(int i=1;i<argc;++i){
        std::string s=argv[i];
        if(s=="--ram")ram=true;
        else if(s=="--native")native=true;
        else if(s=="--dense")dense=true;
        else if((s=="--mib"||s=="--stride-pages"||s=="--cache-mib")&&i+1<argc){
            auto n=std::stoull(argv[++i]);if(s=="--mib")mib=n;else if(s=="--stride-pages")stride=n;else cache_mib=n;
        }else throw std::invalid_argument("unknown argument "+s);
    }
    if(dense)stride=1;
    if(!mib||mib>1024||!stride||stride>1048576||cache_mib>1024||(native&&ram))throw std::invalid_argument("invalid geometry");
    long p=sysconf(_SC_PAGESIZE);if(p<=0)throw std::runtime_error("page size unavailable");
    const size_t page=static_cast<size_t>(p),n=mib*1024*1024;
    if(n%page)throw std::invalid_argument("unaligned size");
    fabric f;linux_fabric_heap::options opt;
    if(!native){
        opt.preferred_device=ram?"fabric-ram":"cuda0";
        std::shared_ptr<provider> prov;
        if(ram)prov=std::make_shared<ram_provider>();else prov=std::make_shared<cuda_provider>();
        f.add_device(opt.preferred_device,prov,n); // only one large buffer fits
    }
    opt.host_cache_budget=cache_mib*1024*1024;
    opt.pager.prepare=linux_fabric_pager::preparation::populate;
    opt.pager.lookahead=true;
    linux_fabric_heap heap(f,opt);
    using clock=std::chrono::steady_clock;
    auto ms=[](auto t){return std::chrono::duration<double,std::milli>(clock::now()-t).count();};
    auto report=[&](const char* phase){
        auto u=heap.stats();
        std::cout<<"phase="<<phase<<" allocations="<<u.allocations<<" paged="<<u.paged_allocations
                 <<" requested="<<u.requested<<" fabric_backing="<<u.fabric_backing
                 <<" direct_ram="<<u.direct_ram<<" cached_host="<<u.cached_host<<std::endl;
    };
    auto start=clock::now();
    auto* small=heap.allocate(128);
    auto* a=heap.allocate(n);
    auto* b=heap.allocate(n);
    bool ok=!heap.is_paged(small)&&heap.is_paged(a)==!native&&!heap.is_paged(b);
    std::cout<<"allocation_ms="<<ms(start)<<" placement_validated="<<(ok?"yes":"no")<<std::endl;
    report("initial");
    ok=ok&&heap.stats().cached_host==0;
    auto value=[](size_t i){return static_cast<unsigned char>(i%251+1);};
    start=clock::now();
    // Synthetic indexed workload: independent read/modify/write of two
    // buffers via normal pointers; second buffer demonstrates budget fallback.
    for(size_t i=0;i<n/page;i+=stride){
        const size_t off=i*page;
        if(a[off]||a[off+page-1]||b[off]||b[off+page-1])ok=false;
        a[off]=value(i);a[off+page-1]=static_cast<unsigned char>(value(i)^0xa5);
        b[off]=static_cast<unsigned char>(a[off]^0x5a);
    }
    for(size_t i=0;i<128;++i){if(small[i])ok=false;small[i]=static_cast<unsigned char>(i);}
    std::cout<<"work_ms="<<ms(start)<<std::endl;report("after_work");
    start=clock::now();auto r=heap.reclaim_quiescent();
    std::cout<<"reclaim_ms="<<ms(start)<<" before="<<r.before<<" after="<<r.after
             <<" writeback_bytes="<<r.written<<" evicted="<<r.evicted<<std::endl;
    ok=ok&&r.after<=opt.host_cache_budget;
    start=clock::now();
    for(size_t i=0;i<n/page;i+=stride){
        const size_t off=i*page;
        if(a[off]!=value(i)||a[off+page-1]!=(value(i)^0xa5)||a[off+1]!=0||
           b[off]!=(value(i)^0x5a)||b[off+page-1]!=0)ok=false;
    }
    for(size_t i=0;i<128;++i)if(small[i]!=i)ok=false;
    std::cout<<"refault_ms="<<ms(start)<<" validated="<<(ok?"yes":"no")<<std::endl;report("after_refault");
    heap.free_quiescent(b);heap.free_quiescent(a);heap.free_quiescent(small);report("released");
    if(!native){const auto used=f.stats(opt.preferred_device).allocated;std::cout<<"released_fabric_bytes="<<used<<std::endl;ok=ok&&used==0;}
    return ok&&heap.stats().allocations==0?0:1;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
