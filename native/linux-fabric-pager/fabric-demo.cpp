// End-to-end test of the actual Memory Fabric address/provider contract.
#include "../memory-fabric/memory-fabric.h"
#include "linux-fabric-pager.h"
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
    bool ram=false,evict=false,writable=false;size_t mib=256,stride=1,write_stride=1;
    linux_fabric_pager::options opt;opt.prepare=linux_fabric_pager::preparation::populate;
    for(int i=1;i<argc;++i){
        std::string s=argv[i];
        if(s=="--ram")ram=true;else if(s=="--evict")evict=true;
        else if(s=="--touch")opt.prepare=linux_fabric_pager::preparation::touch;
        else if(s=="--reserve")opt.prepare=linux_fabric_pager::preparation::reserve;
        else if(s=="--populate")opt.prepare=linux_fabric_pager::preparation::populate;
        else if(s=="--fixed")opt.adaptive=false;
        else if(s=="--lookahead")opt.lookahead=true;
        else if(s=="--writeback")writable=true;
        else if(s=="--dirty"){writable=true;opt.tracked_writes=true;}
        else if((s=="--mib"||s=="--stride-pages"||s=="--write-stride")&&i+1<argc){auto n=std::stoull(argv[++i]);if(s=="--mib")mib=n;else if(s=="--stride-pages")stride=n;else write_stride=n;}
        else throw std::runtime_error("unknown argument "+s);
    }
    if(!mib||mib>2048||!stride||stride>1048576||!write_stride||write_stride>1048576)throw std::invalid_argument("invalid size or stride");
    const size_t n=mib*1024*1024;
    const long ps=sysconf(_SC_PAGESIZE);if(ps<=0)throw std::runtime_error("page size unavailable");const size_t page=static_cast<size_t>(ps);
    if(n%page)throw std::runtime_error("unaligned size");
    opt.max_block=std::min(n,opt.max_block);
    fabric f;std::shared_ptr<provider> p;
    if(ram)p=std::make_shared<ram_provider>();else p=std::make_shared<cuda_provider>();
    const std::string hw=ram?"ram0":"cuda0";
    f.add_device(hw,p,n);auto a=f.allocate(hw,n);
    {
        std::vector<unsigned char> seed(std::max(page,size_t(1024*1024)));
        for(size_t off=0;off<n;off+=seed.size()){
            size_t k=std::min(n-off,seed.size());
            for(size_t i=0;i<k;i+=page)std::memset(seed.data()+i,((off+i)/page)%251+1,page);
            f.upload(fabric::offset(a,off),seed.data(),k);
        }
    }
    bool valid=true;
    size_t expected_dirty_bytes=0;
    for(size_t i=0;i<n/page;i+=stride)if(i%write_stride==0)expected_dirty_bytes+=page;
    {
        linux_fabric_pager::writer sink;
        if(writable)sink=fabric_page_writer(f,a);
        linux_fabric_pager pager(n,fabric_page_reader(f,a),opt,std::move(sink));
        std::cout<<"provider="<<hw<<" registration="<<a.registration_id<<" fabric_bytes="<<f.stats(hw).allocated<<" initial_host_bytes="<<pager.host_bytes()<<std::endl;
        for(int pass=1;pass<=1+int(evict);++pass){
            auto begin=std::chrono::steady_clock::now();
            auto* data=static_cast<const volatile unsigned char*>(pager.data());
            for(size_t i=0;i<n/page;i+=stride){
                const auto original=static_cast<unsigned char>(i%251+1);
                const auto changed=static_cast<unsigned char>(original^0xa5);
                const bool modify=writable&&i%write_stride==0;
                const auto expected=(modify&&pass==2)?changed:original;
                if(data[i*page]!=expected||data[(i+1)*page-1]!=expected||data[i*page+1]!=original)valid=false;
                if(modify&&pass==1){
                    if(opt.tracked_writes){pager.write_bytes(i*page,&changed,1);pager.write_bytes((i+1)*page-1,&changed,1);}
                    else{auto* dst=static_cast<volatile unsigned char*>(pager.writable_data());dst[i*page]=changed;dst[(i+1)*page-1]=changed;}
                }
            }
            double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
            auto s=pager.stats();
            std::cout<<"pass="<<pass<<" validated="<<(valid?"yes":"no")<<" faults="<<s.faults<<" fetched_bytes="<<s.fetched<<" host_bytes="<<pager.host_bytes()<<" elapsed_ms="<<ms<<" prepare_ms="<<s.prepare_ms<<" provider_ms="<<s.transfer_ms<<" map_ms="<<s.map_ms<<" GBps="<<s.fetched/ms/1e6<<" prepared_hits="<<s.prepared_hits<<" speculative_bytes="<<s.speculative_bytes<<" discarded_bytes="<<s.discarded_bytes<<" speculative_work_ms="<<s.speculative_work_ms<<" speculative_wait_ms="<<s.speculative_wait_ms<<std::endl;
            if(pass==1&&(evict||writable)){
                auto start=std::chrono::steady_clock::now();
                size_t written=evict?pager.evict_quiescent():pager.flush_quiescent();
                double wbms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                if(evict)std::cout<<"evicted_host_bytes="<<pager.host_bytes()<<std::endl;
                if(writable){
                    // Independently read the entire registered source in bounded
                    // chunks and compare every byte, including untouched pages.
                    std::vector<unsigned char> verify(std::max(page,size_t(1024*1024)));
                    bool source_valid=true;
                    for(size_t off=0;off<n;off+=verify.size()){
                        const size_t k=std::min(verify.size(),n-off);
                        f.download(fabric::offset(a,off),verify.data(),k);
                        for(size_t j=0;j<k;++j){
                            const size_t index=(off+j)/page,within=(off+j)%page;
                            auto expected=static_cast<unsigned char>(index%251+1);
                            if(index%stride==0&&index%write_stride==0&&(within==0||within==page-1))expected=static_cast<unsigned char>(expected^0xa5);
                            if(verify[j]!=expected)source_valid=false;
                        }
                    }
                    valid=valid&&source_valid;
                    if(opt.tracked_writes){
                        const auto repeat=pager.flush_quiescent();
                        const bool dirty_valid=written==expected_dirty_bytes&&repeat==0;
                        valid=valid&&dirty_valid;
                        std::cout<<"expected_dirty_bytes="<<expected_dirty_bytes<<" repeat_flush_bytes="<<repeat<<" dirty_validated="<<(dirty_valid?"yes":"no")<<std::endl;
                    }
                    std::cout<<"writeback_bytes="<<written<<" writeback_or_evict_ms="<<wbms<<" source_validated="<<(source_valid?"yes":"no")<<std::endl;
                }
            }
        }
    }
    f.release(a);std::cout<<"released_fabric_bytes="<<f.stats(hw).allocated<<std::endl;
    return valid?0:1;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
