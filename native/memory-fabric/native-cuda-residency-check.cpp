#include "native-cuda-provider.h"
#include "execution-rpc.h"
#include <iostream>
using namespace roots::memory;
#define CHECK(x) do{if(!(x))throw std::runtime_error(#x);}while(false)
int main(int argc,char** argv){
    int count=0;
    if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&count)!=CUDA_SUCCESS||!count)return 77;
    try{
        const bytes mib=argc==2?std::stoull(argv[1]):16;
        if(argc>2||!mib||mib>512)throw std::invalid_argument("region MiB 1..512");
        const bytes n=mib*1024*1024;
        auto ctx=std::make_shared<native_cuda_context>();
        auto engine=std::make_shared<native_cuda_engine>(ctx);
        using tier=tiered_residency::tier;
        tiered_residency cache("ram",std::make_shared<native_cuda_provider>(ctx,true),2*n,
            "gpu",std::make_shared<native_cuda_provider>(ctx,false),n,16,
            [engine](fabric& f,const address& a,const address& b,bytes k){return engine->promote(f,a,b,k);});
        cache.register_source("synthetic:v1",2*n,[n](fabric& f,const std::string& hw,bytes off,bytes length){
            auto a=f.allocate(hw,length);
            try{
                f.with_allocation(a,length,[&](allocation& b,bytes o,bytes k){
                    auto* p=static_cast<uint32_t*>(b.mapped_write(o,k));
                    if(!p)throw std::runtime_error("missing pinned RAM");
                    for(bytes i=0;i<k/4;++i)p[i]=uint32_t((i%251)+1+off/n);
                    b.finish_mapped_write();
                });return a;
            }catch(...){f.release(a);throw;}
        }).get();
        cache.register_region("a","synthetic:v1",0,n,0).get();
        cache.register_region("b","synthetic:v1",n,n,1).get();
        auto use=[&](const char* key,uint64_t shift){
            const auto words=n/4;
            const uint64_t expected=(words/251)*(251*252/2)+(words%251)*(words%251+1)/2+shift*words;
            cache.use(key,tier::device,[&](fabric& f,const address& a,bytes k){
                CHECK(engine->sum_u32(f,a,k)==expected);
            }).get();
        };
        CHECK(cache.prefetch("a",tier::device).get());
        use("a",0);use("a",0);use("b",1);use("a",0);
        auto m=cache.stats().get();auto gpu=engine->stats();
        CHECK(m.source_bytes==2*n&&m.promoted_bytes==3*n&&m.device_hits==2&&m.device_evictions==2);
        CHECK(m.provider_copy_bytes==3*n&&gpu.promoted==3*n&&gpu.transfers==3&&gpu.kernels==4);
        cache.trim(tier::device).get();
        use("b",1);
        m=cache.stats().get();gpu=engine->stats();
        CHECK(m.source_bytes==2*n&&m.promoted_bytes==4*n&&gpu.kernels==5);
        // Scoped execution against a resident region, with only a scalar response.
        cache.use("b",tier::device,[&](fabric& f,const address& a,bytes k){
            execution_rpc::service service(f,[&](fabric& owner,const address& src,bytes length){return engine->sum_u32(owner,src,length);});
            auto lease=service.grant("test-peer",a,std::min<bytes>(k,16),1,std::chrono::seconds(60));
            auto send=[&](const rpc::packet& p){return service.handle("test-peer",p);};
            CHECK(execution_rpc::sum(send,lease,4,8)==7);
            CHECK(service.handle("test-peer",execution_rpc::request(lease,0,4))[3]!=0);
        }).get();
        CHECK(engine->stats().kernels==6);
        std::cout<<"execution_rpc_validated=yes execution_rpc_scalar_bytes=8 ";
        std::cout<<"source_bytes="<<m.source_bytes<<" promoted_bytes="<<m.promoted_bytes
                 <<" device_hits="<<m.device_hits<<" transfer_ms="<<gpu.transfer_ms
                 <<" transfer_GBps="<<(gpu.transfer_ms?gpu.promoted/gpu.transfer_ms/1e6:0)
                 <<" compute_ms="<<gpu.compute_ms<<" kernels="<<gpu.kernels
                 <<" result_readback_bytes=40 validated=yes backend=cuda-driver\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
