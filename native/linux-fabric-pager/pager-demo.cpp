#include "linux-fabric-pager.h"
#include <dlfcn.h>
#include <cstring>
#include <string>
#include <iostream>
#include <memory>
using namespace roots::memory;
using Context=void*;using DevicePtr=unsigned long long;using Result=int;
template<class T>T symbol(void* lib,const char* name){auto p=dlsym(lib,name);if(!p)throw std::runtime_error(name);return reinterpret_cast<T>(p);}
void ck(Result r){if(r)throw std::runtime_error("CUDA status "+std::to_string(r));}
int main(int argc,char** argv){try{
    bool ram=false,evict=false,pin=false;size_t mib=256,stride=1;linux_fabric_pager::options opt;
    for(int i=1;i<argc;++i){std::string s=argv[i];if(s=="--ram")ram=true;else if(s=="--evict")evict=true;else if(s=="--pinned")pin=true;else if(s=="--reserve")opt.prepare=linux_fabric_pager::preparation::reserve;else if(s=="--populate")opt.prepare=linux_fabric_pager::preparation::populate;else if(s=="--fixed")opt.adaptive=false;else if((s=="--mib"||s=="--stride-pages")&&i+1<argc){auto n=std::stoull(argv[++i]);if(s=="--mib")mib=n;else stride=n;}else throw std::runtime_error("unknown argument "+s);}
    if(!mib||mib>2048||!stride||stride>1048576||(ram&&pin))throw std::runtime_error("invalid size/stride/pin");
    size_t bytes=mib*1024*1024,page=sysconf(_SC_PAGESIZE);opt.max_block=std::min(bytes,opt.max_block);
    std::vector<unsigned char> seed(ram?bytes:1024*1024);
    auto fill=[&](size_t off,size_t len){for(size_t i=0;i<len;i+=page)std::memset(seed.data()+i,((off+i)/page)%251+1,page);};
    void* lib=nullptr; Context ctx=nullptr;DevicePtr gpu=0;
    Result(*set)(Context)=nullptr; Result(*download)(void*,DevicePtr,size_t)=nullptr;Result(*release)(DevicePtr)=nullptr;Result(*destroy)(Context)=nullptr;Result(*reg)(void*,size_t,unsigned)=nullptr;Result(*unreg)(void*)=nullptr;
    if(ram)fill(0,bytes);else{
        lib=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);if(!lib)lib=dlopen("/usr/lib/wsl/lib/libcuda.so.1",RTLD_NOW|RTLD_LOCAL);if(!lib)throw std::runtime_error("CUDA library unavailable");
        ck(symbol<Result(*)(unsigned)>(lib,"cuInit")(0));int dev;ck(symbol<Result(*)(int*,int)>(lib,"cuDeviceGet")(&dev,0));ck(symbol<Result(*)(Context*,unsigned,int)>(lib,"cuCtxCreate_v2")(&ctx,0,dev));
        ck(symbol<Result(*)(DevicePtr*,size_t)>(lib,"cuMemAlloc_v2")(&gpu,bytes));auto upload=symbol<Result(*)(DevicePtr,const void*,size_t)>(lib,"cuMemcpyHtoD_v2");
        for(size_t off=0;off<bytes;off+=seed.size()){auto n=std::min(seed.size(),bytes-off);fill(off,n);ck(upload(gpu+off,seed.data(),n));}
        set=symbol<Result(*)(Context)>(lib,"cuCtxSetCurrent");download=symbol<Result(*)(void*,DevicePtr,size_t)>(lib,"cuMemcpyDtoH_v2");release=symbol<Result(*)(DevicePtr)>(lib,"cuMemFree_v2");destroy=symbol<Result(*)(Context)>(lib,"cuCtxDestroy_v2");if(pin){reg=symbol<Result(*)(void*,size_t,unsigned)>(lib,"cuMemHostRegister_v2");unreg=symbol<Result(*)(void*)>(lib,"cuMemHostUnregister");}ck(set(nullptr));std::vector<unsigned char>().swap(seed);
    }
    bool valid=true;
    {
        linux_fabric_pager pager(bytes,[&](size_t off,void* dst,size_t n){if(ram)std::memcpy(dst,seed.data()+off,n);else{ck(set(ctx));if(pin)ck(reg(dst,n,0));ck(download(dst,gpu+off,n));if(pin)ck(unreg(dst));ck(set(nullptr));}},opt);
        std::cout<<"initial_host_bytes="<<pager.host_bytes()<<std::endl;
        for(int pass=1;pass<=1+int(evict);++pass){
            auto begin=std::chrono::steady_clock::now();auto* p=static_cast<const volatile unsigned char*>(pager.data());
            for(size_t i=0;i<bytes/page;i+=stride){if(p[i*page]!=i%251+1||p[(i+1)*page-1]!=i%251+1)valid=false;}
            auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();auto s=pager.stats();
            std::cout<<"pass="<<pass<<" validated="<<(valid?"yes":"no")<<" faults="<<s.faults<<" fetched_bytes="<<s.fetched<<" host_bytes="<<pager.host_bytes()<<" elapsed_ms="<<ms<<" prepare_ms="<<s.prepare_ms<<" provider_ms="<<s.transfer_ms<<" map_ms="<<s.map_ms<<" GBps="<<s.fetched/ms/1e6<<std::endl;
            if(evict&&pass==1){pager.evict_quiescent();std::cout<<"evicted_host_bytes="<<pager.host_bytes()<<std::endl;}
        }
    }
    if(!ram){ck(set(ctx));ck(release(gpu));ck(destroy(ctx));dlclose(lib);}return valid?0:1;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
