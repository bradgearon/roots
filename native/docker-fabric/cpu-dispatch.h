#pragma once
#include "container-assembly.h"
#include "../memory-fabric/memory-fabric.h"
#include <cstdlib>
#include <string_view>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

namespace roots::memory::container_assembly {
inline bool cpu_avx2_supported(){
    static const bool supported=[]{
#if defined(_MSC_VER) && defined(_M_X64)
        int r[4];__cpuid(r,0);if(r[0]<7)return false;
        __cpuid(r,1);
        if((r[2]&((1<<27)|(1<<28)))!=((1<<27)|(1<<28)))return false;
        if((_xgetbv(0)&6)!=6)return false;
        __cpuidex(r,7,0);return (r[1]&(1<<5))!=0;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        __builtin_cpu_init();return bool(__builtin_cpu_supports("avx2"));
#else
        return false;
#endif
    }();
    return supported;
}
inline bool env_one(const char* name){const auto* p=std::getenv(name);return p&&std::string_view(p)=="1";}
struct cpu_policy {
    bool direct=true,scalar=true,avx2=false,fusion=true;
    static cpu_policy read(){
        cpu_policy p;
        const auto* env=std::getenv("ROOTS_RFC_CPU_MODE");
        const std::string_view mode=env?env:"auto";
        p.scalar=mode!="generic";
        p.avx2=mode!="generic"&&mode!="scalar"&&cpu_avx2_supported();
        if(mode=="avx2"&&!p.avx2)throw std::runtime_error("AVX2 unavailable in CPU or OS");
        if(mode!="auto"&&mode!="generic"&&mode!="scalar"&&mode!="avx2")throw std::invalid_argument("invalid ROOTS_RFC_CPU_MODE");
        p.direct=!env_one("ROOTS_RFC_DISABLE_CPU_DIRECT");
        p.fusion=!env_one("ROOTS_RFC_DISABLE_AFFINE_REDUCE");
        return p;
    }
};
struct cpu_metrics {uint64_t direct_bytes=0,staged_bytes=0;bool native=false,avx2=false;};
inline uint64_t cpu_words(uint32_t* words,size_t count,a::affine f,bool write,bool reduce,
                          const command& c,const cpu_policy& policy,cpu_metrics& metrics){
    const auto vector=write&&reduce?c.cpu_fused:c.cpu_vector;
    if(policy.avx2&&vector){metrics.native=metrics.avx2=true;return vector(words,count);}
    if(write&&!reduce&&policy.scalar&&c.cpu_affine){metrics.native=true;c.cpu_affine(words,count);return 0;}
    uint64_t sum=0;
    for(size_t i=0;i<count;++i){
        auto v=words[i];if(write){v=f.apply(v);words[i]=v;}if(reduce)sum+=v;
    }
    return sum;
}
// Called only inside a fabric allocation callback. Direct access is
// restricted to the actual RAM provider, not GPU mapped pointers.
template<class Allocation>
inline uint64_t cpu_span(Allocation& a,uint64_t off,uint64_t n,
                         assembly::affine f,bool write,bool reduce,const command& c,
                         const cpu_policy& policy,cpu_metrics& metrics){
    if(off%4||n%4)throw std::invalid_argument("CPU word span alignment");
    if(policy.direct)if(auto* ram=dynamic_cast<roots::memory::ram_allocation*>(&a)){
        metrics.direct_bytes+=n;
        return cpu_words(ram->words(off,n),host_size(n/4),f,write,reduce,c,policy,metrics);
    }
    std::vector<uint32_t> chunk(16*1024);
    uint64_t sum=0;
    for(uint64_t at=0;at<n;){
        auto k=std::min<uint64_t>(chunk.size()*4,n-at);
        a.read(off+at,chunk.data(),host_size(k));
        sum+=cpu_words(chunk.data(),host_size(k/4),f,write,reduce,c,policy,metrics);
        if(write)a.write(off+at,chunk.data(),host_size(k));
        at+=k;
    }
    metrics.staged_bytes+=n;
    return sum;
}
}
