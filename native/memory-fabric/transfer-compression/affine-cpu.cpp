#include "affine-cpu.h"
#include <thread>
#if defined(ROOTS_RAC_HAVE_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif
namespace roots::memory::affine::cpu {
bool avx2_available() noexcept {
#if defined(ROOTS_RAC_HAVE_AVX2) && defined(_MSC_VER)
    int info[4]{};
    __cpuid(info,0);
    if(info[0]<7)return false;
    __cpuidex(info,1,0);
    if((info[2]&((1<<27)|(1<<28)))!=((1<<27)|(1<<28)))return false;
    if((_xgetbv(0)&6)!=6)return false;
    __cpuidex(info,7,0);return (info[1]&(1<<5))!=0;
#elif defined(ROOTS_RAC_HAVE_AVX2) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}
backend resolve(backend requested){
    static const bool available=avx2_available();
    if(requested==backend::automatic)return available?backend::avx2:backend::scalar;
    if(requested==backend::avx2&&!available)throw std::invalid_argument("RAC1 AVX2 unavailable");
    if(requested!=backend::avx2&&requested!=backend::scalar)throw std::invalid_argument("RAC1 CPU backend");
    return requested;
}
const char* name(backend selected) noexcept{
    switch(selected){case backend::scalar:return "scalar";case backend::avx2:return "avx2";default:return "automatic";}
}
static detail::block_fn kernel(backend requested){
    const auto b=resolve(requested);
#if defined(ROOTS_RAC_HAVE_AVX2)
    if(b==backend::avx2)return &detail::block_avx2;
#else
    (void)b;
#endif
    return &block_dot;
}
result dot(const image& a,const image& b,backend requested){
    if(a.count()!=b.count())throw std::invalid_argument("RAC1 CPU dot extent");
    const auto ma=a.transform().get(),mb=b.transform().get();
    dot_bound(ma,mb,a.count());const auto fn=kernel(requested);
    integer sum=0;
    for(word i=0;i<blocks(a.count());++i)sum+=fn(a,i,b,i,block_length(a.count(),i));
    return {sum,ma.exponent+mb.exponent};
}
std::vector<result> matvec(const image& a,word rows,word k,const image& x,backend requested,unsigned workers){
    matrix_geometry(a.count(),rows,k,x.count());
    if(!workers||workers>64)throw std::invalid_argument("RAC1 CPU worker count");
    const auto ma=a.transform().get(),mx=x.transform().get();
    dot_bound(ma,mx,k);const auto fn=kernel(requested);
    const word nb=blocks(k);std::vector<result> out(rows);
    workers=std::min<unsigned>(workers,rows);
    auto run=[&](unsigned w){
        const word first=word(u64(rows)*w/workers),last=word(u64(rows)*(w+1)/workers);
        for(word r=first;r<last;++r){
            integer sum=0;
            for(word b=0;b<nb;++b)sum+=fn(a,r*nb+b,x,b,block_length(k,b));
            out[r]={sum,ma.exponent+mx.exponent};
        }
    };
    std::vector<std::thread> threads;threads.reserve(workers-1);
    try{
        for(unsigned w=1;w<workers;++w)threads.emplace_back(run,w);
        run(0);
    }catch(...){for(auto& t:threads)if(t.joinable())t.join();throw;}
    for(auto& t:threads)t.join();return out;
}
}
