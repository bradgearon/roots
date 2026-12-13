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
static double float_block_scalar(const image& w,word b,const float* x,word n,double sum_x){
    const auto d=w.descriptors()[b];const auto m=w.transform().get();
    double qx=0;
    if(d.bits)for(word j=0;j<(n+3)/4;++j){
        word q=lanes(w.payload().data(),d,j,n);
        for(word l=0;l<4&&4*j+l<n;++l){qx+=double(q&255u)*double(x[4*j+l]);q>>=8;}
    }
    return std::ldexp(double(m.gain*d.base+m.bias)*sum_x+double(m.gain*d.stride)*qx,m.exponent);
}
std::vector<double> matvec_float(const image& w,word rows,word k,const std::vector<float>& x,backend requested){
    if(x.size()!=k)throw std::invalid_argument("RAC1 float activation extent");
    matrix_geometry(w.count(),rows,k,k);
    const word nb=blocks(k);
    std::vector<double> sums(nb,0),out(rows,0);
    for(word b=0;b<nb;++b)
        for(word j=0;j<block_length(k,b);++j){
            const float v=x[size_t(b)*block_words+j];
            if(!std::isfinite(v))throw std::invalid_argument("RAC1 float activation finite");
            sums[b]+=double(v);
        }
    auto fn=&float_block_scalar;
    const auto selected=resolve(requested);
#if defined(ROOTS_RAC_HAVE_AVX2)
    if(selected==backend::avx2)fn=&detail::float_block_avx2;
#else
    (void)selected;
#endif
    for(word r=0;r<rows;++r){
        double y=0;
        for(word b=0;b<nb;++b)y+=fn(w,r*nb+b,x.data()+size_t(b)*block_words,block_length(k,b),sums[b]);
        if(!std::isfinite(y))throw std::overflow_error("RAC1 float projection finite");
        out[r]=y;
    }
    return out;
}
}
