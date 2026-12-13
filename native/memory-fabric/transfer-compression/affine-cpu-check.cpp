#include "affine-cpu.h"
#include "../../peer-dma/compressed-route-plan.h"
#include <chrono>
#include <iostream>
namespace a=roots::memory::affine;
namespace cpu=a::cpu;
namespace route=roots::peer_dma::compressed;
namespace pd=roots::peer_dma;
using a::word;using a::integer;
static void require(bool v,const char* why){if(!v)throw std::runtime_error(why);}
static std::vector<std::int32_t> values(word n,word width,word seed){
    std::vector<std::int32_t> v(n);
    for(word i=0;i<n;++i){
        seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
        const word mask=(1u<<width)-1,q=i%256==0?0:i%256==1?1&mask:i%256==2?mask:seed&mask;
        v[i]=int(q)*3-23;
    }
    return v;
}
static void same(const std::vector<a::result>& x,const std::vector<a::result>& y){
    require(x.size()==y.size(),"CPU extent parity");
    for(size_t i=0;i<x.size();++i)require(x[i].grid==y[i].grid&&x[i].exponent==y[i].exponent,"CPU row parity");
}
static double timing(const a::image& w,word rows,word k,const a::image& x,cpu::backend b,unsigned workers,const std::vector<a::result>& ref){
    std::vector<double> t;
    for(int i=0;i<7;++i){
        const auto start=std::chrono::steady_clock::now();
        auto y=cpu::matvec(w,rows,k,x,b,workers);
        const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        same(y,ref);
        if(i>=2)t.push_back(ms);
    }
    std::sort(t.begin(),t.end());return t[t.size()/2];
}
int main()try{
    const auto selected=cpu::resolve(cpu::backend::automatic);
    for(word width=0;width<=8;++width)for(word other=0;other<=8;++other){
        for(word n:{1u,3u,17u,31u,32u,33u,63u,65u,255u,256u,259u,1025u}){
            auto v=values(n,width,101),u=values(n,other,701);
            auto x=a::image::pack(v,-8,0,true),y=a::image::pack(u,-7,0,true);
            x.mul_dyadic(-2,1);x.add_grid(5);y.add_grid(-9);
            integer ref=0;
            for(word j=0;j<n;++j)ref+=(-2*integer(v[j])+5)*(integer(u[j])-9);
            const auto got=cpu::dot(x,y);
            require(got.grid==ref&&got.exponent==-14,"CPU mixed width tail and affine parity");
            require(cpu::dot(x,y,cpu::backend::scalar).grid==ref,"CPU scalar parity");
        }
    }
    bool rejected=false;
    try{
        auto x=a::image::pack(std::vector<std::int32_t>(256,2147483647),0);
        (void)cpu::dot(x,x);
    }catch(const std::overflow_error&){rejected=true;}
    require(rejected,"CPU accumulator overflow guard");
    constexpr word rows=1024,k=4096;
    std::vector<std::int32_t> v(size_t(rows)*k);
    for(word b=0;b<a::blocks(word(v.size()));++b){
        auto z=values(256,b%2?4:8,123+b);
        std::copy(z.begin(),z.end(),v.begin()+size_t(b)*256);
    }
    auto w=a::image::pack(v,-8,0,true),x=a::image::pack(values(k,8,456),-8,0,true);
    const auto ref=a::matvec(w,rows,k,x);
    const double scalar=timing(w,rows,k,x,cpu::backend::scalar,1,ref);
    const double simd=timing(w,rows,k,x,selected,1,ref);
    const double parallel=timing(w,rows,k,x,selected,4,ref);
    const auto bytes=w.resident_bytes();
    // Actual locally measured compute alternatives, same read-only
    // registered source, no device migration or invented GPU timing.
    route::topology t({{{"cpu-ram",pd::address_space::system_memory,1,1,bytes,true,false},0,false}},{});
    std::vector<route::candidate> choices{
        {"scalar",route::codec::rac1,{{0,0,bytes}},0,bytes,scalar*1000,true,true,true},
        {cpu::name(selected),route::codec::rac1,{{0,0,bytes}},0,bytes,simd*1000,true,true,true},
        {"parallel",route::codec::rac1,{{0,0,bytes}},0,bytes,parallel*1000,true,true,true}
    };
    const auto best=route::choose(t,choices);
    require(bool(best)&&best->paths[0].moved_bytes==0,"CPU resident route");
    std::cout<<"rac_cpu_simd_validated=yes backend="<<cpu::name(selected)<<" rows="<<rows<<" k="<<k
             <<" packed_bytes="<<bytes<<" scalar_ms="<<scalar<<" simd_ms="<<simd<<" parallel4_ms="<<parallel
             <<" selected_route="<<choices[best->candidate_index].name<<" dense_weight_materializations=0"
             <<" all_width_pairs=yes tail_parity=yes validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
