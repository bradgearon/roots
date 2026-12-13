#include "affine-graph-fixture.h"
#include "affine-output-fixture.h"
#include <iostream>
using namespace roots::memory::affine;
namespace f=graph_fixture;
static void require(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
template<class F> void reject(F fn){bool ok=false;try{fn();}catch(const std::exception&){ok=true;}require(ok,"expected rejection");}
int main()try{
    auto first=f::first_matrix(),x=f::activation(),second=f::second_matrix();
    const auto accum=matvec(first,f::hidden,f::input,x);
    auto h=repack_exact(accum,f::activation_op);
    require(h.descriptors()[0].bits==0&&h.descriptors()[1].bits==4&&h.descriptors()[2].bits==8,"mixed output formats");
    for(word i=0;i<f::hidden;++i)require(h.at(i).grid==f::activated_lane(i),"repack exact output");
    const auto y=matvec(second,f::output,f::hidden,h);
    for(word r=0;r<f::output;++r)require(y[r].grid==f::expected(r)&&y[r].exponent==-9,"two layer graph");
    reject([&]{(void)repack_exact(accum,{-3,0,false});});
    reject([]{(void)repack_exact({{0,0},{1,0},{256,0}},{0,0,false});});
    reject([]{(void)repack_exact({{(std::numeric_limits<integer>::min)(),0}},{0,0,false});});
    auto tail=repack_exact({{-4,-4},{0,-4},{8,-4}},{-3,1,true});
    require(tail.at(0).grid==0&&tail.at(2).grid==5&&tail.at(2).exponent==-3,"tail and bias");
    auto zero=repack_exact({{0,-298}},{127,0,false});require(zero.at(0).grid==0,"zero wide shift");
    {
        namespace v=output_fixture;
        for(word bits=1;bits<=8;++bits){
            for(word n:{3u,5u,17u,31u,33u,65u,255u,256u,259u}){
                auto a=v::accumulator(bits,n);
                auto h=repack_exact(a,v::op);
                require(h.descriptors()[0].bits==bits,"CPU narrow output width");
                for(word i=0;i<n;++i)require(h.at(i).grid==v::value(i,bits)+2,"CPU narrow output value");
                u64 bytes=0;
                for(word b=0;b<blocks(n);++b)bytes+=16+4*((block_length(n,b)*bits+31)/32);
                require(h.resident_bytes()==bytes,"CPU narrow output tail storage");
            }
        }
        const auto a=v::matrix(),x=v::activation();
        const auto h=repack_exact(matvec(a,v::rows,v::k,x),v::op);
        const auto ref=v::oracle();
        require(h.payload()==ref.payload()&&h.resident_bytes()==ref.resident_bytes(),"CPU variable graph output parity");
        const auto legacy=repack_exact(matvec(a,v::rows,v::k,x),{-5,2,false,false});
        require(h.resident_bytes()<legacy.resident_bytes(),"CPU variable graph storage reduction");
        std::cout<<"rac_variable_output_cpu_bytes="<<h.resident_bytes()<<" legacy_bytes="<<legacy.resident_bytes()<<" validated=yes\n";
    }
    std::cout<<"RAC1 CPU exact graph and repack validated\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
