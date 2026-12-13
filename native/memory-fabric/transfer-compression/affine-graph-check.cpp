#include "affine-graph-fixture.h"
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
    std::cout<<"RAC1 CPU exact graph and repack validated\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
