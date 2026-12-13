#include "affine-adaptive-fixture.h"
#include <iostream>
using namespace roots::memory::affine;
namespace f=adaptive_fixture;
static void require(bool v,const char* msg){if(!v)throw std::runtime_error(msg);}
template<class F> void reject(F fn){bool ok=false;try{fn();}catch(const std::exception&){ok=true;}require(ok,"expected rejection");}
int main()try{
    auto values=f::values();
    auto a=pack_adaptive(values,f::options);
    require(a.constant_blocks==1&&a.nibble_blocks==1&&a.byte_blocks==1,"adaptive mixed widths");
    require(a.certified_max_error<=f::options.max_abs_error&&a.tensor.resident_bytes()==432,"adaptive storage/error");
    double observed=0,ref=0;
    for(word i=0;i<values.size();++i){
        observed=std::max(observed,std::fabs(double(values[i])-a.tensor.at(i).real()));
        ref+=double(values[i])*values[i];
    }
    require(observed<=a.certified_max_error,"adaptive value certificate");
    const auto error=dot_error_bound(a.tensor,a.tensor);
    require(std::fabs(dot(a.tensor,a.tensor).real()-ref)<=error,"adaptive dot certificate");
    auto exact=pack_adaptive({1.25f,1.5f,1.75f,2.0f},{0,4,1024});
    require(exact.certified_max_error==0&&exact.tensor.transform().get().exponent==-2&&exact.nibble_blocks==1,"adaptive exact dyadic");
    auto zeros=pack_adaptive({0,0,-0.0f},{0,0,1});
    require(zeros.constant_blocks==1&&zeros.certified_max_error==0,"adaptive exact zero");
    auto tail=pack_adaptive({0.1f,0.101f,0.102f},{0.005,0,1024});
    require(tail.constant_blocks==1&&tail.certified_max_error<=0.005,"adaptive constant tail");
    reject([&]{(void)pack_adaptive(values,{0.002,4,1u<<20});});
    reject([]{(void)pack_adaptive({0,1,256},{0,8,1024});});
    reject([]{(void)pack_adaptive({1.0f},{0,8,0});});
    reject([]{(void)pack_adaptive({1.0f},{0,5,1024});});
    reject([]{(void)pack_adaptive({(std::numeric_limits<float>::infinity)()},{0.1,8,1024});});
    reject([]{(void)pack_adaptive({-1000.0f,1000.0f},{0.0001,8,16});});
    std::cout<<"rac_adaptive_values="<<values.size()<<" raw_bytes="<<values.size()*4
             <<" packed_bytes="<<a.tensor.resident_bytes()<<" exponent="<<a.tensor.transform().get().exponent
             <<" constant_blocks="<<a.constant_blocks<<" nibble_blocks="<<a.nibble_blocks<<" byte_blocks="<<a.byte_blocks
             <<" observed_max_error="<<observed<<" certified_max_error="<<a.certified_max_error
             <<" error_budget="<<f::options.max_abs_error<<" dot_error_bound="<<error<<" validated=yes\n";
    std::cout<<"RAC1 adaptive CPU qualification passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
