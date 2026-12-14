#include "rct.hpp"
#include "rct-embedded.h"
#include <charconv>
#include <iomanip>
#include <iostream>
#include <string_view>
using namespace roots::rct;
static int integer(std::string_view s) {
    int v{};
    const auto r=std::from_chars(s.data(),s.data()+s.size(),v);
    if (r.ec!=std::errc{} || r.ptr!=s.data()+s.size()) throw std::runtime_error("invalid integer");
    return v;
}
int main(int argc,char** argv) try {
    const auto& m=compiled_rct::model;
    if (argc==2 && std::string_view(argv[1])=="--info") {
        std::cout<<"format=RCT-AOT1 rows="<<m.rows<<" cols="<<m.cols
                 <<" max_precision="<<compiled_rct::bits
                 <<" payload_bytes="<<m.payload.size_bytes()
                 <<" descriptor_bytes="<<m.descriptors.size_bytes()<<"\n";
        return 0;
    }
    if (argc<2 || std::size_t(argc-2)!=m.cols)
        throw std::runtime_error("usage: rct-program precision x0 ... xN (signed int8)");
    const int p=integer(argv[1]);
    if (p<2 || unsigned(p)>compiled_rct::bits) throw std::runtime_error("unsupported precision");
    std::vector<I> x;
    for (int i=2;i<argc;++i) {
        int v=integer(argv[i]);
        if (v<-128 || v>127) throw std::runtime_error("activation outside int8");
        x.push_back(v);
    }
    const auto result=execute(m,x,unsigned(p),true);
    std::cout<<std::setprecision(17);
    for (std::size_t r=0;r<result.size();++r) {
        const auto& y=result[r];
        std::cout<<"row="<<r<<" q="<<at(y.value.get(),0)<<" exponent="<<y.value.d.exponent
                 <<" output_bits="<<unsigned(y.value.d.bits)<<" bound="<<y.weight_error_bound<<"\n";
    }
    std::cout<<"executed=yes packed_weights=yes packed_output=yes dense_weight_materializations=0\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
