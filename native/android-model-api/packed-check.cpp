#include "packed-model.h"
#include <iostream>
int main(int argc,char** argv)try{
    using namespace roots::mobile;
    if(argc==1){
        auto a=rax::encode(std::vector<rax::U>{1,2,1,2,1},4);
        auto bytes=rax::archive(a);auto b=rax::parse(bytes);
        require(b.at(3)==2&&b.at(4)==1,"RAX word parity");
        std::vector<uint8_t> q(144,0);std::vector<int8_t> x(256,3);
        auto y=rax::q4_execute(q,1,1,x,true);require(y.size()==1&&y[0]==0,"RAX Q4_K reference");
        std::cout<<"roots_mobile_packed_reference=yes rax_word_parity=yes q4k_zero=yes\n";return 0;
    }
    if(argc==3&&std::string(argv[1])=="package"){
        PackageIndex p(argv[2]);std::cout<<"rct_package_preflight=yes version="<<p.version<<" matrices="<<p.entries.size()<<" integrity_verified=no generation_supported=no\n";return 0;
    }
    if(argc==3&&std::string(argv[1])=="rwm"){
        PackedMatrix m(argv[2]);std::vector<float> x(m.cols(),1);
        auto y=m.project(x);require(y.size()==m.rows(),"RCT projection shape");
        std::cout<<"rct_rwm_projection=yes rows="<<m.rows()<<" cols="<<m.cols()<<" first="<<y.front()<<"\n";return 0;
    }
    if(argc==4&&std::string(argv[1])=="package-project"){
        PackedMatrix m(argv[2],unsigned(std::stoul(argv[3])));auto y=m.project(std::vector<float>(m.cols(),1));
        std::cout<<"rct_rwm_projection=yes rows="<<m.rows()<<" cols="<<m.cols()<<" first="<<y.front()<<" package_integrity_verified=no\n";return 0;
    }
    throw std::invalid_argument("usage: roots-mobile-packed-check [package DIR|rwm FILE|package-project DIR ID]");
}catch(const std::exception& e){std::cerr<<"roots-mobile-packed: "<<e.what()<<"\n";return 1;}
