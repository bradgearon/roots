#include "packed-executor.h"
#include "sha256.h"
#include <random>
#include <iostream>
static void reference_check(){
    using namespace roots::mobile;
    Sha256 h;h.add("a",1);h.add("bc",2);
    require(h.finish()=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad","SHA256 known answer");
    Sha256 empty;require(empty.finish()=="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855","SHA256 empty");
    std::mt19937 rng(9);RowWorkers workers(4);PackedWorkspace scratch;
    for(unsigned corrections:{2u,64u}){
        rct::MatrixProgram p;p.rows=193;p.cols=4352;p.ops=1;
        for(unsigned col=0;col<p.cols;col+=4096){
            rvq::Shape s{p.rows,std::min(4096u,p.cols-col),5,corrections};
            const unsigned blocks=s.rows*s.tiles();
            std::vector<rvq::I8> dict(s.entries()*4),resid(64);
            for(size_t i=4;i<dict.size();++i)dict[i]=rvq::I8(int(rng()%31)-15);
            for(size_t i=4;i<resid.size();++i)resid[i]=rvq::I8(int(rng()%15)-7);
            std::vector<rvq::U16> scales(blocks,rvq::U16((256u<<7)|13u));
            std::vector<rvq::U8> codes(size_t(blocks)*s.base_bytes()),extra(size_t(blocks)*s.extra_bytes());
            for(auto& v:codes)v=rvq::U8(rng());
            if(corrections==64)for(auto& v:extra)v=rvq::U8(rng());
            else for(unsigned i=0;i<blocks;++i){
                unsigned word=(3u)|((63u*16u+7u)<<10);
                for(unsigned j=0;j<3;++j)extra[size_t(i)*3+j]=rvq::U8(word>>(8*j));
            }
            p.tiles.push_back({0,col,rct::bind(s,dict,resid,scales,codes,extra)});
        }
        rct::validate_matrix(p);
        for(unsigned repeat=0;repeat<3;++repeat){
            std::vector<float> x(p.cols),out(p.rows);
            for(auto& v:x)v=float(int(rng()%201)-100)/37;
            auto expected=rct::matrix_project(p,x);
            packed_project(p,x,out,scratch,workers);
            for(unsigned i=0;i<p.rows;++i)require(out[i]==float(expected[i]),"packed CPU projection parity");
        }
    }
    require(scratch.calls==6&&scratch.scratch_bytes()>0,"packed scratch reuse");
    std::cout<<"rct_packed_parallel_parity=yes sha256_known_answer=yes scratch_bytes="<<scratch.scratch_bytes()<<"\n";
}
int main(int argc,char** argv)try{
    using namespace roots::mobile;
    if(argc==1){
        reference_check();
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
