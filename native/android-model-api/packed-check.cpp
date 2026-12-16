#include "rax-packed.h"
#include "../rax-reference/rax-residual-cpu.h"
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
    RaxPackedWorkspace rax_ws;
    for(bool q4k:{false,true}){
        const unsigned rows=193,cols=512,block=q4k?256:32,stride=q4k?144:18,blocks=cols/block;
        std::vector<uint8_t> raw(size_t(rows)*blocks*stride);
        for(auto& b:raw)b=uint8_t(rng());
        for(unsigned i=0;i<rows*blocks;++i){
            raw[i*stride]=0;raw[i*stride+1]=0x38; // exactly 0.5
            if(q4k){raw[i*stride+2]=0;raw[i*stride+3]=0x34;} // exactly 0.25
        }
        std::vector<int8_t> x(cols);for(auto& a:x)a=int8_t(int(rng()%256)-128);
        std::vector<double> y(rows),expected(rows);
        if(q4k)expected=rax::q4_execute(raw,rows,blocks,x,true);
        else for(unsigned r=0;r<rows;++r)for(unsigned k=0;k<blocks;++k){
            auto* p=raw.data()+(r*blocks+k)*18+2;int dot=0;
            for(unsigned j=0;j<32;++j)dot+=(int((p[j%16]>>(j/16*4))&15)-8)*int(x[k*32+j]);
            expected[r]+=0.5*dot;
        }
        rax_packed_project(raw,rows,cols,q4k,x,y,rax_ws,workers);
        require(y==expected,"RAX native packed arithmetic parity");
    }
    // Float activation SIMD must agree with the same existing GGML dtype
    // oracle. Independent random rows, two activation vectors, all SIMD types.
    namespace cpu=roots::rax2::cpu;
    namespace rx=roots::rax2::runtime;
    namespace t=roots::memory::compute::tensor;
    unsigned residual_tests=0,i8mm_tests=0;
    cpu::DigitWorkspace digits;
    for(unsigned type:{2u,3u,8u,12u,13u,14u}){
        const unsigned rows=193,cols=512,block=type>=12?256:32,
            stride=type==14?210:type==13?176:type==12?144:type==8?34:type==3?20:18,tokens=5;
        rx::Plan p;require(rx::prepare_plan(p,type,rows,cols,1,rx::Route::fp32),"RAX FP32 plan");
        std::vector<unsigned char> raw(p.weight_bytes);
        for(auto& b:raw)b=uint8_t(rng());
        for(unsigned i=0;i<rows*(cols/block);++i){
            unsigned at=i*stride+(type==14?208:0);
            raw[at]=0;raw[at+1]=0x30;
            if(type==12||type==13||type==3){raw[i*stride+2]=0;raw[i*stride+3]=0x2c;}
        }
        std::vector<float> x(tokens*cols),y(tokens*rows);
        for(auto& v:x)v=float(int(rng()%201)-100)/100.f;
        cpu::submit_fp32(p,raw,{reinterpret_cast<const unsigned char*>(x.data()),x.size()*4},
            {reinterpret_cast<unsigned char*>(y.data()),y.size()*4},tokens,workers);
        std::vector<float> fast(y.size());
        const bool accelerated=cpu::submit_residual(p,raw,
            {reinterpret_cast<const unsigned char*>(x.data()),x.size()*4},
            {reinterpret_cast<unsigned char*>(fast.data()),fast.size()*4},tokens,digits,workers);
        if(accelerated)++residual_tests;
        if(cpu::has_residual_i8mm()){
            std::vector<float> mm(fast.size());
            require(accelerated&&cpu::submit_residual(p,raw,
                {reinterpret_cast<const unsigned char*>(x.data()),x.size()*4},
                {reinterpret_cast<unsigned char*>(mm.data()),mm.size()*4},tokens,digits,workers,true),"I8MM projection dispatch");
            require(std::memcmp(mm.data(),fast.data(),mm.size()*4)==0,"I8MM vs SDOT bit parity including odd output row");
            ++i8mm_tests;
        }
        // Independent token memoization and miss compaction are allowed
        // only because the same numerical route is bit-stable across tile
        // widths, including the four-token tile and its remainder.
        std::vector<float> one(rows);
        for(unsigned token=0;token<tokens;++token){
            const std::span<const unsigned char> input{
                reinterpret_cast<const unsigned char*>(x.data()+token*cols),size_t(cols)*4};
            std::span<unsigned char> output{reinterpret_cast<unsigned char*>(one.data()),size_t(rows)*4};
            cpu::submit_fp32(p,raw,input,output,1,workers);
            require(std::memcmp(one.data(),y.data()+token*rows,size_t(rows)*4)==0,"FP32 token tile bit parity");
            if(accelerated){
                require(cpu::submit_residual(p,raw,input,output,1,digits,workers),"single token residual");
                require(std::memcmp(one.data(),fast.data()+token*rows,size_t(rows)*4)==0,"SDOT token tile bit parity");
            }
        }
        // Compare vector activation preparation bit-for-bit against the
        // original scalar two-digit path before checking projection error.
        rx::Plan digit_plan;
        require(rx::prepare_plan(digit_plan,type,rows,cols,1,rx::Route::digit8_residual),"RAX digit plan");
        cpu::DigitWorkspace scalar_digits,vector_digits;
        const std::span<const unsigned char> activation{reinterpret_cast<const unsigned char*>(x.data()),x.size()*4};
        require(scalar_digits.prepare(digit_plan,activation,tokens,false)&&vector_digits.prepare(digit_plan,activation,tokens,true),
                "RAX digit preparation");
        require(scalar_digits.hi==vector_digits.hi&&scalar_digits.lo==vector_digits.lo&&scalar_digits.scale==vector_digits.scale&&
                scalar_digits.hi_sum==vector_digits.hi_sum&&scalar_digits.lo_sum==vector_digits.lo_sum,"ARM vector digit bit parity");
        const auto dtype=t::ggml_dtype(type);
        for(unsigned i=0;i<tokens;++i)for(unsigned r=0;r<rows;++r){
            double expected=0,scale=0;
            for(unsigned k=0;k<cols;++k){
                double product=double(x[i*cols+k])*t::read_quantized(dtype,raw.data(),uint64_t(r)*cols+k);
                expected+=product;scale+=std::abs(product);
            }
            require(std::isfinite(y[i*rows+r])&&std::abs(y[i*rows+r]-expected)<=0.0001+0.00001*scale,"RAX FP32 packed SIMD parity");
            if(accelerated)require(std::isfinite(fast[i*rows+r])&&std::abs(fast[i*rows+r]-expected)<=0.001+0.0003*scale,"RAX residual SDOT parity");
        }
    }
    require(!cpu::has_residual_dot()||residual_tests==6,"residual dot format coverage");
    require(!cpu::has_residual_i8mm()||i8mm_tests==6,"I8MM format coverage");
    std::cout<<"rax_residual_i8mm_supported="<<(cpu::has_residual_i8mm()?"yes":"no")<<" verified_formats="<<i8mm_tests<<"\n";
    std::cout<<"rax_residual_sdot_supported="<<(cpu::has_residual_dot()?"yes":"no")<<" verified_formats="<<residual_tests<<"\n";
    std::cout<<"rax_token_tile_bit_parity=yes independent_cpu_rows=yes\n";
    std::cout<<"rax_fp32_packed_parity=yes types=q4_0,q4_1,q4_k,q5_k,q6_k,q8_0 tokens=5\n";
    std::cout<<"rax_q4k_q4_0_parity=yes kernel="<<RaxPackedMatrix::kernel()<<"\n";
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
