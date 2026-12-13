#include "tensor-cuda-executor.h"
#include "tensor-ggml-lowering.h"
#include <fstream>
#include <filesystem>
#include <iostream>
#include <iomanip>
using namespace roots::memory;
namespace t=compute::tensor;
struct reader {
    std::ifstream in;
    uint64_t remaining;
    explicit reader(const std::filesystem::path& path):in(path,std::ios::binary),remaining(std::filesystem::file_size(path)){
        if(!in)throw std::runtime_error("open fixture");
    }
    void read(void* p,uint64_t n){
        if(n>remaining||n>uint64_t(std::numeric_limits<std::streamsize>::max())||
            !in.read(static_cast<char*>(p),static_cast<std::streamsize>(n)))throw std::runtime_error("truncated fixture");
        remaining-=n;
    }
    uint32_t u32(){unsigned char b[4];read(b,4);return uint32_t(b[0])|(uint32_t(b[1])<<8)|(uint32_t(b[2])<<16)|(uint32_t(b[3])<<24);}
};
int main(int argc,char** argv){
    int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
    try{
        if(argc!=2)throw std::invalid_argument("usage: roots-gguf-ffn-check fixture.rffn");
        reader r(std::filesystem::u8path(argv[1]));char magic[8];r.read(magic,8);
        if(std::memcmp(magic,"RFFN001",8))throw std::invalid_argument("fixture magic");
        uint64_t m=r.u32(),h=r.u32(),f=r.u32();
        auto gt=t::ggml_dtype(r.u32()),ut=t::ggml_dtype(r.u32()),dt=t::ggml_dtype(r.u32());
        uint32_t eb=r.u32();float epsilon;std::memcpy(&epsilon,&eb,4);
        if(!m||m>128||!h||!f||h>t::max_work/f||m>t::max_work/std::max(h,f)||
           !t::is_quantized(gt)||!t::is_quantized(ut)||!t::is_quantized(dt)||!std::isfinite(epsilon)||epsilon<=0)
            throw std::invalid_argument("fixture geometry");
        t::program p;p.work_budget=t::max_program_work;
        auto ctx=std::make_shared<native_cuda_context>();fabric mem;
        uint64_t budget=0;
        struct item{address a;uint64_t bytes;bool writable;};
        std::vector<item> items;
        auto view=[&](t::dtype type,uint64_t rows,uint64_t cols,bool writable,bool rank1=false){
            uint64_t bytes=t::storage_bytes(type,rows*cols);auto id=uint16_t(p.registers.size());
            p.registers.push_back({{uint64_t(id)+1,0,bytes},type,uint8_t(rank1?1:2),rank1?std::array<uint64_t,4>{cols,0,0,0}:std::array<uint64_t,4>{rows,cols,0,0}});
            (void)p.registers.back().elements();budget+=bytes;
            items.push_back({{},bytes,writable});return id;
        };
        auto x=view(t::dtype::f32,m,h,false),nw=view(t::dtype::f32,1,h,false,true);
        auto wg=view(gt,f,h,false),wu=view(ut,f,h,false),wd=view(dt,h,f,false);
        auto z=view(t::dtype::f32,m,h,true),g=view(t::dtype::f32,m,f,true),u=view(t::dtype::f32,m,f,true),
             d=view(t::dtype::f32,m,h,true),y=view(t::dtype::f32,m,h,true);
        t::append_feed_forward(p,{x,z,wg,wu,wd,g,u,d,y,nw},epsilon);
        uint64_t expected=0;for(auto& i:items)expected+=i.bytes;
        if(expected!=r.remaining)throw std::invalid_argument("fixture byte extent");
        mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),budget);
        std::vector<t::cuda_binding> bindings;
        std::vector<std::vector<float>> oracle;
        for(size_t j=0;j<items.size();++j){
            auto& i=items[j];i.a=mem.allocate("gpu",i.bytes);
            bindings.push_back({j+1,i.a,i.bytes,i.writable});
            if(!i.writable){
                // Bound host staging memory; exact packed bytes retained.
                std::vector<unsigned char> chunk(host_size(std::min<uint64_t>(i.bytes,16ull<<20)));
                for(uint64_t offset=0;offset<i.bytes;offset+=chunk.size()){
                    uint64_t n=std::min<uint64_t>(chunk.size(),i.bytes-offset);
                    r.read(chunk.data(),n);mem.upload(fabric::offset(i.a,offset),chunk.data(),host_size(n));
                }
            }else{
                oracle.emplace_back(host_size(i.bytes/4));r.read(oracle.back().data(),i.bytes);
                for(float v:oracle.back())if(!std::isfinite(v))throw std::invalid_argument("nonfinite fixture oracle");
            }
        }
        t::cuda_executor exec(ctx);
        const char* names[]={"norm","gate_product","up","down","residual"};
        auto scheduled=t::schedule_subgraph(p);
        for(bool graph:{false,true}){
            t::execution_options opts;opts.graph=graph;
            for(unsigned trial=0;trial<4;++trial){
                auto stats=exec.execute(mem,scheduled,bindings,t::cuda_route::compiled,true,opts);
                if(stats.payload_h2d||stats.payload_d2h||(graph&&trial&&stats.graph_hits!=1))
                    throw std::runtime_error("fixture residency or replay failure");
                for(size_t j=5;j<items.size();++j){
                    auto& i=items[j];auto& ref=oracle[j-5];std::vector<float> actual(ref.size());
                    mem.download(i.a,actual.data(),host_size(i.bytes));
                    double max_abs=0,sse=0,denom=0;size_t bad=0;
                    for(size_t k=0;k<ref.size();++k){
                        double diff=double(actual[k])-ref[k];max_abs=std::max(max_abs,std::abs(diff));
                        sse+=diff*diff;denom+=double(ref[k])*ref[k];
                        if(!std::isfinite(actual[k])||std::abs(diff)>0.003*(1+std::abs(ref[k])))++bad;
                    }
                    std::cout<<"stage="<<names[j-5]<<" graph="<<graph<<" trial="<<trial<<" values="<<ref.size()
                        <<" max_abs="<<max_abs<<" relative_l2="<<std::sqrt(sse/std::max(denom,1e-30))<<" mismatches="<<bad<<std::endl;
                    if(bad)throw std::runtime_error("GGUF FFN reference mismatch");
                }
                std::cout<<"gguf_ffn graph="<<graph<<" trial="<<trial<<" kernel_ms="<<stats.kernel_ms<<" wall_ms="<<stats.wall_ms
                    <<" launches="<<stats.launches<<" graph_hits="<<stats.graph_hits
                    <<" payload_h2d=0 payload_d2h=0 validated=yes"<<std::endl;
            }
        }
        for(auto& i:items)mem.release(i.a);return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
