#include <roots/gguf.hpp>
#include <roots/projection.hpp>
#include <roots/rax.hpp>
#include <iostream>
namespace rt=roots::runtime;namespace mem=roots::memory;namespace m=rt::mixed;
static void check(bool ok){if(!ok)throw std::runtime_error("GGUF assembly parity");}
int main(int argc,char** argv)try{
    check(argc==2);
    std::filesystem::path path=argv[1];
    // Tiny GGUF v3 fixture. Architecture tag exercises metadata only;
    // this is not a real PLaMo model or a generation qualification.
    std::vector<uint8_t> b;
    auto u=[&](uint64_t v,unsigned n){for(unsigned i=0;i<n;++i)b.push_back(uint8_t(v>>(8*i)));};
    auto str=[&](std::string_view s){u(s.size(),8);b.insert(b.end(),s.begin(),s.end());};
    b.insert(b.end(),{'G','G','U','F'});u(3,4);u(1,8);u(1,8);
    str("general.architecture");u(8,4);str("plamo3");
    str("test.weight");u(2,4);u(32,8);u(2,8);u(2,4);u(0,8);
    b.resize((b.size()+31)/32*32);
    uint8_t q[36]{};q[1]=q[19]=0x3c;
    std::fill(q+2,q+18,uint8_t(0x99));std::fill(q+20,q+36,uint8_t(0x77));
    b.insert(b.end(),q,q+36);b.resize((b.size()+31)/32*32);
    {std::ofstream f(path,std::ios::binary);f.write(reinterpret_cast<const char*>(b.data()),std::streamsize(b.size()));check(bool(f));}
    {
        rt::GgufDirectory gguf(path);auto t=gguf.matrix("test.weight");
        check(gguf.architecture()=="plamo3"&&t.type==rt::isa::dtype::q4_0&&t.cols==32&&t.rows==2&&t.bytes==36);
        mem::fabric owner;rt::dma::map_ram(owner,"ram",1u<<20);rt::Runtime runtime;rt::MixedRaxCpuProvider cpu;
        auto x=owner.allocate("ram",128),w=owner.allocate("ram",t.bytes),y=owner.allocate("ram",8);
        gguf.load(owner,w,t.name);
        float a[32];for(auto& v:a)v=1;owner.upload(x,a,128);
        rt::dma::run(runtime,owner,{rt::projection(t.rows,t.cols,t.type)},{
            rt::dma::bind(1,x,128,false),rt::dma::bind(2,w,t.bytes,false),rt::dma::bind(3,y,8,true)},cpu);
        float out[2];owner.download(y,out,8);check(out[0]==32&&out[1]==-32&&cpu.rax_calls()==1);
        owner.release(x);owner.release(w);owner.release(y);
    }
    std::filesystem::remove(path);
    std::cout<<"roots_gguf_assembly=yes q4_0_parity=yes rax_calls=1 llama=no generation_qualified=no\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
