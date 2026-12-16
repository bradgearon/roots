#include <roots/dma.hpp>
#include <roots/projection.hpp>
#include <roots/rax.hpp>
#include <iostream>
#ifdef ROOTS_MOBILE_VULKAN
#include <roots/rax-vulkan.hpp>
#endif
namespace rt=roots::runtime;namespace mem=roots::memory;namespace m=rt::mixed;
static void check(bool ok){if(!ok)throw std::runtime_error("native DMA/assembly parity");}
static void run(mem::fabric& owner,const std::string& endpoint,m::TensorProvider& provider,bool native_copy){
    auto x=owner.allocate(endpoint,128),w=owner.allocate(endpoint,36),y=owner.allocate(endpoint,8);
    auto x2=owner.allocate(endpoint,128);
    float input[32];for(auto& v:input)v=1;
    uint8_t q[36]{};q[1]=q[19]=0x3c;
    std::fill(q+2,q+18,uint8_t(0x99));std::fill(q+20,q+36,uint8_t(0x77));
    rt::dma::read_range(owner,x,128,[&](uint64_t at,void* dst,uint64_t n){
        std::memcpy(dst,reinterpret_cast<const uint8_t*>(input)+at,size_t(n));});
    owner.upload(w,q,sizeof(q));
    auto moved=rt::dma::move(owner,x,x2,128);check(moved.moved==128);
    if(native_copy)check(moved.provider_copy);
    auto op=rt::projection(2,32,rt::isa::dtype::q4_0);
    rt::Runtime runtime;
    std::vector<m::Binding> b{rt::dma::bind(1,x2,128,false),rt::dma::bind(2,w,36,false),rt::dma::bind(3,y,8,true)};
    auto stats=rt::dma::run(runtime,owner,{op},b,provider);
    float out[2];owner.download(y,out,8);
    check(stats.completed==1&&out[0]==32&&out[1]==-32);
    for(auto a:{x,x2,w,y})owner.release(a);
    // The same existing RCP and RCT instructions execute in ordinary RAM.
    auto packed=runtime.execute(rt::rcp::pack_u32{256},std::vector<rt::rcp::word>(256,19));
    check(runtime.execute(rt::rcp::unpack_u32{0,1},packed)==std::vector<rt::rcp::word>(256,19));
    auto a=rt::rct::pack(std::vector<rt::rct::I>{-2,3,1},1,4);
    auto c=rt::rct::pack(std::vector<rt::rct::I>{4,-1,2},-1,4);
    auto d=runtime.execute(rt::compressed_isa::dot_instruction{4},a.get(),c.get());
    check(d.coefficient==-9&&d.exponent==0);
    std::cout<<"roots_dma_assembly=yes endpoint="<<endpoint<<" native_copy="<<(moved.provider_copy?"yes":"no")
        <<" q4_0_parity=yes rcp_parity=yes rct_parity=yes\n";
}
#ifdef ROOTS_MOBILE_VULKAN
static int vulkan(){
    std::unique_ptr<rt::dma::VulkanDevice> device;
    try{device=std::make_unique<rt::dma::VulkanDevice>();}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 77;}
    mem::fabric owner;device->map(owner,"vk",1u<<20);
    rt::dma::MixedRaxVulkanProvider provider(*device,"vk",true);
    run(owner,"vk",provider,true);check(provider.gpu_calls()==1);
    // Packed-word paths plus partial final token tile and scalar fallback.
    for(auto type:{rt::isa::dtype::q4_0,rt::isa::dtype::q4_1,rt::isa::dtype::q4_k,
                   rt::isa::dtype::q5_k,rt::isa::dtype::q8_0,rt::isa::dtype::q6_k}){
        constexpr unsigned rows=193,cols=256;
        const unsigned tokens=(type==rt::isa::dtype::q4_0||type==rt::isa::dtype::q4_1)?13u:5u;
        auto bytes=rt::isa::storage_bytes(type,rows*cols);
        std::vector<uint8_t> raw(bytes);auto fmt=rt::isa::format_of(type);
        for(size_t j=0;j<bytes;++j)raw[j]=uint8_t((j*37+11)%251);
        for(size_t j=0;j<bytes;j+=fmt.bytes){
            if(type==rt::isa::dtype::q6_k){raw[j+208]=0;raw[j+209]=0x24;}
            else{raw[j]=0;raw[j+1]=0x24;
                if(type==rt::isa::dtype::q4_k||type==rt::isa::dtype::q5_k||type==rt::isa::dtype::q4_1){raw[j+2]=0;raw[j+3]=0x20;}}
        }
        std::vector<float> input(tokens*cols),expected(tokens*rows),actual(tokens*rows);
        for(unsigned j=0;j<input.size();++j)input[j]=float(int((j*13+7)%17)-8)/8;
        for(unsigned t=0;t<tokens;++t)for(unsigned r=0;r<rows;++r)for(unsigned k=0;k<cols;++k)
            expected[t*rows+r]=std::fma(input[t*cols+k],rt::isa::read_quantized(type,raw.data(),r*cols+k),expected[t*rows+r]);
        auto w=owner.allocate("vk",(bytes+3)/4*4),x=owner.allocate("vk",tokens*cols*4),y=owner.allocate("vk",tokens*rows*4);
        owner.upload(w,raw.data(),raw.size());owner.upload(x,input.data(),input.size()*4);
        rt::Runtime runtime;rt::dma::run(runtime,owner,{rt::projection(rows,cols,type,tokens)},{
            rt::dma::bind(1,x,tokens*cols*4,false),rt::dma::bind(2,w,bytes,false),rt::dma::bind(3,y,tokens*rows*4,true)},provider);
        owner.download(y,actual.data(),actual.size()*4);
        for(size_t r=0;r<actual.size();++r)check(std::isfinite(actual[r])&&std::abs(actual[r]-expected[r])<=0.001+0.001*std::abs(expected[r]));
        for(auto a:{w,x,y})owner.release(a);
    }
    check(provider.gpu_calls()==7);
    std::cout<<"roots_rax_vulkan=yes gpu_compute=yes dispatches="<<provider.gpu_calls()<<" q4_0_q4_1_q4k_q5k_q8_q6_batch_parity=yes gemm_candidate_tokens=13\n";
    return 0;
}
#endif
int main(int argc,char** argv)try{
    if(argc==2&&std::string(argv[1])=="vulkan"){
#ifdef ROOTS_MOBILE_VULKAN
        return vulkan();
#else
        return 77;
#endif
    }
    if(argc!=1)return 1;
    mem::fabric owner;rt::dma::map_ram(owner,"ram",1u<<20);rt::MixedRaxCpuProvider cpu;run(owner,"ram",cpu,false);check(cpu.rax_calls()==1);return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
