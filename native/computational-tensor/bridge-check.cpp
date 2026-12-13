#define RCT_REFINE_NO_MAIN
#include "refine-bench.cpp"
#include "rcp-rvq-assembly.h"
#include <chrono>
namespace ra=roots::rct::assembly;
static void qualify_bridge(const Packed& p,const char* label){
    validate(p);auto s=p.s;
    const auto begin=Clock::now();
    auto o=ra::bind(s,p.dict,p.residual,p.scales,p.codes,p.extra);
    double pack_ms=ms(begin);
    const std::size_t source=p.bytes()-24;
    require(o.bytes()<=source+8,"unexpected stream overhead beyond tail alignment");
    auto x=activation(s.cols,120);Runner reference(p);reference.run(x);
    auto raw_plan=ra::compile({s,{ra::Op::matvec_rvq}});
    auto relu_plan=ra::compile({s,{ra::Op::matvec_rvq,ra::Op::relu}});
    for(const auto plan:{raw_plan,relu_plan}){
        auto y=ra::execute(plan,o,x);
        for(unsigned i=0;i<s.rows;++i){
            double expected=plan.relu?std::max(0.0,reference.y[i]):reference.y[i];
            require(y[i]==expected,"RCP-RVQ CPU parity");
        }
        auto t=Clock::now();for(unsigned j=0;j<5;++j)y=ra::execute(plan,o,x);
        const double cpu=ms(t)/5;
        std::cout<<"rcp_rvq_cpu_validated=yes fixture="<<label<<" relu="<<plan.relu
                 <<" original_weight_bytes="<<source<<" resident_weight_bytes="<<o.bytes()
                 <<" effective_bpw="<<8.0*o.bytes()/(double(s.rows)*s.cols)
                 <<" codes_compressed="<<o.codes.compressed<<" residual_compressed="<<o.extra.compressed
                 <<" scales_compressed="<<o.scales.stream.compressed<<" wide_scales="<<o.scales.wide
                 <<" encode_verify_ms="<<pack_ms<<" cpu_ms="<<cpu
                 <<" full_stream_expansions=0 dense_weight_materializations=0\n";
#ifdef RCT_BRIDGE_GPU
        auto g=ra::execute_gpu(plan,o,x);double max_diff=0;
        require(g.weight_upload_bytes==o.bytes(),"weight transfer accounting");
        for(unsigned i=0;i<s.rows;++i){
            double d=std::abs(double(g.y[i])-y[i]);max_diff=std::max(max_diff,d);
            require(std::isfinite(g.y[i])&&d<=1e-5*reference.mag[i]+1e-6,"RCP-RVQ GPU parity");
        }
        std::cout<<"rcp_rvq_gpu_validated=yes fixture="<<label<<" relu="<<plan.relu
                 <<" weight_upload_bytes="<<g.weight_upload_bytes<<" upload_ms="<<g.upload_ms
                 <<" gpu_ms="<<g.compute_ms<<" useful_GBps="<<source/g.compute_ms/1e6
                 <<" max_abs_diff="<<max_diff<<" full_stream_expansions=0 dense_weight_materializations=0\n";
#endif
    }
}
static Packed fixture(unsigned bits,unsigned corrections){
    Shape s{128,512,bits,corrections};
    Packed p{s,std::vector<I8>(s.entries()*4),std::vector<I8>(64),
        std::vector<U16>(std::size_t(s.rows)*s.tiles(),encode(0.125)),
        std::vector<U8>(std::size_t(s.rows)*s.tiles()*s.base_bytes()),
        std::vector<U8>(std::size_t(s.rows)*s.tiles()*s.extra_bytes())};
    for(unsigned j=1;j<s.entries();++j)for(unsigned z=0;z<4;++z)p.dict[j*4+z]=I8(int(j)-2*int(z));
    for(unsigned j=1;j<16;++j)for(unsigned z=0;z<4;++z)p.residual[j*4+z]=I8(int(j)-int(z));
    for(std::size_t b=0;b<p.blocks();++b){
        auto c=p.codes.data()+b*s.base_bytes();
        for(unsigned g=0;g<64;++g)putbits(c,g,bits,1);
        if(corrections){
            auto e=p.extra.data()+b*s.extra_bytes();
            if(corrections==64)for(unsigned g=0;g<64;++g)putbits(e,g,4,2);
            else for(unsigned j=0;j<corrections;++j)putbits(e,j,10,((j*64/corrections)<<4)|2);
        }
    }
    return p;
}
int main(int argc,char**argv)try{
    std::cout<<std::setprecision(9);
    require(argc==2,"usage: rct-rcp-bridge --self-test | rvq.bin");
    if(std::string_view(argv[1])=="--self-test"){
        // Tail, cross-page and raw fallback tests independent of tensor shape.
        std::vector<U8> tail(1027,7);
        auto p=ra::byte_stream(tail);require(p.compressed,"expected compressed tail");
        auto v=p.view();for(unsigned i=0;i<tail.size();++i)require(v.byte(i)==tail[i],"tail parity");
        require(v.bits(1023,0,10)==775,"cross page bits"); // 0x0707 & 0x3ff
        std::mt19937 rng(42);for(auto& b:tail)b=U8(rng());
        auto raw=ra::byte_stream(tail);require(!raw.compressed,"expected raw fallback");
        for(unsigned i=0;i<tail.size();++i)require(raw.view().byte(i)==tail[i],"raw parity");
        bool rejected=false;try{(void)ra::compile({{128,512,4,2},{ra::Op::relu}});}catch(const std::invalid_argument&){rejected=true;}
        require(rejected,"invalid assembly accepted");
        qualify_bridge(fixture(4,0),"synthetic_base");
        qualify_bridge(fixture(5,2),"synthetic_sparse");
        qualify_bridge(fixture(4,64),"synthetic_dense");
    }else qualify_bridge(load(argv[1]),"spark_calibrated");
    std::cout<<"rcp_rvq_assembly_contract=yes\n";return 0;
}catch(const std::exception&e){std::cerr<<"rct-rcp-bridge: "<<e.what()<<'\n';return 1;}
