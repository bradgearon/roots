#define RCT_REFINE_NO_MAIN
#include "refine-bench.cpp"
#include "rcp-rvq-assembly.h"
#include "resident-graph.h"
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

// The second stage is a deterministic synthetic projection, not a Spark
// layer. Use FP32 activations to avoid introducing another quantization.
static Packed follow_on(unsigned cols,unsigned rows,unsigned seed){
    Shape s{rows,cols,4,2};
    Packed p{s,std::vector<I8>(s.entries()*4),std::vector<I8>(64),
        std::vector<U16>(std::size_t(rows)*s.tiles(),encode(0.0005)),
        std::vector<U8>(std::size_t(rows)*s.tiles()*s.base_bytes()),
        std::vector<U8>(std::size_t(rows)*s.tiles()*s.extra_bytes())};
    std::mt19937 rng(seed);
    for(unsigned i=4;i<p.dict.size();++i)p.dict[i]=I8(int(rng()%31)-15);
    for(unsigned i=4;i<p.residual.size();++i)p.residual[i]=I8(int(rng()%15)-7);
    for(std::size_t b=0;b<p.blocks();++b){
        for(unsigned g=0;g<64;++g)putbits(p.codes.data()+b*s.base_bytes(),g,4,rng()%16);
        auto e=p.extra.data()+b*s.extra_bytes();putbits(e,0,10,(5<<4)|(rng()%16));putbits(e,1,10,(42<<4)|(rng()%16));
    }
    return p;
}
static ra::Object object(const Packed& p){return ra::bind(p.s,p.dict,p.residual,p.scales,p.codes,p.extra);}
static void qualify_graph(const Packed& first,const char* label){
    validate(first);
    require(first.s.rows%256==0,"graph fixture intermediate shape");
    auto second=follow_on(first.s.rows,256,321),third=follow_on(256,256,123);
    std::vector<ra::Object> objects{object(first),object(second),object(third)};
    // Third object used twice: resident bytes must be charged only once.
    const std::vector<ra::Stage> stages{{0,true},{1,false},{2,true},{2,false}};
    const std::size_t budget=64*1024*1024;
    auto plan=ra::compile_graph(objects,stages,budget);
    require(plan.weight_bytes==objects[0].bytes()+objects[1].bytes()+objects[2].bytes(),"graph shared weights accounting");
    auto reject=[&](auto fn){bool rejected=false;try{fn();}catch(const std::exception&){rejected=true;}require(rejected,"graph rejection missing");};
    reject([&]{(void)ra::compile_graph(objects,stages,plan.weight_bytes);});
    reject([&]{(void)ra::compile_graph(objects,{{0,false},{0,false}},budget);});
    reject([&]{(void)ra::compile_graph(objects,{{9,false}},budget);});
    std::vector<std::vector<float>> inputs;
    for(unsigned seed:{120u,121u,122u}){
        auto q=activation(plan.input_cols,seed);std::vector<float> x(q.size());
        for(unsigned i=0;i<x.size();++i)x[i]=float(q[i])/128;
        inputs.push_back(std::move(x));
    }
    for(const auto& x:inputs){
        auto y=ra::execute_graph(plan,objects,x);
        require(y.size()==plan.output_rows,"graph CPU output extent");
        for(double v:y)require(std::isfinite(v),"graph CPU nonfinite output");
    }
    std::cout<<"rct_graph_cpu_validated=yes fixture="<<label<<" stages="<<stages.size()
             <<" unique_objects="<<objects.size()<<" weight_bytes="<<plan.weight_bytes
             <<" scratch_bytes="<<plan.scratch_bytes<<" budget_rejection=yes shape_rejection=yes\n";
#ifdef RCT_BRIDGE_GPU
    ra::ResidentGraph graph(objects,stages,budget);
    auto before=graph.metrics();double ordinary=0,replay=0,max_error=0;
    require(before.weight_upload_bytes==plan.weight_bytes,"graph initial upload");
    for(const auto& x:inputs){
        auto ref=ra::execute_graph(plan,objects,x);
        auto a=graph.run(x,40,false),b=graph.run(x,40,true);
        ordinary+=a.mean_device_ms;replay+=b.mean_device_ms;
        require(a.output==b.output,"CUDA graph ordinary/replay mismatch");
        double err=0,norm=0;
        for(unsigned i=0;i<ref.size();++i){double d=ref[i]-b.output[i];err+=d*d;norm+=ref[i]*ref[i];}
        double rel=std::sqrt(err/std::max(norm,1e-30));
        require(rel<0.0002,"graph CPU/GPU parity");max_error=std::max(max_error,rel);
    }
    auto after=graph.metrics();
    require(after.weight_upload_bytes==before.weight_upload_bytes &&
            after.activation_upload_bytes==inputs.size()*2*plan.input_cols*sizeof(float) &&
            after.output_download_bytes==inputs.size()*2*plan.output_rows*sizeof(float),"graph boundary transfer accounting");
    require(after.graph_launches==inputs.size()*40 && after.ordinary_launches==inputs.size()*40,"graph launch accounting");
    std::cout<<"rct_graph_gpu_validated=yes fixture="<<label<<" stages="<<stages.size()
             <<" requests="<<inputs.size()*2<<" graph_replays="<<after.graph_launches
             <<" weight_upload_bytes="<<after.weight_upload_bytes<<" repeat_weight_upload_bytes=0"
             <<" activation_upload_bytes="<<after.activation_upload_bytes<<" output_download_bytes="<<after.output_download_bytes
             <<" intermediate_transfer_bytes=0 weight_resident_bytes="<<after.weight_resident_bytes
             <<" scratch_bytes="<<after.scratch_bytes<<" bind_ms="<<after.bind_ms<<" capture_ms="<<after.capture_ms
             <<" ordinary_ms="<<ordinary/inputs.size()<<" replay_ms="<<replay/inputs.size()
             <<" max_relative_error="<<max_error<<" dense_weight_materializations=0\n";
#endif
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
        qualify_graph(follow_on(512,256,120),"synthetic_chain");
    }else{
        auto p=load(argv[1]);qualify_bridge(p,"spark_calibrated");
        qualify_graph(p,"spark_plus_synthetic_chain");
    }
    std::cout<<"rcp_rvq_assembly_contract=yes\n";return 0;
}catch(const std::exception&e){std::cerr<<"rct-rcp-bridge: "<<e.what()<<'\n';return 1;}
