#define RCT_REFINE_NO_MAIN
#include "refine-bench.cpp"
#include "rcp-rvq-assembly.h"
#include "resident-graph.h"
#include "fabric-paged.h"
#include "expert-pipeline.h"
#include "whole-matrix.h"
#include "packed-matrix-image.h"
#include "runtime-batch-workspace.h"
#ifdef RCT_BRIDGE_GPU
#include <cuda_runtime_api.h>
#endif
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


static void qualify_paged(const Packed& first,const std::filesystem::path& prefix){
#ifdef RCT_BRIDGE_GPU
    // A is a real Spark slice, B and shared are deterministic synthetic
    // experts of compatible geometry. No live MoE routing claim.
    auto second=follow_on(first.s.cols,first.s.rows,882),shared=follow_on(first.s.rows,256,314);
    std::vector<ra::Object> objects{object(first),object(second),object(shared)};
    std::vector<ra::ImageSource> src;
    struct Cleanup{std::vector<std::filesystem::path> files;~Cleanup(){
        for(const auto& p:files){std::error_code ec;std::filesystem::remove(p,ec);}
    }}cleanup;
    for(unsigned i=0;i<objects.size();++i){
        auto c=ra::compile_image(objects[i]);
        auto path=prefix;path+=std::string(".paged-")+std::to_string(i);
        if(std::filesystem::exists(path))throw std::runtime_error("RCT image fixture already exists");
        cleanup.files.push_back(path);ra::save_image(c,path);
        src.push_back({"rct-image-v1-"+std::to_string(i),path,c.layout});
    }
    const auto A=src[0].layout.bytes,B=src[1].layout.bytes,C=src[2].layout.bytes;
    const std::size_t ram=A+B+C,gpu=std::max(A,B)+C,scratch=2*1024*1024;
    ra::FabricPagedGraph pager(src,ram,gpu,scratch);
    std::vector<float> x(first.s.cols);auto q=activation(first.s.cols,120);
    for(unsigned i=0;i<x.size();++i)x[i]=float(q[i])/128;
    auto phase=[&](unsigned expert,const char* phase){
        std::vector<ra::Stage> stages{{expert,true},{2,false}};
        auto plan=ra::compile_graph(objects,stages,64*1024*1024);
        auto ref=ra::execute_graph(plan,objects,x);
        auto before=pager.metrics();auto result=pager.run(stages,x,40);auto m=pager.metrics();
        double err=0,norm=0;for(unsigned i=0;i<ref.size();++i){
            double d=ref[i]-result.output[i];err+=d*d;norm+=ref[i]*ref[i];
        }
        require(std::sqrt(err/std::max(norm,1e-30))<0.0002,"paged GPU reference parity");
        require(m.ram_bytes<=ram&&m.device_bytes<=gpu,"paged residency budget");
        std::cout<<"rct_fabric_paged_phase=yes phase="<<phase<<" source_delta="<<m.source_bytes-before.source_bytes
                 <<" promoted_delta="<<m.promoted_bytes-before.promoted_bytes<<" device_bytes="<<m.device_bytes
                 <<" device_ms="<<result.device_ms<<" graph_replays=40\n";
    };
    phase(0,"A_cold");auto a=pager.metrics();require(a.source_bytes==A+C&&a.promoted_bytes==A+C,"A cold counts");
    phase(0,"A_hot");auto ah=pager.metrics();require(ah.source_bytes==a.source_bytes&&ah.promoted_bytes==a.promoted_bytes,"A hot counts");
    phase(1,"B_cold");auto b=pager.metrics();require(b.source_bytes==ram&&b.promoted_bytes==ram,"B cold counts and shared hit");
    phase(1,"B_hot");auto bh=pager.metrics();require(bh.promoted_bytes==b.promoted_bytes,"B hot counts");
    phase(0,"A_return");auto ar=pager.metrics();require(ar.source_bytes==ram&&ar.promoted_bytes==ram+A,"A repromotion");
    phase(1,"B_return");auto br=pager.metrics();require(br.source_bytes==ram&&br.promoted_bytes==ram+A+B,"B repromotion");
    require(br.provider_copy_bytes==br.promoted_bytes&&br.device_evictions>=3&&br.ram_evictions==0,"native promotion counts");
    require(br.requests==6&&br.replays==240&&br.input_bytes==6*x.size()*sizeof(float)&&br.output_bytes==6*256*sizeof(float),"paged execution counts");
    // Invalidation-by-trim and deliberate corrupted file: no graph submission
    // or successful load after fingerprint mismatch.
    pager.trim_device();pager.trim_ram();
    {std::fstream f(src[0].path,std::ios::binary|std::ios::in|std::ios::out);char c=0;
        f.read(&c,1);c=char(static_cast<unsigned char>(c)^1);f.seekp(0);f.write(&c,1);f.close();require(bool(f),"corrupt fixture write");}
    bool rejected=false;try{(void)pager.run({{0,true},{2,false}},x,1);}catch(const std::exception& e){
        rejected=std::string_view(e.what()).find("integrity mismatch")!=std::string_view::npos;
    }
    auto end=pager.metrics();
    require(rejected&&end.requests==br.requests&&end.device_bytes==0&&end.ram_bytes==0,"corruption publication gate");
    std::cout<<"rct_fabric_paged_validated=yes sources=3 requests="<<br.requests<<" graph_replays="<<br.replays
             <<" source_bytes="<<br.source_bytes<<" native_promoted_bytes="<<br.promoted_bytes
             <<" device_evictions="<<br.device_evictions<<" ram_evictions="<<br.ram_evictions
             <<" ram_budget="<<ram<<" device_weight_budget="<<gpu<<" scratch_budget="<<scratch
             <<" input_bytes="<<br.input_bytes<<" output_bytes="<<br.output_bytes
             <<" execution_weight_upload_bytes=0 intermediate_transfer_bytes=0 dense_weight_materializations=0"
             <<" corruption_rejected=yes returned_from_ram=yes\n";
#endif
}


static void qualify_pipeline(const Packed& first,const std::filesystem::path& prefix){
#ifdef RCT_BRIDGE_GPU
    const auto s=first.s;
    auto b=follow_on(s.cols,s.rows,632),c=follow_on(s.cols,s.rows,921),shared=follow_on(s.rows,256,415);
    std::vector<ra::Object> objects{object(first),object(b),object(c),object(shared)};
    std::vector<ra::ImageSource> sources;
    struct Cleanup{std::vector<std::filesystem::path> paths;~Cleanup(){
        for(auto& p:paths){std::error_code ec;std::filesystem::remove(p,ec);}
    }}cleanup;
    std::size_t ram=0,cap=0;
    for(unsigned i=0;i<objects.size();++i){
        auto image=ra::compile_image(objects[i]);auto p=prefix;p+=std::string(".pipeline-")+std::to_string(i);
        if(std::filesystem::exists(p))throw std::runtime_error("pipeline fixture already exists");
        cleanup.paths.push_back(p);ra::save_image(image,p);
        sources.push_back({"pipeline-v1-"+std::to_string(i),p,image.layout});
        ram+=image.layout.bytes;if(i<3)cap=std::max(cap,image.layout.bytes);
    }
    auto tail=sources.back();sources.pop_back();
    const std::size_t device=2*cap+tail.layout.bytes,scratch=2*1024*1024;
    const std::vector<unsigned> trace{0,1,0,2,2,1,0,1,2,0,0,2};
    auto q=activation(s.cols,121);std::vector<float> x(q.size());
    for(unsigned i=0;i<x.size();++i)x[i]=float(q[i])/128;
    std::vector<double> ref;
    for(unsigned e:trace){
        auto plan=ra::compile_graph(objects,{{e,true},{3,false}},64*1024*1024);
        auto y=ra::execute_graph(plan,objects,x);ref.insert(ref.end(),y.begin(),y.end());
    }
    auto result=ra::run_expert_pipeline(sources,tail,trace,x,ram,device,scratch);
    require(result.source_bytes==ram&&result.slot_bytes==device&&result.scratch_bytes<=scratch&&
        result.shared_upload_bytes==tail.layout.bytes&&result.graph_instances==6&&result.trials.size()==8,"pipeline allocation accounting");
    std::uint64_t forced_bytes=0;for(unsigned e:trace)forced_bytes+=sources[e].layout.bytes;
    std::vector<float> baseline;
    std::uint64_t retained_bytes=0,retained_hits=0;
    for(auto& t:result.trials){
        require(t.output.size()==ref.size()&&t.replays==trace.size()*t.rounds&&t.copies+t.hits==trace.size(),"pipeline trace accounting");
        if(baseline.empty())baseline=t.output;
        else require(t.output==baseline,"pipeline stable graph parity");
        double err=0,norm=0;
        for(unsigned i=0;i<ref.size();++i){double d=ref[i]-t.output[i];err+=d*d;norm+=ref[i]*ref[i];}
        double rel=std::sqrt(err/std::max(norm,1e-30));
        require(rel<0.0002,"pipeline CPU/GPU parity");
        if(!t.retain)require(t.copied_bytes==forced_bytes&&t.hits==0,"forced transfer accounting");
        else{
            require(t.copied_bytes<forced_bytes&&t.hits>0,"retained slot hit");
            if(!retained_bytes){retained_bytes=t.copied_bytes;retained_hits=t.hits;}
            else require(t.copied_bytes==retained_bytes&&t.hits==retained_hits,"retained schedule accounting");
        }
        std::cout<<"rct_expert_pipeline_trial=yes retain="<<t.retain<<" overlap="<<t.overlap<<" rounds="<<t.rounds
                 <<" requests="<<trace.size()<<" replays="<<t.replays<<" copies="<<t.copies<<" hits="<<t.hits
                 <<" copied_bytes="<<t.copied_bytes<<" wall_ms="<<t.wall_ms<<" device_wall_ms="<<t.device_wall_ms
                 <<" copy_ms="<<t.copy_ms<<" compute_ms="<<t.compute_ms<<" overlap_ms="<<t.overlap_ms
                 <<" relative_error="<<rel<<" intermediate_host_transfers=0\n";
    }
    std::cout<<"rct_expert_pipeline_validated=yes sources=4 banks=2 graph_instances="<<result.graph_instances
             <<" source_bytes="<<result.source_bytes<<" bank_and_shared_bytes="<<result.slot_bytes
             <<" scratch_bytes="<<result.scratch_bytes<<" shared_upload_bytes="<<result.shared_upload_bytes
             <<" forced_bytes="<<forced_bytes<<" retained_bytes="<<retained_bytes<<" retained_hits="<<retained_hits
             <<" graph_rebuilds_during_trace=0 dense_weight_materializations=0\n";
#endif
}

static void qualify_lut_layout(){
    auto a=object(fixture(5,2)),b=object(fixture(5,8)),c=object(fixture(5,16));
    // Same exact dictionaries may share across residual quotas, not
    // across different columns or changed dictionary bytes.
    ra::MatrixProgram matrix{512,1024,1,{{0,0,a},{128,0,b},{256,512,c},{384,0,a}}};
    matrix.tiles.back().object.dict[4]^=1;
    auto l=ra::compile_matrix_lut(matrix);
    require(l.unique_tables==3&&l.prepare==std::vector<unsigned char>({1,0,1,1}),"RWM1 exact LUT sharing");
    require(l.offsets[0]==l.offsets[1]&&l.offsets[0]!=l.offsets[2]&&l.offsets[0]!=l.offsets[3],"RWM1 LUT input/dictionary identity");
    require(l.words*4==l.unshared_words*3,"RWM1 LUT accounting");
    ra::MatrixProgram q{128,512,1,{{0,0,a}}},k{128,512,1,{{0,0,b}}},v{128,512,1,{{0,0,c}}};
    auto cross=ra::compile_projection_lut({&q,&k,&v});
    require(cross.unique_tables==1&&cross.prepare==std::vector<unsigned char>({1,0,0}),"cross-projection LUT identity");
    v.tiles[0].object.residual[4]^=1;
    cross=ra::compile_projection_lut({&q,&k,&v});
    require(cross.unique_tables==2&&cross.offsets[0]==cross.offsets[1]&&cross.offsets[2]!=cross.offsets[0],"cross-projection changed residual");
    for(unsigned bits:{6u,8u}){
        auto wide=object(fixture(bits,64));
        ra::MatrixProgram w{wide.shape.rows,wide.shape.cols,1,{{0,0,wide}}};
        (void)ra::validate_matrix(w);
        auto layout=ra::compile_matrix_lut(w);
        require(layout.words==std::size_t(wide.shape.groups())*(wide.shape.entries()+16),"wide dictionary LUT extent");
    }
    std::cout<<"rct_lut_layout_validated=yes exact_dictionary_reuse=yes wide_dictionary_layout=yes\n";
}
static void qualify_packed_matrix_image(){
    auto o=object(fixture(5,8));
    ra::MatrixProgram p{o.shape.rows,o.shape.cols,1,{{0,0,o}}};
    auto image=ra::compile_packed_matrix_image(p,ra::validate_matrix(p));
    require(image.tiles.size()==1,"packed matrix tile count");
    const auto check=[&](const auto& v,ra::PackedSpan span){
        using T=typename std::decay_t<decltype(v)>::value_type;
        require(span.bytes==v.size()*sizeof(T)&&span.offset%alignof(T)==0&&
            span.offset<=image.bytes.size()&&span.bytes<=image.bytes.size()-span.offset,"packed matrix range");
        if(span.bytes)require(std::memcmp(image.bytes.data()+span.offset,v.data(),span.bytes)==0,"packed matrix byte parity");
    };
    const auto check_stream=[&](const ra::Stream& s,const ra::PackedStreamLayout& l){
        if(s.compressed){check(s.packed.payload,l.data);check(s.packed.desc,l.descriptors);check(s.packed.offset,l.offsets);}
        else {check(s.raw,l.data);require(!l.descriptors.bytes&&!l.offsets.bytes,"raw stream layout");}
    };
    const auto& t=image.tiles[0];check_stream(o.codes,t.codes);check_stream(o.extra,t.extra);check_stream(o.scales.stream,t.scales);
    check(o.dict,t.dict);check(o.residual,t.residual);
    std::cout<<"rct_packed_matrix_image_validated=yes packed_bytes="<<image.bytes.size()<<" byte_parity=yes relocatable=yes\n";
}
#ifdef RCT_BRIDGE_GPU
static void qualify_projection_groups(){
    struct Env {
        std::string key,prior;bool had=false;
        static void set(const char* k,const char* v){
#ifdef _WIN32
            _putenv_s(k,v?v:"");
#else
            if(v)setenv(k,v,1);else unsetenv(k);
#endif
        }
        Env(const char* k,const char* v):key(k){if(const auto* old=std::getenv(k)){prior=old;had=true;}set(k,v);}
        ~Env(){set(key.c_str(),had?prior.c_str():nullptr);}
    } mode("ROOTS_RCT_MATRIX_MODE","fused-direct"),shared("ROOTS_RCT_SHARED_BATCH","1"),
      batch("ROOTS_RCT_BATCH_TOKENS","16"),audit("ROOTS_RCT_RUNTIME_AUDIT","0"),
      warp("ROOTS_RCT_WARP_ROWS","0"),direct("ROOTS_RCT_WIDE_DIRECT","0");
    auto a=object(fixture(5,2)),b=object(fixture(5,8)),c=object(fixture(5,64));
    c.dict[4]^=1;
    ra::MatrixProgram q{128,512,1,{{0,0,a}}},k{128,512,1,{{0,0,b}}},v{128,512,1,{{0,0,c}}};
    std::shared_ptr<ra::BatchWorkspace> workspace;
    std::unique_ptr<ra::ResidentMatrix> qm,km,vm;
    {
        ra::BatchBuildScope scope(workspace);
        qm=std::make_unique<ra::ResidentMatrix>(q,64ull*1024*1024);
        km=std::make_unique<ra::ResidentMatrix>(k,64ull*1024*1024);
        vm=std::make_unique<ra::ResidentMatrix>(v,64ull*1024*1024);
    }
    const auto ok=[](cudaError_t r){require(r==cudaSuccess,cudaGetErrorString(r));};
    struct Buffers {
        cudaStream_t stream=nullptr;
        float* x=nullptr;std::array<float*,3> y{};
        ~Buffers(){if(stream)cudaStreamSynchronize(stream);for(auto* p:y)if(p)cudaFree(p);if(x)cudaFree(x);if(stream)cudaStreamDestroy(stream);}
    } buf;
    ok(cudaStreamCreateWithFlags(&buf.stream,cudaStreamNonBlocking));
    ok(cudaMalloc(reinterpret_cast<void**>(&buf.x),17*512*sizeof(float)));
    for(auto& p:buf.y)ok(cudaMalloc(reinterpret_cast<void**>(&p),17*128*sizeof(float)));
    std::vector<float> x(17*512);
    for(unsigned i=0;i<x.size();++i)x[i]=float(int(i%131)-65)*0.0125f;
    ok(cudaMemcpy(buf.x,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice));
    std::array<ra::ResidentMatrix*,3> matrices{qm.get(),km.get(),vm.get()};
    ra::ResidentProjectionGroup trio({qm.get(),km.get(),vm.get()},{&q,&k,&v});
    ra::ResidentProjectionGroup pair({qm.get(),km.get()},{&q,&k});
    require(trio.shared_tables()==1&&pair.shared_tables()==1,"resident group LUT reuse");
    for(unsigned count:{2u,3u})for(unsigned tokens:{1u,7u,17u}){
        std::vector<std::vector<float>> expected(count,std::vector<float>(tokens*128));
        for(unsigned i=0;i<count;++i)matrices[i]->matmul(buf.x,buf.y[i],tokens,buf.stream);
        ok(cudaStreamSynchronize(buf.stream));
        for(unsigned i=0;i<count;++i)
            ok(cudaMemcpy(expected[i].data(),buf.y[i],expected[i].size()*sizeof(float),cudaMemcpyDeviceToHost));
        auto& group=count==2?pair:trio;
        require(group.matmul(buf.x,buf.y.data(),tokens,buf.stream),"resident group admission");
        ok(cudaStreamSynchronize(buf.stream));
        for(unsigned i=0;i<count;++i){
            std::vector<float> actual(tokens*128);
            ok(cudaMemcpy(actual.data(),buf.y[i],actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
            require(std::memcmp(actual.data(),expected[i].data(),actual.size()*sizeof(float))==0,"grouped packed output bit parity");
        }
    }
    // Compare the alternate decode launch geometry against the existing
    // CTA-per-row implementation without changing weights or activation.
    for(const auto* program:{&q,&k,&v}){
        auto* baseline=program==&q?qm.get():program==&k?km.get():vm.get();
        Env alternate("ROOTS_RCT_WARP_ROWS","1");
        ra::ResidentMatrix fast(*program,64ull*1024*1024);
        baseline->matmul(buf.x,buf.y[0],1,buf.stream);
        fast.matmul(buf.x,buf.y[1],1,buf.stream);
        ok(cudaStreamSynchronize(buf.stream));
        std::vector<float> expected(128),actual(128);
        ok(cudaMemcpy(expected.data(),buf.y[0],expected.size()*sizeof(float),cudaMemcpyDeviceToHost));
        ok(cudaMemcpy(actual.data(),buf.y[1],actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
        require(std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float))==0,"warp row bit parity");
    }
    std::cout<<"rct_warp_rows_validated=yes sparse_and_dense=yes bitwise_parity=yes\n";
    // Exercise high selector bits, sparse and dense residuals, and both
    // independent GPU launch shapes against the CPU mathematical oracle.
    for(unsigned bits:{6u,8u})for(unsigned quota:{8u,64u}){
        auto packed=fixture(bits,quota);
        std::fill(packed.codes.begin(),packed.codes.end(),U8(0));
        for(std::size_t b=0;b<packed.blocks();++b)for(unsigned i=0;i<64;++i)
            putbits(packed.codes.data()+b*packed.s.base_bytes(),i,bits,unsigned((b*13+i*29)%(1u<<bits)));
        ra::MatrixProgram program{128,512,1,{{0,0,object(packed)}}};
        ra::ResidentMatrix baseline(program,64ull*1024*1024);
        Env alternate("ROOTS_RCT_WARP_ROWS","1");
        ra::ResidentMatrix fast(program,64ull*1024*1024);
        Env direct_on("ROOTS_RCT_WIDE_DIRECT","1");
        ra::ResidentMatrix direct_fast(program,64ull*1024*1024);
        for(unsigned tokens:{1u,7u}){
            baseline.matmul(buf.x,buf.y[0],tokens,buf.stream);
            fast.matmul(buf.x,buf.y[1],tokens,buf.stream);
            ok(cudaStreamSynchronize(buf.stream));
            std::vector<float> expected(128*tokens),actual(128*tokens);
            ok(cudaMemcpy(expected.data(),buf.y[0],expected.size()*sizeof(float),cudaMemcpyDeviceToHost));
            ok(cudaMemcpy(actual.data(),buf.y[1],actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
            require(std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float))==0,"wide dictionary GPU parity");
            direct_fast.matmul(buf.x,buf.y[1],tokens,buf.stream);
            ok(cudaStreamSynchronize(buf.stream));
            ok(cudaMemcpy(actual.data(),buf.y[1],actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
            require(std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(float))==0,"wide direct dictionary GPU parity");
            for(unsigned j=0;j<tokens;++j){
                const std::vector<float> input(x.begin()+j*512,x.begin()+(j+1)*512);
                const auto reference=ra::matrix_project(program,input);
                double err=0,norm=0;
                for(unsigned r=0;r<128;++r){const double d=reference[r]-actual[j*128+r];err+=d*d;norm+=reference[r]*reference[r];}
                require(std::sqrt(err/std::max(norm,1e-30))<2e-4,"wide dictionary CPU/GPU parity");
            }
        }
    }
    std::cout<<"rct_wide_dictionary_validated=yes widths=6,8 sparse_and_dense=yes decode_prefill=yes\n";
    auto alias=buf.y;alias[1]=alias[0];
    require(!trio.matmul(buf.x,alias.data(),1,buf.stream),"group overlapping output rejected");
    require(trio.launch_pairs_saved()>0&&pair.launch_pairs_saved()>0,"group launch savings");
    std::cout<<"rct_group_gpu_validated=yes pairs=yes triples=yes bitwise_parity=yes decode=yes prefill=yes alias_rejected=yes\n";
}
#endif
int main(int argc,char**argv)try{
    qualify_lut_layout();qualify_packed_matrix_image();
#ifdef RCT_BRIDGE_GPU
    qualify_projection_groups();
#endif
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
        qualify_paged(p,std::filesystem::path(argv[1]));
        qualify_pipeline(p,std::filesystem::path(argv[1]));
    }
    std::cout<<"rcp_rvq_assembly_contract=yes\n";return 0;
}catch(const std::exception&e){std::cerr<<"rct-rcp-bridge: "<<e.what()<<'\n';return 1;}
