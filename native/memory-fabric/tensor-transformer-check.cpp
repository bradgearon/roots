#include "tensor-subgraph.h"
#include "tensor-batch.h"
#include "tensor-matrix-plan.h"
#include "tensor-ggml-lowering.h"
#include <iostream>
#include <iomanip>
#include <algorithm>
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
#include "tensor-cuda-executor.h"
#include "tensor-token-ops.h"
#include "tensor-position-ops.h"
#endif
namespace t=roots::memory::compute::tensor;
using t::op;
static void check(bool b,const char* message){if(!b)throw std::runtime_error(message);}
template<class F>static void rejects(F f){bool failed=false;try{f();}catch(const std::exception&){failed=true;}check(failed,"expected rejection");}
struct object {std::vector<unsigned char> data;bool writable;};
struct fixture {
    t::program p;
    std::vector<object> objects;
    uint16_t add(t::dtype type,uint64_t rows,uint64_t width,bool writable){
        uint64_t n=rows*width;
        uint64_t bytes=t::storage_bytes(type,n);
        uint16_t idx=static_cast<uint16_t>(objects.size());
        p.registers.push_back({{uint64_t(idx)+1,0,bytes},type,2,{rows,width,0,0}});
        objects.push_back({std::vector<unsigned char>(size_t(bytes),0),writable});return idx;
    }
    void f32(uint16_t id,uint64_t k,float x){t::write_f32(objects.at(id).data.data(),k,x);}
    void q4_block(uint16_t id,uint64_t block,uint16_t d,uint16_t dm,const std::array<unsigned,8>& sc,
                  const std::array<unsigned,8>& mn,unsigned seed){
        auto* b=objects.at(id).data.data()+block*144;
        std::memcpy(b,&d,2);std::memcpy(b+2,&dm,2);
        for(unsigned j=0;j<4;++j){
            b[4+j]=static_cast<unsigned char>((sc[j]&63)|((sc[j+4]>>4)<<6));
            b[8+j]=static_cast<unsigned char>((mn[j]&63)|((mn[j+4]>>4)<<6));
            b[12+j]=static_cast<unsigned char>((sc[j+4]&15)|((mn[j+4]&15)<<4));
        }
        for(unsigned j=0;j<128;++j){
            unsigned k=(j/32)*64+j%32;
            b[16+j]=static_cast<unsigned char>(((k+seed)%16)|(((k+32+seed+1)%16)<<4));
        }
    }
    // Encode known values independently, then compare with decoding and dot products.
    std::vector<float> packed_block(uint16_t id,uint64_t block,unsigned seed,uint16_t scale=0x3800){
        auto type=p.registers.at(id).type;auto f=t::format_of(type);
        auto* b=objects.at(id).data.data()+block*f.bytes;
        std::fill(b,b+f.bytes,0);
        auto half=[&](unsigned offset,uint16_t v){std::memcpy(b+offset,&v,2);};
        const float d=scale==0x1c00?0.00390625f:0.5f,dm=d*0.5f;
        uint16_t minscale=scale==0x1c00?0x1800:0x3400;
        std::vector<float> out(f.values);
        if(type==t::dtype::q2_k){
            half(80,scale);half(82,minscale);
            for(unsigned g=0;g<16;++g)b[g]=static_cast<unsigned char>((1+g%15)|(((g+seed)%16)<<4));
            for(unsigned i=0;i<256;++i){
                unsigned raw=(i+seed+i/32)%4,g=i/16;
                b[16+(i/128)*32+i%32]|=static_cast<unsigned char>(raw<<((i/32)%4*2));
                out[i]=d*float(1+g%15)*float(raw)-dm*float((g+seed)%16);
            }
        }else if(type==t::dtype::q3_k){
            half(108,scale);
            for(unsigned g=0;g<16;++g){
                unsigned sc=(g*7+seed)%64;
                b[96+g%8]|=static_cast<unsigned char>((sc&15)<<((g/8)*4));
                b[104+g%4]|=static_cast<unsigned char>((sc>>4)<<((g/4)*2));
            }
            for(unsigned i=0;i<256;++i){
                int raw=int((i+seed+i/32)%8)-4;
                unsigned lo=unsigned(raw<0?raw+4:raw);
                b[32+(i/128)*32+i%32]|=static_cast<unsigned char>(lo<<((i/32)%4*2));
                if(raw>=0)b[i%32]|=static_cast<unsigned char>(1u<<(i/32));
                out[i]=d*float(int(((i/16)*7+seed)%64)-32)*float(raw);
            }
        }else if(type==t::dtype::q4_k||type==t::dtype::q5_k){
            half(0,scale);half(2,minscale);
            unsigned sc[8],mn[8];
            for(unsigned g=0;g<8;++g){sc[g]=(g*7+seed)%63+1;mn[g]=(g*9+seed)%64;}
            for(unsigned j=0;j<4;++j){
                b[4+j]=static_cast<unsigned char>(sc[j]|((sc[j+4]>>4)<<6));
                b[8+j]=static_cast<unsigned char>(mn[j]|((mn[j+4]>>4)<<6));
                b[12+j]=static_cast<unsigned char>((sc[j+4]&15)|((mn[j+4]&15)<<4));
            }
            for(unsigned i=0;i<256;++i){
                unsigned g=i/32,raw=(i+seed+g*3)%(type==t::dtype::q4_k?16:32);
                unsigned off=(type==t::dtype::q4_k?16:48)+(i/64)*32+i%32;
                b[off]|=static_cast<unsigned char>((raw&15)<<((g%2)*4));
                if(type==t::dtype::q5_k&&raw>=16)b[16+i%32]|=static_cast<unsigned char>(1u<<g);
                out[i]=d*float(sc[g])*float(raw)-dm*float(mn[g]);
            }
        }else if(type==t::dtype::q6_k){
            half(208,scale);
            for(unsigned g=0;g<16;++g)b[192+g]=static_cast<unsigned char>(int((g+seed)%15)-7);
            for(unsigned i=0;i<256;++i){
                unsigned h=i/128,g=(i%128)/32,l=i%32,raw=(i+seed+g*11)%64;
                b[h*64+(g%2)*32+l]|=static_cast<unsigned char>((raw&15)<<((g/2)*4));
                b[128+h*32+l]|=static_cast<unsigned char>((raw>>4)<<(g*2));
                out[i]=d*float(int((i/16+seed)%15)-7)*float(int(raw)-32);
            }
        }else if(type==t::dtype::q8_0){
            half(0,scale);
            for(unsigned i=0;i<32;++i){int raw=int((i*11+seed)%256)-128;
                b[2+i]=static_cast<unsigned char>(raw);out[i]=d*float(raw);}
        }else if(type==t::dtype::q4_0||type==t::dtype::q4_1||type==t::dtype::q5_0||type==t::dtype::q5_1){
            bool five=type==t::dtype::q5_0||type==t::dtype::q5_1,affine=type==t::dtype::q4_1||type==t::dtype::q5_1;
            unsigned prefix=affine?4:2,qs=prefix+(five?4:0);
            half(0,scale);if(affine)half(2,minscale);
            for(unsigned i=0;i<32;++i){
                unsigned raw=(i*7+seed)%(five?32:16);
                b[qs+i%16]|=static_cast<unsigned char>((raw&15)<<((i/16)*4));
                if(five&&raw>=16)b[prefix+i/8]|=static_cast<unsigned char>(1u<<(i%8));
                out[i]=affine?d*float(raw)+dm:d*float(int(raw)-(five?16:8));
            }
        }else throw std::invalid_argument("packed test format");
        return out;
    }
    std::vector<t::host_binding> bindings(std::vector<object>& data)const{
        std::vector<t::host_binding> result;
        for(size_t k=0;k<data.size();++k)result.push_back({uint64_t(k)+1,data[k].data.data(),data[k].data.size(),data[k].writable});
        return result;
    }
    float value(const std::vector<object>& data,uint16_t id,uint64_t k)const{return t::read_f32(data[id].data.data(),k);}
};
static void near(float a,float b,const char* message,float tol=0.0005f){
    if(!std::isfinite(a)||!std::isfinite(b)||std::abs(a-b)>tol*(1+std::abs(b))){
        std::cerr<<message<<" actual="<<a<<" expected="<<b<<std::endl;throw std::runtime_error(message);
    }
}
static std::vector<object> run(fixture& f,const char* label,t::execution_options opts={}){
    auto graph=t::plan_subgraph(f.p);auto scheduled=t::schedule_subgraph(f.p);
    auto ref=f.objects,linear=f.objects;
    t::execute_reference(f.p,f.bindings(linear),false);
    t::execute_reference(scheduled,f.bindings(ref),true);
    for(size_t r=0;r<ref.size();++r)check(ref[r].data==linear[r].data,"scheduled CPU parity");
    if(std::string(label)=="multi_attention"||std::string(label)=="rms_epilogues"||std::string(label)=="masked_attention")scheduled=f.p; // retain contiguous triplets
    std::cout<<label<<" instructions="<<f.p.code.size()<<" passes="<<graph.nodes.size()<<" waves="<<graph.waves.size()
        <<" work="<<graph.work<<" cpu_validated=yes"<<std::endl;
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
    using namespace roots::memory;
    auto ctx=std::make_shared<native_cuda_context>();
    fabric mem;mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),64ull*1024*1024);
    std::vector<address> addresses;std::vector<t::cuda_binding> bindings;
    for(size_t r=0;r<f.objects.size();++r){
        const auto& o=f.objects[r];auto a=mem.allocate("gpu",o.data.size());addresses.push_back(a);
        mem.upload(a,o.data.data(),o.data.size());bindings.push_back({uint64_t(r)+1,a,o.data.size(),o.writable});
    }
    t::cuda_executor exec(ctx);
    const bool ff=std::string(label)=="feed_forward";
    const bool fused_ff=std::string(label)=="feed_forward_fused_graph";
    for(auto route:{t::cuda_route::interpreter,t::cuda_route::compiled})for(unsigned mode=0;mode<((ff||fused_ff||std::string(label)=="geglu")?3u:2u);++mode){
        const bool fuse=mode!=0,epilogue=mode==2;
        std::vector<double> warm_kernel,warm_wall;
        for(unsigned trial=0;trial<(ff?9u:1u);++trial){
        for(size_t r=0;r<f.objects.size();++r)if(f.objects[r].writable)
            mem.upload(addresses[r],f.objects[r].data.data(),f.objects[r].data.size());
        auto selected=opts;selected.fuse_projection_activation=epilogue;
        t::cuda_executor::prepared_graph prepared;
        auto stats=exec.execute(mem,scheduled,bindings,route,fuse,selected,nullptr,&prepared);
        if(opts.graph){
            check(stats.graph_misses+stats.graph_hits==1&&stats.graph_launches==1,"graph initial execution");
            for(size_t r=0;r<f.objects.size();++r)if(f.objects[r].writable)
                mem.upload(addresses[r],f.objects[r].data.data(),f.objects[r].data.size());
            if(prepared.ready()){
                check(exec.replay(mem,prepared,stats)&&stats.prepared_hits==1,"prepared graph replay");
            }else stats=exec.execute(mem,scheduled,bindings,route,fuse,selected);
            check(stats.graph_hits==1&&stats.graph_launches==1,"graph cached replay");
            if(std::string(label)=="batch_graph"&&route==t::cuda_route::compiled){
                check(prepared.ready(),"compiled batch must qualify for prepared replay");
                exec.clear_graphs();check(!exec.replay(mem,prepared,stats),"evicted prepared graph must miss");
                stats=exec.execute(mem,scheduled,bindings,route,fuse,selected);
            }
        }
        if(std::string(label)=="feed_forward"){
            check(stats.quantized_projections==3,"feed-forward projection count");
            check(stats.grouped_projections==(fuse?1u:0u),"grouped mixed-format projection");
            check(stats.fused_swiglu==(fuse?1u:0u),"fused SwiGLU");
            check(stats.fused_residual==(fuse?1u:0u),"fused projection residual");
            check(stats.fused_projection_activation==(epilogue?1u:0u),"grouped projection activation epilogue");
            check(stats.launches==(epilogue?3u:fuse?4u:7u),"feed-forward launch reduction");
        }
        if(std::string(label)=="geglu"&&epilogue)check(stats.fused_geglu==1&&stats.launches==1,"GEGLU projection epilogue");
        if(fused_ff&&fuse){
            check(stats.graph_fused_groups>=2&&stats.grouped_projections==1&&stats.fused_residual==1,"fused graph nodes");
            check(stats.launches==(epilogue?3u:4u),"fused graph launch reduction");
        }
        if(std::string(label)=="fused_graph_external_edge"&&fuse)
            check(stats.graph_fused_groups==1&&stats.fused_residual==1,"fused graph external dependency");
        if(std::string(label)=="short_attention"||std::string(label)=="multi_attention"){
            int cap=0;{native_cuda_context::scope scope(*ctx);CUdevice device;
                native_cuda_check(cuCtxGetDevice(&device),"attention test device");
                native_cuda_check(cuDeviceGetAttribute(&cap,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device),"attention test capability");}
            bool eligible=fuse&&cap>=7;
            const bool multi=std::string(label)=="multi_attention";unsigned heads=multi?8u:1u;
            check(stats.fused_attention_heads==(eligible?heads:0u)&&stats.launches==(eligible?1u:3u*heads),"short attention fusion");
            if(multi)check(stats.multi_attention_groups==(eligible?1u:0u),"multi-head dispatch");
        }
        if(std::string(label)=="rms_epilogues"){
            check(stats.fused_norm_residual==(fuse?1u:0u)&&stats.fused_norm_rope==(fuse?1u:0u),"RMS epilogue fusion");
        }
        if(std::string(label)=="fast_gemv"){
            native_cuda_context::scope scope(*ctx);CUdevice device;int cap=0;
            native_cuda_check(cuCtxGetDevice(&device),"GEMV device");
            native_cuda_check(cuDeviceGetAttribute(&cap,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device),"GEMV capability");
            check(stats.fast_gemv_launches==(cap>=7?1u:0u),"warp GEMV selection");
        }
        if(std::string(label)=="vector_gemv"||std::string(label)=="masked_attention"){
            native_cuda_context::scope scope(*ctx);CUdevice device;int cap=0;
            native_cuda_check(cuCtxGetDevice(&device),"optimized test device");
            native_cuda_check(cuDeviceGetAttribute(&cap,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device),"optimized test capability");
            if(std::string(label)=="vector_gemv"){
                check(stats.vector_gemv_launches==(cap>=7?1u:0u),"vector GEMV route");
                check(stats.multi_row_gemv_launches==(cap>=7&&opts.multi_row_gemv?1u:0u),"multi-row GEMV route");
            }else{
                bool eligible=fuse&&cap>=7;
                check(stats.dynamic_attention_heads==(eligible?8u:0u)&&stats.dynamic_attention_groups==(eligible?1u:0u),"masked attention group");
                if(eligible)check(stats.launches==1,"masked attention launch reduction");
            }
        }
        check(stats.payload_h2d==0&&stats.payload_d2h==0,"resident compute transfers");
        for(size_t r=0;r<ref.size();++r){
            std::vector<unsigned char> actual(ref[r].data.size());mem.download(addresses[r],actual.data(),actual.size());
            if(!ref[r].writable){check(actual==ref[r].data,"immutable input changed");continue;}
            for(uint64_t k=0;k<f.p.registers[r].elements();++k)
                near(t::read_f32(actual.data(),k),t::read_f32(ref[r].data.data(),k),label);
        }
        std::cout<<label<<" route="<<(route==t::cuda_route::compiled?"compiled":"interpreter")
            <<" fuse="<<fuse<<" epilogue="<<epilogue<<" trial="<<trial<<" launches="<<stats.launches<<" quantized_projections="<<stats.quantized_projections
            <<" grouped_projections="<<stats.grouped_projections<<" fused_swiglu="<<stats.fused_swiglu
            <<" fused_residual="<<stats.fused_residual<<" fused_projection_activation="<<stats.fused_projection_activation
            <<" gemv="<<stats.specialized_gemv<<" tiled="<<stats.tiled_gemm<<" tensor="<<stats.packed_tensor
            <<" chunks="<<stats.projection_chunks<<" parallel_rows="<<stats.parallel_row_ops<<" graph_hits="<<stats.graph_hits
            <<" graph_waves="<<stats.graph_waves<<" kernel_ms="<<stats.kernel_ms<<" wall_ms="<<stats.wall_ms
            <<" payload_h2d=0 payload_d2h=0 gpu_validated=yes"<<std::endl;
        if(trial){warm_kernel.push_back(stats.kernel_ms);warm_wall.push_back(stats.wall_ms);}
        }
        if(ff){
            auto median=[](std::vector<double>& v){std::sort(v.begin(),v.end());return (v[3]+v[4])*0.5;};
            std::cout<<label<<" route="<<(route==t::cuda_route::compiled?"compiled":"interpreter")
                <<" fuse="<<fuse<<" epilogue="<<epilogue<<" warm_trials=8 median_kernel_ms="<<median(warm_kernel)
                <<" median_wall_ms="<<median(warm_wall)<<std::endl;
        }
    }
    for(auto a:addresses)mem.release(a);
#endif
    return ref;
}
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
// Opt-in benchmark: real projection dimensions, independently generated
// packed weights. Repeated row patterns bound the CPU oracle cost without
// reducing the physical GPU allocation or the bytes read by the kernels.
static void model_projection(t::dtype type,const char* label,uint32_t rows,uint32_t cols,bool grouped,bool compare_routes=false,uint32_t tokens=1){
    using namespace roots::memory;
    fixture f;
    auto x=f.add(t::dtype::f32,tokens,cols,false);
    for(uint32_t i=0;i<tokens*cols;++i)f.f32(x,i,float(int((i*13+i/17)%37)-18)/64);
    auto fmt=t::format_of(type);
    const uint32_t patterns=std::min(rows,257u);
    const uint64_t row_bytes=t::storage_bytes(type,cols);
    std::vector<uint16_t> outputs;
    std::vector<std::vector<float>> expected;
    uint64_t packed_bytes=0;
    for(unsigned projection=0;projection<(grouped?2u:1u);++projection){
        auto w=f.add(type,rows,cols,false);
        auto y=f.add(t::dtype::f32,tokens,rows,true);
        outputs.push_back(y);
        expected.emplace_back(uint64_t(tokens)*patterns);
        for(uint32_t row=0;row<patterns;++row){
            std::vector<double> dot(tokens,0);
            for(uint32_t block=0;block<cols/fmt.values;++block){
                auto values=f.packed_block(w,uint64_t(row)*(cols/fmt.values)+block,
                    row*17+block*7+projection*29+1,0x1c00);
                for(uint32_t token=0;token<tokens;++token)for(unsigned j=0;j<fmt.values;++j)
                    dot[token]+=double(values[j])*t::read_f32(f.objects[x].data.data(),uint64_t(token)*cols+uint64_t(block)*fmt.values+j);
            }
            for(uint32_t token=0;token<tokens;++token)expected.back()[uint64_t(token)*patterns+row]=float(dot[token]);
        }
        auto* dst=f.objects[w].data.data();
        for(uint32_t row=patterns;row<rows;++row)
            std::memcpy(dst+uint64_t(row)*row_bytes,dst+uint64_t(row%patterns)*row_bytes,size_t(row_bytes));
        f.p.code.push_back({op::matmul_quantized,y,x,w});
        packed_bytes+=f.objects[w].data.size();
    }
    // Opt in to the exact workload, with the per-launch safety cap unchanged.
    f.p.work_budget=std::max<uint64_t>(t::max_work,uint64_t(tokens)*rows*cols*outputs.size());
    auto work=t::validate(f.p);
    auto ctx=std::make_shared<native_cuda_context>();
    uint64_t budget=0;
    for(const auto& o:f.objects)budget+=o.data.size();
    fabric mem;
    mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),budget);
    std::vector<address> addresses;
    std::vector<t::cuda_binding> bindings;
    for(size_t i=0;i<f.objects.size();++i){
        const auto& o=f.objects[i];
        auto a=mem.allocate("gpu",o.data.size());
        addresses.push_back(a);
        mem.upload(a,o.data.data(),o.data.size());
        bindings.push_back({uint64_t(i)+1,a,o.data.size(),o.writable});
    }
    t::cuda_executor exec(ctx);
    std::vector<float> actual(uint64_t(tokens)*rows);
    std::cout<<std::fixed<<std::setprecision(6);
    struct mode_config {const char* name;t::execution_options opts;bool fuse;};
    t::execution_options generic,automatic,tiled,graph,warp,compact,compact_warp,pair,pair_warp;
    pair.grouped_pair_values=true;
    pair_warp=pair;pair_warp.grouped_warp_reduction=true;
    warp.grouped_warp_reduction=true;
    compact.grouped_compact_decode=true;
    compact_warp=compact;compact_warp.grouped_warp_reduction=true;
    generic.projection=t::projection_policy::generic;
    tiled.projection=t::projection_policy::tiled;
    graph.graph=true;
    std::vector<mode_config> modes;
    if(compare_routes){
        modes.push_back({"generic",generic,false});
        modes.push_back({tokens==1?"specialized":"automatic",automatic,false});
        if(!grouped)modes.push_back({"tiled",tiled,false});
        if(grouped){modes.push_back({"grouped",automatic,true});modes.push_back({"grouped_warp",warp,true});modes.push_back({"grouped_compact",compact,true});modes.push_back({"grouped_compact_warp",compact_warp,true});if(type==t::dtype::q6_k){modes.push_back({"grouped_pair",pair,true});modes.push_back({"grouped_pair_warp",pair_warp,true});}}
        modes.push_back({"graph",graph,false});
    }else{
        modes.push_back({"automatic",automatic,false});
        if(grouped)modes.push_back({"grouped",automatic,true});
    }
    for(const auto& mode:modes){
        const bool fuse=mode.fuse;
        const auto planned=t::plan_projection({tokens,rows,cols},type,mode.opts);
        const size_t expected_launches=fuse?1:outputs.size()*planned.chunks.size();
        std::vector<double> kernel,wall;
        for(unsigned trial=0;trial<9;++trial){
            auto stats=exec.execute(mem,f.p,bindings,t::cuda_route::compiled,fuse,mode.opts);
            if(mode.opts.graph){
                check(stats.graph_launches==1,"model graph submission");
                check(trial?stats.graph_hits==1:stats.graph_misses==1,"model graph cache");
            }else check(stats.graph_launches==0,"unexpected model graph");
            if(mode.opts.projection==t::projection_policy::generic)
                check(stats.specialized_gemv==0&&stats.tiled_gemm==0,"generic projection route");
            if(mode.opts.projection==t::projection_policy::tiled)
                check(stats.tiled_gemm==outputs.size(),"tiled projection route");
            if(mode.opts.projection==t::projection_policy::automatic&&!fuse&&tokens==1)
                check(stats.specialized_gemv==outputs.size(),"specialized single-token route");
            check(stats.quantized_projections==outputs.size(),"model projection count");
            check(stats.launches==expected_launches,"model projection launches");
            if(!fuse)check(stats.projection_chunks==expected_launches,"model projection chunks");
            check(stats.grouped_projections==(fuse?1u:0u),"model projection grouping");
            check(stats.grouped_warp_reductions==(mode.opts.grouped_warp_reduction?1u:0u),"model grouped warp route");
            check(stats.grouped_compact_decodes==(mode.opts.grouped_compact_decode?1u:0u),"model compact decode route");
            check(stats.grouped_paired_decodes==(mode.opts.grouped_pair_values?1u:0u),"model paired decode route");
            check(stats.payload_h2d==0&&stats.payload_d2h==0,"model resident payload transfers");
            double max_error=0;
            for(size_t p=0;p<outputs.size();++p){
                mem.download(addresses[outputs[p]],actual.data(),uint64_t(tokens)*rows*sizeof(float));
                for(uint32_t token=0;token<tokens;++token)for(uint32_t row=0;row<rows;++row){
                    float want=expected[p][uint64_t(token)*patterns+row%patterns];
                    float got=actual[uint64_t(token)*rows+row];
                    near(got,want,"model projection oracle");
                    max_error=std::max(max_error,std::abs(double(got)-want));
                }
            }
            if(trial){kernel.push_back(stats.kernel_ms);wall.push_back(stats.wall_ms);}
            std::cout<<"model_projection name="<<label<<" format="<<fmt.name
                <<" tokens="<<tokens<<" rows="<<rows<<" cols="<<cols<<" projections="<<outputs.size()
                <<" route="<<mode.name<<" fuse="<<fuse<<" trial="<<trial<<" launches="<<stats.launches<<" chunks="<<stats.projection_chunks
                <<" specialized_gemv="<<stats.specialized_gemv<<" tiled_gemm="<<stats.tiled_gemm
                <<" grouped_warp_reductions="<<stats.grouped_warp_reductions<<" grouped_compact_decodes="<<stats.grouped_compact_decodes<<" grouped_paired_decodes="<<stats.grouped_paired_decodes<<" graph_hits="<<stats.graph_hits<<" graph_launches="<<stats.graph_launches
                <<" packed_bytes="<<packed_bytes<<" work="<<work
                <<" kernel_ms="<<stats.kernel_ms<<" wall_ms="<<stats.wall_ms
                <<" packed_GBps="<<(stats.kernel_ms?packed_bytes/stats.kernel_ms/1e6:0)
                <<" max_abs_error="<<max_error<<" payload_h2d=0 payload_d2h=0 validated=yes"<<std::endl;
        }
        std::sort(kernel.begin(),kernel.end());std::sort(wall.begin(),wall.end());
        double km=(kernel[3]+kernel[4])*0.5,wm=(wall[3]+wall[4])*0.5;
        std::cout<<"model_summary name="<<label<<" format="<<fmt.name
            <<" tokens="<<tokens<<" rows="<<rows<<" cols="<<cols<<" projections="<<outputs.size()
            <<" route="<<mode.name<<" fuse="<<fuse<<" launches="<<expected_launches<<" warm_trials=8 packed_bytes="<<packed_bytes
            <<" median_kernel_ms="<<km<<" median_wall_ms="<<wm
            <<" median_packed_GBps="<<(km?packed_bytes/km/1e6:0)
            <<" median_effective_MAC_Gps="<<(km?work/km/1e6:0)
            <<" median_token_ms="<<km/tokens
            <<" min_kernel_ms="<<kernel.front()<<" max_kernel_ms="<<kernel.back()<<std::endl;
    }
    for(auto a:addresses)mem.release(a);
}
static void model_benchmark(bool compare_routes=false){
    for(auto type:{t::dtype::q4_k,t::dtype::q6_k}){
        model_projection(type,"query",4096,5120,false,compare_routes);
        model_projection(type,"key_value_each",1024,5120,false,compare_routes);
        model_projection(type,"attention_output",5120,4096,false,compare_routes);
        model_projection(type,"ffn_gate_or_up",32768,5120,false,compare_routes);
        model_projection(type,"ffn_down",5120,32768,false,compare_routes);
        // Two 32768-row projections exceed the existing 2^28 work cap.
        // A half-row tile allows apples-to-apples grouped vs separate dispatch.
        model_projection(type,"ffn_gate_up_half_tile",16384,5120,true,compare_routes);
        if(compare_routes){
            model_projection(type,"query",4096,5120,false,true,4);
            model_projection(type,"ffn_gate_or_up",32768,5120,false,true,4);
            model_projection(type,"ffn_down",5120,32768,false,true,4);
        }
    }
    std::cout<<"model-sized resident projection benchmark validated=yes\n";
}
#endif
int main(int argc,char** argv){
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
    int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
#endif
    try{
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
        if(argc==2&&std::string(argv[1])=="--model-sized"){model_benchmark();return 0;}
        if(argc==2&&std::string(argv[1])=="--model-routes"){model_benchmark(true);return 0;}
        if(argc==2&&std::string(argv[1])=="--model-grouped"){
            for(auto type:{t::dtype::q4_k,t::dtype::q6_k})model_projection(type,"ffn_gate_up_half_tile",16384,5120,true,true);
            std::cout<<"model grouped benchmark validated=yes\n";return 0;
        }
#endif
        if(argc!=1)throw std::invalid_argument("usage: transformer-check [--model-sized | --model-routes | --model-grouped on CUDA build]");
        // Independent fixture covers high scale/min bits, all 8 groups,
        // both nibble halves, block and row boundaries, multi-token projection.
        fixture q;
        auto w=q.add(t::dtype::q4_k,2,512,false),a=q.add(t::dtype::f32,2,512,false);
        auto d=q.add(t::dtype::f32,2,512,true),y=q.add(t::dtype::f32,2,2,true);
        const std::array<unsigned,8> sc{1,8,15,22,29,36,43,50},mn{2,7,12,17,22,27,32,37};
        for(unsigned b=0;b<4;++b)q.q4_block(w,b,0x3800,0x3400,sc,mn,b);
        for(uint64_t k=0;k<1024;++k)q.f32(a,k,float(int(k%13)-6)/64);
        q.p.code={{op::dequant_q4_k,d,w},{op::matmul_q4_k,y,a,w}};
        auto qr=run(q,"q4_k");
        for(unsigned k=0;k<1024;++k){
            unsigned j=k%256,g=j/32,block=k/256;
            unsigned nib=(j+block+((j&32)?1:0))%16;
            float expected=0.5f*float(sc[g]*nib)-0.25f*float(mn[g]);
            check(q.value(qr,d,k)==expected,"packed Q4_K decoder");
        }
        for(unsigned row=0;row<2;++row)for(unsigned col=0;col<2;++col){
            float expected=0;for(unsigned k=0;k<512;++k)
                expected=std::fma(q.value(q.objects,a,row*512+k),q.value(qr,d,col*512+k),expected);
            check(q.value(qr,y,row*2+col)==expected,"direct Q4_K projection");
        }
        auto invalid=q.p;invalid.registers[w].address.bytes-=2;rejects([&]{t::validate(invalid);});
        invalid=q.p;invalid.registers[w].shape[1]=511;rejects([&]{t::validate(invalid);});
        for(auto type:{t::dtype::q2_k,t::dtype::q3_k,t::dtype::q4_k,t::dtype::q5_k,t::dtype::q6_k,t::dtype::q8_0,t::dtype::q4_0,t::dtype::q4_1,t::dtype::q5_0,t::dtype::q5_1}){
            auto fmt=t::format_of(type);const uint64_t width=2*fmt.values,rows=3;
            fixture packed;
            auto weights=packed.add(type,rows,width,false),act=packed.add(t::dtype::f32,2,width,false);
            auto decoded=packed.add(t::dtype::f32,rows,width,true),result=packed.add(t::dtype::f32,2,rows,true);
            std::vector<float> want;
            for(unsigned block=0;block<rows*2;++block){
                auto v=packed.packed_block(weights,block,block+1);want.insert(want.end(),v.begin(),v.end());
            }
            for(uint64_t k=0;k<2*width;++k)packed.f32(act,k,float(int(k%17)-8)/64);
            packed.p.code={{op::dequant_quantized,decoded,weights},{op::matmul_quantized,result,act,weights}};
            auto got=run(packed,fmt.name);
            for(size_t k=0;k<want.size();++k)check(packed.value(got,decoded,k)==want[k],"independent packed value");
            for(uint64_t row=0;row<2;++row)for(uint64_t col=0;col<rows;++col){
                float dot=0;
                for(uint64_t k=0;k<width;++k)dot=std::fma(packed.value(packed.objects,act,row*width+k),want[col*width+k],dot);
                check(packed.value(got,result,row*rows+col)==dot,"parameterized projection reference");
            }
            packed.p.registers[act].shape[0]=1;packed.p.registers[act].address.bytes=width*4;
            packed.p.registers[result].shape[0]=1;packed.p.registers[result].address.bytes=rows*4;
            auto single=run(packed,"single_token");
            for(uint64_t k=0;k<rows;++k)check(packed.value(single,result,k)==packed.value(got,result,k),"GEMV geometry");
            auto malformed=packed.p;malformed.registers[weights].address.bytes-=2;rejects([&]{t::validate(malformed);});
            if(type!=t::dtype::q4_k){
                malformed=packed.p;malformed.code.back().code=op::matmul_q4_k;rejects([&]{t::validate(malformed);});
            }
        }
        // Actual normalized gated MLP with independent projections.
        fixture f;
        auto input=f.add(t::dtype::f32,2,256,false),norm=f.add(t::dtype::f32,2,256,true);
        auto gw=f.add(t::dtype::q4_k,256,256,false),uw=f.add(t::dtype::q6_k,256,256,false),dw=f.add(t::dtype::q5_k,256,256,false);
        auto gate=f.add(t::dtype::f32,2,256,true),up=f.add(t::dtype::f32,2,256,true),
            projected=f.add(t::dtype::f32,2,256,true),out=f.add(t::dtype::f32,2,256,true);
        auto nw=f.add(t::dtype::f32,1,256,false);f.p.registers[nw].rank=1;f.p.registers[nw].shape={256,0,0,0};
        for(uint64_t k=0;k<512;++k)f.f32(input,k,float(int(k%31)-15)/32);
        for(uint64_t k=0;k<256;++k)f.f32(nw,k,0.5f+float(k%7)/16);
        std::array<unsigned,8> one{1,1,1,1,1,1,1,1},zero{};
        for(unsigned k=0;k<256;++k){f.q4_block(gw,k,0x1c00,0,one,zero,k);
            f.packed_block(uw,k,k+3,0x1c00);f.packed_block(dw,k,k+5,0x1c00);}
        t::append_feed_forward(f.p,{input,norm,gw,uw,dw,gate,up,projected,out,nw});
        auto g=t::plan_subgraph(f.p);
        check(g.nodes.size()==7&&g.nodes[1].wave==g.nodes[2].wave,"independent projection waves");
        auto fr=run(f,"feed_forward");
        for(uint64_t k=0;k<512;++k)near(f.value(fr,out,k),f.value(f.objects,input,k)+f.value(fr,projected,k),"residual");
        auto single_ff=f;
        for(auto id:{input,norm,gate,up,projected,out}){
            single_ff.p.registers[id].shape[0]=1;
            single_ff.p.registers[id].address.bytes=256*4;
            single_ff.objects[id].data.resize(256*4);
        }
        std::cout<<"single-token feed-forward fixture\n";
        (void)run(single_ff,"feed_forward");
        auto bad=f.p;bad.code.clear();rejects([&]{t::append_feed_forward(bad,{input,norm,gw,uw,dw,gate,gate,projected,out,nw});});
        // Interleaved RoPE, explicit causal additive mask, stable softmax,
        // and rectangular Q*K^T / P*V attention. Two queries, three keys.
        fixture att;
        auto raw=att.add(t::dtype::f32,2,4,false),table=att.add(t::dtype::f32,2,4,false),qq=att.add(t::dtype::f32,2,4,true);
        auto kk=att.add(t::dtype::f32,3,4,false),vv=att.add(t::dtype::f32,3,2,false);
        auto scores=att.add(t::dtype::f32,2,3,true),mask=att.add(t::dtype::f32,2,3,false),output=att.add(t::dtype::f32,2,2,true);
        for(unsigned i=0;i<8;++i){att.f32(raw,i,float(i+1)/8);att.f32(table,i,i%2?1.0f:0.0f);}
        for(unsigned i=0;i<12;++i)att.f32(kk,i,float(int(i%5)-2)/4);
        for(unsigned i=0;i<6;++i)att.f32(vv,i,float(i+1)/4);
        att.f32(mask,2,-std::numeric_limits<float>::infinity());
        att.p.code={{op::rope,qq,raw,table}};
        t::append_attention(att.p,{qq,kk,vv,scores,output,mask});
        auto ar=run(att,"attention");
        for(unsigned i=0;i<8;i+=2){near(att.value(ar,qq,i),-att.value(att.objects,raw,i+1),"RoPE x");
            near(att.value(ar,qq,i+1),att.value(att.objects,raw,i),"RoPE y");}
        for(unsigned row=0;row<2;++row){
            float total=0;for(unsigned k=0;k<3;++k)total+=att.value(ar,scores,row*3+k);
            near(total,1,"softmax row sum");
        }
        check(att.value(ar,scores,2)==0,"masked probability");
        // Range hazards include distinct register IDs sharing a physical object.
        t::program hazard{{{{1,0,16},t::dtype::f32,1,{4,0,0,0}},{{1,8,16},t::dtype::f32,1,{4,0,0,0}}},
            {{op::fill,0,t::none,t::none,1},{op::fill,1,t::none,t::none,2}}};
        auto hg=t::plan_subgraph(hazard);
        check(hg.nodes[1].wave==1&&hg.nodes[1].predecessors==std::vector<size_t>{0},"WAW overlapping views");
        // Large prefill admission and complete, bounded dispatch coverage.
        t::q4_geometry large{128,11008,4096};
        {
            fixture mh;auto k=mh.add(t::dtype::f32,3,96,false),v=mh.add(t::dtype::f32,3,96,false);
            for(unsigned j=0;j<288;++j){mh.f32(k,j,float(int(j%17)-8)/32);mh.f32(v,j,float(int(j%13)-6)/16);}
            for(unsigned h=0;h<8;++h){
                auto q=mh.add(t::dtype::f32,1,96,false),s=mh.add(t::dtype::f32,1,3,true),p=mh.add(t::dtype::f32,1,3,true),o=mh.add(t::dtype::f32,1,96,true);
                for(unsigned j=0;j<96;++j)mh.f32(q,j,float(int((j+h)%11)-5)/16);
                mh.p.code.push_back({op::matmul_f32_t,s,q,k});mh.p.code.push_back({op::softmax,p,s});mh.p.code.push_back({op::matmul_f32,o,p,v});
            }
            (void)run(mh,"multi_attention");
            t::execution_options go;go.graph=true;go.fuse_graph=true;
            (void)run(mh,"multi_attention",go);
        }
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
        {
            using namespace roots::memory;
            auto ctx=std::make_shared<native_cuda_context>();fabric mem;
            mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),4u<<20);
            t::resident_token_ops tokens(ctx);
            for(auto type:{t::dtype::q2_k,t::dtype::q3_k,t::dtype::q4_k,t::dtype::q5_k,t::dtype::q6_k,t::dtype::q8_0,t::dtype::q4_0,t::dtype::q4_1,t::dtype::q5_0,t::dtype::q5_1}){
                fixture packed;auto fmt=t::format_of(type);auto id=packed.add(type,1,fmt.values*2,false);
                auto a=packed.packed_block(id,0,3),b=packed.packed_block(id,1,11);a.insert(a.end(),b.begin(),b.end());
                auto row=mem.allocate("gpu",packed.objects[id].data.size()),out=mem.allocate("gpu",7*4),out2=mem.allocate("gpu",9*4);
                mem.upload(row,packed.objects[id].data.data(),packed.objects[id].data.size());
                tokens.gather(mem,row,packed.objects[id].data.size(),fmt.values*2,0,type,{{out,fmt.values-3,7,2},{out2,1,9,-.5f}});
                std::array<float,7> x{};std::array<float,9> y{};mem.download(out,x.data(),sizeof(x));mem.download(out2,y.data(),sizeof(y));
                for(unsigned j=0;j<x.size();++j)near(x[j],a[fmt.values-3+j]*2,"packed embedding slice");
                for(unsigned j=0;j<y.size();++j)near(y[j],a[1+j]*-.5f,"packed embedding slice 2");
                mem.release(row);mem.release(out);mem.release(out2);
            }
            for(int type:{0,1,30}){
                std::array<float,4> source{-2.f,1.f,.5f,4.f};
                std::array<uint16_t,4> half{0xc000,0x3c00,0x3800,0x4400};
                std::array<uint16_t,4> bf16{0xc000,0x3f80,0x3f00,0x4080};
                auto size=type==0?sizeof(source):sizeof(half);
                auto row=mem.allocate("gpu",size),dest=mem.allocate("gpu",12);
                const void* data=type==0?static_cast<const void*>(source.data()):type==1?static_cast<const void*>(half.data()):static_cast<const void*>(bf16.data());
                mem.upload(row,data,size);
                tokens.gather(mem,row,size,4,type,type==1?t::dtype::f16:t::dtype::f32,{{dest,1,3,2}});
                std::array<float,3> result{};mem.download(dest,result.data(),sizeof(result));
                for(unsigned j=0;j<3;++j)near(result[j],source[j+1]*2,"float embedding gather");
                mem.release(row);mem.release(dest);
            }
            auto a=mem.allocate("gpu",16),b=mem.allocate("gpu",16);
            std::array<float,4> x{-2,7,7,3},y{7,2,0,-1};
            mem.upload(a,x.data(),sizeof(x));mem.upload(b,y.data(),sizeof(y));
            auto best=tokens.greedy(mem,{{a,4},{b,4}});
            check(best.token==1&&best.logit==7,"greedy earliest tie");
            y[2]=std::numeric_limits<float>::quiet_NaN();mem.upload(b,y.data(),sizeof(y));
            rejects([&]{(void)tokens.greedy(mem,{{a,4},{b,4}});});
            mem.release(a);mem.release(b);
            std::cout<<"resident embedding and greedy acceptance passed"<<std::endl;
        }
#endif
        for(unsigned width:{256u,512u,2560u}){
            fixture f;unsigned rows=7;
            auto a=f.add(t::dtype::f32,1,width,false),w=f.add(t::dtype::q6_k,rows,width,false),d=f.add(t::dtype::f32,1,rows,true);
            for(unsigned i=0;i<width;++i)f.f32(a,i,float(int(i%17)-8)/128);
            for(unsigned i=0;i<rows*width/256;++i)f.packed_block(w,i,i+1,0x1c00);
            f.p.code={{op::matmul_quantized,d,a,w}};
            for(bool multi:{false,true}){
                t::execution_options opts;opts.vector_gemv=true;opts.multi_row_gemv=multi;
                (void)run(f,"vector_gemv",opts);
                opts.graph=true;opts.fuse_graph=true;(void)run(f,"vector_gemv",opts);
            }
        }
        for(auto extent:{std::array<unsigned,3>{1,0,1},std::array<unsigned,3>{16,0,5},std::array<unsigned,3>{64,29,44},std::array<unsigned,3>{64,0,64}}){
            unsigned len=extent[0],first=extent[1],end=extent[2];fixture f;
            auto k=f.add(t::dtype::f32,len,96,false),v=f.add(t::dtype::f32,len,96,false),mask=f.add(t::dtype::f32,1,len,false);
            for(unsigned i=0;i<len*96;++i){f.f32(k,i,float(int(i%17)-8)/32);f.f32(v,i,float(int(i%13)-6)/16);}
            for(unsigned i=0;i<len;++i)f.f32(mask,i,i>=first&&i<end?0.f:-1e30f);
            for(unsigned h=0;h<8;++h){
                auto q=f.add(t::dtype::f32,1,96,false),score=f.add(t::dtype::f32,1,len,true),p=f.add(t::dtype::f32,1,len,true),o=f.add(t::dtype::f32,1,96,true);
                for(unsigned i=0;i<96;++i)f.f32(q,i,float(int((i+h)%11)-5)/16);
                f.p.code.push_back({op::matmul_f32_t,score,q,k});f.p.code.push_back({op::add,score,score,mask});
                f.p.code.push_back({op::softmax,p,score});f.p.code.push_back({op::matmul_f32,o,p,v});
            }
            t::execution_options opts;opts.dynamic_attention=true;(void)run(f,"masked_attention",opts);
            opts.graph=true;opts.fuse_graph=true;(void)run(f,"masked_attention",opts);
        }
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
        {
            using namespace roots::memory;
            auto ctx=std::make_shared<native_cuda_context>();fabric mem;
            mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),1u<<20);
            // Two position-major tables of widths 2 and 3, capacity 3.
            std::array<float,15> data{1,2,3,4,5,6,11,12,13,21,22,23,31,32,33};
            auto table=mem.allocate("gpu",sizeof(data)),a=mem.allocate("gpu",8),b=mem.allocate("gpu",12);
            mem.upload(table,data.data(),sizeof(data));t::resident_position_ops pos(ctx);
            std::vector<t::position_slice> slices{{a,0,8},{b,24,12}};
            for(unsigned i:{0u,2u,1u,0u}){
                pos.apply(mem,table,sizeof(data),3,i,slices);
                std::array<float,2>x{};std::array<float,3>y{};
                mem.download(a,x.data(),sizeof(x));mem.download(b,y.data(),sizeof(y));
                for(unsigned j=0;j<2;++j)check(x[j]==data[i*2+j],"resident position first table");
                for(unsigned j=0;j<3;++j)check(y[j]==data[6+i*3+j],"resident position second table");
            }
            check(pos.metadata_bytes==48&&pos.launches==4,"position descriptor reuse");
            rejects([&]{pos.apply(mem,table,sizeof(data),3,3,slices);});
            rejects([&]{pos.apply(mem,table,sizeof(data),3,0,{{table,0,8}});});
            mem.release(table);mem.release(a);mem.release(b);
        }
#endif
        for(unsigned len:{1u,3u,32u}){
            fixture short_att;
            auto aq=short_att.add(t::dtype::f32,1,96,false),ak=short_att.add(t::dtype::f32,len,96,false),av=short_att.add(t::dtype::f32,len,96,false);
            auto as=short_att.add(t::dtype::f32,1,len,true),ap=short_att.add(t::dtype::f32,1,len,true),ao=short_att.add(t::dtype::f32,1,96,true);
            for(unsigned k=0;k<96;++k)short_att.f32(aq,k,float(int(k%11)-5)/16);
            for(unsigned k=0;k<len*96;++k){short_att.f32(ak,k,float(int(k%17)-8)/32);short_att.f32(av,k,float(int(k%13)-6)/16);}
            short_att.p.code={{op::matmul_f32_t,as,aq,ak},{op::softmax,ap,as},{op::matmul_f32,ao,ap,av}};
            (void)run(short_att,"short_attention");
            t::execution_options att_graph;att_graph.graph=true;att_graph.fuse_graph=true;
            (void)run(short_att,"short_attention",att_graph);
        }
        {
            t::program a,b;
            a.registers={{{1,0,16},t::dtype::f32,2,{1,4,0,0}},{{2,0,16},t::dtype::f32,2,{1,4,0,0}}};
            a.code={{op::scale,1,0,t::none,2}};
            b.registers={a.registers[1],{{3,0,16},t::dtype::f32,2,{1,4,0,0}}};
            b.code={{op::scale,1,0,t::none,3}};
            t::program merged;t::append_batch(merged,a);t::append_batch(merged,b);
            auto dag=t::plan_subgraph(merged);
            check(dag.nodes.size()==2&&dag.nodes[1].predecessors==std::vector<size_t>{0},"batch cross-stage dependency");
            fixture fb;
            fb.add(t::dtype::f32,1,4,false);fb.add(t::dtype::f32,1,4,true);fb.add(t::dtype::f32,1,4,true);
            for(unsigned j=0;j<4;++j)fb.f32(0,j,float(j+1));
            fb.p=merged;t::execution_options bg;bg.graph=true;bg.fuse_graph=true;
            auto result=run(fb,"batch_graph",bg);
            check(t::read_f32(result[2].data.data(),3)==24.f,"batch graph value");
            t::program large_batch;
            for(unsigned j=0;j<130;++j)t::append_batch(large_batch,a);
            check(large_batch.registers.size()==260&&t::validate(large_batch)==520,"explicit expanded register budget");
        }
        {
            fixture gf;
            auto x=gf.add(t::dtype::f32,1,256,false),w1=gf.add(t::dtype::q6_k,8,256,false),w2=gf.add(t::dtype::q6_k,8,256,false);
            auto g=gf.add(t::dtype::f32,1,8,true),u=gf.add(t::dtype::f32,1,8,true);
            for(unsigned j=0;j<256;++j)gf.f32(x,j,float(int(j%13)-6)/128);
            for(unsigned j=0;j<8;++j){gf.packed_block(w1,j,j+1,0x1c00);gf.packed_block(w2,j,j+23,0x1c00);}
            gf.p.code={{op::matmul_quantized,g,x,w1},{op::matmul_quantized,u,x,w2},{op::gelu,g,g},{op::mul,g,g,u}};
            (void)run(gf,"geglu");
            t::execution_options go;go.graph=true;go.fuse_graph=true;
            (void)run(gf,"geglu",go);
        }
        {
            fixture f;
            auto a=f.add(t::dtype::f32,2,96,false),w=f.add(t::dtype::f32,1,96,false),r=f.add(t::dtype::f32,2,96,false);
            auto n=f.add(t::dtype::f32,2,96,true),d=f.add(t::dtype::f32,2,96,true),nr=f.add(t::dtype::f32,2,96,true),table=f.add(t::dtype::f32,2,96,false);
            f.p.registers[w].rank=1;f.p.registers[w].shape={96,0,0,0};
            for(unsigned i=0;i<192;++i){f.f32(a,i,float(int(i%21)-10)/16);f.f32(r,i,float(int(i%7)-3)/8);f.f32(table,i,i%2?.6f:.8f);}
            for(unsigned i=0;i<96;++i)f.f32(w,i,.75f+float(i%11)/16);
            f.p.code={{op::rmsnorm,n,a,w,1e-5f},{op::add,d,r,n},{op::scale,d,d,t::none,.75f},{op::rmsnorm,nr,d,w,1e-5f},{op::rope_split,nr,nr,table}};
            t::execution_options opts;opts.fuse_epilogues=true;
            (void)run(f,"rms_epilogues",opts);opts.graph=true;opts.fuse_graph=true;
            (void)run(f,"rms_epilogues",opts);
        }
        for(auto type:{t::dtype::q4_k,t::dtype::q6_k}){
            fixture f;
            auto a=f.add(t::dtype::f32,1,512,false),w=f.add(type,8,512,false),d=f.add(t::dtype::f32,1,8,true);
            for(unsigned i=0;i<512;++i)f.f32(a,i,float(int(i%17)-8)/128);
            for(unsigned i=0;i<16;++i)f.packed_block(w,i,i+1,0x1c00);
            f.p.code={{op::matmul_quantized,d,a,w}};
            t::execution_options opts;opts.fast_gemv=true;(void)run(f,"fast_gemv",opts);opts.graph=true;opts.fuse_graph=true;
            (void)run(f,"fast_gemv",opts);
        }
        {
            fixture f;auto cache=f.add(t::dtype::f32,4,8,true),row=f.add(t::dtype::f32,1,8,false),pos=f.add(t::dtype::f32,1,1,false);
            for(unsigned i=0;i<32;++i)f.f32(cache,i,-9.f);
            for(unsigned i=0;i<8;++i)f.f32(row,i,float(i+1));f.f32(pos,0,2.f);
            f.p.code={{op::kv_store,cache,row,pos}};
            t::execution_options opts;opts.graph=true;opts.fuse_graph=true;
            auto result=run(f,"indexed_kv",opts);
            for(unsigned i=0;i<32;++i)check(t::read_f32(result[cache].data.data(),i)==(i>=16&&i<24?float(i-15):-9.f),"indexed KV write extent");
            f.f32(pos,0,4.f);rejects([&]{auto objects=f.objects;t::execute_reference(f.p,f.bindings(objects));});
        }
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
        {
            using namespace roots::memory;
            auto ctx=std::make_shared<native_cuda_context>();fabric mem;
            mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),1u<<20);
            auto a=mem.allocate("gpu",32),d=mem.allocate("gpu",16);
            std::array<float,8> input{1,2,3,4,5,6,7,8};mem.upload(a,input.data(),sizeof(input));
            t::program p;p.registers={{{1,0,16},t::dtype::f32,2,{1,4,0,0}},{{2,0,16},t::dtype::f32,2,{1,4,0,0}},{{3,0,16},t::dtype::f32,2,{1,4,0,0}}};
            p.code={{op::add,2,0,1}};
            std::vector<t::cuda_binding> bindings{{1,a,16,false},{2,fabric::offset(a,16),16,false},{3,d,16,true}};
            t::cuda_executor exec(ctx);t::execution_options opts;opts.graph=true;opts.fuse_graph=true;
            rejects([&]{exec.execute(mem,p,bindings,t::cuda_route::compiled,true,opts);});
            opts.shared_readonly=true;t::cuda_executor::prepared_graph ticket;
            exec.execute(mem,p,bindings,t::cuda_route::compiled,true,opts,nullptr,&ticket);
            t::cuda_stats stats;check(exec.replay(mem,ticket,stats),"shared readonly prepared replay");
            std::array<float,4> actual{};mem.download(d,actual.data(),sizeof(actual));
            for(unsigned i=0;i<4;++i)check(actual[i]==input[i]+input[i+4],"shared immutable range");
            bindings[1].writable=true;rejects([&]{exec.execute(mem,p,bindings,t::cuda_route::compiled,true,opts);});
            exec.clear_graphs();mem.release(a);mem.release(d);
        }
#endif
        fixture gemma_math;
        auto gx=gemma_math.add(t::dtype::f32,2,4,false),gt=gemma_math.add(t::dtype::f32,2,4,false);
        auto gr=gemma_math.add(t::dtype::f32,2,4,true),gg=gemma_math.add(t::dtype::f32,2,4,true),gh=gemma_math.add(t::dtype::f32,2,4,true);
        for(unsigned k=0;k<8;++k){gemma_math.f32(gx,k,float(int(k)-4));gemma_math.f32(gt,k,k%2?1.f:0.f);}
        gemma_math.p.code={{op::rope_split,gr,gx,gt},{op::gelu,gg,gr},{op::tanh,gh,gg}};
        auto gm=run(gemma_math,"gemma_math");
        check(t::read_f32(gm[gr].data.data(),0)==2.f&&t::read_f32(gm[gr].data.data(),2)==-4.f,"split-half quarter turn");
        auto large_plan=t::plan_projection(large,t::dtype::q4_k);
        check(large_plan.route==t::projection_route::tiled&&large_plan.chunks.size()>1,"large prefill partition");
        uint64_t blocks=0;
        for(auto c:large_plan.chunks){check(c.first==blocks&&uint64_t(c.blocks)*4*large.k<=t::max_work,"partition coverage");blocks+=c.blocks;}
        check(blocks==uint64_t(large.m/4)*large.n,"partition total");
        auto auto8=t::plan_projection(large,t::dtype::q4_k,{},false,true);
        check(auto8.token_tile==8,"automatic large prefill tile");
        auto auto16=t::plan_projection({32,4096,4096},t::dtype::q6_k,{},false,true);
        check(auto16.token_tile==16,"automatic medium prefill tile");
        t::execution_options limited;limited.launch_mac_budget=32768;
        check(t::plan_projection({32,4096,4096},t::dtype::q6_k,limited,false,true).token_tile==8,"wide budget fallback");
        t::program wide;
        wide.registers={{{1,0,uint64_t(large.m)*large.k*4},t::dtype::f32,2,{large.m,large.k,0,0}},
            {{2,0,t::storage_bytes(t::dtype::q4_k,uint64_t(large.n)*large.k)},t::dtype::q4_k,2,{large.n,large.k,0,0}},
            {{3,0,uint64_t(large.m)*large.n*4},t::dtype::f32,2,{large.m,large.n,0,0}}};
        wide.code={{op::matmul_quantized,2,0,1}};rejects([&]{t::validate(wide);});
        wide.work_budget=t::max_program_work;
        check(t::validate(wide)==uint64_t(large.m)*large.n*large.k,"trusted larger work budget");
        check(t::schedule_subgraph(wide).work_budget==wide.work_budget,"scheduled work budget");
        t::execution_options graph_opts;graph_opts.graph=true;graph_opts.launch_mac_budget=32768;
        (void)run(f,"feed_forward_graph",graph_opts);
        auto fused_graph=graph_opts;fused_graph.fuse_graph=true;fused_graph.launch_mac_budget=t::max_work;
        (void)run(f,"feed_forward_fused_graph",fused_graph);
        // Only the residual epilogue reads the independent filled tensor.
        // Its incoming edge must survive collapsing both projection passes.
        fixture external;
        auto ex=external.add(t::dtype::f32,1,256,false),ew=external.add(t::dtype::q4_k,3,256,false);
        auto er=external.add(t::dtype::f32,1,3,true),ep=external.add(t::dtype::f32,1,3,true);
        auto ey=external.add(t::dtype::f32,1,3,true),ec=external.add(t::dtype::f32,1,3,true);
        for(unsigned k=0;k<3;++k)external.packed_block(ew,k,k+1);
        for(unsigned k=0;k<256;++k)external.f32(ex,k,float(int(k%11)-5)/64);
        external.p.code={{op::fill,er,t::none,t::none,2},{op::matmul_quantized,ep,ex,ew},
            {op::add,ey,er,ep},{op::copy,ec,ey}};
        (void)run(external,"fused_graph_external_edge",fused_graph);
        // Two independent reductions reuse persistent scratch safely.
        fixture shared;
        auto sa=shared.add(t::dtype::f32,1,257,false),sb=shared.add(t::dtype::f32,1,257,false);
        auto sum_a=shared.add(t::dtype::f32,1,1,true),sum_b=shared.add(t::dtype::f32,1,1,true),copied=shared.add(t::dtype::f32,1,257,true);
        for(auto id:{sum_a,sum_b}){shared.p.registers[id].rank=1;shared.p.registers[id].shape={1,0,0,0};}
        for(unsigned i=0;i<257;++i){shared.f32(sa,i,0.25f);shared.f32(sb,i,-0.5f);}
        shared.p.code={{op::sum_parallel,sum_a,sa},{op::sum_parallel,sum_b,sb},{op::copy,copied,sa}};
        auto sr=run(shared,"graph_shared_scratch",graph_opts);
        check(shared.value(sr,sum_a,0)==64.25f&&shared.value(sr,sum_b,0)==-128.5f,"graph reduction results");
        // Odd token and output tails, multiple launch partitions.
        for(auto type:{t::dtype::q4_k,t::dtype::q6_k,t::dtype::q5_1,t::dtype::q8_0}){
            fixture tile;
            auto w=tile.add(type,17,256,false),a=tile.add(t::dtype::f32,5,256,false),y=tile.add(t::dtype::f32,5,17,true);
            auto fmt=t::format_of(type);
            for(unsigned k=0;k<17*256/fmt.values;++k)tile.packed_block(w,k,k+1);
            for(unsigned k=0;k<5*256;++k)tile.f32(a,k,float(int(k%13)-6)/64);
            tile.p.code={{op::matmul_quantized,y,a,w}};
            t::execution_options opts;opts.projection=t::projection_policy::tiled;opts.launch_mac_budget=4096;
            (void)run(tile,"tiled_tail",opts);
            opts.launch_mac_budget=8192;opts.projection=t::projection_policy::tiled8;
            (void)run(tile,"tiled8_tail",opts);
            opts.projection=t::projection_policy::tiled16;
            (void)run(tile,"tiled16_tail",opts);
        }
        // Explicit WMMA: inputs and decoded weights exactly representable in FP16.
        fixture wm;
        auto ww=wm.add(t::dtype::q4_k,16,256,false),wa=wm.add(t::dtype::f32,16,256,false),wy=wm.add(t::dtype::f32,16,16,true);
        for(unsigned k=0;k<16;++k)wm.packed_block(ww,k,k+1,0x1c00);
        for(unsigned k=0;k<16*256;++k)wm.f32(wa,k,float(int(k%13)-6)/64);
        wm.p.code={{op::matmul_quantized,wy,wa,ww}};
        t::execution_options tc;tc.projection=t::projection_policy::tensor_fp16;tc.launch_mac_budget=65536;
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
        CUdevice dev=0;int major=0;roots::memory::native_cuda_check(cuDeviceGet(&dev,0),"test WMMA device");
        roots::memory::native_cuda_check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,dev),"test WMMA capability");
        if(major>=7)(void)run(wm,"packed_wmma",tc);
#else
        (void)run(wm,"packed_wmma",tc);
#endif
        // Shared decoded weight tile, two independent WMMA warps.
        fixture sw;
        auto ww2=sw.add(t::dtype::q6_k,32,256,false),wa2=sw.add(t::dtype::f32,32,256,false),wy2=sw.add(t::dtype::f32,32,32,true);
        for(unsigned k=0;k<32;++k)sw.packed_block(ww2,k,k+1,0x1c00);
        for(unsigned k=0;k<32*256;++k)sw.f32(wa2,k,float(int(k%13)-6)/64);
        sw.p.code={{op::matmul_quantized,wy2,wa2,ww2}};
        tc.projection=t::projection_policy::tensor_shared;tc.launch_mac_budget=131072;
#ifdef ROOTS_TENSOR_TRANSFORMER_CUDA
        if(major>=7)(void)run(sw,"shared_wmma",tc);
#else
        (void)run(sw,"shared_wmma",tc);
#endif
        std::vector<t::ggml_tensor_metadata> md{
            {12,{256,3,1,1},{144,144,432,432},{1,0,432}},
            {0,{256,2,1,1},{4,1024,2048,2048},{2,0,2048}},
            {0,{3,2,1,1},{4,12,24,24},{3,0,24}}};
        auto lower=t::lower_ggml_subgraph(md,{{t::ggml_node_kind::mul_mat,2,0,1}});
        check(lower.code[0].code==op::matmul_quantized&&lower.code[0].a==1&&lower.code[0].b==0,"GGML projection lowering");
        md[0].nb[1]=146;rejects([&]{t::lower_ggml_subgraph(md,{{t::ggml_node_kind::mul_mat,2,0,1}});});
        std::cout<<"transformer ISA and subgraph validation passed\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
