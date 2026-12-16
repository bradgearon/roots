#include "tensor-cuda-executor.h"
#include "tensor-ggml-lowering.h"
#include "tensor-tuning-profile.h"
#ifndef ROOTS_TENSOR_PROFILE_REVISION
#define ROOTS_TENSOR_PROFILE_REVISION "unversioned"
#endif
#include <fstream>
#include <filesystem>
#include <iostream>
#include <iomanip>
#include <chrono>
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
        const bool predictive=argc==5&&std::string(argv[2])=="--predictive";
        const bool pipeline=predictive||(argc==4&&std::string(argv[2])=="--pipeline");
        const bool slots=pipeline||(argc==4&&std::string(argv[2])=="--slots");
        const bool switching=slots||(argc==4&&std::string(argv[2])=="--switch");
        const bool tiered=switching||(argc==3&&std::string(argv[2])=="--tiered");
        if(argc!=2&&!tiered&&!(argc==4&&(std::string(argv[2])=="--profile"||std::string(argv[2])=="--tune")))
            throw std::invalid_argument("usage: roots-gguf-ffn-check fixture.rffn [--profile DIR|--tune DIR|--tiered|--switch OTHER.rffn|--slots OTHER.rffn|--pipeline OTHER.rffn|--predictive B.rffn C.rffn]");
        const bool persistent=argc==4&&!switching,retune=persistent&&std::string(argv[2])=="--tune";
        if(persistent&&std::string(ROOTS_TENSOR_PROFILE_REVISION)=="unversioned")
            throw std::runtime_error("persistent tuning requires versioned CMake build");
        auto ctx=std::make_shared<native_cuda_context>();fabric mem;
        struct item{address a;uint64_t bytes;bool writable;};
        struct fixture{
            std::filesystem::path path;
            uint64_t m=0,h=0,f=0,budget=0,input_bytes=0,file_bytes=0;
            t::dtype gt{},ut{},dt{};
            t::program p;
            std::vector<item> items;
            std::vector<t::cuda_binding> bindings;
            std::vector<std::vector<float>> oracle;
            std::vector<std::string> keys;
        };
        auto load_fixture=[&](const std::filesystem::path& path){
        fixture model;model.path=path;model.file_bytes=std::filesystem::file_size(path);
        reader r(path);char magic[8];r.read(magic,8);
        if(std::memcmp(magic,"RFFN001",8))throw std::invalid_argument("fixture magic");
        const auto m=model.m=r.u32(),h=model.h=r.u32(),f=model.f=r.u32();
        const auto gt=model.gt=t::ggml_dtype(r.u32()),ut=model.ut=t::ggml_dtype(r.u32()),dt=model.dt=t::ggml_dtype(r.u32());
        uint32_t eb=r.u32();float epsilon;std::memcpy(&epsilon,&eb,4);
        if(!m||m>128||!h||!f||h>t::max_work/f||m>t::max_work/std::max(h,f)||
           !t::is_quantized(gt)||!t::is_quantized(ut)||!t::is_quantized(dt)||!std::isfinite(epsilon)||epsilon<=0)
            throw std::invalid_argument("fixture geometry");
        auto& p=model.p;p.work_budget=t::max_program_work;
        auto& budget=model.budget;
        auto& items=model.items;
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
        if(!tiered)mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),budget);
        auto& bindings=model.bindings;
        auto& oracle=model.oracle;
        for(size_t j=0;j<items.size();++j){
            auto& i=items[j];
            if(!tiered){i.a=mem.allocate("gpu",i.bytes);bindings.push_back({j+1,i.a,i.bytes,i.writable});}
            if(!i.writable){
                model.input_bytes+=i.bytes;
                if(tiered){
                    if(i.bytes>r.remaining||!r.in.seekg(static_cast<std::streamoff>(i.bytes),std::ios::cur))
                        throw std::runtime_error("fixture weight extent");
                    r.remaining-=i.bytes;continue;
                }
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
        return model;
        };
        auto a=load_fixture(std::filesystem::u8path(argv[1]));
        std::optional<fixture> other,third;
        if(switching){
            const auto second=std::filesystem::u8path(argv[3]);
            if(std::filesystem::equivalent(a.path,second))throw std::invalid_argument("switch requires distinct fixtures");
            other.emplace(load_fixture(second));
            if(predictive){
                const auto path=std::filesystem::u8path(argv[4]);
                if(std::filesystem::equivalent(a.path,path)||std::filesystem::equivalent(second,path))
                    throw std::invalid_argument("predictive requires three distinct fixtures");
                third.emplace(load_fixture(path));
            }
        }
        // One executor for the entire benchmark lifetime. Module caches,
        // instruction storage and reduction scratch survive model switches.
        t::cuda_executor exec(ctx);
        auto run=[&](fixture& model,fabric& mem,const std::vector<t::cuda_binding>& bindings,const char* phase,bool expect_replay=false){
        const auto m=model.m,h=model.h,f=model.f;
        const auto gt=model.gt,ut=model.ut,dt=model.dt;
        auto& items=model.items;auto& oracle=model.oracle;auto& p=model.p;
        const char* names[]={"norm","gate_product","up","down","residual"};
        auto scheduled=t::schedule_subgraph(p);
        int major=0,minor=0,driver=0;CUdevice device;CUuuid uuid{};
        {
            native_cuda_context::scope scope(*ctx);
            native_cuda_check(cuCtxGetDevice(&device),"profile device");
            native_cuda_check(cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,device),"profile major");
            native_cuda_check(cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,device),"profile minor");
            native_cuda_check(cuDeviceGetUuid(&uuid,device),"profile UUID");
            native_cuda_check(cuDriverGetVersion(&driver),"profile driver");
        }
        std::ostringstream hardware;
        hardware<<driver<<":"<<CUDA_VERSION<<":"<<major<<":"<<minor<<":"<<(std::getenv("ROOTS_TENSOR_AOT_DIR")?1:0)<<":";
        for(unsigned char c:uuid.bytes)hardware<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(c);
        const auto key=t::tuning_key(scheduled,hardware.str(),ROOTS_TENSOR_PROFILE_REVISION);
        auto measure=[&](t::profile_choice choice,bool paired=false){
            auto opts=t::profile_options(choice);bool graph=opts.graph;
            if(paired){opts.grouped_pair_values=true;opts.grouped_warp_reduction=true;}
            std::vector<double> warm;
            for(unsigned trial=0;trial<4;++trial){
                // Prevent stale outputs from making a missing write look
                // correct. Explicit host setup is outside execution timing.
                for(size_t j=5;j<items.size();++j){
                    std::vector<float> poison(oracle[j-5].size(),std::numeric_limits<float>::quiet_NaN());
                    mem.upload(items[j].a,poison.data(),host_size(items[j].bytes));
                }
                auto stats=exec.execute(mem,scheduled,bindings,t::cuda_route::compiled,true,opts);
                if(stats.payload_h2d||stats.payload_d2h||(graph&&(trial||expect_replay)&&stats.graph_hits!=1)||
                    (paired&&(stats.grouped_paired_decodes!=1||stats.grouped_projection_chunks!=
                        (f+std::min<uint64_t>(opts.launch_mac_budget/(2*h),1u<<20)-1)/
                        std::min<uint64_t>(opts.launch_mac_budget/(2*h),1u<<20))))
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
                        <<" strategy="<<t::profile_graph_name(choice.graph)<<" projection="<<t::profile_projection_name(choice.projection)
                        <<" max_abs="<<max_abs<<" relative_l2="<<std::sqrt(sse/std::max(denom,1e-30))<<" mismatches="<<bad<<std::endl;
                    if(bad)throw std::runtime_error("GGUF FFN reference mismatch");
                }
                std::cout<<"gguf_ffn phase="<<phase<<" graph="<<graph<<" trial="<<trial<<" kernel_ms="<<stats.kernel_ms<<" wall_ms="<<stats.wall_ms
                    <<" strategy="<<t::profile_graph_name(choice.graph)<<" projection="<<t::profile_projection_name(choice.projection)
                    <<" paired="<<paired<<" grouped_chunks="<<stats.grouped_projection_chunks
                    <<" launches="<<stats.launches<<" graph_hits="<<stats.graph_hits<<" fused_groups="<<stats.graph_fused_groups
                    <<" tile4="<<stats.tile4<<" tile8="<<stats.tile8<<" tile16="<<stats.tile16
                    <<" aot_loads="<<stats.aot_loads<<" ptx_loads="<<stats.ptx_loads<<" aot_misses="<<stats.aot_misses
                    <<" payload_h2d=0 payload_d2h=0 validated=yes"<<std::endl;
                if(trial)warm.push_back(stats.wall_ms);
            }
            std::sort(warm.begin(),warm.end());choice.median_wall_ms=warm.at(1);
            std::cout<<"candidate="<<t::profile_projection_name(choice.projection)<<" paired="<<paired<<" strategy="<<t::profile_graph_name(choice.graph)
                <<" median_wall_ms="<<choice.median_wall_ms<<" qualified=yes"<<std::endl;
            return choice;
        };
        if(!persistent){
            for(auto strategy:{t::graph_policy::ordinary,t::graph_policy::concurrent,t::graph_policy::fused})
                (void)measure({t::projection_policy::automatic,strategy,1});
            if(m==1&&gt==t::dtype::q6_k&&ut==t::dtype::q6_k&&2*h<=t::execution_options{}.launch_mac_budget){
                (void)measure({t::projection_policy::automatic,t::graph_policy::ordinary,1},true);
                (void)measure({t::projection_policy::automatic,t::graph_policy::fused,1},true);
            }
        }else{
            t::tuning_profiles profiles(std::filesystem::u8path(argv[3]));
            auto cached=retune?std::optional<t::profile_choice>{}:profiles.load(key);
            if(cached){
                auto result=measure(*cached); // revalidate every intermediate on this fixture
                std::cout<<"profile_hit=yes projection="<<t::profile_projection_name(result.projection)
                    <<" strategy="<<t::profile_graph_name(result.graph)<<" median_wall_ms="<<result.median_wall_ms<<std::endl;
            }else{
                // The FFN fixture owns disjoint writable scratch and immutable
                // inputs, so repeating candidates is safe. No generic
                // stateful graph autotuning or KV-cache mutation.
                std::vector<t::profile_choice> candidates;
                for(auto strategy:{t::graph_policy::ordinary,t::graph_policy::concurrent,t::graph_policy::fused})
                    candidates.push_back({t::projection_policy::automatic,strategy,1});
                std::vector<t::projection_policy> policies;
                if(m==1){
                    policies.push_back(t::projection_policy::generic);
                    auto specialized=[](t::dtype x){return x==t::dtype::q4_k||x==t::dtype::q6_k;};
                    if(specialized(gt)&&specialized(ut)&&specialized(dt))policies.push_back(t::projection_policy::specialized_gemv);
                }else{
                    policies.push_back(t::projection_policy::tiled);
                    if(major>=7){policies.push_back(t::projection_policy::tiled8);policies.push_back(t::projection_policy::tiled16);}
                }
                for(auto policy:policies)for(auto strategy:{t::graph_policy::ordinary,t::graph_policy::concurrent})
                    candidates.push_back({policy,strategy,1});
                std::optional<t::profile_choice> best;
                for(auto candidate:candidates){
                    auto measured=measure(candidate);
                    if(!best||measured.median_wall_ms<best->median_wall_ms)best=measured;
                }
                profiles.save(key,*best);
                std::cout<<"profile_saved=yes projection="<<t::profile_projection_name(best->projection)
                    <<" strategy="<<t::profile_graph_name(best->graph)<<" median_wall_ms="<<best->median_wall_ms<<std::endl;
            }
        }
        };
        if(!tiered){run(a,mem,a.bindings,"resident");exec.clear_graphs();for(auto& i:a.items)mem.release(i.a);return 0;}
        const auto input_bytes=a.input_bytes;
        const auto other_bytes=other?other->input_bytes:0;
        const auto third_bytes=third?third->input_bytes:0;
        if(other_bytes>UINT64_MAX-input_bytes||third_bytes>UINT64_MAX-input_bytes-other_bytes)
            throw std::length_error("RAM budget overflow");
        const auto ram_budget=input_bytes+other_bytes+third_bytes;
        auto weight_budget=std::max(input_bytes,other_bytes);
        auto scratch_reserve=std::max(a.budget-input_bytes,other?other->budget-other_bytes:uint64_t(0));
        std::vector<bytes> capacities;
        if(slots){
            // One reusable allocation per logical binding, large enough
            // for either shape. Different shapes can have different maxima.
            weight_budget=0;scratch_reserve=0;
            for(size_t j=0;j<a.items.size();++j){
                auto n=std::max(a.items[j].bytes,other->items[j].bytes);
                if(third)n=std::max(n,third->items[j].bytes);
                capacities.push_back(n);
                auto& total=j<5?weight_budget:scratch_reserve;
                if(n>UINT64_MAX-total)throw std::length_error("slot capacity overflow");
                total+=n;
            }
        }
        if(pipeline){
            if(weight_budget>UINT64_MAX/2||scratch_reserve>UINT64_MAX/2)
                throw std::length_error("pipeline slot budget");
            weight_budget*=2;scratch_reserve*=2;
        }
        std::cout<<"gguf_cache ram_budget="<<ram_budget<<" weight_budget="<<weight_budget
            <<" scratch_reserve="<<scratch_reserve<<" a_bytes="<<input_bytes<<" b_bytes="<<other_bytes
            <<" c_bytes="<<third_bytes<<" persistent_executor=yes"<<std::endl;
        auto engine=std::make_shared<native_cuda_engine>(ctx);
        using tier=tiered_residency::tier;
        tiered_residency cache("ram",std::make_shared<native_cuda_provider>(ctx,true),ram_budget,
            "gpu",std::make_shared<native_cuda_provider>(ctx,false),weight_budget,32,
            [engine](fabric& f,const address& a,const address& b,bytes n){return engine->promote(f,a,b,n);},scratch_reserve);
        auto register_fixture=[&](fixture& model,const std::string& version){
        const auto path=model.path;const auto file_bytes=model.file_bytes;
        cache.register_source(version,file_bytes,[path,file_bytes](fabric& f,const std::string& hw,bytes off,bytes n){
            if(std::filesystem::file_size(path)!=file_bytes)throw std::runtime_error("fixture changed");
            std::ifstream in(path,std::ios::binary);
            if(!in||!in.seekg(static_cast<std::streamoff>(off)))throw std::runtime_error("fixture seek");
            auto a=f.allocate(hw,n);
            try{
                f.with_allocation(a,n,[&](allocation& b,bytes o,bytes k){
                    auto* dst=static_cast<char*>(b.mapped_write(o,k));
                    if(!dst||!in.read(dst,static_cast<std::streamsize>(k)))throw std::runtime_error("fixture pinned read");
                    b.finish_mapped_write();
                });return a;
            }catch(...){f.release(a);throw;}
        }).get();
        uint64_t offset=36;
        for(size_t j=0;j<5;++j){
            model.keys.push_back(version+":input:"+std::to_string(j));
            cache.register_region(model.keys.back(),version,offset,model.items[j].bytes,j).get();offset+=model.items[j].bytes;
        }
        };
        register_fixture(a,"fixture:a");
        if(other)register_fixture(*other,"fixture:b");
        if(third)register_fixture(*third,"fixture:c");
        if(pipeline){
            using clock=std::chrono::steady_clock;
            auto keys=a.keys;keys.insert(keys.end(),other->keys.begin(),other->keys.end());
            if(third)keys.insert(keys.end(),third->keys.begin(),third->keys.end());
            auto begin=clock::now();
            cache.use_many(keys,tier::ram,[&](fabric& f,const std::vector<tiered_residency::region_view>& v){
                const auto ram_ms=std::chrono::duration<double,std::milli>(clock::now()-begin).count();
                native_cuda_context::scope scope(*ctx);
                CUstream copy=nullptr;CUevent origin=nullptr,copy_end=nullptr;
                std::array<std::vector<address>,2> buffers;
                for(auto& b:buffers)b.reserve(capacities.size());
                auto retire=[&]{
                    if(copy&&cuStreamSynchronize(copy)!=CUDA_SUCCESS)std::abort();
                    try{exec.clear_graphs();}catch(...){std::abort();}
                    if(origin)(void)cuEventDestroy(origin);
                    if(copy_end)(void)cuEventDestroy(copy_end);
                    if(copy)(void)cuStreamDestroy(copy);
                    for(auto& b:buffers)for(auto addr:b)f.release(addr);
                };
                try{
                    native_cuda_check(cuStreamCreate(&copy,CU_STREAM_NON_BLOCKING),"FFN pipeline copy stream");
                    native_cuda_check(cuEventCreate(&origin,0),"FFN pipeline copy begin");
                    native_cuda_check(cuEventCreate(&copy_end,0),"FFN pipeline copy end");
                    for(auto& b:buffers)for(auto n:capacities)b.push_back(f.allocate("gpu",n));
                    // Both banks and every pinned source are owned by this
                    // exclusive queue callback until BOTH streams retire.
                    // The copy submission releases the Fabric mutex before
                    // compute acquires it; no other owner job can mutate
                    // these allocations. Only the inactive bank is written.
                    auto submit_copy=[&](fixture& model,size_t bank){
                        const size_t offset=&model==&a?0:&model==&*other?5:10;
                        std::vector<fabric::native_binding> native;
                        for(size_t j=0;j<5;++j){
                            const auto& src=v.at(offset+j);
                            if(src.length!=model.items[j].bytes)throw std::runtime_error("pipeline extent");
                            native.push_back({src.location,src.length,false});
                            native.push_back({buffers[bank][j],src.length,true});
                        }
                        f.with_allocations(native,[&](const std::vector<fabric::native_span>& spans){
                            native_cuda_check(cuEventRecord(origin,copy),"FFN copy begin");
                            native_cuda_check(cuEventSynchronize(origin),"FFN timeline origin");
                            for(size_t j=0;j<5;++j){
                                const auto& s=spans[2*j];const auto& t=spans[2*j+1];
                                auto* host=dynamic_cast<native_cuda_ram*>(s.data);
                                auto* gpu=dynamic_cast<native_cuda_buffer*>(t.data);
                                if(!host||!gpu||host->context()!=ctx.get()||gpu->context()!=ctx.get())
                                    throw std::runtime_error("FFN pipeline provider");
                                native_cuda_check(cuMemcpyHtoDAsync(gpu->native_range(t.offset,t.length),
                                    host->mapped_write(s.offset,s.length),host_size(s.length),copy),"FFN pipeline copy");
                            }
                            native_cuda_check(cuEventRecord(copy_end,copy),"FFN copy publication");
                        });
                    };
                    auto wait_copy=[&]{
                        native_cuda_check(cuEventSynchronize(copy_end),"FFN copy retirement");
                        float ms=0;native_cuda_check(cuEventElapsedTime(&ms,origin,copy_end),"FFN copy elapsed");
                        return double(ms);
                    };
                    auto prepare=[&](fixture& model,size_t bank){
                        std::vector<t::cuda_binding> bindings;bindings.reserve(model.items.size());
                        for(size_t j=0;j<model.items.size();++j){
                            const auto& i=model.items[j];
                            bindings.push_back({j+1,buffers[bank][j],i.bytes,i.writable});
                            if(i.writable){
                                std::vector<float> poison(host_size(i.bytes/4),std::numeric_limits<float>::quiet_NaN());
                                f.upload(buffers[bank][j],poison.data(),host_size(i.bytes));
                            }
                        }
                        return bindings;
                    };
                    auto execute=[&](fixture& model,const std::vector<t::cuda_binding>& bindings,CUevent timeline){
                        auto opts=t::profile_options({t::projection_policy::automatic,t::graph_policy::fused,1});
                        if(model.m==1&&model.gt==t::dtype::q6_k&&model.ut==t::dtype::q6_k&&2*model.h<=opts.launch_mac_budget){
                            opts.grouped_pair_values=true;opts.grouped_warp_reduction=true;
                        }else opts=t::profile_options({t::projection_policy::automatic,t::graph_policy::concurrent,1});
                        auto stats=exec.execute(f,t::schedule_subgraph(model.p),bindings,t::cuda_route::compiled,true,opts,timeline);
                        if(stats.payload_h2d||stats.payload_d2h)throw std::runtime_error("pipeline payload transfer");
                        return stats;
                    };
                    auto validate=[&](fixture& model,size_t bank){
                        for(size_t j=5;j<model.items.size();++j){
                            const auto& ref=model.oracle[j-5];std::vector<float> actual(ref.size());
                            f.download(buffers[bank][j],actual.data(),host_size(model.items[j].bytes));
                            for(size_t k=0;k<ref.size();++k)
                                if(!std::isfinite(actual[k])||std::abs(double(actual[k])-ref[k])>0.003*(1+std::abs(ref[k])))
                                    throw std::runtime_error("pipeline FFN oracle mismatch");
                        }
                    };
                    // Warm each model on each bank; this creates at most
                    // four graphs and keeps the measured paths identical.
                    std::vector<fixture*> models{&a,&*other};
                    if(third)models.push_back(&*third);
                    for(auto* model:models)for(size_t bank=0;bank<2;++bank){
                        submit_copy(*model,bank);(void)wait_copy();
                        auto bindings=prepare(*model,bank);
                        (void)execute(*model,bindings,nullptr);validate(*model,bank);
                    }
                    std::cout<<"gguf_pipeline ram_acquire_ms="<<ram_ms<<" ram_bytes="<<ram_budget
                        <<" slot_bytes="<<weight_budget+scratch_reserve<<" warm_graph_candidates="<<2*models.size()<<std::endl;
                    // Three sources and two banks force genuine misses,
                    // while immediate repeats and interleaved requests
                    // exercise both same-bank and alternate-bank hits.
                    const std::vector<fixture*> sequence=predictive?
                        std::vector<fixture*>{&a,&*other,&a,&*third,&a,&*other,&*other,&*third,&a,&*third,&*other,&a}:
                        std::vector<fixture*>{&a,&*other,&*other,&a,&a,&*other,&*other,&a};
                    uint64_t forced_bytes=0;for(auto* model:sequence)forced_bytes+=model->input_bytes;
                    uint64_t serial_resident_bytes=0;size_t serial_hits=0;
                    for(bool resident:{false,true}){
                        if(resident&&!predictive)continue;
                        for(bool overlap:{false,true}){
                            // Reset logical residency between controls,
                            // regardless of physical bytes left by warmup.
                            std::array<fixture*,2> contents{nullptr,nullptr};
                            size_t bank=0,hits=0,copies=1;
                            double total=0,copy_ms=0,compute_ms=0,overlap_ms=0;uint64_t copied=0;
                            auto initial=clock::now();
                            submit_copy(*sequence[0],bank);copy_ms+=wait_copy();
                            contents[bank]=sequence[0];
                            total+=std::chrono::duration<double,std::milli>(clock::now()-initial).count();
                            copied+=sequence[0]->input_bytes;
                            for(size_t step=0;step<sequence.size();++step){
                                auto& model=*sequence[step];
                                if(contents[bank]!=&model)throw std::runtime_error("pipeline active slot identity");
                                auto bindings=prepare(model,bank);
                                auto* next=step+1<sequence.size()?sequence[step+1]:nullptr;
                                size_t next_bank=1-bank;
                                bool hit=false;
                                if(next&&resident){
                                    if(contents[bank]==next){next_bank=bank;hit=true;}
                                    else if(contents[1-bank]==next){next_bank=1-bank;hit=true;}
                                }
                                const bool missing=next&&!hit;
                                const auto start=clock::now();
                                if(missing&&overlap){contents[next_bank]=nullptr;submit_copy(*next,next_bank);}
                                auto stats=execute(model,bindings,missing&&overlap?origin:nullptr);
                                if(stats.graph_hits!=1||stats.aot_loads||stats.ptx_loads)
                                    throw std::runtime_error("pipeline warm graph contract");
                                if(missing&&!overlap){contents[next_bank]=nullptr;submit_copy(*next,next_bank);}
                                double transfer=0,intersection=0;
                                if(missing){
                                    transfer=wait_copy();contents[next_bank]=next;
                                    copied+=next->input_bytes;copy_ms+=transfer;++copies;
                                    if(overlap)intersection=std::max(0.0,std::min(transfer,stats.timeline_end_ms)-
                                        std::max(0.0,stats.timeline_start_ms));
                                }else if(hit)++hits;
                                const auto wall=std::chrono::duration<double,std::milli>(clock::now()-start).count();
                                total+=wall;compute_ms+=stats.kernel_ms;overlap_ms+=intersection;
                                validate(model,bank);
                                std::cout<<"gguf_pipeline_step resident="<<resident<<" overlap="<<overlap<<" step="<<step
                                    <<" bank="<<bank<<" model="<<(&model==&a?"a":&model==&*other?"b":"c")
                                    <<" next_hit="<<hit<<" wall_ms="<<wall<<" copy_ms="<<transfer<<" kernel_ms="<<stats.kernel_ms
                                    <<" timeline_overlap_ms="<<intersection<<" graph_hits="<<stats.graph_hits
                                    <<" validated=yes"<<std::endl;
                                bank=next_bank;
                            }
                            if(copies+hits!=sequence.size()||(!resident&&(hits||copied!=forced_bytes)))
                                throw std::runtime_error("pipeline byte contract");
                            if(resident){
                                // Independent fixed-sequence oracle:
                                // Validate exact totals in addition to comparing
                                // serial and overlapping residency policies.
                                const auto expected=3*input_bytes+3*other_bytes+2*third_bytes;
                                if(hits!=4||copied!=expected)throw std::runtime_error("predictive residency contract");
                                if(!overlap){serial_resident_bytes=copied;serial_hits=hits;}
                                else if(copied!=serial_resident_bytes||hits!=serial_hits)
                                    throw std::runtime_error("predictive control mismatch");
                            }
                            std::cout<<"gguf_pipeline_summary resident="<<resident<<" overlap="<<overlap<<" wall_ms="<<total
                                <<" copy_ms="<<copy_ms<<" kernel_ms="<<compute_ms<<" timeline_overlap_ms="<<overlap_ms
                                <<" promoted_bytes="<<copied<<" copies="<<copies<<" residency_hits="<<hits
                                <<" executions="<<sequence.size()<<" validated=yes"<<std::endl;
                        }
                    }
                }catch(...){retire();throw;}
                retire();
            }).get();
            const auto m=cache.stats().get();
            if(m.source_bytes!=ram_budget||m.ram_bytes!=ram_budget||m.ram_evictions||m.device_bytes||m.promoted_bytes)
                throw std::runtime_error("pipeline RAM contract");
            std::cout<<"gguf pipeline validated=yes source_bytes="<<m.source_bytes<<" ram_evictions="<<m.ram_evictions<<std::endl;
            return 0;
        }
        if(slots){
            using clock=std::chrono::steady_clock;
            auto keys=a.keys;keys.insert(keys.end(),other->keys.begin(),other->keys.end());
            auto begin=clock::now();
            // Own both RAM working sets and all GPU slots within one
            // exclusive callback. No borrowed address escapes the job.
            cache.use_many(keys,tier::ram,[&](fabric& f,const std::vector<tiered_residency::region_view>& v){
                const auto ram_acquire_ms=std::chrono::duration<double,std::milli>(clock::now()-begin).count();
                std::vector<address> buffers;buffers.reserve(capacities.size());
                fixture* active=nullptr;
                auto execute_slot=[&](fixture& model,size_t offset,const char* label,bool replay){
                    const auto start=clock::now();
                    const auto before=engine->stats();
                    const bool reload=active!=&model;
                    if(reload){
                        // Previous execution is synchronous. Graphs only
                        // retain addresses, so contents may now change.
                        active=nullptr;
                        for(size_t j=0;j<5;++j){
                            if(v.at(offset+j).length!=model.items[j].bytes)
                                throw std::runtime_error("slot input extent");
                            engine->promote(f,v.at(offset+j).location,buffers[j],model.items[j].bytes);
                        }
                        active=&model;
                    }
                    std::vector<t::cuda_binding> bindings;bindings.reserve(buffers.size());
                    for(size_t j=0;j<buffers.size();++j){
                        model.items[j].a=buffers[j];
                        bindings.push_back({j+1,buffers[j],model.items[j].bytes,model.items[j].writable});
                    }
                    const auto acquisition=std::chrono::duration<double,std::milli>(clock::now()-start).count();
                    const auto after=engine->stats();
                    const auto copied=after.promoted-before.promoted;
                    if(copied!=(reload?model.input_bytes:0))throw std::runtime_error("slot promotion contract");
                    run(model,f,bindings,label,replay);
                    std::cout<<"gguf_slot phase="<<label<<" acquire_ms="<<acquisition
                        <<" transfer_bytes="<<copied<<" transfer_ms="<<after.transfer_ms-before.transfer_ms
                        <<" stable_bindings=yes expected_replay="<<replay
                        <<" slot_bytes="<<weight_budget+scratch_reserve<<std::endl;
                };
                try{
                    for(auto n:capacities)buffers.push_back(f.allocate("gpu",n));
                    std::cout<<"gguf_slot ram_acquire_ms="<<ram_acquire_ms<<" ram_bytes="<<ram_budget<<std::endl;
                    execute_slot(a,0,"slot_a_first",false);
                    execute_slot(a,0,"slot_a_hot",true);
                    execute_slot(*other,5,"slot_b_first",false);
                    execute_slot(*other,5,"slot_b_hot",true);
                    execute_slot(a,0,"slot_a_return",true);
                    execute_slot(*other,5,"slot_b_return",true);
                    if(engine->stats().promoted!=2*ram_budget)
                        throw std::runtime_error("slot total promotion contract");
                }catch(...){
                    try{exec.clear_graphs();}catch(...){std::abort();}
                    for(auto addr:buffers)f.release(addr);
                    throw;
                }
                // All graph instances must be destroyed before the
                // stable addresses are released, including on failure.
                try{exec.clear_graphs();}catch(...){std::abort();}
                for(auto addr:buffers)f.release(addr);
            }).get();
            const auto m=cache.stats().get();
            if(m.source_bytes!=ram_budget||m.ram_bytes!=ram_budget||m.ram_evictions||m.device_bytes||m.promoted_bytes)
                throw std::runtime_error("slot RAM retention contract");
            std::cout<<"gguf slots validated=yes source_bytes="<<m.source_bytes
                <<" promoted_bytes="<<engine->stats().promoted<<" ram_evictions="<<m.ram_evictions<<std::endl;
            return 0;
        }
        auto phase=[&](fixture& model,const char* label){
            auto& items=model.items;const auto& keys=model.keys;
            using clock=std::chrono::steady_clock;
            const auto begin=clock::now();
            const auto ingress_before=engine->stats();
            double acquire_ms=0;
            cache.use_many(keys,tier::device,[&](fabric& f,const std::vector<tiered_residency::region_view>& v){
                acquire_ms=std::chrono::duration<double,std::milli>(clock::now()-begin).count();
                std::vector<t::cuda_binding> b;std::vector<address> scratch;
                b.reserve(items.size());scratch.reserve(items.size()-v.size());
                try{
                    for(size_t j=0;j<items.size();++j){
                        if(j<v.size()){
                            if(v[j].length!=items[j].bytes)throw std::runtime_error("fixture binding extent");
                            items[j].a=v[j].location;
                        }
                        else{items[j].a=f.allocate("gpu",items[j].bytes);scratch.push_back(items[j].a);}
                        b.push_back({j+1,items[j].a,items[j].bytes,items[j].writable});
                    }
                    run(model,f,b,label);
                }catch(...){
                    // If synchronization fails, do not release scratch
                    // explicitly while native work may still reference it.
                    exec.clear_graphs();
                    for(auto a:scratch)f.release(a);
                    throw;
                }
                exec.clear_graphs();
                for(auto a:scratch)f.release(a);
            }).get();
            const double phase_ms=std::chrono::duration<double,std::milli>(clock::now()-begin).count();
            auto m=cache.stats().get();
            const auto ingress_after=engine->stats();
            const double transfer_ms=ingress_after.transfer_ms-ingress_before.transfer_ms;
            const auto transferred=ingress_after.promoted-ingress_before.promoted;
            std::cout<<"gguf_residency phase="<<label
                <<" acquire_ms="<<acquire_ms<<" phase_ms="<<phase_ms
                <<" transfer_ms="<<transfer_ms<<" transfer_bytes="<<transferred
                <<" transfer_GBps="<<(transfer_ms>0?transferred/transfer_ms/1e6:0)<<" source_bytes="<<m.source_bytes
                <<" promoted_bytes="<<m.promoted_bytes<<" ram_bytes="<<m.ram_bytes
                <<" device_bytes="<<m.device_bytes<<" device_hits="<<m.device_hits
                <<" provider_copy_bytes="<<m.provider_copy_bytes
                <<" device_evictions="<<m.device_evictions<<" ram_evictions="<<m.ram_evictions<<std::endl;
            return m;
        };
        auto cold=phase(a,"cold"),hot=phase(a,"hot");
        if(cold.source_bytes!=input_bytes||cold.promoted_bytes!=input_bytes||
            hot.source_bytes!=cold.source_bytes||hot.promoted_bytes!=cold.promoted_bytes||
            hot.device_hits!=cold.device_hits+a.keys.size())throw std::runtime_error("hot residency contract");
        if(other){
            // A smaller working set may coexist with some of the larger one.
            // Assert byte accounting without requiring unnecessary evictions.
            auto b=phase(*other,"b_cold"),bh=phase(*other,"b_hot");
            if(b.source_bytes!=ram_budget||b.promoted_bytes!=ram_budget||
                !b.device_evictions||b.ram_evictions||
                bh.source_bytes!=b.source_bytes||bh.promoted_bytes!=b.promoted_bytes||
                bh.device_hits!=b.device_hits+other->keys.size())
                throw std::runtime_error("switch B residency contract");
            auto a2=phase(a,"a_return"),b2=phase(*other,"b_return");
            const auto ap=a2.promoted_bytes-bh.promoted_bytes;
            const auto bp=b2.promoted_bytes-a2.promoted_bytes;
            if(a2.source_bytes!=ram_budget||b2.source_bytes!=ram_budget||
                !ap||ap>input_bytes||!bp||bp>other_bytes||
                b2.provider_copy_bytes!=b2.promoted_bytes||
                a2.device_evictions<=bh.device_evictions||b2.device_evictions<=a2.device_evictions||
                b2.ram_evictions||b2.ram_bytes!=ram_budget||b2.device_bytes>weight_budget)
                throw std::runtime_error("switch retained RAM contract");
            // Preserve exact full-eviction acceptance for equal byte sizes.
            if(input_bytes==other_bytes&&(ap!=input_bytes||bp!=other_bytes||
                b2.device_evictions!=3*a.keys.size()||b2.device_bytes!=weight_budget))
                throw std::runtime_error("equal-size switch contract");
            std::cout<<"gguf switch validated=yes"<<std::endl;return 0;
        }
        cache.trim(tier::device).get();
        auto warm=phase(a,"ram_repromotion");
        if(warm.source_bytes!=cold.source_bytes||warm.promoted_bytes!=2*input_bytes||
            warm.provider_copy_bytes!=2*input_bytes)throw std::runtime_error("RAM repromotion contract");
        std::cout<<"gguf tiered residency validated=yes"<<std::endl;return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
