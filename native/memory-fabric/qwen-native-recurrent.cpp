// Resident, single-token Qwen decoder session. Binary stdio protocol RQT1.
// No GGML inference or external server. Host supplies projected embeddings;
// hidden/logits are returned for the initial integration controller.
#include "tensor-audio.h"
#include "tensor-cuda-executor.h"
#include "tensor-ggml-lowering.h"
#include "gguf-cuda-range-loader.h"
#include "tensor-projection-group.h"
#include <fstream>
#include <iostream>
#include <chrono>
#include <numeric>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
using namespace roots::memory;
namespace t=compute::tensor;
namespace a=t::audio;
static void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
struct reader{
    std::ifstream f;uint64_t remaining;
    explicit reader(const std::filesystem::path& p):f(p,std::ios::binary),remaining(std::filesystem::file_size(p)){require(bool(f),"open Qwen session plan");}
    void read(void* p,uint64_t n){require(n<=remaining&&bool(f.read(static_cast<char*>(p),std::streamsize(n))),"truncated Qwen session plan");remaining-=n;}
    uint32_t u32(){unsigned char b[4];read(b,4);return uint32_t(b[0])|uint32_t(b[1])<<8|uint32_t(b[2])<<16|uint32_t(b[3])<<24;}
    uint64_t u64(){uint64_t lo=u32();return lo|(uint64_t(u32())<<32);}
    float scalar(){uint32_t b=u32();float x;std::memcpy(&x,&b,4);return x;}
    std::vector<float> floats(uint64_t n){std::vector<float> v(host_size(n));read(v.data(),n*4);for(float x:v)require(std::isfinite(x),"nonfinite session constant");return v;}
};
struct object{
    uint64_t bytes,offset=0;bool source=false,writable=false;
    std::vector<float> initial;address allocation{};
    struct source_part{uint64_t file_offset,length,dest_offset;};
    std::vector<source_part> parts;
};
int main(int argc,char** argv){
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
    try{
        require(argc==3,"usage: roots-qwen-native-recurrent MODEL PLAN");
        auto model=std::filesystem::u8path(argv[1]);auto size=std::filesystem::file_size(model);
        reader r(std::filesystem::u8path(argv[2]));char magic[8];r.read(magic,8);
        require(!std::memcmp(magic,"RFQREC1",8),"session magic");
        const uint64_t capacity=r.u32(),d=r.u32(),ff=r.u32(),nq=r.u32(),nk=r.u32(),hd=r.u32(),layers=r.u32(),vocab=r.u32(),heads=r.u32();
        const float eps=r.scalar(),theta=r.scalar();
        require(capacity>=heads+1&&capacity<=2048&&d&&d<=4096&&ff&&ff<=32768&&nq&&nq<=64&&nk&&nk<=nq&&nq%nk==0&&hd&&hd<=256&&hd%2==0&&layers&&layers<=48&&vocab&&vocab<=65536&&heads>=1&&heads<=15&&std::isfinite(eps)&&eps>0&&std::isfinite(theta)&&theta>0,"session geometry");
        const uint64_t qw=nq*hd,kw=nk*hd;
        t::program p;p.register_budget=t::max_batch_registers;p.work_budget=t::max_program_work;
        std::vector<object> objects;
        auto allocate=[&](t::dtype type,uint64_t nr,uint64_t nc,std::vector<float> data={},bool rank1=false,bool source=false,uint64_t offset=0){
            require(p.registers.size()<p.register_budget&&nr&&nc&&nr<=t::max_work/nc,"session allocation geometry");
            auto bytes=t::storage_bytes(type,nr*nc);auto id=uint16_t(p.registers.size());
            bool writable=!source&&data.empty();
            require(source||writable||data.size()==nr*nc,"session input geometry");
            p.registers.push_back({{objects.size()+1,0,bytes},type,uint8_t(rank1?1:2),
                rank1?std::array<uint64_t,4>{nc,0,0,0}:std::array<uint64_t,4>{nr,nc,0,0}});
            objects.push_back({bytes,offset,source,writable,std::move(data)});return id;
        };
        auto out=[&](uint64_t nr,uint64_t nc){return allocate(t::dtype::f32,nr,nc);};
        auto norm=[&](uint16_t input,uint64_t nr,uint64_t nc){
            auto weight=allocate(t::dtype::f32,1,nc,r.floats(nc),true),dest=out(nr,nc);
            a::emit(p,t::op::rmsnorm,dest,input,weight,eps);return dest;
        };
        const bool group_q8=[]{
            auto v=std::getenv("ROOTS_AUDIO_GROUP_Q8");return v&&std::string(v)=="1";
        }();
        const auto enabled=[](const char* key){auto v=std::getenv(key);return v&&std::string(v)=="1";};
        const bool fuse_gate=enabled("ROOTS_AUDIO_FUSE_SWIGLU");
        const bool frame_graph=enabled("ROOTS_AUDIO_FRAME_GRAPH")&&heads==15&&vocab==2048;
        const bool combined_talker=enabled("ROOTS_AUDIO_COMBINED_TALKER")&&heads==1;
        const bool profile_frames=enabled("ROOTS_AUDIO_PROFILE_FRAMES");
        struct projection_source{t::dtype type;uint64_t rows,offset,length;};
        auto read_projection=[&](uint16_t input,uint64_t n){
            auto k=t::reg(p,input).shape[1];
            auto type=t::ggml_dtype(r.u32());auto offset=r.u64(),bytes=r.u64();
            require((type==t::dtype::f32||type==t::dtype::f16||type==t::dtype::q8_0)&&bytes==t::storage_bytes(type,n*k)&&(!t::is_quantized(type)||k%32==0),"session projection format");
            check_range(size,offset,bytes);
            return projection_source{type,n,offset,bytes};
        };
        auto emit_projection=[&](uint16_t input,projection_source src){
            auto iv=t::reg(p,input);auto k=iv.shape[1],m=iv.shape[0];
            auto w=allocate(src.type,src.rows,k,{},false,true,src.offset),dest=out(m,src.rows);
            auto op=src.type==t::dtype::f16?t::op::matmul_f16_weight:src.type==t::dtype::f32?t::op::matmul_f32_t:t::op::matmul_quantized;
            a::emit(p,op,dest,input,w);return dest;
        };
        auto projection=[&](uint16_t input,uint64_t n){return emit_projection(input,read_projection(input,n));};
        auto projection_group=[&](uint16_t input,std::initializer_list<uint64_t> sizes){
            auto iv=t::reg(p,input);auto k=iv.shape[1],m=iv.shape[0];
            std::vector<projection_source> sources;
            uint64_t rows=0;bool eligible=group_q8&&m==1;
            for(auto n:sizes){auto src=read_projection(input,n);sources.push_back(src);rows+=n;eligible=eligible&&src.type==t::dtype::q8_0;}
            std::vector<uint16_t> results;
            if(!eligible||rows>t::max_work/k){
                for(auto src:sources)results.push_back(emit_projection(input,src));
                return results;
            }
            // The grouped layout is chosen before loading. Original source
            // offsets need not be adjacent; the same RootsMap loader scatters
            // each immutable range to its packed destination.
            auto w=allocate(t::dtype::q8_0,rows,k,{},false,true,sources[0].offset);
            auto dest=out(1,rows);
            auto weight=t::reg(p,w),output=t::reg(p,dest);
            auto& object=objects.at(weight.address.object-1);
            uint64_t row=0,offset=0;
            for(auto src:sources){
                object.parts.push_back({src.offset,src.length,offset});
                require(p.registers.size()+2<=p.register_budget,"projection group register budget");
                uint16_t wi=uint16_t(p.registers.size()),di=wi+1;
                p.registers.push_back({{weight.address.object,offset,src.length},t::dtype::q8_0,2,{src.rows,k,0,0}});
                p.registers.push_back({{output.address.object,row*4,src.rows*4},t::dtype::f32,2,{1,src.rows,0,0}});
                a::emit(p,t::op::matmul_quantized,di,input,wi);results.push_back(di);
                row+=src.rows;offset+=src.length;
            }
            require(row==rows&&offset==object.bytes,"projection group coverage");
            return results;
        };
        auto input=out(1,d),pos=out(1,1);
        auto rope_table=[&](uint64_t count){
            std::vector<float> table(capacity*count*hd);
            for(uint64_t i=0;i<capacity;++i)for(uint64_t h=0;h<count;++h)for(uint64_t j=0;j<hd/2;++j){
                double angle=double(i)*std::pow(double(theta),-2.0*double(j)/double(hd));
                auto idx=(i*count+h)*hd+2*j;table[idx]=float(std::cos(angle));table[idx+1]=float(std::sin(angle));
            }
            auto lookup=allocate(t::dtype::f32,capacity,count*hd,std::move(table)),row=out(1,count*hd);
            a::emit(p,t::op::token_gather,row,lookup,pos);
            return a::slice(p,row,0,count*hd,count,hd);
        };
        auto qt=rope_table(nq),kt=rope_table(nk);
        auto qk=[&](uint16_t x,uint64_t count,uint16_t table){
            auto view=a::slice(p,x,0,count*hd,count,hd),n=norm(view,count,hd),rot=out(count,hd);
            a::emit(p,t::op::rope_split,rot,n,table);
            return a::slice(p,rot,0,count*hd,1,count*hd);
        };
        auto expand=[&](uint16_t x){
            if(nq==nk)return x;
            auto y=out(1,qw);
            for(uint64_t h=0;h<nq;++h){
                auto src=a::slice(p,x,(h/(nq/nk))*hd,hd);
                auto dst=a::slice(p,y,h*hd,hd);a::emit(p,t::op::copy,dst,src);
            }
            return y;
        };
        auto residual=[&](uint16_t x,uint16_t y){auto z=out(1,d);a::emit(p,t::op::add,z,x,y);return z;};
        auto x=input;
        for(uint64_t layer=0;layer<layers;++layer){
            auto h=norm(x,1,d);
            auto qkv=projection_group(h,{qw,kw,kw});
            auto q=qkv[0],k=qkv[1],v=qkv[2];
            q=qk(q,nq,qt);k=expand(qk(k,nk,kt));v=expand(v);
            auto packed=out(1+2*capacity,qw);
            auto qrow=a::slice(p,packed,0,qw,1,qw);
            auto kc=a::slice(p,packed,qw,capacity*qw,capacity,qw);
            auto vc=a::slice(p,packed,(1+capacity)*qw,capacity*qw,capacity,qw);
            a::emit(p,t::op::copy,qrow,q);
            a::emit(p,t::op::kv_store,kc,k,pos);a::emit(p,t::op::kv_store,vc,v,pos);
            auto att=out(1,qw);a::emit(p,t::op::attention_window,att,packed,pos,float(nq));
            x=residual(x,projection(att,d));
            h=norm(x,1,d);
            auto gu=projection_group(h,{ff,ff});auto gate=gu[0],up=gu[1];
            a::emit(p,t::op::silu,gate,gate);a::emit(p,t::op::mul,gate,gate,up);
            x=residual(x,projection(gate,d));
        }
        auto hidden=norm(x,1,d);
        auto trunk_end=p.code.size();
        std::vector<uint16_t> logits;
        for(uint64_t i=0;i<heads;++i)logits.push_back(projection(hidden,vocab));
        require(!r.remaining,"session plan trailing bytes");
        uint16_t frame_tables=t::none,frame_codes=t::none,frame_params=t::none;
        if(frame_graph){
            frame_tables=out(heads*vocab,d);frame_codes=out(1,heads+1);
            frame_params=allocate(t::dtype::u32,heads,4);
        }
        size_t grouped=0,removed=0;
        auto phase=[&](size_t begin,size_t end){
            t::program q;q.registers=p.registers;q.register_budget=p.register_budget;q.work_budget=p.work_budget;
            q.code.assign(p.code.begin()+begin,p.code.begin()+end);
            if(group_q8){auto lowered=t::lower_contiguous_q8_groups(q,fuse_gate);grouped+=lowered.groups;removed+=lowered.removed;q=std::move(lowered.graph);}
            // Preserve projection/activation adjacency for the existing fused kernel.
            return fuse_gate?q:t::schedule_subgraph(q);
        };
        std::vector<t::program> programs;programs.push_back(phase(0,trunk_end));
        for(size_t h=0;h<heads;++h)programs.push_back(phase(trunk_end+h,trunk_end+h+1));
        if(frame_graph){
            t::program q=p;q.code.clear();
            auto append_trunk=[&]{q.code.insert(q.code.end(),p.code.begin(),p.code.begin()+trunk_end);};
            auto token=a::slice(q,frame_codes,0,1,1,1);
            a::emit(q,t::op::fill,pos,t::none,t::none,0.f);append_trunk();
            for(uint64_t g=0;g<heads;++g){
                auto table=a::slice(q,frame_tables,g*vocab*d,vocab*d,vocab,d);
                auto result=a::slice(q,frame_codes,g+1,1,1,1);
                auto params=t::reg(q,frame_params);
                params.address.offset+=g*16;params.address.bytes=16;params.shape={1,4,0,0};
                require(q.registers.size()<q.register_budget,"frame parameter register budget");
                auto param=uint16_t(q.registers.size());q.registers.push_back(params);
                a::emit(q,t::op::token_gather,input,table,token);
                a::emit(q,t::op::fill,pos,t::none,t::none,float(g+1));append_trunk();
                q.code.push_back(p.code.at(trunk_end+g));
                a::emit(q,t::op::predictor_sample,result,logits[g],param);
                token=result;
            }
            // Shared scratch and KV ranges encode the cross-step dependencies.
            // No host positions, embeddings or logits between the 16 steps.
            if(group_q8)q=t::lower_contiguous_q8_groups(q,fuse_gate).graph;
            (void)t::validate(q);
            std::cerr<<"qwen_frame_graph_plan=yes instructions="<<q.code.size()<<" registers="<<q.registers.size()<<"\n";
            programs.push_back(std::move(q));
        }
        const size_t combined_index=programs.size();
        if(combined_talker){
            // Same weights, KV and scratch allocations; one graph instead of
            // two synchronous trunk/head replays. Keep trunk-only prefill.
            programs.push_back(phase(0,trunk_end+1));
            (void)t::validate(programs.back());
        }
        auto ctx=std::make_shared<native_cuda_context>();fabric mem;
        uint64_t total=0;for(auto& o:objects)total+=o.bytes;
        mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),total+objects.size()*65536ull+64ull*1024*1024);
        std::vector<gguf_cuda_range_loader::range_request> weights;
        std::vector<t::cuda_binding> bindings;
        for(size_t i=0;i<objects.size();++i){
            auto& o=objects[i];o.allocation=mem.allocate("gpu",o.bytes);
            if(o.source){
                if(o.parts.empty())weights.push_back({o.allocation,o.offset,o.bytes});
                else for(auto part:o.parts)weights.push_back({fabric::offset(o.allocation,part.dest_offset),part.file_offset,part.length});
            }
            else if(!o.writable)mem.upload(o.allocation,o.initial.data(),o.bytes);
            // Initializing mutable buffers also avoids speculative loads of uninitialized KV.
            else {std::vector<unsigned char> zero(host_size(o.bytes));mem.upload(o.allocation,zero.data(),o.bytes);}
            bindings.push_back({i+1,o.allocation,o.bytes,o.writable});
        }
        const auto loader=gguf_cuda_range_loader::load_batch(ctx,mem,model,weights,
            gguf_cuda_range_loader::configured_workers(),gguf_cuda_range_loader::configured_map(model),true,group_q8);
        std::cerr<<"qwen_projection_grouping="<<(group_q8?"yes":"no")<<" groups="<<grouped<<" removed_projections="<<removed<<"\n";
        std::cerr<<"qwen_weight_ingress workers="<<loader.workers<<" lanes="<<loader.lanes
            <<" bytes="<<loader.uploaded<<" physical_read="<<loader.physical_read<<" unbuffered="<<loader.unbuffered
            <<" requests="<<loader.requests<<" ms="<<loader.ms<<" GBps="<<(loader.ms?loader.uploaded/loader.ms/1e6:0)<<"\n";
        std::cerr<<"qwen_filesystem_array="<<(loader.array_reader?"yes":"no")<<" queue_requests="<<loader.queue_requests
            <<" worker_jobs="<<loader.worker_jobs<<" read_ahead_bytes="<<loader.read_ahead<<" fallback_bytes="<<loader.queue_fallback<<"\n";
        // All model loads may overlap; the controller releases graph warmup
        // only after every resident model has completed ingress.
        if(std::getenv("ROOTS_AUDIO_DEFER_WARMUP")){
            std::cout.write("RQL1",4).flush();
            char go=0;require(bool(std::cin.get(go))&&go=='G',"audio warmup gate");
        }
        t::cuda_executor exec(ctx);t::execution_options opts;opts.graph=true;opts.fuse_graph=fuse_gate;opts.graph_cache_limit=32;
        // Use the existing grouped-projection warp shuffle reduction, which
        // retains the original 128-lane tree for the returned lane-zero sum.
        // Keep it opt-in until the real audio cross-build oracle qualifies it.
        opts.grouped_warp_reduction=enabled("ROOTS_AUDIO_WARP_REDUCTION");
        if(const auto* value=std::getenv("ROOTS_AUDIO_RAX"))opts.rax_projection=t::parse_rax_projection(value);
        if(const auto* rules=std::getenv("ROOTS_AUDIO_RAX_RULES"))opts.rax_shape_rules=t::parse_rax_shape_rules(rules);
        if(const auto* limit=std::getenv("ROOTS_AUDIO_RAX_GROUP_LIMIT")){
            const std::string value(limit);size_t used=0;auto n=std::stoul(value,&used);
            require(used==value.size()&&n>=1&&n<=16,"RAX group limit");opts.rax_group_limit=unsigned(n);
        }
        if(const auto* worker=std::getenv("ROOTS_AUDIO_RAX_WORKER")){
            const std::string scope(worker);
            require(scope=="all"||scope=="predictor"||scope=="talker","RAX worker scope");
            if((scope=="predictor"&&heads!=15)||(scope=="talker"&&heads!=1)){
                opts.rax_projection=t::rax_projection_policy::off;opts.rax_shape_rules.clear();
            }
        }
        if(enabled("ROOTS_AUDIO_RAX_COALESCE")&&group_q8&&
           (opts.rax_projection!=t::rax_projection_policy::off||!opts.rax_shape_rules.empty())){
            for(size_t i=0;i<programs.size();++i){
                // The owner already packed gate/up weight and output ranges.
                // No allocation, copy, reorder or arithmetic change: use a
                // single projection over the existing contiguous views.
                auto packed=t::lower_contiguous_q8_groups(programs[i],false,&opts);
                if(packed.groups){
                    std::cerr<<"qwen_rax_coalesced=yes graph="<<i<<" groups="<<packed.groups
                             <<" removed_projections="<<packed.removed<<"\n";
                    programs[i]=std::move(packed.graph);
                }
            }
        }
#ifdef ROOTS_TENSOR_RAX_RUNTIME
        // Admission remains the existing explicit numerical route policy.
        // Memo uses the same ordered projection and never changes sampling.
        const bool memo_route=opts.rax_projection==t::rax_projection_policy::q8_1_ordered||
            std::any_of(opts.rax_shape_rules.begin(),opts.rax_shape_rules.end(),
                [](const auto& rule){return rule.policy==t::rax_projection_policy::q8_1_ordered;});
        size_t memo_mib=memo_route?256:0;
        if(const auto* value=std::getenv("ROOTS_RAX_OPERATION_MEMO_MIB")){
            const std::string raw(value);size_t used=0;const auto n=std::stoull(raw,&used);
            require(!raw.empty()&&raw.front()!='-'&&used==raw.size()&&n<=SIZE_MAX/(1024ull*1024),"RAX operation memo budget");
            memo_mib=memo_route?size_t(n):0;
        }
        if(memo_mib){
            namespace rp=roots::rax2::persist;
            std::string identity;
            if(const char* key=std::getenv("ROOTS_RAX_AUDIO_IDENTITY"))identity=key;
#ifdef _WIN32
            if(identity.empty()){
                const auto plan_path=std::filesystem::u8path(argv[2]);
                const auto plan_bytes=std::filesystem::file_size(plan_path);
                roots::rax2::fixture::Source plan_source(plan_path,plan_bytes),model_source(model,size);
                rp::Sha hash;hash.source(plan_source,plan_bytes);
                identity=rp::identity(model_source,size,"RAX_AUDIO_PROJECTION_V2|"+hash.finish());
            }
#endif
            require(identity.size()==64&&std::all_of(identity.begin(),identity.end(),[](char c){return (c>='0'&&c<='9')||(c>='a'&&c<='f');}),"RAX audio model/plan/build identity required");
            int driver=0,runtime=0,device=0;cudaDeviceProp props{};
            require(cudaDriverGetVersion(&driver)==cudaSuccess&&cudaRuntimeGetVersion(&runtime)==cudaSuccess&&
                    cudaGetDevice(&device)==cudaSuccess&&cudaGetDeviceProperties(&props,device)==cudaSuccess,
                    "RAX audio device identity");
            std::filesystem::path directory=std::filesystem::u8path(argv[2]).parent_path()/"rax-operation-cache";
            if(const char* local=std::getenv("LOCALAPPDATA"))
                directory=std::filesystem::u8path(local)/"Roots"/"RaxModelCache"/"v1";
            if(const char* root=std::getenv("ROOTS_RAX_PERSIST_DIR");root&&*root&&std::string_view(root)!="0")
                directory=std::filesystem::u8path(root);
            directory/="audio-projection-v2";directory/=identity;
            std::string uuid;constexpr char hex[]="0123456789abcdef";
            for(unsigned char c:props.uuid.bytes){uuid+=hex[c>>4];uuid+=hex[c&15];}
            directory/=("cuda-"+std::to_string(driver)+"-"+std::to_string(runtime)+"-"+
                         std::to_string(props.major)+"-"+std::to_string(props.minor)+"-"+uuid);
            unsigned initial=16;
            if(const char* value=std::getenv("ROOTS_RAX_OPERATION_MEMO_SLOTS")){
                const std::string raw(value);size_t used=0;auto n=std::stoul(raw,&used);
                require(used==raw.size()&&n>=16&&n<=4096,"RAX audio initial memo slots");initial=unsigned(n);
            }
            exec.configure_rax_operation_memo(memo_mib*1024ull*1024,directory,identity,initial);
        }
        // Capture the cache-aware graphs with the live flag off so dummy
        // warmup vectors never consume slots.
        auto log_memo=[&]{
            if(!memo_mib)return;
            const auto s=exec.rax_operation_memo_stats();
            std::cerr<<"roots_audio_operation_memo=yes heads="<<heads<<" bytes="<<s.bytes
                     <<" tensors="<<s.tensors<<" lookups="<<s.lookups<<" hits="<<s.hits
                     <<" slots="<<s.slots<<" restored="<<s.restored<<" saved="<<s.saved<<"\n";
        };
#endif
        std::cerr<<"qwen_rax_policy="<<t::rax_projection_name(opts.rax_projection)<<" heads="<<heads
                 <<" shape_rules="<<opts.rax_shape_rules.size()<<" group_limit="<<opts.rax_group_limit<<"\n";
        // List actual compiled projection geometries (including symbolic QKV
        // groups), not model-family assumptions. Shape rules use these values.
        for(size_t i=0;i<programs.size();++i){
            std::map<std::pair<uint32_t,uint32_t>,size_t> shapes;
            for(const auto& op:programs[i].code)if(t::quantized_matmul(op.code)&&t::reg(programs[i],op.b).type==t::dtype::q8_0){
                auto s=t::quant_geometry(programs[i],op);
                if(s.m==1)++shapes[{s.n,s.k}];
            }
            for(auto item:shapes){
                auto [n,k]=item.first;
                std::cerr<<"qwen_rax_shape=yes graph="<<i<<" n="<<n<<" k="<<k<<" count="<<item.second
                         <<" policy="<<t::rax_projection_name(t::select_rax_projection({1,n,k},t::dtype::q8_0,opts.rax_projection,opts.rax_shape_rules))<<"\n";
            }
        }
        std::cerr<<"qwen_projection_warp_reduction="<<(opts.grouped_warp_reduction?"yes":"no")<<"\n";
        std::vector<t::cuda_executor::prepared_graph> graphs(programs.size());
        auto ptr=[&](uint16_t id){const auto& v=t::reg(p,id);return fabric::offset(objects.at(v.address.object-1).allocation,v.address.offset);};
        uint64_t position=0,prefix=0,rax_replays=0;
        uint64_t total_rax_projections=0,total_memo_projections=0,total_rax_fallbacks=0;
        size_t last_rax_projections=0,last_rax_preparations=0,last_rax_reuses=0;
        auto launch=[&](size_t i){
            t::cuda_stats stats{};
            if(!graphs[i].ready()||!exec.replay(mem,graphs[i],stats)){
                stats=exec.execute(mem,programs[i],bindings,t::cuda_route::compiled,true,opts,nullptr,&graphs[i]);
                std::cerr<<"qwen_graph_compiled index="<<i<<" launches="<<stats.launches<<" fused_swiglu="<<stats.fused_swiglu<<" fused_projection_activation="<<stats.fused_projection_activation<<" grouped_warp_reductions="<<stats.grouped_warp_reductions<<" rax_policy="<<t::rax_projection_name(opts.rax_projection)<<" rax_projections="<<stats.rax_projections<<" rax_preparations="<<stats.rax_preparations<<" rax_prepared_reuses="<<stats.rax_prepared_reuses<<" rax_groups="<<stats.rax_groups<<" rax_max_group="<<stats.rax_max_group<<" rax_memo_projections="<<stats.rax_memo_projections<<" rax_fallbacks="<<stats.rax_fallbacks<<" grouped_projections="<<stats.grouped_projections<<" projection_chunks="<<stats.projection_chunks<<" aot_loads="<<stats.aot_loads<<" ptx_loads="<<stats.ptx_loads<<"\n";
            }
            require(!stats.payload_h2d&&!stats.payload_d2h,"session intermediate transfer");
            total_rax_projections+=stats.rax_projections;total_memo_projections+=stats.rax_memo_projections;total_rax_fallbacks+=stats.rax_fallbacks;
            last_rax_projections=stats.rax_projections;last_rax_preparations=stats.rax_preparations;last_rax_reuses=stats.rax_prepared_reuses;
            if(stats.rax_projections){
                ++rax_replays;
                if(rax_replays<=3||rax_replays%64==0)
                    std::cerr<<"qwen_rax_replay=yes index="<<i<<" policy="<<t::rax_projection_name(opts.rax_projection)
                             <<" projections="<<stats.rax_projections<<" preparations="<<stats.rax_preparations
                             <<" reused="<<stats.rax_prepared_reuses<<" groups="<<stats.rax_groups<<" max_group="<<stats.rax_max_group<<" replays="<<rax_replays<<"\n";
            }
            return stats.kernel_ms;
        };
        auto step=[&](const std::vector<float>& value,uint32_t head,bool project=true){
            require(position<capacity&&(!project||head<heads),"session context or head limit");
            float pf=float(position++);mem.upload(ptr(input),value.data(),d*4);mem.upload(ptr(pos),&pf,4);
            if(project&&combined_talker)launch(combined_index);
            else {launch(0);if(project)launch(head+1);}
        };
        // Warm every head graph twice, with actual model weights and dynamic KV.
        const auto warm_start=std::chrono::steady_clock::now();
        std::vector<float> zero(d,0.01f);
        for(unsigned pass=0;pass<2;++pass){
            position=0;for(uint32_t h=0;h<heads;++h){
                if(combined_talker){
                    float pf=float(position++);mem.upload(ptr(input),zero.data(),d*4);mem.upload(ptr(pos),&pf,4);
                    launch(0);launch(h+1);
                }else step(zero,h);
            }
        }
        if(combined_talker){
            // Compare independent old and combined executions at position 0.
            // No live request state exists here. Repeat the exact same input.
            position=0;step(zero,0);
            require(graphs[combined_index].ready(),"combined talker graph warmup failed");
            std::vector<float> combined_hidden(d),combined_scores(vocab),reference_hidden(d),reference_scores(vocab);
            mem.download(ptr(hidden),combined_hidden.data(),d*4);mem.download(ptr(logits[0]),combined_scores.data(),vocab*4);
            float pf=0;mem.upload(ptr(input),zero.data(),d*4);mem.upload(ptr(pos),&pf,4);
            launch(0);launch(1);
            mem.download(ptr(hidden),reference_hidden.data(),d*4);mem.download(ptr(logits[0]),reference_scores.data(),vocab*4);
            require(combined_hidden==reference_hidden&&combined_scores==reference_scores,"combined talker exact numerical parity");
            std::cerr<<"qwen_combined_talker_ready=yes graph_launches=1 parity=exact\n";
        }
        // Only trunk and individual head graphs can be warmed here.
        // The optional frame graph consumes predictor tables supplied by T
        // and is compiled/qualified by the controller's first C requests.
        for(size_t i=0;i<=heads;++i)require(graphs.at(i).ready(),"session graph warmup failed");
        // Reset logical length. Old cache rows cannot be observed because the
        // dynamic attention kernel only reads [0,current_position].
        position=0;
#ifdef ROOTS_TENSOR_RAX_RUNTIME
        exec.enable_rax_operation_memo(true);
        log_memo();
#endif
        std::cerr<<"qwen_recurrent_ready=yes heads="<<heads<<" capacity="<<capacity<<" resident_bytes="<<total
                 <<" warm_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-warm_start).count()<<"\n";
        std::cerr<<"qwen_operation_telemetry=v2\n";
        std::cout.write("RQT1",4).flush();
        std::vector<float> value(d),h(d),scores(vocab);
        // Optional native predictor controller: keep projected embedding
        // tables in this process, execute a complete acoustic frame per IPC.
        // Sampling uses a deterministic score-descending top-k ordering.
        std::vector<float> predictor_tables;uint64_t frame_graph_calls=0;
        auto pick=[&](double uniform,double temp){
            require(std::isfinite(uniform)&&uniform>=0&&uniform<1&&std::isfinite(temp)&&temp>=0&&temp<=10,"predictor sampling input");
            std::vector<uint32_t> ids(vocab);std::iota(ids.begin(),ids.end(),0u);
            for(float x:scores)require(std::isfinite(x),"nonfinite predictor scores");
            const auto count=std::min<size_t>(50,ids.size());
            auto order=[&](uint32_t a,uint32_t b){return scores[a]>scores[b]||(scores[a]==scores[b]&&a<b);};
            std::partial_sort(ids.begin(),ids.begin()+count,ids.end(),order);
            if(temp==0)return ids.front();
            double weights[50]{},sum=0;
            for(size_t j=0;j<count;++j){weights[j]=std::exp((double(scores[ids[j]])-scores[ids[0]])/temp);sum+=weights[j];}
            double threshold=uniform*sum;
            for(size_t j=0;j<count;++j){threshold-=weights[j];if(threshold<0)return ids[j];}
            return ids[count-1];
        };

        for(;;){
            char command=0;if(!std::cin.get(command)||command=='Q')break;
            // Read-only telemetry snapshot; never writes to the GPU graph or KV.
            // Fixed little-endian u64 wire fields, including explicit build/budget.
            if(command=='I'){
                std::array<uint64_t,12> counters{};
#ifdef ROOTS_TENSOR_RAX_RUNTIME
                exec.checkpoint_rax_operation_memo();
                const auto memo=exec.rax_operation_memo_stats();
                counters[0]=1;counters[1]=memo_mib*1024ull*1024;
                counters[2]=memo.bytes;counters[3]=memo.tensors;
                counters[4]=memo.lookups;counters[5]=memo.hits;
                counters[9]=memo.slots;counters[10]=memo.restored;counters[11]=memo.saved;
#endif
                counters[6]=total_rax_projections;counters[7]=total_memo_projections;
                counters[8]=total_rax_fallbacks;
                std::cout.put('K');std::cout.write(reinterpret_cast<const char*>(counters.data()),sizeof(counters)).flush();continue;
            }
            if(command=='R'){
#ifdef ROOTS_TENSOR_RAX_RUNTIME
                log_memo();
#endif
                position=0;prefix=0;std::cout.put('K').flush();continue;
            }
            if(command=='M'){require(position>0,"empty session prefix");prefix=position;std::cout.put('K').flush();continue;}
            if(command=='B'){
#ifdef ROOTS_TENSOR_RAX_RUNTIME
                log_memo();
#endif
                require(prefix>0,"session prefix not initialized");position=prefix;std::cout.put('K').flush();continue;
            }
            if(command=='T'){
                require(heads==15&&vocab==2048&&predictor_tables.empty(),"predictor table configuration");
                const uint64_t n=heads*vocab*d;
                require(n<=64ull*1024*1024,"predictor table budget");
                predictor_tables.resize(host_size(n));
                require(bool(std::cin.read(reinterpret_cast<char*>(predictor_tables.data()),n*4)),"truncated predictor tables");
                for(float x:predictor_tables)require(std::isfinite(x),"nonfinite predictor table");
                if(frame_graph)mem.upload(ptr(frame_tables),predictor_tables.data(),n*4);
                std::cout.put('K').flush();continue;
            }
            if(command=='C'){
                require(heads==15&&vocab==2048&&!predictor_tables.empty(),"predictor frame not configured");
                uint32_t first=0;double temperature=0;std::array<double,15> uniforms{};
                require(bool(std::cin.read(reinterpret_cast<char*>(&first),4))&&first<vocab&&
                        bool(std::cin.read(reinterpret_cast<char*>(&temperature),8))&&
                        bool(std::cin.read(reinterpret_cast<char*>(uniforms.data()),sizeof(uniforms)))&&
                        bool(std::cin.read(reinterpret_cast<char*>(value.data()),d*4)),"truncated predictor frame");
                for(float x:value)require(std::isfinite(x),"nonfinite predictor frame input");
                require(std::isfinite(temperature)&&temperature>=0&&temperature<=10,"predictor temperature");
                for(double u:uniforms)require(std::isfinite(u)&&u>=0&&u<1,"predictor uniform");
                if(frame_graph){
                    auto start=std::chrono::steady_clock::now();
                    std::array<double,30> params{};
                    for(size_t g=0;g<heads;++g){params[g*2]=uniforms[g];params[g*2+1]=temperature;}
                    float first_code=float(first);
                    mem.upload(ptr(input),value.data(),d*4);mem.upload(ptr(frame_codes),&first_code,4);
                    mem.upload(ptr(frame_params),params.data(),sizeof(params));
                    const auto uploaded=std::chrono::steady_clock::now();
                    const auto kernel_ms=launch(programs.size()-1);
                    const auto executed=std::chrono::steady_clock::now();
                    require(graphs.back().ready(),"predictor frame graph warmup failed");
                    std::array<float,16> codes{};mem.download(ptr(frame_codes),codes.data(),sizeof(codes));
                    std::array<uint32_t,15> result{};
                    for(size_t g=0;g<heads;++g){float v=codes[g+1];require(std::isfinite(v)&&v>=0&&v<vocab&&std::floor(v)==v,"frame graph invalid token");result[g]=uint32_t(v);}
                    position=heads+1;prefix=0;
                    ++frame_graph_calls;
                    if(profile_frames){
                        const auto end=std::chrono::steady_clock::now();
                        auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
                        std::cerr<<"qwen_predictor_profile=yes call="<<frame_graph_calls<<" upload_ms="<<ms(start,uploaded)
                                 <<" graph_wait_ms="<<ms(uploaded,executed)<<" gpu_ms="<<kernel_ms
                                 <<" readback_ms="<<ms(executed,end)<<" total_ms="<<ms(start,end)<<"\n";
                    }
                    if(frame_graph_calls<=3||frame_graph_calls%64==0)std::cerr<<"qwen_frame_graph_complete=yes codes=15 graph_launches=1 call="<<frame_graph_calls<<" rax_projections="<<last_rax_projections<<" rax_preparations="<<last_rax_preparations<<" rax_prepared_reuses="<<last_rax_reuses<<" ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<"\n";
                    std::cout.put('K');std::cout.write(reinterpret_cast<const char*>(result.data()),sizeof(result)).flush();continue;
                }
                position=0;prefix=0;step(value,0,false);
                std::array<uint32_t,15> result{};uint32_t token=first;
                for(uint32_t g=0;g<heads;++g){
                    const size_t offset=(size_t(g)*vocab+token)*d;
                    std::copy_n(predictor_tables.data()+offset,d,value.data());
                    step(value,g);
                    mem.download(ptr(logits[g]),scores.data(),vocab*4);
                    token=pick(uniforms[g],temperature);result[g]=token;
                }
                std::cout.put('K');std::cout.write(reinterpret_cast<const char*>(result.data()),sizeof(result)).flush();
                continue;
            }
            // One bounded packet for prompt ingestion, one acknowledgment.
            // Last-row output is optional; arithmetic and graph order are
            // identical to the individual P/S commands.
            if(command=='A'||command=='F'){
                uint32_t count=0;
                require(bool(std::cin.read(reinterpret_cast<char*>(&count),4))&&count&&count<=capacity-position,"batch prefill count");
                std::vector<float> batch(size_t(count)*d);
                require(bool(std::cin.read(reinterpret_cast<char*>(batch.data()),batch.size()*4)),"truncated batch prefill");
                for(float x:batch)require(std::isfinite(x),"nonfinite batch prefill");
                for(uint32_t i=0;i<count;++i){
                    std::copy_n(batch.data()+size_t(i)*d,d,value.data());
                    step(value,0,command=='F'&&i+1==count);
                }
                std::cout.put('K');
                if(command=='F'){
                    mem.download(ptr(hidden),h.data(),d*4);
                    mem.download(ptr(logits[0]),scores.data(),vocab*4);
                    for(float x:h)require(std::isfinite(x),"nonfinite batch hidden");
                    for(float x:scores)require(std::isfinite(x),"nonfinite batch logits");
                    std::cout.write(reinterpret_cast<const char*>(h.data()),d*4);
                    std::cout.write(reinterpret_cast<const char*>(scores.data()),vocab*4);
                }
                std::cout.flush();continue;
            }
            // P advances KV without a projection/readback. L returns logits
            // only; the predictor does not consume its final hidden state.
            require(command=='S'||command=='P'||command=='L',"session command");
            uint32_t head=0;require(bool(std::cin.read(reinterpret_cast<char*>(&head),4))&&bool(std::cin.read(reinterpret_cast<char*>(value.data()),d*4)),"truncated session input");
            for(float f:value)require(std::isfinite(f),"nonfinite session input");
            step(value,head,command!='P');
            if(command=='P'){std::cout.put('K').flush();continue;}
            if(command=='S'){
                mem.download(ptr(hidden),h.data(),d*4);
                for(float f:h)require(std::isfinite(f),"nonfinite session hidden");
            }
            mem.download(ptr(logits[head]),scores.data(),vocab*4);
            for(float f:scores)require(std::isfinite(f),"nonfinite session logits");
            std::cout.put('K');
            if(command=='S')std::cout.write(reinterpret_cast<const char*>(h.data()),d*4);
            std::cout.write(reinterpret_cast<const char*>(scores.data()),vocab*4).flush();
        }
#ifdef ROOTS_TENSOR_RAX_RUNTIME
        log_memo();
#endif
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
