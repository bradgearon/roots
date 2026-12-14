#include "tensor-audio.h"
#include "whisper-checkpoint-ranges.h"
#include <memory>
#include <iostream>
#include <fstream>
#include <cstring>
#include <chrono>
#include <algorithm>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
#ifdef ROOTS_AUDIO_CUDA
#include "tensor-cuda-executor.h"
#include "gguf-cuda-range-loader.h"
#endif
namespace t=roots::memory::compute::tensor;
namespace a=t::audio;
static void check(bool x,const char* why){if(!x)throw std::runtime_error(why);}
struct fixture{
    t::program p;std::vector<std::vector<float>> data;std::vector<bool> writable;
    std::vector<size_t> phase_ends;
    unsigned repeat_decode=0,generate_limit=0,generate_eot=0,generate_vocab=0;
    bool voice_mode=false;
    uint16_t generated_current=t::none;
    std::unique_ptr<a::whisper_checkpoint_ranges> checkpoint;
    std::map<size_t,a::checkpoint_tensor> source_ranges;
    uint64_t object_bytes(size_t i)const{
        auto it=source_ranges.find(i);return it==source_ranges.end()?uint64_t(data.at(i).size())*4:it->second.bytes;
    }
    uint16_t add_source(uint64_t rows,uint64_t cols,const a::checkpoint_tensor& range){
        check(p.registers.size()<p.register_budget&&p.registers.size()<t::none,"source register budget");
        auto id=uint16_t(p.registers.size());auto object=uint64_t(data.size())+1;
        p.registers.push_back({{object,0,range.bytes},range.type,2,{rows,cols,0,0}});
        (void)p.registers.back().elements();source_ranges.emplace(data.size(),range);
        data.emplace_back();writable.push_back(false);return id;
    }
    void seal_phase(){check(phase_ends.empty()||phase_ends.back()<p.code.size(),"empty audio phase");phase_ends.push_back(p.code.size());}
    uint16_t add(uint64_t rows,uint64_t cols,std::vector<float> values={}){
        // Macro lowering appends slice registers without allocating new objects.
        // Register indices and backing object IDs are independent namespaces.
        check(p.registers.size()<p.register_budget&&p.registers.size()<t::none,"fixture register budget");
        auto id=static_cast<uint16_t>(p.registers.size());auto object=uint64_t(data.size())+1;auto n=rows*cols;
        bool write=values.empty();if(write)values.resize(n);
        check(values.size()==n,"fixture extent");
        p.registers.push_back({{object,0,n*4},t::dtype::f32,2,{rows,cols,0,0}});
        data.push_back(std::move(values));writable.push_back(write);return id;
    }
    struct output_check {uint16_t reg;const std::vector<float>* values;float abs,rel;};
#ifdef ROOTS_AUDIO_CUDA
    void serve_dac(uint16_t input,uint16_t output,const std::vector<output_check>& checks){
        using namespace roots::memory;
#ifdef _WIN32
        _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
        auto ctx=std::make_shared<native_cuda_context>();fabric mem;
        uint64_t total=0;for(size_t i=0;i<data.size();++i)total+=object_bytes(i);
        mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),total+data.size()*65536ull+64ull*1024*1024);
        std::vector<address> addresses;std::vector<t::cuda_binding> bindings;
        for(size_t i=0;i<data.size();++i){
            auto n=object_bytes(i);auto addr=mem.allocate("gpu",n);addresses.push_back(addr);
            mem.upload(addr,data[i].data(),n);bindings.push_back({i+1,addr,n,writable[i]});
        }
        auto addr=[&](uint16_t id){auto v=t::reg(p,id);return fabric::offset(addresses.at(size_t(v.address.object-1)),v.address.offset);};
        // All model loads may overlap; the controller releases graph warmup
        // only after every resident model has completed ingress.
        if(std::getenv("ROOTS_AUDIO_DEFER_WARMUP")){
            std::cout.write("RQL1",4).flush();
            char go=0;check(bool(std::cin.get(go))&&go=='G',"audio warmup gate");
        }
        auto scheduled=t::schedule_subgraph(p);t::cuda_executor exec(ctx);
        t::execution_options opts;opts.graph=true;
        t::cuda_executor::prepared_graph graphs[2];
        auto launch=[&](unsigned route){t::cuda_stats stats{};
            opts.audio_f32_tiles=route==1;
            auto& graph=graphs[route];
            if(!graph.ready()||!exec.replay(mem,graph,stats))
                stats=exec.execute(mem,scheduled,bindings,t::cuda_route::compiled,true,opts,nullptr,&graph);
            check(!stats.payload_h2d&&!stats.payload_d2h,"DAC intermediate transfer");
            return stats;
        };
        auto parity=[&](){
            for(const auto& item:checks){
                auto v=t::reg(p,item.reg);std::vector<float> actual(v.elements());
                mem.download(addr(item.reg),actual.data(),v.address.bytes);
                if(actual.size()!=item.values->size())return false;
                for(size_t i=0;i<actual.size();++i)
                    if(!std::isfinite(actual[i])||std::abs(actual[i]-item.values->at(i))>item.abs+item.rel*std::abs(item.values->at(i)))return false;
            }
            return true;
        };
        const auto start=std::chrono::steady_clock::now();
        unsigned selected=0;
        std::filesystem::path profile;
        std::string signature;
        if(const char* value=std::getenv("ROOTS_AUDIO_DAC_PROFILE")){
            profile=std::filesystem::u8path(value);
            native_cuda_context::scope scope(*ctx);
            CUdevice device{};CUuuid uuid{};int driver=0;
            native_cuda_check(cuCtxGetDevice(&device),"DAC profile device");
            native_cuda_check(cuDeviceGetUuid(&uuid,device),"DAC profile UUID");
            native_cuda_check(cuDriverGetVersion(&driver),"DAC profile driver");
            signature="RQDROUTE1-"+std::to_string(driver)+"-";
            constexpr char hex[]="0123456789abcdef";
            for(unsigned char c:uuid.bytes){signature+=hex[c>>4];signature+=hex[c&15];}
        }
        bool cached=false,cache_rejected=false;
        if(!profile.empty()){
            std::ifstream in(profile);
            std::string key,route,extra;
            if(in>>key>>route&&key==signature&&(route=="tiled"||route=="baseline")&&!(in>>extra)){
                selected=route=="tiled"?1:0;
                const auto stats=launch(selected);launch(selected);
                cached=graphs[selected].ready()&&(!selected||stats.audio_f32_tile_launches)&&parity();
                cache_rejected=!cached;
            }
        }
        if(cached){
            std::cerr<<"qwen_dac_route_cache=hit selected="<<(selected?"tiled":"baseline")<<" parity=yes\n";
        }else{
            // Only the first run for this executable/fixture/device/driver
            // performs the costly comparison. Never trust cached output.
            launch(0);launch(0);check(graphs[0].ready()&&parity(),"DAC baseline warmup numerical mismatch");
            selected=0;
            auto median=[&](unsigned route){
                std::array<double,3> ms{};
                for(auto& v:ms){const auto begin=std::chrono::steady_clock::now();launch(route);v=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();}
                std::sort(ms.begin(),ms.end());return ms[1];
            };
            const double baseline=median(0);
            double tiled=0.;size_t tiled_launches=0;bool tiled_ok=false;
            if(!cache_rejected){
                const auto stats=launch(1);launch(1);tiled_launches=stats.audio_f32_tile_launches;
                tiled_ok=graphs[1].ready()&&tiled_launches&&parity();
                if(tiled_ok){tiled=median(1);if(tiled<baseline*.98)selected=1;}
            }
            std::cerr<<"qwen_dac_route_calibrated=yes baseline_ms="<<baseline<<" tiled_ms="<<tiled
                <<" tiled_parity="<<(tiled_ok?"yes":"no")<<" tiled_launches="<<tiled_launches
                <<" selected="<<(selected?"tiled":"baseline")<<"\n";
            if(!profile.empty()){
                // A partial record is never accepted on the next launch.
                std::ofstream out(profile,std::ios::trunc);
                if(out){out<<signature<<' '<<(selected?"tiled":"baseline")<<'\n';out.close();}
                std::cerr<<"qwen_dac_route_cache="<<(out?"saved":"unavailable")<<" selected="<<(selected?"tiled":"baseline")<<"\n";
            }
        }
        std::cerr<<"qwen_dac_ready=yes resident_bytes="<<total<<" warm_ms="
            <<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<"\n";
        std::cout.write("RQD1",4).flush();
        std::vector<float> latent(t::reg(p,input).elements()),pcm(t::reg(p,output).elements());
        for(char command;std::cin.get(command)&&command!='Q';){
            check(command=='S'&&bool(std::cin.read(reinterpret_cast<char*>(latent.data()),latent.size()*4)),"DAC session input");
            for(float x:latent)check(std::isfinite(x),"DAC session nonfinite input");
            mem.upload(addr(input),latent.data(),latent.size()*4);launch(selected);
            mem.download(addr(output),pcm.data(),pcm.size()*4);
            for(float x:pcm)check(std::isfinite(x),"DAC session nonfinite output");
            std::cout.put('K');std::cout.write(reinterpret_cast<char*>(pcm.data()),pcm.size()*4).flush();
        }
    }
#endif
    void run(unsigned repeat=1,bool transformer=false,bool graph=false,bool gpu_only=false,const std::vector<output_check>& checks={}){
#ifndef ROOTS_AUDIO_CUDA
        check(!gpu_only,"--gpu-only requires CUDA executable");
#endif
        check(!gpu_only||!checks.empty(),"GPU-only requires independent expected outputs");
        check(source_ranges.empty()||gpu_only,"checkpoint ranges require --gpu-only");
        std::cout<<"registers="<<p.registers.size()<<" objects="<<data.size()<<"\n";
        auto ends=phase_ends;
        if(ends.empty()||ends.back()!=p.code.size())ends.push_back(p.code.size());
        std::vector<t::program> scheduled;
        size_t begin=0;
        for(auto end:ends){
            check(end>begin&&end<=p.code.size(),"invalid audio phase");
            t::program phase;phase.registers=p.registers;phase.register_budget=p.register_budget;phase.work_budget=p.work_budget;
            phase.code.assign(p.code.begin()+begin,p.code.begin()+end);
            scheduled.push_back(t::schedule_subgraph(phase));begin=end;
        }
        check(!repeat_decode||scheduled.size()==2,"dynamic decode phase geometry");
        if(repeat_decode)for(unsigned i=1;i<repeat_decode;++i)scheduled.push_back(scheduled[1]);
        std::cout<<"resident_execution_phases="<<scheduled.size()<<"\n";
        if(repeat_decode&&!voice_mode)std::cout<<"dynamic_decode_programs=1 replay_steps="<<repeat_decode<<"\n";
        if(voice_mode)std::cout<<"resident_voice_programs=1 prompt_replays="<<repeat_decode<<"\n";
        std::vector<bool> exact(data.size(),false);
        for(const auto& instruction:p.code)if(instruction.code==t::op::argmax_token)
            exact.at(size_t(t::reg(p,instruction.dst).address.object-1))=true;
        std::vector<std::vector<float>> ref;
        if(!gpu_only){
        ref=data;std::vector<t::host_binding> b;
        for(size_t i=0;i<ref.size();++i)b.push_back({uint64_t(i)+1,reinterpret_cast<unsigned char*>(ref[i].data()),ref[i].size()*4,writable[i]});
        const auto cpu_start=std::chrono::steady_clock::now();
        uint64_t instructions=0,passes=0,work=0;
        for(const auto& phase:scheduled){auto stats=t::execute_reference(phase,b);instructions+=stats.instructions;passes+=stats.passes;work+=stats.work;}
        const auto cpu_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-cpu_start).count();
        std::cout<<"cpu_reference_ms="<<cpu_ms<<"\n";
        std::cout<<"instructions="<<instructions<<" passes="<<passes<<" work="<<work<<"\n";
        }else{
            uint64_t passes=0,work=0;
            for(const auto& phase:scheduled){auto plan=t::compile(phase,true);passes+=plan.passes.size();work+=plan.work;}
            std::cout<<"cpu_reference_skipped=yes independent_fixture_reference=yes\n";
            std::cout<<"instructions="<<p.code.size()<<" passes="<<passes<<" work="<<work<<"\n";
        }
#ifdef ROOTS_AUDIO_CUDA
        using namespace roots::memory;
        auto ctx=std::make_shared<native_cuda_context>();fabric mem;
        uint64_t bytes=0;
        for(size_t i=0;i<data.size();++i)bytes+=object_bytes(i);
        const uint64_t budget=std::max<uint64_t>((transformer?256ull:64ull)*1024*1024,bytes+uint64_t(data.size())*65536+64ull*1024*1024);
        std::cout<<"resident_fixture_bytes="<<bytes<<" fabric_budget_bytes="<<budget<<"\n";
        mem.add_device("gpu",std::make_shared<native_cuda_provider>(ctx,false),budget);
        std::vector<address> addresses;std::vector<t::cuda_binding> bindings;
        std::vector<gguf_cuda_range_loader::range_request> weights;
        uint64_t half_bytes=0;
        const auto load_start=std::chrono::steady_clock::now();
        for(size_t i=0;i<data.size();++i){
            auto n=object_bytes(i);auto addr=mem.allocate("gpu",n);addresses.push_back(addr);
            auto range=source_ranges.find(i);
            if(range!=source_ranges.end()){
                weights.push_back({addr,range->second.offset,n});
                if(range->second.type==t::dtype::f16)half_bytes+=n;
            }else mem.upload(addr,data[i].data(),n);
            bindings.push_back({uint64_t(i)+1,addr,n,writable[i]});
        }
        if(!weights.empty()){
            auto loader=gguf_cuda_range_loader::load_batch(ctx,mem,checkpoint->path(),weights,
                gguf_cuda_range_loader::configured_workers(),gguf_cuda_range_loader::configured_map(checkpoint->path()));
            std::cout<<"whisper_weight_ingress workers="<<loader.workers<<" lanes="<<loader.lanes<<" bytes="<<loader.uploaded<<" ms="<<loader.ms<<"\n";
            std::cout<<"whisper_checkpoint_ranges_loaded=yes tensors="<<source_ranges.size()
            <<" fp16_bytes="<<half_bytes<<" staged_dma_bytes="<<loader.uploaded
            <<" physical_read="<<loader.physical_read<<" unbuffered="<<loader.unbuffered
            <<" setup_ms="<<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-load_start).count()<<"\n";
        }
        t::cuda_executor exec(ctx);t::execution_options opts;
        for(auto route:{t::cuda_route::interpreter,t::cuda_route::compiled}){
        opts.graph=graph&&route==t::cuda_route::compiled;
        std::vector<t::cuda_executor::prepared_graph> prepared(scheduled.size());
        std::vector<double> decode_timings;
        for(size_t i=0;i<data.size();++i)if(writable[i])mem.upload(addresses[i],data[i].data(),data[i].size()*4);
        std::vector<double> timings;
        auto validate_device=[&](){
        if(gpu_only){
            for(const auto& item:checks){
                size_t i=size_t(t::reg(p,item.reg).address.object-1);
                mem.download(addresses[i],data[i].data(),data[i].size()*4);
                expect(item.reg,*item.values,item.abs,item.rel);
            }
            std::cout<<"cuda_independent_fixture_outputs_validated=yes outputs="<<checks.size()<<"\n";
            return;
        }
        for(size_t i=0;i<data.size();++i){
            std::vector<float> v(data[i].size());mem.download(addresses[i],v.data(),v.size()*4);
            for(size_t j=0;j<v.size();++j)if(!std::isfinite(v[j])||(exact[i]?v[j]!=ref[i][j]:std::abs(v[j]-ref[i][j])>=(transformer?.008f:.002f)+(transformer?2e-4f:2e-5f)*std::abs(ref[i][j]))){
                std::cerr<<"cuda route="<<(route==t::cuda_route::compiled?"compiled":"interpreter")
                         <<" object="<<i+1<<" index="<<j<<" expected="<<ref[i][j]<<" actual="<<v[j]<<"\n";
                throw std::runtime_error("audio CUDA parity");
            }
        }
        };
        for(unsigned i=0;i<repeat;++i){
            const auto gpu_start=std::chrono::steady_clock::now();
            t::cuda_stats gpu{};
            double decode_ms=0;
            for(size_t phase=0;phase<scheduled.size();++phase){
                const auto phase_start=std::chrono::steady_clock::now();
                t::cuda_stats result{};
                const auto ticket=repeat_decode&&phase?1:phase;
                bool replayed=opts.graph&&prepared[ticket].ready()&&exec.replay(mem,prepared[ticket],result);
                if(!replayed)result=exec.execute(mem,scheduled[phase],bindings,route,true,opts,nullptr,opts.graph?&prepared[ticket]:nullptr);
                const auto phase_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-phase_start).count();
                gpu.payload_h2d+=result.payload_h2d;gpu.payload_d2h+=result.payload_d2h;
                gpu.kernel_ms+=result.kernel_ms;gpu.prepared_hits+=result.prepared_hits;
                if(phase)decode_ms+=phase_ms;
                if(scheduled.size()>1)std::cout<<"resident_phase="<<phase<<" route="<<(route==t::cuda_route::compiled?"compiled":"interpreter")
                    <<" iteration="<<i+1<<" execute_ms="<<phase_ms<<" kernel_ms="<<result.kernel_ms<<" prepared_hit="<<result.prepared_hits<<"\n";
            }
            if(scheduled.size()>1&&i>0)decode_timings.push_back(decode_ms/double(scheduled.size()-1));
            const auto gpu_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-gpu_start).count();
            check(gpu.payload_h2d==0&&gpu.payload_d2h==0,"audio intermediate transfers");
            timings.push_back(gpu_ms);
            std::cout<<"cuda_route="<<(route==t::cuda_route::compiled?"compiled":"interpreter")
                     <<" iteration="<<i+1<<" execute_ms="<<gpu_ms<<" kernel_ms="<<gpu.kernel_ms
                     <<" graph="<<opts.graph<<" prepared_hit="<<gpu.prepared_hits<<"\n";
            if(i==0||i+1==repeat)validate_device();
        }
        if(repeat>1){
            std::vector<double> warm(timings.begin()+1,timings.end());
            std::sort(warm.begin(),warm.end());
            auto mid=warm.size()/2;
            auto median=warm.size()%2?warm[mid]:(warm[mid-1]+warm[mid])/2;
            std::cout<<"cuda_route="<<(route==t::cuda_route::compiled?"compiled":"interpreter")
                     <<" first_ms="<<timings.front()<<" warm_median_ms="<<median
                     <<" warm_min_ms="<<warm.front()<<" warm_max_ms="<<warm.back()
                     <<" warm_runs="<<warm.size()<<" between_run_uploads=0\n";
        }
        if(!decode_timings.empty()){
            std::sort(decode_timings.begin(),decode_timings.end());
            auto m=decode_timings.size()/2;double median=decode_timings.size()%2?decode_timings[m]:(decode_timings[m-1]+decode_timings[m])/2;
            if(voice_mode)std::cout<<"resident_voice_route="<<(route==t::cuda_route::compiled?"compiled":"interpreter")<<" warm_ms_per_prompt="<<median<<" prompt_replays="<<scheduled.size()-1<<"\n";
            else std::cout<<"resident_decode_route="<<(route==t::cuda_route::compiled?"compiled":"interpreter")
                <<" warm_ms_per_token="<<median<<" raw_tokens_per_second="<<1000.0/median<<" decode_steps="<<scheduled.size()-1<<"\n";
        }
        std::cout<<"cuda_validated=yes payload_h2d=0 payload_d2h=0\n";
        if(generate_limit&&route==t::cuda_route::compiled){
            check(repeat_decode&&scheduled.size()>=2&&generated_current!=t::none,"generation program missing");
            uint64_t scalar_bytes=0;unsigned count=0;bool eot_seen=false;
            const auto generation_start=std::chrono::steady_clock::now();
            auto launch=[&](size_t phase){
                t::cuda_stats stats{};
                if(!opts.graph||!prepared[phase].ready()||!exec.replay(mem,prepared[phase],stats))
                    stats=exec.execute(mem,scheduled[phase],bindings,route,true,opts,nullptr,opts.graph?&prepared[phase]:nullptr);
                check(!stats.payload_h2d&&!stats.payload_d2h,"generation intermediate payload transfer");
            };
            launch(0);
            for(unsigned i=0;i<generate_limit;++i){
                if(i)launch(1);
                float id=-1;auto& v=t::reg(p,generated_current);
                mem.download(fabric::offset(addresses.at(size_t(v.address.object-1)),v.address.offset),&id,4);scalar_bytes+=4;
                check(std::isfinite(id)&&id>=0&&id<generate_vocab&&std::floor(id)==id,"invalid generated token");
                ++count;
                std::cout<<"whisper_generated_token index="<<count<<" id="<<uint32_t(id)<<"\n";
                if(uint32_t(id)==generate_eot){eot_seen=true;break;}
            }
            std::cout<<"whisper_generation_complete=yes tokens="<<count<<" stop="<<(eot_seen?"eot":"limit")
                <<" scalar_d2h_bytes="<<scalar_bytes<<" payload_h2d=0 elapsed_ms="
                <<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-generation_start).count()<<"\n";
        }
        }
#endif
        if(!gpu_only)data=std::move(ref);
    }
    void expect(uint16_t r,const std::vector<float>& expected,float eps=1e-5f,float relative=0){
        const auto& view=t::reg(p,r);
        const auto& values=data.at(size_t(view.address.object-1));
        check(view.address.offset%4==0&&view.address.bytes==expected.size()*4,"expected size");
        auto offset=size_t(view.address.offset/4);
        check(offset<=values.size()&&expected.size()<=values.size()-offset,"expected range");
        for(size_t i=0;i<expected.size();++i){
            auto actual=values[offset+i];
            if(!std::isfinite(actual)||std::abs(actual-expected[i])>eps+relative*std::abs(expected[i])){
                std::cerr<<"register="<<r<<" object="<<view.address.object<<" index="<<i<<" expected="<<expected[i]<<" actual="<<actual<<"\n";
                throw std::runtime_error("audio numeric mismatch");
            }
        }
    }
};

static void real_fixture(const char* path,unsigned repeat,bool graph=false,bool gpu_only=false,const std::string& checkpoint_path={},unsigned generate=0){
    std::ifstream file(path,std::ios::binary);
    check(bool(file),"cannot open real audio fixture");
    char magic[8]{};uint32_t frames=0,mels=0,samples=0;
    file.read(magic,8);
    file.read(reinterpret_cast<char*>(&frames),4);
    file.read(reinterpret_cast<char*>(&mels),4);
    file.read(reinterpret_cast<char*>(&samples),4);
    const bool policy=std::memcmp(magic,"RFAUD8\0\0",8)==0;
    const bool incremental=policy||std::memcmp(magic,"RFAUD7\0\0",8)==0;
    const bool prefill=incremental||std::memcmp(magic,"RFAUD6\0\0",8)==0;
    const bool decoder=prefill||std::memcmp(magic,"RFAUD5\0\0",8)==0;
    const bool chain=decoder||std::memcmp(magic,"RFAUD4\0\0",8)==0;
    const bool transformer=chain||std::memcmp(magic,"RFAUD3\0\0",8)==0;
    const bool encoder=transformer||std::memcmp(magic,"RFAUD2\0\0",8)==0;
    check(bool(file)&&(encoder||std::memcmp(magic,"RFAUD1\0\0",8)==0)&&frames>=1&&frames<=3000&&
          (mels==80||mels==128)&&samples==400+(frames-1)*160,"invalid real audio fixture header");
    uint32_t width=0;
    if(encoder){file.read(reinterpret_cast<char*>(&width),4);check(bool(file)&&width>=1&&width<=1280,"invalid encoder width");}
    uint32_t heads=0;
    if(transformer){file.read(reinterpret_cast<char*>(&heads),4);check(bool(file)&&heads>=1&&heads<=32&&width%heads==0,"invalid encoder heads");}
    uint32_t blocks=transformer?1:0,final_norm=0;
    if(chain){file.read(reinterpret_cast<char*>(&blocks),4);file.read(reinterpret_cast<char*>(&final_norm),4);
        check(bool(file)&&blocks>=1&&blocks<=32&&final_norm<=1,"invalid encoder chain geometry");}
    uint32_t decoder_layers=0,decoder_heads=0,vocab=0,token=0;
    if(decoder){
        file.read(reinterpret_cast<char*>(&decoder_layers),4);
        file.read(reinterpret_cast<char*>(&decoder_heads),4);
        file.read(reinterpret_cast<char*>(&vocab),4);
        file.read(reinterpret_cast<char*>(&token),4);
        check(bool(file)&&final_norm&&decoder_layers>=1&&decoder_layers<=32&&
              decoder_heads>=1&&decoder_heads<=32&&width%decoder_heads==0&&
              vocab>=1&&vocab<=65536&&token<vocab,"invalid decoder geometry");
    }
    uint32_t prompt_rows=1;
    if(prefill){
        file.read(reinterpret_cast<char*>(&prompt_rows),4);
        check(bool(file)&&prompt_rows>=1&&prompt_rows<=32,"invalid decoder prompt length");
        for(uint32_t i=0;i<prompt_rows;++i){
            uint32_t id=0;file.read(reinterpret_cast<char*>(&id),4);
            check(bool(file)&&id<vocab&&(i!=0||id==token),"invalid decoder prompt token");
        }
    }
    uint32_t steps=0;
    if(incremental){file.read(reinterpret_cast<char*>(&steps),4);check(bool(file)&&(policy||steps>=1)&&steps<=8,"invalid decode steps");}
    uint32_t eot=0;
    if(policy){file.read(reinterpret_cast<char*>(&eot),4);check(bool(file)&&eot<vocab,"invalid EOT");}
    check(!generate||(policy&&steps&&gpu_only&&!checkpoint_path.empty()),"--generate requires policy fixture, decode steps, --gpu-only and --checkpoint");
    auto read=[&](size_t n){
        std::vector<float> out(n);
        file.read(reinterpret_cast<char*>(out.data()),std::streamsize(n*4));
        check(bool(file),"truncated real audio fixture");
        for(auto v:out)check(std::isfinite(v),"nonfinite real audio fixture");
        return out;
    };
    auto pcm=read(samples),filters=read(201*mels);
    auto expected_power=read(frames*201),expected_mel=read(frames*mels);
    std::vector<float> w1,b1,y1,w2,b2,y2;
    if(encoder){w1=read(size_t(3)*mels*width);b1=read(width);y1=read(size_t(frames)*width);
        w2=read(size_t(3)*width*width);b2=read(width);y2=read(size_t((frames+1)/2)*width);}

    fixture f;
    if(!checkpoint_path.empty()){
        check(gpu_only&&transformer,"--checkpoint requires --gpu-only and encoder weights");
        f.checkpoint=std::make_unique<a::whisper_checkpoint_ranges>(std::filesystem::u8path(checkpoint_path));
    }
    auto matrix=[&](const std::string& name,uint64_t rows,uint64_t cols){
        if(!f.checkpoint)return f.add(rows,cols,read(rows*cols));
        const auto& range=f.checkpoint->matrix(name,rows,cols);
        const auto offset=file.tellg();
        check(offset>=0&&uint64_t(offset)<=std::filesystem::file_size(path)&&rows*cols*4<=std::filesystem::file_size(path)-uint64_t(offset),"fixture matrix extent");
        file.seekg(std::streamoff(rows*cols*4),std::ios::cur);check(bool(file),"skip expanded fixture matrix");
        return f.add_source(rows,cols,range);
    };
    uint32_t capacity=prompt_rows+steps;
    if(generate){
        const auto& pos=f.checkpoint->tensor("decoder.positional_embedding");
        check(pos.type==t::dtype::f32&&pos.shape.size()==2&&pos.shape[1]==width&&pos.shape[0]<=2048&&
              generate<=pos.shape[0]-prompt_rows+1,"generation exceeds checkpoint position context");
        capacity=std::max<uint32_t>(capacity,prompt_rows+generate-1);
        f.generate_limit=generate;f.generate_eot=eot;f.generate_vocab=vocab;
    }
    auto projection=[&](uint16_t weights){return t::reg(f.p,weights).type==t::dtype::f16?t::op::matmul_f16_weight:t::op::matmul_f32_t;};
    auto input=f.add(1,samples,std::move(pcm)),fr=f.add(frames,400);
    auto w=a::hann_dft(400);
    auto wr=f.add(400,201,std::move(w.real)),wi=f.add(400,201,std::move(w.imag));
    auto real=f.add(frames,201),imag=f.add(frames,201),power=f.add(frames,201);
    auto mel=f.add(201,mels,std::move(filters)),output=f.add(frames,mels),temp=f.add(frames,mels);
    auto n=uint64_t(frames)*mels;
    auto ma=f.add(1,(n+1)/2),mb=f.add(1,(n+1)/2),sc=f.add(1,1),ones=f.add(1,n,std::vector<float>(n,1));
    f.p.register_budget=t::max_batch_registers;
    // Authorize the bounded real-fixture workload before the first macro validates it.
    // Full-context DFT alone exceeds the normal small-program budget.
    f.p.work_budget=t::max_program_work;
    a::frames(f.p,input,fr,160);a::power_spectrum(f.p,{fr,wr,wi,real,imag,power});
    a::logmel(f.p,{power,mel,output,temp,ma,mb,sc,ones});
    uint16_t enc1=t::none,enc2=t::none;
    if(encoder){
        auto layer=[&](uint16_t in,uint64_t rows,uint64_t cin,uint64_t stride,std::vector<float> w,std::vector<float> b){
            auto nout=(rows+stride-1)/stride;
            auto pad=f.add(rows+2,cin),weights=f.add(3*cin,width,std::move(w));
            auto bias=f.add(1,width,std::move(b)),ones=f.add(nout,1,std::vector<float>(nout,1));
            auto patch=f.add(nout,3*cin),dst=f.add(nout,width),tmp=f.add(nout,width);
            a::append(f.p,[&](t::program& c){
                a::emit(c,t::op::fill,pad);
                auto interior=a::slice(c,pad,cin,rows*cin,rows,cin);
                a::emit(c,t::op::copy,interior,in);
            });
            a::conv1d(f.p,{pad,weights,patch,dst,bias,ones,tmp},3,stride);
            a::append(f.p,[&](t::program& c){a::emit(c,t::op::gelu,dst,dst);});
            return dst;
        };
        enc1=layer(output,frames,mels,1,std::move(w1),std::move(b1));
        enc2=layer(enc1,frames,width,2,std::move(w2),std::move(b2));
    }
    std::vector<uint16_t> block_results;
    std::vector<std::vector<float>> block_expected;
    uint16_t normalized=t::none;
    std::vector<float> normalized_expected;
    if(transformer){
        const uint64_t rows=(frames+1)/2, d=width, dh=d/heads, hidden=4*d;
        const auto position=f.add(rows,d,read(rows*d));
        auto x=f.add(rows,d);
        a::append(f.p,[&](t::program& c){a::emit(c,t::op::add,x,enc2,position);});
        const auto ones_time=f.add(rows,1,std::vector<float>(rows,1));
        const auto ones_channel=f.add(1,d,std::vector<float>(d,1));
        auto norm=[&](uint16_t input){
            auto gamma=f.add(1,d,read(d)),beta=f.add(1,d,read(d));
            auto out=f.add(rows,d),sq=f.add(rows,d),expanded=f.add(rows,d);
            auto mean=f.add(rows,1),tmp=f.add(rows,1);
            a::layer_norm(f.p,{input,out,sq,expanded,mean,tmp,ones_channel,ones_time,gamma,beta});
            return out;
        };
        std::string prefix;
        auto linear=[&](uint16_t input,uint64_t out_channels,const char* name,bool has_bias=true){
            const auto in_channels=t::reg(f.p,input).shape[1];
            auto weights=matrix(prefix+name+".weight",out_channels,in_channels);
            auto out=f.add(rows,out_channels);
            uint16_t bias=t::none,tmp=t::none;
            if(has_bias){bias=f.add(1,out_channels,read(out_channels));tmp=f.add(rows,out_channels);}
            a::append(f.p,[&](t::program& c){
                a::emit(c,projection(weights),out,input,weights);
                if(has_bias){
                    a::emit(c,t::op::matmul_f32,tmp,ones_time,bias);
                    a::emit(c,t::op::add,out,out,tmp);
                }
            });
            return out;
        };
        for(uint32_t layer_index=0;layer_index<blocks;++layer_index){
            prefix="encoder.blocks."+std::to_string(layer_index)+".";
            auto z=norm(x);
            auto q=linear(z,d,"attn.query"),k=linear(z,d,"attn.key",false),v=linear(z,d,"attn.value");
            // Three whole-plane copies, then one window-attention instruction.
            auto attended=f.add(rows,d),packed=f.add(3*rows,d);
            a::append(f.p,[&](t::program& c){
                uint64_t plane=0;
                for(auto source:{q,k,v}){
                    auto dst=a::slice(c,packed,plane++*rows*d,rows*d,rows,d);
                    a::emit(c,t::op::copy,dst,source);
                }
                a::emit(c,t::op::attention_window,attended,packed,t::none,float(heads));
            });
            auto projected=linear(attended,d,"attn.out");
            auto residual=f.add(rows,d);
            a::append(f.p,[&](t::program& c){a::emit(c,t::op::add,residual,x,projected);});
            z=norm(residual);
            auto ff=linear(z,hidden,"mlp.0");
            a::append(f.p,[&](t::program& c){a::emit(c,t::op::gelu,ff,ff);});
            auto ffout=linear(ff,d,"mlp.2");
            auto block_result=f.add(rows,d);
            a::append(f.p,[&](t::program& c){a::emit(c,t::op::add,block_result,residual,ffout);});
            block_results.push_back(block_result);
            block_expected.push_back(read(rows*d));
            x=block_result;
        }
        if(final_norm){normalized=norm(x);normalized_expected=read(rows*d);}
    }
    std::vector<uint16_t> decoder_results;
    std::vector<std::vector<float>> decoder_expected;
    uint16_t decoder_norm=t::none,logits=t::none,selected_token=t::none;
    std::vector<float> decoder_norm_expected,logits_expected;
    std::vector<uint16_t> step_logits,step_tokens;
    std::vector<std::vector<float>> step_expected;
    if(decoder){
        const uint64_t d=width, hidden=4*d;
        uint64_t nr=prompt_rows;
        struct cached_weights {uint16_t w,b;};
        struct cache {uint16_t self_k=t::none,self_v=t::none,cross_k=t::none,cross_v=t::none;};
        std::vector<cached_weights> params;
        std::vector<cache> caches(decoder_layers);
        bool decoding=false;size_t cursor=0;
        uint16_t dynamic_pos=t::none;
        std::string prefix;
        auto parameters=[&](uint64_t wr,uint64_t wc,bool bias,uint64_t bias_size,const char* name=nullptr){
            if(decoding){check(cursor<params.size(),"decoder parameter cursor");return params[cursor++];}
            auto w=name?matrix(prefix+name+".weight",wr,wc):f.add(wr,wc,read(wr*wc));
            auto b=bias?f.add(1,bias_size,read(bias_size)):t::none;
            cached_weights pair{w,b};params.push_back(pair);return pair;
        };
        auto tok=f.add(nr,d,read(nr*d)),pos=f.add(nr,d,read(nr*d)),x=f.add(nr,d);
        a::append(f.p,[&](t::program& c){a::emit(c,t::op::add,x,tok,pos);});
        auto ones=f.add(nr,1,std::vector<float>(nr,1)),channels=f.add(1,d,std::vector<float>(d,1));
        auto norm=[&](uint16_t input){
            auto pair=parameters(1,d,true,d);auto gamma=pair.w,beta=pair.b;
            auto out=f.add(nr,d),sq=f.add(nr,d),expanded=f.add(nr,d);
            auto mean=f.add(nr,1),tmp=f.add(nr,1);
            a::layer_norm(f.p,{input,out,sq,expanded,mean,tmp,channels,ones,gamma,beta});
            return out;
        };
        auto linear=[&](uint16_t input,uint64_t out_channels,const char* name,bool has_bias=true){
            auto iv=t::reg(f.p,input);const auto rows=iv.shape[0],in_channels=iv.shape[1];
            auto pair=parameters(out_channels,in_channels,has_bias,out_channels,name);
            auto weights=pair.w,bias=pair.b;
            auto out=f.add(rows,out_channels);
            uint16_t tmp=t::none,ones_rows=t::none;
            if(has_bias){
                tmp=f.add(rows,out_channels);
                ones_rows=rows==nr?ones:f.add(rows,1,std::vector<float>(rows,1));
            }
            a::append(f.p,[&](t::program& c){
                a::emit(c,projection(weights),out,input,weights);
                if(has_bias){a::emit(c,t::op::matmul_f32,tmp,ones_rows,bias);a::emit(c,t::op::add,out,out,tmp);}
            });
            return out;
        };
        auto attention=[&](uint16_t q,uint16_t k,uint16_t v,uint16_t active=t::none){
            const uint64_t qr=t::reg(f.p,q).shape[0],kr=t::reg(f.p,k).shape[0];
            auto out=f.add(qr,d),packed=f.add(qr+2*kr,d);
            a::append(f.p,[&](t::program& c){
                uint64_t offset=0;
                for(auto source:{q,k,v}){
                    auto count=a::extent(c,source);
                    auto dst=a::slice(c,packed,offset,count,count/d,d);
                    a::emit(c,t::op::copy,dst,source);offset+=count;
                }
                a::emit(c,t::op::attention_window,out,packed,active,float(decoder_heads));
            });
            return out;
        };
        auto causal_attention=[&](uint16_t q,uint16_t k,uint16_t v){
            // Restrict each query to its exact prefix using resident range views.
            // A future batched causal kernel can replace this bounded prefill lowering.
            auto out=f.add(nr,d);
            for(uint64_t row=0;row<nr;++row){
                auto packed=f.add(1+2*(row+1),d);
                a::append(f.p,[&](t::program& c){
                    auto qrow=a::slice(c,q,row*d,d,1,d);
                    auto kp=a::slice(c,k,0,(row+1)*d,row+1,d);
                    auto vp=a::slice(c,v,0,(row+1)*d,row+1,d);
                    auto dstq=a::slice(c,packed,0,d,1,d);
                    auto dstk=a::slice(c,packed,d,(row+1)*d,row+1,d);
                    auto dstv=a::slice(c,packed,(row+2)*d,(row+1)*d,row+1,d);
                    auto dst=a::slice(c,out,row*d,d,1,d);
                    a::emit(c,t::op::copy,dstq,qrow);
                    a::emit(c,t::op::copy,dstk,kp);
                    a::emit(c,t::op::copy,dstv,vp);
                    a::emit(c,t::op::attention_window,dst,packed,t::none,float(decoder_heads));
                });
            }
            return out;
        };
        auto residual=[&](uint16_t input,uint16_t projection){
            auto out=f.add(nr,d);
            a::append(f.p,[&](t::program& c){a::emit(c,t::op::add,out,input,projection);});
            return out;
        };
        auto run_decoder=[&](uint16_t input,uint64_t position){
        auto x=input;
        for(uint32_t block=0;block<decoder_layers;++block){
            auto& cache=caches[block];
            prefix="decoder.blocks."+std::to_string(block)+".";
            auto z=norm(x);
            auto q=linear(z,d,"attn.query"),k=linear(z,d,"attn.key",false),v=linear(z,d,"attn.value");
            uint16_t attended=t::none;
            if(!decoding){
                if(steps){
                    cache.self_k=f.add(capacity,d);cache.self_v=f.add(capacity,d);
                    a::append(f.p,[&](t::program& c){
                        auto sk=a::slice(c,cache.self_k,0,nr*d,nr,d),sv=a::slice(c,cache.self_v,0,nr*d,nr,d);
                        a::emit(c,t::op::copy,sk,k);a::emit(c,t::op::copy,sv,v);
                        // Initialize unused tail so repeat verification sees deterministic contents.
                        auto tk=a::slice(c,cache.self_k,nr*d,(capacity-nr)*d),tv=a::slice(c,cache.self_v,nr*d,(capacity-nr)*d);
                        a::emit(c,t::op::fill,tk);a::emit(c,t::op::fill,tv);
                    });
                }
                attended=nr==1?attention(q,k,v):causal_attention(q,k,v);
            }else{
                a::append(f.p,[&](t::program& c){
                    a::emit(c,t::op::kv_store,cache.self_k,k,dynamic_pos);
                    a::emit(c,t::op::kv_store,cache.self_v,v,dynamic_pos);
                });
                attended=attention(q,cache.self_k,cache.self_v,dynamic_pos);
            }
            x=residual(x,linear(attended,d,"attn.out"));
            z=norm(x);
            q=linear(z,d,"cross_attn.query");
            if(!decoding){
                k=linear(normalized,d,"cross_attn.key",false);v=linear(normalized,d,"cross_attn.value");
                cache.cross_k=k;cache.cross_v=v;
            }else{
                // Keep parameter cursor aligned, but do not execute encoder K/V projections again.
                (void)parameters(d,d,false,d);(void)parameters(d,d,true,d);
                k=cache.cross_k;v=cache.cross_v;
            }
            x=residual(x,linear(attention(q,k,v),d,"cross_attn.out"));
            z=norm(x);
            auto ff=linear(z,hidden,"mlp.0");
            a::append(f.p,[&](t::program& c){a::emit(c,t::op::gelu,ff,ff);});
            x=residual(x,linear(ff,d,"mlp.2"));
            if(!decoding){decoder_results.push_back(x);decoder_expected.push_back(read(nr*d));}
        }
        return norm(x);
        };
        decoder_norm=run_decoder(x,0);decoder_norm_expected=read(nr*d);
        auto table=f.add(vocab,d,read(uint64_t(vocab)*d));
        logits=f.add(1,vocab);selected_token=f.add(1,1);
        logits_expected=read(vocab);
        uint16_t mask=t::none;
        if(policy){
            auto values=read(vocab);
            check(values[eot]==0&&std::all_of(values.begin(),values.end(),[](float x){return x==0||x==-1e9f;}),"invalid suppression mask");
            mask=f.add(1,vocab,std::move(values));
        }
        a::append(f.p,[&](t::program& c){
            auto last=a::slice(c,decoder_norm,(nr-1)*d,d,1,d);
            a::emit(c,t::op::matmul_f32_t,logits,last,table);
            if(policy)a::emit(c,t::op::add,logits,logits,mask);
            a::emit(c,t::op::argmax_token,selected_token,logits);
        });
        if(steps){
            std::vector<float> positions(uint64_t(prompt_rows+steps)*d,0.f);
            for(uint32_t step=0;step<steps;++step){
                auto pos=read(d);
                std::copy(pos.begin(),pos.end(),positions.begin()+uint64_t(prompt_rows+step)*d);
                step_expected.push_back(read(vocab));
            }
            auto pos_table=generate?f.add_source(f.checkpoint->tensor("decoder.positional_embedding").shape[0],d,f.checkpoint->tensor("decoder.positional_embedding")):f.add(prompt_rows+steps,d,std::move(positions));
            dynamic_pos=f.add(1,1);auto current=f.add(1,1),one=f.add(1,1,{1});
            f.generated_current=current;
            auto history=f.add(capacity,vocab),ids=f.add(capacity,1);
            a::append(f.p,[&](t::program& c){
                a::emit(c,t::op::fill,dynamic_pos,t::none,t::none,float(prompt_rows));
                a::emit(c,t::op::copy,current,selected_token);
                a::emit(c,t::op::fill,history);a::emit(c,t::op::fill,ids);
            });
            f.seal_phase();
            nr=1;ones=f.add(1,1,{1});decoding=true;cursor=0;
            auto emb=f.add(1,d),position=f.add(1,d),input=f.add(1,d);
            a::append(f.p,[&](t::program& c){
                a::emit(c,t::op::token_gather,emb,table,current);
                a::emit(c,t::op::token_gather,position,pos_table,dynamic_pos);
                a::emit(c,t::op::add,input,emb,position);
            });
            auto state=run_decoder(input,0);
            check(cursor==params.size(),"decoder parameter reuse mismatch");
            auto scores=f.add(1,vocab);
            a::append(f.p,[&](t::program& c){
                a::emit(c,t::op::matmul_f32_t,scores,state,table);
                if(policy)a::emit(c,t::op::add,scores,scores,mask);
                a::emit(c,t::op::argmax_token,current,scores);
                a::emit(c,t::op::kv_store,history,scores,dynamic_pos);
                a::emit(c,t::op::kv_store,ids,current,dynamic_pos);
                a::emit(c,t::op::add,dynamic_pos,dynamic_pos,one);
                for(uint32_t step=0;step<steps;++step){
                    step_logits.push_back(a::slice(c,history,uint64_t(prompt_rows+step)*vocab,vocab,1,vocab));
                    step_tokens.push_back(a::slice(c,ids,prompt_rows+step,1,1,1));
                }
            });
            f.seal_phase();f.repeat_decode=steps;
        }
    }
    check(file.peek()==std::char_traits<char>::eof(),"trailing real audio fixture bytes");
    std::vector<fixture::output_check> checks;
    checks.push_back({power,&expected_power,.001f,2e-5f});
    checks.push_back({output,&expected_mel,.0005f,0});
    if(encoder){checks.push_back({enc1,&y1,.003f,.0005f});checks.push_back({enc2,&y2,.008f,.001f});}
    for(size_t i=0;i<block_results.size();++i)checks.push_back({block_results[i],&block_expected[i],.025f,.002f});
    if(final_norm)checks.push_back({normalized,&normalized_expected,.025f,.002f});
    std::vector<std::vector<float>> expected_ids;
    expected_ids.reserve(1+steps);
    if(decoder){
        for(size_t i=0;i<decoder_results.size();++i)checks.push_back({decoder_results[i],&decoder_expected[i],.05f,.003f});
        checks.push_back({decoder_norm,&decoder_norm_expected,.04f,.003f});
        checks.push_back({logits,&logits_expected,.08f,.003f});
        auto add_id=[&](uint16_t reg,const std::vector<float>& scores){
            expected_ids.push_back({float(std::distance(scores.begin(),std::max_element(scores.begin(),scores.end())))});
            checks.push_back({reg,&expected_ids.back(),0,0});
        };
        add_id(selected_token,logits_expected);
        for(size_t i=0;i<step_logits.size();++i){
            checks.push_back({step_logits[i],&step_expected[i],.08f,.003f});
            add_id(step_tokens[i],step_expected[i]);
        }
    }
    f.run(repeat,transformer,graph,gpu_only,checks);
    if(transformer){
        for(size_t i=0;i<block_results.size();++i){
            f.expect(block_results[i],block_expected[i],.025f,.002f);
            std::cout<<"whisper_encoder_block_validated=yes block="<<i<<" heads="<<heads
                     <<" attention=unmasked_window\n";
        }
        if(final_norm){f.expect(normalized,normalized_expected,.025f,.002f);
            std::cout<<"whisper_encoder_final_norm_validated=yes\n";}
        std::cout<<"whisper_encoder_chain_validated=yes blocks="<<blocks<<" final_norm="<<final_norm<<"\n";
    }
    if(decoder){
        for(size_t i=0;i<decoder_results.size();++i){
            f.expect(decoder_results[i],decoder_expected[i],.05f,.003f);
            std::cout<<"whisper_decoder_block_validated=yes block="<<i<<" input_token="<<token<<"\n";
        }
        f.expect(decoder_norm,decoder_norm_expected,.04f,.003f);
        f.expect(logits,logits_expected,.08f,.003f);
        auto& values=f.data.at(size_t(t::reg(f.p,logits).address.object-1));
        auto actual=std::distance(values.begin(),std::max_element(values.begin(),values.end()));
        auto expected=std::distance(logits_expected.begin(),std::max_element(logits_expected.begin(),logits_expected.end()));
        check(actual==expected,"decoder raw logit argmax mismatch");
        f.expect(selected_token,{float(expected)},0);
        std::cout<<"whisper_resident_argmax_validated=yes token="<<actual<<"\n";
        if(prefill)std::cout<<"whisper_causal_prefill_validated=yes prompt_rows="<<prompt_rows<<"\n";
        if(policy)std::cout<<"whisper_token_suppression_validated=yes eot="<<eot<<"\n";
        for(size_t i=0;i<step_logits.size();++i){
            f.expect(step_logits[i],step_expected[i],.08f,.003f);
            auto id=std::distance(step_expected[i].begin(),std::max_element(step_expected[i].begin(),step_expected[i].end()));
            f.expect(step_tokens[i],{float(id)},0);
            std::cout<<"whisper_incremental_step_validated=yes step="<<i+1<<" raw_argmax="<<id<<"\n";
        }
        if(steps)std::cout<<"whisper_resident_decode_validated=yes steps="<<steps<<" encoder_runs=1 cross_kv_reused=yes self_kv_appended=yes\n";
        std::cout<<"whisper_decoder_raw_logits_validated=yes layers="<<decoder_layers
                 <<" vocab="<<vocab<<" input_token="<<token<<" raw_argmax="<<actual<<"\n";
    }
    if(encoder){
        f.expect(enc1,y1,.003f,.0005f);f.expect(enc2,y2,.008f,.001f);
        std::cout<<"whisper_encoder_convolutions_validated=yes width="<<width
                 <<" output_frames="<<(frames+1)/2<<"\n";
    }
    f.expect(power,expected_power,.001f,2e-5f);
    f.expect(output,expected_mel,.0005f);
    std::cout<<"real_audio_fixture_validated=yes frames="<<frames<<" mels="<<mels
             <<" normalization=window_global\n";
}


// Complete DAC waveform synthesis from a small deterministic latent input.
// Time-major layout; dilated conv lowered as tap projections and accumulation
// rather than creating thousands of per-frame slice operations.
static void dac_fixture(const char* path,unsigned repeat,bool graph,bool serve=false){
    std::ifstream file(path,std::ios::binary);char magic[8]{};uint32_t rows=0;
    file.read(magic,8);file.read(reinterpret_cast<char*>(&rows),4);
    const bool upsample=!std::memcmp(magic,"RFQDAC2",8);
    check(bool(file)&&(upsample||!std::memcmp(magic,"RFQDAC1",8))&&rows>=1&&rows<=(serve?32:2),"invalid DAC fixture");
    auto read=[&](uint64_t n){
        check(n<=t::max_work,"DAC fixture extent");std::vector<float> v(size_t(n),0.f);
        file.read(reinterpret_cast<char*>(v.data()),std::streamsize(n*4));
        check(bool(file),"truncated DAC fixture");
        for(float x:v)check(std::isfinite(x),"nonfinite DAC fixture");
        return v;
    };
    fixture f;f.p.register_budget=t::max_batch_registers;f.p.work_budget=t::max_program_work;
    std::vector<uint16_t> taps;std::vector<std::vector<float>> expected;
    auto capture=[&](uint16_t reg){taps.push_back(reg);expected.push_back(read(t::reg(f.p,reg).elements()));};
    auto bias=[&](uint16_t input,std::vector<float> b){
        auto v=t::reg(f.p,input);auto nr=v.shape[0],nc=v.shape[1];
        auto gain=f.add(1,nc,std::move(b)),ones=f.add(nr,1,std::vector<float>(nr,1)),tmp=f.add(nr,nc);
        a::emit(f.p,t::op::matmul_f32,tmp,ones,gain);a::emit(f.p,t::op::add,input,input,tmp);
        return input;
    };
    auto conv=[&](uint16_t input,uint64_t oc,uint64_t k,uint64_t dilation=1){
        auto shape=t::reg(f.p,input).shape;auto nr=shape[0],ic=shape[1],pad=(k-1)*dilation;
        auto padded=f.add(nr+pad,ic),dest=f.add(nr,oc),tmp=f.add(nr,oc);
        a::emit(f.p,t::op::fill,padded);
        auto interior=a::slice(f.p,padded,pad*ic,nr*ic,nr,ic);a::emit(f.p,t::op::copy,interior,input);
        a::emit(f.p,t::op::fill,dest);
        for(uint64_t tap=0;tap<k;++tap){
            auto weight=f.add(oc,ic,read(oc*ic));
            auto src=a::slice(f.p,padded,tap*dilation*ic,nr*ic,nr,ic);
            a::emit(f.p,t::op::matmul_f32_t,tmp,src,weight);a::emit(f.p,t::op::add,dest,dest,tmp);
        }
        return bias(dest,read(oc));
    };
    auto snake=[&](uint16_t input){
        auto shape=t::reg(f.p,input).shape;auto nr=shape[0],nc=shape[1];
        auto alpha=f.add(1,nc,read(nc)),beta=f.add(1,nc,read(nc));
        auto dest=f.add(nr,nc),ones=f.add(nr,1,std::vector<float>(nr,1)),at=f.add(nr,nc),bt=f.add(nr,nc);
        a::snake_beta(f.p,{input,dest,alpha,beta,ones,at,bt});return dest;
    };
    auto transconv=[&](uint16_t input,uint64_t oc,uint64_t stride,uint64_t kernel=0){
        auto shape=t::reg(f.p,input).shape;auto nr=shape[0],ic=shape[1],k=kernel?kernel:2*stride;
        check(k==stride||k==2*stride,"DAC transconv kernel");
        auto w=f.add(ic,k*oc,read(ic*k*oc));auto b=read(oc);
        auto tmp=f.add(nr,k*oc);
        a::emit(f.p,t::op::matmul_f32,tmp,input,w);
        uint16_t cropped=t::none;
        if(k==stride)cropped=a::slice(f.p,tmp,0,nr*stride*oc,nr*stride,oc);
        else{
            // Each projected row holds two stride-wide halves. Keep the
            // first half and add the previous row's second half; discard
            // the final overlap, exactly matching causal right trim.
            const uint64_t span=stride*oc;
            auto first=f.add(nr,span);
            a::emit(f.p,t::op::window_pack,first,tmp,t::none,float(2*span));
            if(nr>1){
                auto tail=a::slice(f.p,tmp,span,(nr-1)*2*span,nr-1,2*span);
                auto prior=f.add(nr-1,span);
                a::emit(f.p,t::op::window_pack,prior,tail,t::none,float(2*span));
                auto dest=a::slice(f.p,first,span,(nr-1)*span,nr-1,span);
                a::emit(f.p,t::op::add,dest,dest,prior);
            }
            cropped=a::slice(f.p,first,0,nr*span,nr*stride,oc);
        }
        return bias(cropped,std::move(b));
    };
    auto pointwise=[&](uint16_t input,uint64_t oc){
        auto shape=t::reg(f.p,input).shape;auto weight=f.add(oc,shape[1],read(oc*shape[1]));
        auto dest=f.add(shape[0],oc);
        a::emit(f.p,t::op::matmul_f32_t,dest,input,weight);return bias(dest,read(oc));
    };
    auto convnext=[&](uint16_t input){
        auto shape=t::reg(f.p,input).shape;auto nr=shape[0],c=shape[1];
        auto padded=f.add(nr+6,c),dest=f.add(nr,c),tmp=f.add(nr,c);
        a::emit(f.p,t::op::fill,padded);
        auto interior=a::slice(f.p,padded,6*c,nr*c,nr,c);a::emit(f.p,t::op::copy,interior,input);
        a::emit(f.p,t::op::fill,dest);
        for(uint64_t j=0;j<7;++j){
            auto tap=read(c);std::vector<float> repeated;
            for(uint64_t row=0;row<nr;++row)repeated.insert(repeated.end(),tap.begin(),tap.end());
            auto w=f.add(nr,c,std::move(repeated)),src=a::slice(f.p,padded,j*c,nr*c,nr,c);
            a::emit(f.p,t::op::mul,tmp,src,w);a::emit(f.p,t::op::add,dest,dest,tmp);
        }
        dest=bias(dest,read(c));
        auto gamma=f.add(1,c,read(c)),beta=f.add(1,c,read(c));
        auto normalized=f.add(nr,c),sq=f.add(nr,c),expanded=f.add(nr,c);
        auto mean=f.add(nr,1),rt=f.add(nr,1),ones_c=f.add(1,c,std::vector<float>(c,1)),ones_t=f.add(nr,1,std::vector<float>(nr,1));
        a::layer_norm(f.p,{dest,normalized,sq,expanded,mean,rt,ones_c,ones_t,gamma,beta},1e-6f);
        auto h=pointwise(normalized,4*c);
        a::emit(f.p,t::op::gelu,h,h);h=pointwise(h,c);
        auto scale=read(c);std::vector<float> repeated;
        for(uint64_t row=0;row<nr;++row)repeated.insert(repeated.end(),scale.begin(),scale.end());
        auto gain=f.add(nr,c,std::move(repeated));
        a::emit(f.p,t::op::mul,h,h,gain);
        auto y=f.add(nr,c);a::emit(f.p,t::op::add,y,input,h);return y;
    };
    auto input=f.add(rows,1024,read(uint64_t(rows)*1024));auto x=input;
    if(upsample)for(unsigned i=0;i<2;++i){x=convnext(transconv(x,1024,2,2));capture(x);}
    x=conv(x,1536,7);capture(x);
    const uint64_t channels[]={768,384,192,96},strides[]={8,5,4,3};
    for(unsigned i=0;i<4;++i){
        auto oc=channels[i];x=transconv(snake(x),oc,strides[i]);
        for(uint64_t dilation:{1ull,3ull,9ull}){
            auto h=conv(snake(x),oc,7,dilation);h=conv(snake(h),oc,1);
            auto nr=t::reg(f.p,x).shape[0];auto dest=f.add(nr,oc);
            a::emit(f.p,t::op::add,dest,x,h);x=dest;
        }
        capture(x);
    }
    x=conv(snake(x),1,7);capture(x);
    check(file.peek()==std::char_traits<char>::eof(),"trailing DAC fixture bytes");
    std::vector<fixture::output_check> checks;
    for(size_t i=0;i<taps.size();++i)checks.push_back({taps[i],&expected[i],.015f,.01f});
    if(serve){
#ifdef ROOTS_AUDIO_CUDA
        f.serve_dac(input,x,checks);return;
#else
        throw std::runtime_error("DAC session requires CUDA");
#endif
    }
    f.run(repeat,true,graph,true,checks);
    for(size_t i=0;i<taps.size();++i)f.expect(taps[i],expected[i],.015f,.01f);
    std::cout<<"qwen_dac_waveform_validated=yes blocks=4 residual_units=12 samples="<<t::reg(f.p,x).elements()<<" rate=24000\n";
    if(upsample)std::cout<<"qwen_upsample_dac_validated=yes upsample_blocks=2 samples="<<t::reg(f.p,x).elements()<<" rate=24000\n";
}


static void speaker_fixture(const char* path,unsigned repeat,const char* export_path=nullptr){
    std::ifstream file(path,std::ios::binary);char magic[8]{};uint32_t rows=0,samples=0,emb=0;
    file.read(magic,8);file.read(reinterpret_cast<char*>(&rows),4);file.read(reinterpret_cast<char*>(&samples),4);file.read(reinterpret_cast<char*>(&emb),4);
    check(bool(file)&&!std::memcmp(magic,"RFSPEAK1",8)&&rows>=16&&rows<=4096&&samples==1024+(rows-1)*256&&emb>=1&&emb<=4096,"speaker fixture geometry");
    auto read=[&](uint64_t n){
        check(n<=t::max_work,"speaker fixture extent");
        std::vector<float> v(size_t(n),0.f);file.read(reinterpret_cast<char*>(v.data()),std::streamsize(n*4));
        check(bool(file),"truncated speaker fixture");for(float x:v)check(std::isfinite(x),"nonfinite speaker fixture");return v;
    };
    fixture f;f.p.register_budget=t::max_batch_registers;f.p.work_budget=t::max_program_work;
    std::vector<uint16_t> taps;std::vector<std::vector<float>> expected;
    auto capture=[&](uint16_t r){taps.push_back(r);expected.push_back(read(t::reg(f.p,r).elements()));};
    auto shape=[&](uint16_t r){return t::reg(f.p,r).shape;};
    auto out=[&](uint64_t n,uint64_t c){return f.add(n,c);};
    auto fill=[&](uint64_t n,uint64_t c,float value){return f.add(n,c,std::vector<float>(n*c,value));};
    auto unary=[&](t::op op,uint16_t src,float imm=0.f){
        auto sh=shape(src);auto d=out(sh[0],sh[1]);a::emit(f.p,op,d,src,t::none,imm);return d;
    };
    auto binary=[&](t::op op,uint16_t lhs,uint16_t rhs){
        auto sh=shape(lhs);auto d=out(sh[0],sh[1]);a::emit(f.p,op,d,lhs,rhs);return d;
    };
    auto plus_scalar=[&](uint16_t src,float value){
        auto sh=shape(src);auto c=fill(sh[0],sh[1],value);return binary(t::op::add,src,c);
    };
    auto sqrt_eps=[&](uint16_t src,float eps){
        auto x=plus_scalar(src,eps);return binary(t::op::mul,x,unary(t::op::rsqrt,x));
    };
    auto broadcast=[&](uint16_t src,uint64_t n){
        auto sh=shape(src);check(sh[0]==1,"speaker broadcast");
        if(n==1)return src;
        auto d=out(n,sh[1]);a::emit(f.p,t::op::matmul_f32,d,fill(n,1,1),src);return d;
    };
    auto reduce=[&](uint16_t src,bool mean){
        auto sh=shape(src);auto d=out(1,sh[1]);
        a::emit(f.p,t::op::matmul_f32,d,fill(1,sh[0],mean?1.f/float(sh[0]):1.f),src);return d;
    };
    auto channels=[&](uint16_t src,uint64_t first,uint64_t count){
        auto sh=shape(src);check(first+count<=sh[1],"speaker channel range");
        auto view=a::slice(f.p,src,first,(sh[0]-1)*sh[1]+count);
        auto d=out(sh[0],count);a::emit(f.p,t::op::window_pack,d,view,t::none,float(sh[1]));return d;
    };
    auto concat=[&](const std::vector<uint16_t>& parts){
        uint64_t nr=shape(parts.at(0))[0],nc=0;
        for(auto p:parts){auto sh=shape(p);check(sh[0]==nr,"speaker concat rows");nc+=sh[1];}
        auto dest=out(nr,nc);a::emit(f.p,t::op::fill,dest);uint64_t offset=0;
        for(auto p:parts){a::emit(f.p,t::op::channel_store,dest,p,t::none,float(offset));offset+=shape(p)[1];}
        return dest;
    };
    auto transpose=[&](uint16_t src){
        auto sh=shape(src);auto d=out(sh[1],sh[0]);a::emit(f.p,t::op::transpose_f32,d,src);return d;
    };
    auto conv=[&](uint16_t input,uint64_t oc,uint64_t k=1,uint64_t dilation=1,bool relu=false){
        auto sh=shape(input);auto nr=sh[0],ic=sh[1],pad=(k-1)*dilation/2;
        check(pad<nr,"speaker reflection pad");
        auto padded=input;
        if(pad){
            padded=out(nr+2*pad,ic);
            auto center=a::slice(f.p,padded,pad*ic,nr*ic,nr,ic);a::emit(f.p,t::op::copy,center,input);
            for(uint64_t i=0;i<pad;++i){
                auto left=a::slice(f.p,input,(pad-i)*ic,ic);
                auto right=a::slice(f.p,input,(nr-2-i)*ic,ic);
                auto dl=a::slice(f.p,padded,i*ic,ic),dr=a::slice(f.p,padded,(pad+nr+i)*ic,ic);
                a::emit(f.p,t::op::copy,dl,left);a::emit(f.p,t::op::copy,dr,right);
            }
        }
        auto dest=out(nr,oc),tmp=out(nr,oc);a::emit(f.p,t::op::fill,dest);
        for(uint64_t j=0;j<k;++j){
            auto weight=f.add(oc,ic,read(oc*ic)),src=a::slice(f.p,padded,j*dilation*ic,nr*ic,nr,ic);
            a::emit(f.p,t::op::matmul_f32_t,tmp,src,weight);a::emit(f.p,t::op::add,dest,dest,tmp);
        }
        auto bias=f.add(1,oc,read(oc));a::emit(f.p,t::op::add,dest,dest,broadcast(bias,nr));
        if(relu)a::emit(f.p,t::op::relu,dest,dest);
        return dest;
    };
    // Qwen's 24 kHz, 1024 FFT, 256 hop, magnitude Slaney log-mel.
    auto pcm=f.add(1,samples,read(samples)),bank=f.add(513,128,read(513*128));
    auto fr=out(rows,1024);auto w=a::hann_dft(1024);
    auto wr=f.add(1024,513,std::move(w.real)),wi=f.add(1024,513,std::move(w.imag));
    auto real=out(rows,513),imag=out(rows,513),power=out(rows,513);
    a::frames(f.p,pcm,fr,256);a::power_spectrum(f.p,{fr,wr,wi,real,imag,power});
    auto magnitude=sqrt_eps(power,1e-9f),mel=out(rows,128);
    a::emit(f.p,t::op::matmul_f32,mel,magnitude,bank);
    mel=unary(t::op::log,plus_scalar(unary(t::op::relu,plus_scalar(mel,-1e-5f)),1e-5f));capture(mel);
    auto x=conv(mel,512,5,1,true);capture(x);
    std::vector<uint16_t> blocks;
    for(uint64_t dilation:{2ull,3ull,4ull}){
        auto res=x,h=conv(x,512,1,1,true);
        std::vector<uint16_t> parts{channels(h,0,64)};
        for(uint64_t j=1;j<8;++j){
            auto chunk=channels(h,j*64,64);
            if(j>=2)chunk=binary(t::op::add,chunk,parts.back());
            parts.push_back(conv(chunk,64,3,dilation,true));
        }
        h=conv(concat(parts),512,1,1,true);
        auto se=conv(reduce(h,true),128,1,1,true);se=conv(se,512);
        auto sigmoid_den=plus_scalar(unary(t::op::exp,unary(t::op::scale,se,-1.f)),1.f);
        auto gated=binary(t::op::div,h,broadcast(sigmoid_den,rows));
        x=binary(t::op::add,res,gated);blocks.push_back(x);capture(x);
    }
    x=conv(concat(blocks),1536,1,1,true);capture(x);
    auto mean=reduce(x,true),center=binary(t::op::sub,x,broadcast(mean,rows));
    auto std=sqrt_eps(reduce(binary(t::op::mul,center,center),true),1e-12f);
    auto att=concat({x,broadcast(mean,rows),broadcast(std,rows)});
    att=unary(t::op::tanh,conv(att,128,1,1,true));att=conv(att,1536);
    auto prob=transpose(unary(t::op::softmax,transpose(att)));
    mean=reduce(binary(t::op::mul,prob,x),false);
    center=binary(t::op::sub,x,broadcast(mean,rows));
    std=sqrt_eps(reduce(binary(t::op::mul,prob,binary(t::op::mul,center,center)),false),1e-12f);
    auto stats=concat({mean,std});capture(stats);
    auto embedding=conv(stats,emb);capture(embedding);
    check(file.peek()==std::char_traits<char>::eof(),"trailing speaker fixture bytes");
    // Three distinct prompt consumers reuse the embedding and one prepared
    // graph. Extraction is performed once at the beginning of each trial.
    constexpr uint64_t requests=3;
    auto counter=out(1,1),history=out(requests,emb),one=fill(1,1,1);
    a::emit(f.p,t::op::fill,counter);a::emit(f.p,t::op::fill,history);f.seal_phase();
    std::vector<float> prompt(requests*emb),oracle(requests*emb);
    for(size_t j=0;j<prompt.size();++j){prompt[j]=float(.01*std::sin(double(j)*.17));oracle[j]=prompt[j]+expected.back()[j%emb];}
    auto table=f.add(requests,emb,std::move(prompt)),current=out(1,emb),conditioned=out(1,emb);
    a::emit(f.p,t::op::token_gather,current,table,counter);a::emit(f.p,t::op::add,conditioned,current,embedding);
    a::emit(f.p,t::op::kv_store,history,conditioned,counter);a::emit(f.p,t::op::add,counter,counter,one);
    f.seal_phase();f.repeat_decode=requests;f.voice_mode=true;
    taps.push_back(history);expected.push_back(std::move(oracle));
    std::vector<fixture::output_check> checks;
    for(size_t i=0;i<taps.size();++i)checks.push_back({taps[i],&expected[i],i==0?.012f:.025f,.01f});
    f.run(repeat,true,true,true,checks);
    for(size_t i=0;i<taps.size();++i)f.expect(taps[i],expected[i],i==0?.012f:.025f,.01f);
    if(export_path){
        auto v=t::reg(f.p,embedding);const auto& values=f.data.at(size_t(v.address.object-1));
        std::ofstream out(std::filesystem::u8path(export_path),std::ios::binary|std::ios::trunc);
        check(bool(out.write(reinterpret_cast<const char*>(values.data()+v.address.offset/4),v.address.bytes)),"speaker export failed");
    }
    std::cout<<"qwen_speaker_conditioning_validated=yes frames="<<rows<<" embedding_width="<<emb
        <<" extraction_runs_per_trial=1 resident_prompt_replays="<<requests<<"\n";
}

int main(int argc,char** argv){
#ifdef ROOTS_AUDIO_CUDA
    int devices=0;if(cuInit(0)!=CUDA_SUCCESS||cuDeviceGetCount(&devices)!=CUDA_SUCCESS||!devices)return 77;
#endif
    try{
        if((argc==4||argc==5)&&std::string(argv[1])=="--speaker-fixture"){
            auto repeat=std::stoul(argv[3]);check(repeat>=1&&repeat<=20,"speaker repeat must be 1..20");
            speaker_fixture(argv[2],unsigned(repeat),argc==5?argv[4]:nullptr);return 0;
        }
        if((argc==4||argc==5)&&std::string(argv[1])=="--dac-fixture"){
            auto repeat=std::stoul(argv[3]);check(repeat>=1&&repeat<=20,"DAC repeat must be 1..20");
            check(argc==4||std::string(argv[4])=="--serve","DAC session flag");
            dac_fixture(argv[2],unsigned(repeat),true,argc==5);return 0;
        }
        if(argc>=3&&std::string(argv[1])=="--fixture"){
            unsigned repeat=1,generate=0;bool graph=false,gpu_only=false;std::string checkpoint;
            for(int arg=3;arg<argc;++arg){
                const std::string flag=argv[arg];
                if(flag=="--graph"){graph=true;continue;}
                if(flag=="--gpu-only"){gpu_only=true;continue;}
                if(flag=="--checkpoint"){check(arg+1<argc,"checkpoint path required");checkpoint=argv[++arg];continue;}
                if(flag=="--generate"){
                    check(arg+1<argc,"generation limit required");std::string n=argv[++arg];size_t used=0;auto v=std::stoul(n,&used);
                    check(used==n.size()&&v>=1&&v<=448,"generation limit must be 1..448");generate=unsigned(v);continue;
                }
                check(flag=="--repeat"&&arg+1<argc,"expected --repeat N, --graph or --gpu-only");
                std::string value=argv[++arg];size_t consumed=0;
                auto count=std::stoul(value,&consumed);
                check(consumed==value.size()&&count>=1&&count<=100,"repeat must be 1..100");
                repeat=static_cast<unsigned>(count);
            }
            real_fixture(argv[2],repeat,graph,gpu_only,checkpoint,generate);return 0;
        }
        check(argc==1,"usage: roots-tensor-audio-check [--fixture file [--repeat N] [--graph] [--gpu-only] [--checkpoint MODEL] [--generate N]]");
        fixture f;
        auto pcm=f.add(1,6,{1,2,3,4,5,6}),fr=f.add(2,4);
        auto w=a::hann_dft(4);
        auto wr=f.add(4,3,w.real),wi=f.add(4,3,w.imag),real=f.add(2,3),imag=f.add(2,3),pow=f.add(2,3);
        auto mel=f.add(3,3,{1,0,0,0,1,0,0,0,1}),out=f.add(2,3),tmp=f.add(2,3);
        auto ma=f.add(1,3),mb=f.add(1,3),sc=f.add(1,1),ones=f.add(1,6,{1,1,1,1,1,1});
        a::frames(f.p,pcm,fr,2);a::power_spectrum(f.p,{fr,wr,wi,real,imag,pow});
        a::logmel(f.p,{pow,mel,out,tmp,ma,mb,sc,ones});
        const auto next_register=f.p.registers.size(),next_object=f.data.size()+1;
        check(next_register>=next_object,"slice register regression setup");
        auto x=f.add(4,1,{1,2,3,4}),weight=f.add(2,1,{2,3}),patch=f.add(3,2),y=f.add(3,1);
        check(x==next_register&&t::reg(f.p,x).address.object==next_object,"register/object allocation after slice lowering");
        auto bias=f.add(1,1,{1}),one=f.add(3,1,{1,1,1}),bt=f.add(3,1);
        a::conv1d(f.p,{x,weight,patch,y,bias,one,bt},2);
        auto dw=f.add(2,1,{1,2}),dp=f.add(2,2),dy=f.add(2,1);
        a::conv1d(f.p,{x,dw,dp,dy},2,1,2);
        auto tw=f.add(1,2,{1,2}),tp=f.add(4,2),ty=f.add(5,1);
        a::convtranspose1d(f.p,{x,tw,tp,ty},2);
        auto sel=f.add(2,3,{0,1,0,0,0,1}),table=f.add(3,2,{1,2,3,4,5,6}),codes=f.add(2,2);
        a::codebook_project(f.p,sel,table,codes);
        auto q=f.add(1,2,{1,0}),k=f.add(2,2,{1,0,0,1}),v=f.add(2,1,{2,4});
        auto scores=f.add(1,2),att=f.add(1,1);
        a::cross_attention(f.p,{q,k,v,scores,att});
        // Two heads, two query/key rows; zero Q/K yields uniform probabilities.
        auto packed=f.add(6,2,{0,0,0,0, 0,0,0,0, 2,4,6,8}),window=f.add(2,2);
        a::append(f.p,[&](t::program& c){a::emit(c,t::op::attention_window,window,packed,t::none,2);});
        // Unequal query/KV lengths exercise the same kernel used by the decoder.
        auto cross=f.add(5,2,{0,0, 0,0,0,0, 2,4,6,8}),crossout=f.add(1,2);
        a::append(f.p,[&](t::program& c){a::emit(c,t::op::attention_window,crossout,cross,t::none,2);});
        auto tied=f.add(1,5,{-2,9,0,9,-1}),winner=f.add(1,1);
        a::append(f.p,[&](t::program& c){a::emit(c,t::op::argmax_token,winner,tied);});
        auto picked=f.add(1,2),packed_windows=f.add(2,4);
        a::append(f.p,[&](t::program& c){
            a::emit(c,t::op::token_gather,picked,table,winner);
            a::emit(c,t::op::window_pack,packed_windows,pcm,t::none,2);
        });
        auto nx=f.add(2,2,{1,3,2,4}),ny=f.add(2,2),sq=f.add(2,2),expanded=f.add(2,2);
        auto rows=f.add(2,1),rowtemp=f.add(2,1),onesc=f.add(1,2,{1,1}),onest=f.add(2,1,{1,1});
        auto gamma=f.add(1,2,{2,3}),beta=f.add(1,2,{1,-1});
        a::layer_norm(f.p,{nx,ny,sq,expanded,rows,rowtemp,onesc,onest,gamma,beta});
        auto sx=f.add(2,2,{0,.5f,1,1.5f}),sy=f.add(2,2),sa=f.add(1,2,{0,0}),sb=f.add(1,2,{0,0}),sat=f.add(2,2),sbt=f.add(2,2);
        a::snake_beta(f.p,{sx,sy,sa,sb,onest,sat,sbt});
        const auto prior=f.p.code.size();bool rejected=false;
        try{a::frames(f.p,pcm,fr,99);}catch(const std::exception&){rejected=true;}
        check(rejected&&f.p.code.size()==prior,"invalid geometry accepted or mutated plan");
        f.run();
        f.expect(fr,{1,2,3,4,3,4,5,6});
        f.expect(pow,{36,10,0,100,26,0},.0001f);
        std::vector<float> expected;for(float x:{36.f,10.f,0.f,100.f,26.f,0.f})
            expected.push_back((std::max(std::log10(std::max(x,1e-10f)),-6.f)+4)/4);
        f.expect(out,expected,.0001f);
        f.expect(y,{9,14,19});f.expect(dy,{7,10});f.expect(ty,{1,4,7,10,8});
        f.expect(window,{4,6,4,6});f.expect(crossout,{4,6});f.expect(winner,{1},0);f.expect(picked,{3,4},0);f.expect(packed_windows,{1,2,3,4,3,4,5,6},0);
        f.expect(codes,{3,4,5,6});auto e=std::exp(1/std::sqrt(2.f));f.expect(att,{(2*e+4)/(e+1)});
        auto inv=1.f/std::sqrt(1.f+1e-5f);
        f.expect(ny,{1-2*inv,3*inv-1,1-2*inv,3*inv-1});
        std::vector<float> snake;for(float v:{0.f,.5f,1.f,1.5f})snake.push_back(v+std::sin(v)*std::sin(v));
        f.expect(sy,snake);
        // Reproduce the full-context budget boundary without executing a large DFT.
        // The normal small-program ceiling must still reject this plan.
        fixture long_audio;
        auto pcm30=long_audio.add(1,400+2999*160),frames30=long_audio.add(3000,400);
        auto wr30=long_audio.add(400,201),wi30=long_audio.add(400,201);
        auto real30=long_audio.add(3000,201),imag30=long_audio.add(3000,201),power30=long_audio.add(3000,201);
        long_audio.p.register_budget=t::max_batch_registers;
        a::frames(long_audio.p,pcm30,frames30,160);
        bool budget_rejected=false;
        try{a::power_spectrum(long_audio.p,{frames30,wr30,wi30,real30,imag30,power30});}
        catch(const std::length_error&){budget_rejected=true;}
        check(budget_rejected,"full-context default budget must reject DFT");
        check(long_audio.p.code.size()==1,"rejected DFT mutated program");
        long_audio.p.work_budget=t::max_program_work;
        a::power_spectrum(long_audio.p,{frames30,wr30,wi30,real30,imag30,power30});
        auto work30=t::validate(long_audio.p);
        check(work30>t::max_work&&work30<=t::max_program_work,"full-context explicit budget");
        std::cout<<"audio_full_context_budget_validated=yes work="<<work30<<"\n";
        std::cout<<"audio_macro_assembly_validated=yes\n";return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
