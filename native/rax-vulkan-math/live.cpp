// Full resident-model qualification. Unlike main.cpp, this never
// captures or replays a single tensor. All math executes inside the
// actual llama decode graph. The reference is teacher-forced so a
// single changed token cannot hide downstream numerical differences.
#include "llama.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using U32=std::uint32_t;
static void need(bool b,const char* e){if(!b)throw std::runtime_error(e);}
static double ms(Clock::time_point begin){return std::chrono::duration<double,std::milli>(Clock::now()-begin).count();}
static unsigned number(const char* x,unsigned lo,unsigned hi){
    std::size_t n=0;const auto v=std::stoul(x,&n);need(n==std::strlen(x)&&v>=lo&&v<=hi,"argument range");return unsigned(v);
}
template<class T> static void write(std::ostream& out,const T& v){out.write(reinterpret_cast<const char*>(&v),sizeof(v));}
template<class T> static void read(std::istream& in,T& v){in.read(reinterpret_cast<char*>(&v),sizeof(v));need(bool(in),"reference truncated");}
struct Reference {
    U32 vocab=0,steps=0;
    std::vector<llama_token> prompt,generated;
    std::vector<float> logits;
    void save(const fs::path& file)const{
        // This is a qualification fixture, not a persistent operation memo.
        // Exclusive run directory; write through a temporary file.
        auto temp=file;temp+=".tmp";
        std::ofstream out(temp,std::ios::binary|std::ios::trunc);need(bool(out),"create reference");
        const U32 magic=0x31564b52,nt=U32(prompt.size());
        write(out,magic);write(out,vocab);write(out,steps);write(out,nt);
        out.write(reinterpret_cast<const char*>(prompt.data()),std::streamsize(prompt.size()*sizeof(llama_token)));
        out.write(reinterpret_cast<const char*>(generated.data()),std::streamsize(generated.size()*sizeof(llama_token)));
        out.write(reinterpret_cast<const char*>(logits.data()),std::streamsize(logits.size()*sizeof(float)));
        out.close();need(bool(out),"write reference");
        if(fs::exists(file))fs::remove(file);
        fs::rename(temp,file);
    }
    static Reference load(const fs::path& file,U32 expected_steps){
        std::ifstream in(file,std::ios::binary);need(bool(in),"open stock reference");
        U32 magic=0,nt=0;Reference r;read(in,magic);read(in,r.vocab);read(in,r.steps);read(in,nt);
        need(magic==0x31564b52&&r.steps==expected_steps&&r.vocab>0&&r.vocab<=1048576&&nt>0&&nt<=8192,"reference geometry");
        const std::uint64_t floats=std::uint64_t(r.vocab)*r.steps;
        need(floats<=128ull*1024*1024,"reference budget");
        const auto bytes=16ull+(nt+std::uint64_t(r.steps))*sizeof(llama_token)+floats*4;
        need(fs::file_size(file)==bytes,"reference extent");
        r.prompt.resize(nt);r.generated.resize(r.steps);r.logits.resize(std::size_t(floats));
        in.read(reinterpret_cast<char*>(r.prompt.data()),std::streamsize(nt*sizeof(llama_token)));
        in.read(reinterpret_cast<char*>(r.generated.data()),std::streamsize(r.steps*sizeof(llama_token)));
        in.read(reinterpret_cast<char*>(r.logits.data()),std::streamsize(floats*4));
        need(bool(in),"reference read");return r;
    }
};
struct Error {
    double sq=0,norm=0,max_abs=0,max_step_l2=0;
    std::uint64_t exact=0,count=0,nonfinite=0;
    unsigned greedy_mismatch=0;
    void compare(const float* a,const float* b,U32 n){
        double d2=0,base=0;
        for(U32 i=0;i<n;++i){
            ++count;exact+=std::bit_cast<U32>(a[i])==std::bit_cast<U32>(b[i]);
            if(!std::isfinite(a[i])||!std::isfinite(b[i])){
                if(!(std::isnan(a[i])&&std::isnan(b[i]))&&a[i]!=b[i])++nonfinite;
                continue;
            }
            const double d=double(a[i])-b[i];d2+=d*d;base+=double(a[i])*a[i];
            max_abs=std::max(max_abs,std::abs(d));
        }
        sq+=d2;norm+=base;max_step_l2=std::max(max_step_l2,std::sqrt(d2/std::max(base,1e-30)));
    }
};
int main(int argc,char** argv)try{
    need(argc==7,"usage: roots-rax-vulkan-live MODEL DEVICE STEPS CONTEXT record|compare REFERENCE");
    const unsigned index=number(argv[2],0,15),steps=number(argv[3],2,256),context=number(argv[4],256,32768);
    const std::string mode=argv[5];need(mode=="record"||mode=="compare","record or compare");
    const bool record=mode=="record";const fs::path reference_path=argv[6];
    if(record){
        // Prevent accidental recording of a non-stock reference.
        for(const char* key:{"ROOTS_VK_RAX_PROJECTION","ROOTS_VK_RAX_SCALAR","ROOTS_VK_RAX_MESH","ROOTS_VK_RAX_FUSED_NORM","ROOTS_VK_RAX_MEMO"}){
            const char* value=std::getenv(key);need(!value||!*value||std::strcmp(value,"0")==0,"record requires all RAX execution modes off");
        }
    }
    Reference ref;if(!record)ref=Reference::load(reference_path,steps);
    const auto start=Clock::now();
    std::cerr<<"rax_vk_stage stage=backend_init mode="<<mode<<" device="<<index<<" steps="<<steps<<" context="<<context<<std::endl;
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    need(index<unsigned(ggml_backend_vk_get_device_count()),"Vulkan device unavailable");
    const auto name="Vulkan"+std::to_string(index);
    ggml_backend_dev_t devices[]{ggml_backend_dev_by_name(name.c_str()),nullptr};need(bool(devices[0]),"Vulkan device registration");
    std::cerr<<"rax_vk_stage stage=model_load device="<<name<<std::endl;
    auto mp=llama_model_default_params();mp.devices=devices;mp.n_gpu_layers=999;mp.main_gpu=0;mp.split_mode=LLAMA_SPLIT_MODE_NONE;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    need(bool(model),"model load");const double load_ms=ms(start);
    std::cerr<<"rax_vk_stage stage=model_loaded ms="<<load_ms<<std::endl;
    const auto* vocab=llama_model_get_vocab(model.get());const U32 nv=U32(llama_vocab_n_tokens(vocab));
    need(nv&&std::uint64_t(nv)*steps<=128ull*1024*1024,"logit fixture budget");
    std::string prompt;
    if(const char* p=std::getenv("ROOTS_VK_RAX_PROMPT"))prompt=p;
    if(prompt.empty()){
        for(unsigned i=0;i<8;++i)prompt+="A scientific experiment compares a control with a treatment. Memory stores observations, evaluates evidence, and draws a conclusion. The engineer measures latency, bandwidth and numerical error before optimizing the calculation. ";
        prompt+="Explain why this matters.";
    }
    need(prompt.size()<=32768,"prompt byte limit");
    std::vector<llama_token> tokens(prompt.size()+64);
    const int n=llama_tokenize(vocab,prompt.data(),int(prompt.size()),tokens.data(),int(tokens.size()),true,false);
    need(n>0&&unsigned(n)+steps+8<=context,"prompt and decode exceed context");tokens.resize(n);
    if(const char* p=std::getenv("ROOTS_VK_RAX_PREFIX_TOKENS");p&&*p){
        const auto target=number(p,0,8192);
        if(target){
            need(target+steps+8<=context,"requested prefix exceeds context");
            const auto original=tokens;
            need(original.size()>1,"cannot extend empty token pattern");
            while(tokens.size()<target){
                const size_t i=1+(tokens.size()-original.size())%(original.size()-1);
                tokens.push_back(original[i]);
            }
            tokens.resize(target);
        }
    }
    if(record){ref.vocab=nv;ref.steps=steps;ref.prompt=tokens;ref.generated.reserve(steps);ref.logits.reserve(std::size_t(nv)*steps);}
    else need(ref.vocab==nv&&ref.prompt==tokens,"stock reference prompt/model geometry differs");
    auto cp=llama_context_default_params();cp.n_ctx=context;cp.n_batch=128;cp.n_ubatch=128;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;cp.type_k=GGML_TYPE_F16;cp.type_v=GGML_TYPE_F16;
    // No eval callback. Reserve and submit the real dependent graph.
    std::cerr<<"rax_vk_stage stage=context_init prompt_tokens="<<tokens.size()<<std::endl;
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
    need(bool(ctx),"context");const double ready_ms=ms(start);
    // llama_decode records/submits asynchronously. The logits getter
    // already synchronizes; do not force a second host fence before it.
    auto submit=[&](llama_token* t,unsigned count){
        const auto begin=Clock::now();
        const auto rc=llama_decode(ctx.get(),llama_batch_get_one(t,int(count)));
        need(rc==0,"decode");return ms(begin);
    };
    auto await_logits=[&](){
        const auto* ptr=llama_get_logits_ith(ctx.get(),-1);
        need(ptr!=nullptr,"logits unavailable");return ptr;
    };
    auto prefill=[&](){
        // The caller owns the stable token array until results retire.
        // The native scheduler owns inter-batch input/KV hazards.
        for(unsigned at=0;at<tokens.size();){
            const auto count=std::min(128u,unsigned(tokens.size()-at));
            submit(tokens.data()+at,count);at+=count;
        }
        return await_logits();
    };
    std::cerr<<"rax_vk_stage stage=prefill ready_ms="<<ready_ms<<std::endl;
    const auto prefill_start=Clock::now();
    const float* logits=prefill();
    const double prefill_ms=ms(prefill_start),first_logits_ms=ms(start);
    std::cerr<<"rax_vk_stage stage=decode first_logits_ms="<<first_logits_ms<<std::endl;
    Error error;double decode_ms=0,decode_submit_ms=0,decode_wait_ms=0;
    std::vector<double> latencies,submit_times,wait_times;
    latencies.reserve(steps);submit_times.reserve(steps);wait_times.reserve(steps);
    for(unsigned i=0;i<steps;++i){
        llama_token chosen=llama_token(std::max_element(logits,logits+nv)-logits);
        if(record){
            ref.generated.push_back(chosen);ref.logits.insert(ref.logits.end(),logits,logits+nv);
        }else{
            error.greedy_mismatch+=chosen!=ref.generated[i];
            error.compare(ref.logits.data()+std::size_t(i)*nv,logits,nv);
            chosen=ref.generated[i];
            need(chosen>=0&&U32(chosen)<nv,"invalid reference token");
        }
        const auto begin=Clock::now();
        const double submitted=submit(&chosen,1);
        const auto waiting=Clock::now();
        logits=await_logits();
        const double waited=ms(waiting),dt=ms(begin);
        decode_ms+=dt;decode_submit_ms+=submitted;decode_wait_ms+=waited;
        latencies.push_back(dt);submit_times.push_back(submitted);wait_times.push_back(waited);
    }
    // No console I/O inside the measured decode interval.
    std::vector<unsigned> order(steps);
    for(unsigned i=0;i<steps;++i)order[i]=i;
    std::sort(order.begin(),order.end(),[&](unsigned a,unsigned b){return latencies[a]>latencies[b];});
    const double max_decode_ms=latencies[order.front()];
    const char* trace=std::getenv("ROOTS_VK_RAX_TOKEN_TRACE");
    const auto reported=trace&&std::strcmp(trace,"1")==0?steps:std::min(5u,steps);
    for(unsigned rank=0;rank<reported;++rank){
        const unsigned i=order[rank];
        std::cout<<"rax_vk_token_timing step="<<i+1<<" total_ms="<<latencies[i]
            <<" submit_ms="<<submit_times[i]<<" result_wait_ms="<<wait_times[i]<<std::endl;
    }
    std::sort(latencies.begin(),latencies.end());
    if(record){
        std::cerr<<"rax_vk_stage stage=save_reference logits="<<ref.logits.size()<<std::endl;
        ref.save(reference_path);
    }
    const double rel=std::sqrt(error.sq/std::max(error.norm,1e-30));
    const bool numerical=record||(!error.greedy_mismatch&&!error.nonfinite&&
        std::isfinite(error.max_step_l2)&&error.max_step_l2<=1e-3);
    // This gate is intentionally only a diagnostic; full-logit bitwise
    // parity and measured performance are printed separately.
    std::cout<<std::setprecision(9)<<"rax_vk_live mode="<<mode<<" prompt_tokens="<<tokens.size()
        <<" decode_steps="<<steps<<" model_load_ms="<<load_ms<<" ready_ms="<<ready_ms
        <<" prefill_ms="<<prefill_ms<<" first_logits_ms="<<first_logits_ms
        <<" decode_ms="<<decode_ms<<" decode_tps="<<1000.0*steps/decode_ms
        <<" decode_submit_ms="<<decode_submit_ms<<" decode_result_wait_ms="<<decode_wait_ms
        <<" decode_max_ms="<<max_decode_ms<<" host_result_boundaries="<<steps
        <<" decode_p50_ms="<<latencies[latencies.size()/2]<<" decode_p95_ms="<<latencies[(latencies.size()-1)*95/100]
        <<" greedy_mismatch="<<error.greedy_mismatch<<" logit_exact="<<error.exact<<'/'<<error.count
        <<" logit_rel_l2="<<rel<<" max_step_l2="<<error.max_step_l2<<" max_abs="<<error.max_abs
        <<" nonfinite_mismatch="<<error.nonfinite<<" diagnostic_gate="<<(numerical?"pass":"fail")
        <<" teacher_forced="<<(record?"no":"yes")<<" production_admitted=no"<<std::endl;
    // Independent diagnostic for already-known teacher-forced inputs:
    // queue one-token decodes, without per-token host result retrieval,
    // and drain only at the final logits boundary. Do not conflate this
    // with autoregressive sampling throughput or full-logit validation.
    bool async_ok=true;
    if(const char* opt=std::getenv("ROOTS_VK_RAX_ASYNC_DECODE");opt&&std::strcmp(opt,"1")==0){
        const std::vector<float> expected(logits,logits+nv);
        auto memory=llama_get_memory(ctx.get());need(memory!=nullptr,"async KV memory unavailable");
        llama_memory_clear(memory,true);
        const auto* prefix_logits=prefill();(void)prefix_logits;
        double submit_total=0,submit_max=0;
        const auto stream_start=Clock::now();
        for(unsigned i=0;i<steps;++i){
            const double elapsed=submit(ref.generated.data()+i,1);
            submit_total+=elapsed;submit_max=std::max(submit_max,elapsed);
        }
        const auto drain_start=Clock::now();
        const float* final=await_logits();
        const double drain_ms=ms(drain_start),stream_ms=ms(stream_start);
        Error stream_error;stream_error.compare(expected.data(),final,nv);
        async_ok=!stream_error.nonfinite&&std::isfinite(stream_error.max_step_l2)&&stream_error.max_step_l2<=1e-3;
        std::cout<<"rax_vk_async_decode steps="<<steps<<" total_ms="<<stream_ms
            <<" submit_ms="<<submit_total<<" submit_max_ms="<<submit_max<<" final_wait_ms="<<drain_ms
            <<" teacher_forced_tps="<<1000.0*steps/stream_ms<<" explicit_result_boundaries=1"
            <<" final_logit_exact="<<stream_error.exact<<'/'<<stream_error.count
            <<" final_logit_rel_l2="<<stream_error.max_step_l2<<" diagnostic_gate="<<(async_ok?"pass":"fail")
            <<" autoregressive=no"<<std::endl;
    }
    std::cerr<<"rax_vk_stage stage=retire"<<std::endl;
    ctx.reset();model.reset();
    std::cerr<<"rax_vk_stage stage=complete"<<std::endl;
    return numerical&&async_ok?0:2;
}catch(const std::exception& e){std::cerr<<"roots-rax-vulkan-live: "<<e.what()<<std::endl;return 1;}
