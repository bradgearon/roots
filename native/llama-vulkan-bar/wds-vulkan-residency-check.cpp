// Physical same-process model A -> B -> A acceptance. Never start a
// second GPU server. Destroy and synchronize contexts before model free.
#include "wds-vulkan-pool-api.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <stdexcept>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

using model_ptr=std::unique_ptr<llama_model,decltype(&llama_model_free)>;
struct ctx_deleter { void operator()(llama_context * ctx) const { if(ctx){llama_synchronize(ctx);llama_free(ctx);} } };
using ctx_ptr=std::unique_ptr<llama_context,ctx_deleter>;
using sampler_ptr=std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)>;
struct backend_scope { ~backend_scope(){llama_backend_free();} };
struct pool_scope { ~pool_scope(){llama_wds_vulkan_pool_end();} };
static double ms(std::chrono::steady_clock::time_point from) {
    return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-from).count();
}
int main(int argc,char ** argv) {
    // Build-time probe can inspect the loaded registry without a model.
    if(argc==2 && std::strcmp(argv[1],"--pool-capabilities")==0) {
        ggml_backend_load_all();
        auto * reg=ggml_backend_reg_by_name("Vulkan");
        const bool ok=reg && ggml_backend_reg_get_proc_address(reg,"wds_vk_bar_pool_status_v7");
        const auto pool_proc=reg?ggml_backend_reg_get_proc_address(reg,"wds_vk_bar_pool_status_v7"):nullptr;
        HMODULE module=nullptr;
        char path[32768]{};
        if(pool_proc && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                          reinterpret_cast<LPCSTR>(pool_proc),&module)){
            const DWORD length=GetModuleFileNameA(module,path,DWORD(sizeof(path)));
            if(length&&length<sizeof(path))std::printf("WDS Vulkan loaded backend: %s\n",path);
        }
        const bool gpu_cache=reg&&ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_cache_trim_v1");
        std::printf("WDS Vulkan pool capabilities: backend_v7=%d fast_reloads=1 fast_initial_load=1 metadata_cache=1 gpu_ingress_cache=%d prewarm=%d\n",int(ok),int(gpu_cache),int(reg&&ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_prewarm_v1")));
        return ok?0:1;
    }
    const bool fast_reloads=argc==6 && std::strcmp(argv[5],"--fast-reloads")==0;
    if(argc<3 || argc>6 || (argc==6 && !fast_reloads)) {
        std::fprintf(stderr,"usage: roots-vulkan-residency-check <model-a.gguf> <model-b.gguf> [Vulkan0] [pool-MiB=4096] [--fast-reloads]\n");
        return 2;
    }
    try {
        const std::string name=argc>3?argv[3]:"Vulkan0";
        const uint64_t mib=argc>4?std::stoull(argv[4]):4096;
        if(mib>65536) throw std::runtime_error("pool-MiB must be 0..65536");
        // Verification is a separate diagnostic mode. Fast mode skips
        // readback from the first load onward, including distinct models.
        _putenv_s("WDS_LLAMA_VULKAN_BAR","1");
        _putenv_s("WDS_LLAMA_VULKAN_BAR_VERIFY",fast_reloads?"0":"1");
        _putenv_s("WDS_NVME_SECTOR_LAYOUT","1");
        _putenv_s("WDS_NVME_STREAM","1");
        _putenv_s("WDS_NVME_PACK_SECTORS","1");
        _putenv_s("WDS_NVME_COALESCE","1");
        _putenv_s("WDS_NVME_TRACE","0");
        ggml_backend_load_all();
        llama_backend_init();
        backend_scope backend;
        auto * dev=ggml_backend_dev_by_name(name.c_str());
        if(!dev || name.rfind("Vulkan",0)!=0) throw std::runtime_error("Vulkan device not found");
        auto * reg=ggml_backend_dev_backend_reg(dev);
        if(mib && (!reg || !ggml_backend_reg_get_proc_address(reg,"wds_vk_bar_pool_status_v7")))
            throw std::runtime_error("Missing Vulkan pool v7 backend callback; rebuild matching ggml-vulkan.dll and llama.dll");
        ggml_backend_dev_t devices[]={dev,nullptr};
        pool_scope pool;
        if(mib && !llama_wds_vulkan_pool_begin(mib*1024ull*1024))
            throw std::runtime_error("pool session failed");
        if(const char* profile=std::getenv("WDS_NVME_PREWARM_BUFFER_BYTES")){
            if(!fast_reloads||!mib||!llama_wds_vulkan_pool_prepare(name.c_str(),profile))
                throw std::runtime_error("explicit startup prewarm failed");
        }
        // The final A -> A forces an exact allocation-size reuse opportunity
        // even when B's layout differs. Report actual hits; never assume.
        std::vector<std::string> sequence={argv[1],argv[2],argv[1],argv[1]};
        std::map<std::string,std::vector<llama_token>> expected;
        for(size_t i=0;i<sequence.size();++i) {
            const bool verify=!fast_reloads;
            if(_putenv_s("WDS_LLAMA_VULKAN_BAR_VERIFY",verify?"1":"0")!=0)
                throw std::runtime_error("cannot select readback policy");
            auto p=llama_model_default_params();
            p.devices=devices;p.n_gpu_layers=-1;p.split_mode=LLAMA_SPLIT_MODE_NONE;
            p.main_gpu=0;p.load_mode=LLAMA_LOAD_MODE_MMAP;
            const auto start=std::chrono::steady_clock::now();
            model_ptr model(llama_model_load_from_file(sequence[i].c_str(),p),llama_model_free);
            if(!model) throw std::runtime_error("model load failed");
            const double load_ms=ms(start);
            if(llama_model_has_encoder(model.get())) throw std::runtime_error("decoder-only test");
            auto c=llama_context_default_params();
            c.n_ctx=2048;c.n_batch=128;c.n_ubatch=128;c.n_seq_max=1;
            ctx_ptr ctx(llama_init_from_model(model.get(),c));
            if(!ctx) throw std::runtime_error("context initialization failed");
            const double context_ready_ms=ms(start);
            const auto * vocab=llama_model_get_vocab(model.get());
            const char * prompt="The sum of two and three is";
            const int n=-llama_tokenize(vocab,prompt,int(std::strlen(prompt)),nullptr,0,true,true);
            if(n<=0 || n>128) throw std::runtime_error("tokenization size failed");
            std::vector<llama_token> tokens(n);
            if(llama_tokenize(vocab,prompt,int(std::strlen(prompt)),tokens.data(),n,true,true)!=n)
                throw std::runtime_error("tokenization failed");
            sampler_ptr sampler(llama_sampler_init_greedy(),llama_sampler_free);
            if(!sampler) throw std::runtime_error("sampler failed");
            std::vector<llama_token> output;
            for(int k=0;k<8;++k) {
                if(llama_decode(ctx.get(),llama_batch_get_one(tokens.data(),int(tokens.size())))!=0)
                    throw std::runtime_error("decode failed");
                auto token=llama_sampler_sample(sampler.get(),ctx.get(),-1);
                if(token<0) throw std::runtime_error("invalid sampled token");
                output.push_back(token);
                if(llama_vocab_is_eog(vocab,token)) break;
                tokens.assign(1,token);
            }
            auto found=expected.find(sequence[i]);
            if(found==expected.end()) expected.emplace(sequence[i],output);
            else if(found->second!=output) throw std::runtime_error("model reload token mismatch");
            llama_synchronize(ctx.get());
            const double decode_ready_ms=ms(start);
            const auto release_start=std::chrono::steady_clock::now();
            sampler.reset();
            ctx.reset(); // fence and destroy before releasing its model
            model.reset();
            std::fprintf(stderr,"WDS pool phase: pass=%zu verify=%d context_ms=%.3f inference_ms=%.3f release_ms=%.3f\n",
                i+1,int(verify),context_ready_ms-load_ms,decode_ready_ms-context_ready_ms,ms(release_start));
            std::fflush(stderr);
            llama_wds_vulkan_pool_stats s{};
            if(mib && !llama_wds_vulkan_pool_get_stats(&s)) throw std::runtime_error("pool stats missing");
            std::printf("WDS pool check: pass=%zu model=%s load_ms=%.3f decoded_ms=%.3f hits=%llu misses=%llu reused_bytes=%llu fresh_bytes=%llu retained_bytes=%llu evicted_bytes=%llu returned_buffers=%llu tokens=",
                i+1,sequence[i].c_str(),load_ms,decode_ready_ms,(unsigned long long)s.hits,(unsigned long long)s.misses,
                (unsigned long long)s.reused_bytes,(unsigned long long)s.fresh_bytes,(unsigned long long)s.retained_bytes,
                (unsigned long long)s.evicted_bytes,(unsigned long long)s.returned_buffers);
            for(auto token:output) std::printf("%d,",int(token));
            std::puts("");std::fflush(stdout);
            if(s.retained_bytes>mib*1024ull*1024) throw std::runtime_error("pool budget exceeded");
            if(mib && i==0 && !s.returned_buffers)
                throw std::runtime_error("No buffers returned on first release; see WDS Vulkan pool release/event records");
        }
        llama_wds_vulkan_pool_stats s{};
        if(mib && (!llama_wds_vulkan_pool_get_stats(&s) || !s.hits))
            throw std::runtime_error("No actual pool hit; check capacity and backend eligibility");
        llama_wds_vulkan_pool_trim();
        if(mib && (!llama_wds_vulkan_pool_get_stats(&s) || s.retained_bytes))
            throw std::runtime_error("pool trim failed");
        const char* cache_env=std::getenv("WDS_NVME_GPU_PUBLICATION_CACHE");
        if(cache_env&&std::strcmp(cache_env,"1")==0){
            using trim_fn=int(*)(ggml_backend_dev_t);
            auto trim=reg?reinterpret_cast<trim_fn>(ggml_backend_reg_get_proc_address(reg,"wds_vk_gpu_cache_trim_v1")):nullptr;
            if(!trim||trim(dev)!=1||trim(dev)!=0)throw std::runtime_error("GPU staging cache trim failed");
        }
        std::puts("WDS pool check: repeat token parity passed; pool trimmed.");
        return 0;
    } catch(const std::exception & e) {
        std::fprintf(stderr,"WDS pool check failed: %s\n",e.what());return 1;
    }
}
