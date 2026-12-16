#include "mapped-model-source.h"
#include "live-weight-trace.h"
#include "live-host-ffn.h"
#include "live-paged-weights.h"
#include "live-placement-fit.h"
#include "roots-shift-probe.h"
#include <iostream>
#include <iomanip>
#include <limits>
#include <array>
#include <memory>
#include <set>
#include <fstream>
#include <cstdio>
#include <exception>
#include <future>
#ifdef ROOTS_LLAMA_WEIGHT_VMM
#include <cuda.h>
#endif

namespace {
using namespace roots::llama_adapter;
using clock_type=std::chrono::steady_clock;
double ms(clock_type::time_point t){return std::chrono::duration<double,std::milli>(clock_type::now()-t).count();}
struct options {
    std::string command,map,model,device="CUDA0",prompt,map_b,model_b,trace;
    bool quiet=false,map_parallel=false,map_pipeline=false,map_workers=false;
    int map_read_mib=8,map_queue_depth=1,map_io_chunk_kib=4096;
    int layers_b=0,slice=4,stream_layer=-1,stream_layer_b=-1;
    int stream_cache_mib=0,stream_cache_b_mib=0,shared_vmm_mib=0,stream_layer_a=-1;
    bool adaptive_vmm=false,shared_prefetch=false,shared_partial=false,shared_retain=false;
    int retain_limit_mib=-1;
    std::string page_mode_b,page_mode;
    std::string page_policy_b="lru";
    bool page_pack_b=false,page_batch_b=false,page_resident_fast_b=false,page_evict_batch_b=false;
    bool page_auto_b=false,page_qwen2_b=false,page_fit_b=false;
    bool page_resident_only_b=false,page_resident_lean_b=false;
    int page_fit_headroom_mib=2048;
    int global_page_mib=0;
    bool global_window=false;
#ifdef ROOTS_LLAMA_LIVE_GRAPH
    std::shared_ptr<live_global_pool> global_page;
#endif
    bool page_pool_b=false,page_dma_b=false,page_prefetch_b=false,native_stream_b=false;
    int page_window_b_mib=0,page_pin_b_mib=0;
    std::vector<std::string> page_catalog;
    int page_first_b=0,page_count_b=2,page_budget_b_mib=96;
    bool native_pair_b=false,native_pair=false,native_ffn_b=false;
    std::string native_ffn_down_b="generic",native_ffn_gate_b="block";
    bool native_ffn_profile_b=false;
    bool stream_direct=false,stream_direct_b=false,stream_park=false,stream_park_b=false;
    int layers=-1,context=2048,tokens=32,repeat=2,threads=8,batch_threads=8;
};
int number(const std::string& s,int low,int high){
    size_t used=0;const auto n=std::stoll(s,&used);
    if(used!=s.size()||n<low||n>high)throw std::invalid_argument("integer option out of range");
    return static_cast<int>(n);
}
void help(){
    std::cout<<"roots-llama probe-shift ORIGINAL.gguf\n"
             <<"roots-llama prepare-map ORIGINAL.gguf OUTPUT.rootsmap DIRECTORY WEIGHT [DIRECTORY WEIGHT ...]\n"
             <<"roots-llama inspect --map model.rootsmap\n"
             <<"roots-llama run (--map model.rootsmap | --model original.gguf) --prompt TEXT [options]\n"
             <<"roots-llama verify --map model.rootsmap --model original.gguf --prompt TEXT [options]\n"
             <<"roots-llama interleave (--model A.gguf|--map A.rootsmap) (--model-b B.gguf|--map-b B.rootsmap) [--model-b ORIGINAL.gguf --map-read-mib N --map-parallel 0|1 --map-pipeline 0|1 --map-workers 0|1 --map-queue-depth N --map-io-chunk-kib N] --prompt TEXT [--gpu-layers N --gpu-layers-b N --slice N --trace FILE --stream-layer-b N --stream-cache-b-mib N --stream-direct-b 0|1 --stream-park-b 0|1 --shared-vmm-mib N --stream-layer-a N --shared-prefetch 0|1 --shared-partial 0|1 --shared-retain 0|1 --retain-limit-mib N --page-b ffn|model|weights --page-first-b N --page-count-b N --page-budget-b-mib N --page-policy-b lru|next-use --global-page-mib N --global-window 0|1 --page-auto-b 0|1 --page-resident-only-b 0|1 --page-resident-lean-b 0|1 --page-fit-b 0|1 --page-fit-headroom-mib N --page-qwen2-b 0|1 --page-pack-b 0|1 --page-batch-b 0|1 --page-resident-fast-b 0|1 --page-evict-batch-b 0|1 --page-pool-b 0|1 --page-dma-b 0|1 --page-prefetch-b 0|1 --page-window-b-mib N --page-pin-b-mib N --native-pair-b 0|1 --native-ffn-b 0|1 --native-ffn-down-b generic|warp|vector|stock --native-ffn-gate-b block|warp4|auto --native-ffn-profile-b 0|1 --native-stream-b 0|1]\n"
             <<"Options: --device CUDA0|Vulkan0|CPU --gpu-layers -1..256 --context 256..32768\n"
             <<"         --tokens 1..1024 --repeat 1..20 --threads 1..128 --threads-batch 1..128 --quiet 0|1\n";
}
options parse(int argc,char** argv){
    options o;o.command=argv[1];
    for(int i=2;i<argc;++i){
        std::string k=argv[i];if(i+1>=argc)throw std::invalid_argument("missing value for "+k);
        std::string v=argv[++i];
        if(k=="--map")o.map=v;else if(k=="--model")o.model=v;else if(k=="--device")o.device=v;
        else if(k=="--trace")o.trace=v;else if(k=="--quiet")o.quiet=number(v,0,1)!=0;
        else if(k=="--map-read-mib")o.map_read_mib=number(v,1,256);
        else if(k=="--map-queue-depth")o.map_queue_depth=number(v,1,32);
        else if(k=="--map-io-chunk-kib")o.map_io_chunk_kib=number(v,4,65536);
        else if(k=="--map-workers")o.map_workers=number(v,0,1)!=0;
        else if(k=="--map-pipeline")o.map_pipeline=number(v,0,1)!=0;
        else if(k=="--map-parallel")o.map_parallel=number(v,0,1)!=0;
        else if(k=="--model-b")o.model_b=v;else if(k=="--map-b")o.map_b=v;
        else if(k=="--native-ffn-profile-b")o.native_ffn_profile_b=number(v,0,1)!=0;
        else if(k=="--native-ffn-gate-b")o.native_ffn_gate_b=v;
        else if(k=="--native-ffn-down-b")o.native_ffn_down_b=v;
        else if(k=="--native-ffn-b")o.native_ffn_b=number(v,0,1)!=0;
        else if(k=="--native-pair-b")o.native_pair_b=number(v,0,1)!=0;
        else if(k=="--global-window")o.global_window=number(v,0,1)!=0;
        else if(k=="--global-page-mib")o.global_page_mib=number(v,1,32768);
        else if(k=="--page-resident-only-b")o.page_resident_only_b=number(v,0,1)!=0;
        else if(k=="--page-resident-lean-b")o.page_resident_lean_b=number(v,0,1)!=0;
        else if(k=="--page-fit-b")o.page_fit_b=number(v,0,1)!=0;
        else if(k=="--page-fit-headroom-mib")o.page_fit_headroom_mib=number(v,256,16384);
        else if(k=="--page-auto-b")o.page_auto_b=number(v,0,1)!=0;
        else if(k=="--page-qwen2-b")o.page_qwen2_b=number(v,0,1)!=0;
        else if(k=="--page-evict-batch-b")o.page_evict_batch_b=number(v,0,1)!=0;
        else if(k=="--page-batch-b")o.page_batch_b=number(v,0,1)!=0;
        else if(k=="--page-resident-fast-b")o.page_resident_fast_b=number(v,0,1)!=0;
        else if(k=="--page-pack-b")o.page_pack_b=number(v,0,1)!=0;
        else if(k=="--page-pool-b")o.page_pool_b=number(v,0,1)!=0;
        else if(k=="--page-dma-b")o.page_dma_b=number(v,0,1)!=0;
        else if(k=="--page-prefetch-b")o.page_prefetch_b=number(v,0,1)!=0;
        else if(k=="--page-pin-b-mib")o.page_pin_b_mib=number(v,0,16384);
        else if(k=="--page-window-b-mib")o.page_window_b_mib=number(v,0,16384);
        else if(k=="--native-stream-b")o.native_stream_b=number(v,0,1)!=0;
        else if(k=="--page-policy-b")o.page_policy_b=v;
        else if(k=="--page-b")o.page_mode_b=v;
        else if(k=="--page-first-b")o.page_first_b=number(v,0,255);
        else if(k=="--page-count-b")o.page_count_b=number(v,1,256);
        else if(k=="--page-budget-b-mib")o.page_budget_b_mib=number(v,1,16384);
        else if(k=="--retain-limit-mib")o.retain_limit_mib=number(v,0,16384);
        else if(k=="--shared-retain")o.shared_retain=number(v,0,1)!=0;
        else if(k=="--shared-partial")o.shared_partial=number(v,0,1)!=0;
        else if(k=="--shared-prefetch")o.shared_prefetch=number(v,0,1)!=0;
        else if(k=="--shared-vmm-mib")o.shared_vmm_mib=number(v,1,16384);
        else if(k=="--stream-layer-a")o.stream_layer_a=number(v,0,255);
        else if(k=="--stream-park-b")o.stream_park_b=number(v,0,1)!=0;
        else if(k=="--stream-direct-b")o.stream_direct_b=number(v,0,1)!=0;
        else if(k=="--stream-cache-b-mib")o.stream_cache_b_mib=number(v,0,16384);
        else if(k=="--stream-layer-b")o.stream_layer_b=number(v,0,255);
        else if(k=="--gpu-layers-b")o.layers_b=number(v,0,256);else if(k=="--slice")o.slice=number(v,1,1024);
        else if(k=="--prompt")o.prompt=v;else if(k=="--gpu-layers")o.layers=number(v,-1,256);
        else if(k=="--context")o.context=number(v,256,32768);else if(k=="--tokens")o.tokens=number(v,1,1024);
        else if(k=="--repeat")o.repeat=number(v,1,20);else if(k=="--threads")o.threads=number(v,1,128);
        else if(k=="--threads-batch")o.batch_threads=number(v,1,128);else throw std::invalid_argument("unknown option "+k);
    }
    if(o.command=="inspect"){
        if(o.map.empty()||!o.model.empty())throw std::invalid_argument("inspect requires --map");
    }else if(o.command=="interleave"){
        if(o.prompt.empty()||o.prompt.size()>65536||(o.map.empty()==o.model.empty())||(o.map_b.empty()&&o.model_b.empty())||(!o.map_b.empty()&&!o.model_b.empty()&&o.page_mode_b!="weights"))
            throw std::invalid_argument("interleave requires two sources and a nonempty raw prompt");
        if(o.device!="CPU"&&o.device.rfind("CUDA",0)!=0&&o.device.rfind("Vulkan",0)!=0)throw std::invalid_argument("only native CUDA, Vulkan or CPU");
        if(o.device!="CPU"&&o.layers<0)throw std::invalid_argument("interleave requires explicit --gpu-layers for capacity control");
    }else if(o.command=="run"||o.command=="verify"){
        if(o.prompt.empty()||o.prompt.size()>65536||
           (o.command=="run"&&(o.map.empty()==o.model.empty()))||
           (o.command=="verify"&&(o.map.empty()||o.model.empty())))
            throw std::invalid_argument("supply source(s) and nonempty raw prompt");
        if(o.device!="CPU"&&o.device.rfind("CUDA",0)!=0&&o.device.rfind("Vulkan",0)!=0)throw std::invalid_argument("only native CUDA, Vulkan or CPU");
    }else throw std::invalid_argument("unknown command");
    if(o.map_io_chunk_kib%4||uint64_t(o.map_queue_depth)*o.map_io_chunk_kib>256*1024||(o.map_queue_depth>1&&!o.map_workers))throw std::invalid_argument("map queue requires persistent workers and bounded 4 KiB-aligned IO chunks");
    if(o.map_workers&&(!o.map_parallel||(o.map.empty()&&o.map_b.empty())))throw std::invalid_argument("map workers require parallel map reads");
    if(o.map_pipeline&&(!o.map_parallel||o.map_read_mib>128||(o.map.empty()&&o.map_b.empty())))
        throw std::invalid_argument("map pipeline requires a map, parallel reads and <=128 MiB chunks");
    if(o.command!="interleave"&&(!o.model_b.empty()||!o.map_b.empty()))throw std::invalid_argument("second source requires interleave");
    if((o.page_resident_only_b||o.page_resident_lean_b)&&!o.page_auto_b)
        throw std::invalid_argument("resident-only and lean routes require automatic local residency");
    if(o.page_fit_b&&(!o.page_auto_b||!o.page_qwen2_b||o.global_page_mib||!o.map.empty()||!o.map_b.empty()||o.layers<=0||o.layers_b<=0))
        throw std::invalid_argument("fit placement requires automatic local Qwen2 paging and positive GPU layer maxima");
    if(o.page_auto_b){
        if(o.page_mode_b!="weights"||o.global_page_mib||o.page_prefetch_b||o.page_pin_b_mib||o.page_window_b_mib||o.page_batch_b||o.native_pair_b||o.native_ffn_b||o.native_stream_b)
            throw std::invalid_argument("automatic residency requires local stock weights without explicit prefetch/pins/window/batch/native overrides");
        o.page_policy_b="next-use";o.page_pack_b=true;o.page_pool_b=true;o.page_dma_b=true;
        o.page_evict_batch_b=true;o.page_resident_fast_b=true;
    }
    if(o.page_qwen2_b&&(o.page_mode_b!="weights"||o.global_page_mib||o.native_pair_b||o.native_ffn_b||o.native_stream_b))
        throw std::invalid_argument("experimental Qwen2 paging requires local stock weight catalog");
    if(o.global_window&&(!o.global_page_mib||o.page_prefetch_b||o.page_policy_b!="next-use"))
        throw std::invalid_argument("global window admission requires global paging, next-use and no prefetch");
    if(o.global_page_mib){
        if(o.page_mode_b!="weights"||o.global_page_mib<o.page_budget_b_mib||o.page_pin_b_mib||o.layers<=0||!o.map.empty()||o.native_pair_b||o.native_ffn_b||o.native_stream_b)
            throw std::invalid_argument("global paging requires two stock dense Gemma catalogs, weights mode, no fixed pins/native overrides, global cap >= local cap");
        o.page_pool_b=true;
    }
    if(o.native_ffn_down_b!="generic"&&o.native_ffn_down_b!="warp"&&o.native_ffn_down_b!="vector"&&o.native_ffn_down_b!="stock")throw std::invalid_argument("unknown FFN down route");
    if((o.native_ffn_down_b!="generic"||o.native_ffn_profile_b)&&!o.native_ffn_b)throw std::invalid_argument("FFN down route requires native FFN");
    if(o.native_ffn_gate_b!="block"&&o.native_ffn_gate_b!="warp4"&&o.native_ffn_gate_b!="auto")throw std::invalid_argument("unknown FFN gate route");
    if(o.native_ffn_gate_b!="block"&&!o.native_ffn_b)throw std::invalid_argument("FFN gate route requires native FFN");
    if(o.native_ffn_b){o.native_pair_b=true;o.native_stream_b=true;}
    if(o.native_stream_b&&!o.native_pair_b)throw std::invalid_argument("native stream requires native pair");
    if((o.page_evict_batch_b||o.page_batch_b||o.page_resident_fast_b||o.page_pack_b||o.page_pool_b||o.page_dma_b||o.page_prefetch_b||o.page_window_b_mib||o.page_pin_b_mib)&&
       (o.page_mode_b.empty()||o.page_mode_b=="native"))
        throw std::invalid_argument("pool/DMA/lookahead require weight paging");
    if(o.page_evict_batch_b&&o.page_policy_b!="next-use")throw std::invalid_argument("batched eviction requires next-use");
    if(o.page_batch_b&&(!o.page_pack_b||!o.page_dma_b))throw std::invalid_argument("packed batch requires packing and DMA");
    if(o.page_resident_fast_b&&(o.page_policy_b!="next-use"||o.page_mode_b!="weights"||o.global_page_mib||o.page_prefetch_b||o.page_pin_b_mib||o.page_window_b_mib||(o.native_pair_b&&!o.native_stream_b)))
        throw std::invalid_argument("resident fast path requires next-use weights, no global/prefetch/pins/window limit, ordered native if enabled");
    if(o.page_prefetch_b&&(!o.page_dma_b||o.page_policy_b!="next-use"))
        throw std::invalid_argument("page prefetch requires DMA and next-use policy");
    if(o.page_pin_b_mib&&(o.page_policy_b!="next-use"||o.page_pin_b_mib>=o.page_budget_b_mib))
        throw std::invalid_argument("page pin requires next-use and pin cap below budget");
    if(o.page_window_b_mib>o.page_budget_b_mib)
        throw std::invalid_argument("page window exceeds budget");
    if(o.page_policy_b!="lru"&&o.page_policy_b!="next-use")throw std::invalid_argument("unknown page eviction policy");
    if(o.page_policy_b!="lru"&&(o.page_mode_b.empty()||o.page_mode_b=="native"))throw std::invalid_argument("page eviction policy requires paging");
    if(o.native_pair_b&&o.page_mode_b.empty())o.page_mode_b="native";
    if(!o.page_mode_b.empty()){
#ifndef ROOTS_LLAMA_LIVE_GRAPH
        throw std::invalid_argument("paging requires ROOTS_LLAMA_LIVE_GRAPH=ON");
#endif
        if(o.command!="interleave"||o.device=="CPU"||(!o.map_b.empty()&&(o.model_b.empty()||o.page_mode_b!="weights"||!o.page_auto_b||o.global_page_mib||o.native_pair_b))||
           o.layers_b<=0||o.stream_layer_b>=0||o.shared_vmm_mib||!o.trace.empty()||
           (o.page_mode_b!="ffn"&&o.page_mode_b!="model"&&o.page_mode_b!="weights"&&!(o.page_mode_b=="native"&&o.native_pair_b)))
            throw std::invalid_argument("paging requires stock dense Gemma model B; omit shared/stream/trace options");
    }
    if(o.shared_retain&&!o.shared_vmm_mib)
        throw std::invalid_argument("retention requires shared VMM");
    if(o.retain_limit_mib>=0&&!o.shared_retain)
        throw std::invalid_argument("retain limit requires retention");
    if(o.shared_partial&&!o.shared_vmm_mib)throw std::invalid_argument("partial prefetch requires shared VMM");
    if(o.shared_prefetch&&!o.shared_vmm_mib)throw std::invalid_argument("prefetch requires shared VMM");
    if(o.shared_vmm_mib){
#ifndef ROOTS_LLAMA_WEIGHT_VMM
        throw std::invalid_argument("shared residency requires ROOTS_LLAMA_VMM=ON");
#endif
        if(o.command!="interleave"||o.device=="CPU"||!o.map.empty()||!o.map_b.empty()||
           o.layers<=0||o.layers_b<=0||o.stream_layer_a<0||o.stream_layer_b<0||
           o.stream_park_b||o.stream_direct_b||o.stream_cache_b_mib)
            throw std::invalid_argument("shared VMM requires two stock dense Gemma models, explicit CUDA layers and both stream layers; omit individual cache/direct/park options");
    }else if(o.stream_layer_a>=0)throw std::invalid_argument("stream-layer-a requires shared VMM");
    if(o.stream_park_b&&!o.stream_direct_b)throw std::invalid_argument("parking requires direct bindings");
#ifndef ROOTS_LLAMA_WEIGHT_VMM
    if(o.stream_park_b)throw std::invalid_argument("parking requires ROOTS_LLAMA_VMM=ON build");
#endif
    if(o.stream_direct_b&&(!o.stream_cache_b_mib||o.stream_layer_b<0))throw std::invalid_argument("direct binding requires stream layer and positive cache budget");
    if(o.stream_cache_b_mib&&o.stream_layer_b<0)throw std::invalid_argument("stream cache requires --stream-layer-b");
    if(o.stream_layer_b>=0&&(o.command!="interleave"||o.device=="CPU"||o.layers_b<=0||!o.map_b.empty()))
        throw std::invalid_argument("stream layer requires stock model B with CUDA offload");
    if(o.command!="interleave"&&!o.trace.empty())throw std::invalid_argument("trace requires interleave");
    return o;
}
using sequence=std::vector<llama_token>;
sequence tokenize(const llama_vocab* v,const std::string& prompt){
    sequence result(prompt.size()+32);
    int n=llama_tokenize(v,prompt.data(),static_cast<int>(prompt.size()),result.data(),static_cast<int>(result.size()),true,false);
    if(n<0){
        if(n==INT32_MIN||-n>65536)throw std::runtime_error("tokenizer capacity");
        result.resize(-n);n=llama_tokenize(v,prompt.data(),static_cast<int>(prompt.size()),result.data(),static_cast<int>(result.size()),true,false);
    }
    if(n<=0)throw std::runtime_error("tokenization failed");
    result.resize(n);return result;
}
std::string piece(const llama_vocab* v,llama_token t){
    std::string p(128,'\0');
    auto n=llama_token_to_piece(v,t,p.data(),static_cast<int>(p.size()),0,false);
    if(n<0){if(n==INT32_MIN||-n>65536)throw std::runtime_error("token piece capacity");
        p.resize(-n);n=llama_token_to_piece(v,t,p.data(),static_cast<int>(p.size()),0,false);}
    if(n<0)throw std::runtime_error("token piece failed");
    p.resize(n);return p;
}
std::vector<sequence> run(const options& o,bool mapped){
    const char* label=mapped?"rootsmap":"stock";
    ggml_backend_dev_t devices[2]={nullptr,nullptr};
    auto mp=llama_model_default_params();
    mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.devices=devices;
    mp.n_gpu_layers=o.device=="CPU"?0:o.layers;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts=false;
    if(o.device!="CPU"){
        devices[0]=ggml_backend_dev_by_name(o.device.c_str());
        if(!devices[0]||ggml_backend_dev_type(devices[0])!=GGML_BACKEND_DEVICE_TYPE_GPU)
            throw std::runtime_error("requested native GPU device unavailable");
    }
    std::unique_ptr<mapped_model_source> source;
    auto start=clock_type::now();
    if(mapped)source=std::make_unique<mapped_model_source>(std::filesystem::u8path(o.map),o.map_read_mib,o.map_parallel,o.map_pipeline,o.map_workers,o.map_queue_depth,size_t(o.map_io_chunk_kib)*1024);
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(
        mapped?source->load(mp):llama_model_load_from_file(o.model.c_str(),mp),llama_model_free);
    if(!model)throw std::runtime_error("model loading failed");
    const auto load_ms=ms(start);
    if(llama_model_has_encoder(model.get())||!llama_model_has_decoder(model.get()))
        throw std::runtime_error("decoder-only generation supported");
    auto cp=llama_context_default_params();
    cp.n_ctx=o.context;cp.n_batch=std::min(256,o.context);cp.n_ubatch=std::min(128,o.context);
    cp.n_threads=o.threads;cp.n_threads_batch=o.batch_threads;
    if(o.device=="CPU"){cp.offload_kqv=false;cp.op_offload=false;}
    start=clock_type::now();
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
    if(!ctx)throw std::runtime_error("context initialization failed");
    const auto ctx_ms=ms(start);
    const auto* vocab=llama_model_get_vocab(model.get());
    auto input=tokenize(vocab,o.prompt);
    if(input.size()+static_cast<size_t>(o.tokens)>llama_n_ctx(ctx.get()))
        throw std::runtime_error("prompt plus generation exceeds context");
    auto mem=llama_get_memory(ctx.get());
    if(!mem)throw std::runtime_error("model context has no decoder memory");
    std::cout<<std::fixed<<std::setprecision(3)<<"source="<<label<<" model_load_ms="<<load_ms<<" context_ms="<<ctx_ms;
    if(source)std::cout<<" metadata_read_bytes="<<source->metadata_bytes()<<" weight_read_bytes="<<source->weight_bytes()
                       <<" tensor_callbacks="<<source->tensors()<<" parallel_reads="<<source->parallel_reads()<<" raw_read_bytes="<<source->raw_bytes()<<" read_ahead_bytes="<<source->ahead_bytes()
                       <<" queue_requests="<<source->queue_requests()<<" queue_fallback_bytes="<<source->queue_fallback_bytes()<<" queue_peak_pending="<<source->queue_pending()
                       <<" disk_worker_jobs="<<source->worker_jobs()<<" disk_workers="<<source->worker_count()<<" pipeline_worker_jobs="<<source->pipeline_jobs()
                       <<" staging_peak_bytes="<<source->staging_peak()<<" read_publish_overlap_ms="<<source->overlap_ms()
                       <<" source_read_ms="<<source->source_read_ms()<<" source_read_bytes="<<source->source_bytes()
                       <<" source_read_GBps="<<(source->source_read_ms()>0?source->source_bytes()/source->source_read_ms()/1e6:0);
    std::cout<<"\n";
    const auto baseline=source?source->source_bytes():0;
    std::vector<sequence> outputs;
    for(int req=0;req<o.repeat;++req){
        llama_synchronize(ctx.get());llama_memory_clear(mem,false);
        std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(),llama_sampler_free);
        if(!sampler)throw std::runtime_error("sampler initialization failed");
        start=clock_type::now();
        for(size_t at=0;at<input.size();){
            const auto n=std::min<size_t>(llama_n_batch(ctx.get()),input.size()-at);
            if(llama_decode(ctx.get(),llama_batch_get_one(input.data()+at,static_cast<int32_t>(n)))!=0)
                throw std::runtime_error("prompt decode failed");
            at+=n;
        }
        sequence output;double first=0;std::string text;
        for(int i=0;i<o.tokens;++i){
            auto token=llama_sampler_sample(sampler.get(),ctx.get(),-1);
            if(!i)first=ms(start);
            output.push_back(token);
            if(llama_vocab_is_eog(vocab,token))break;
            text+=piece(vocab,token);
            if(i+1<o.tokens&&llama_decode(ctx.get(),llama_batch_get_one(&token,1))!=0)
                throw std::runtime_error("generation decode failed");
        }
        llama_synchronize(ctx.get());const auto elapsed=ms(start);
        if(source&&source->source_bytes()!=baseline)throw std::runtime_error("unexpected RootsMap reload during inference");
        if(!outputs.empty()&&outputs.front()!=output)throw std::runtime_error("resident greedy token mismatch");
        const double decode_ms=std::max(0.0,elapsed-first);
        const double decode_tps=output.size()>1&&decode_ms>0?(output.size()-1)*1000.0/decode_ms:0;
        std::cout<<"source="<<label<<" request="<<req+1<<" first_token_ms="<<first<<" total_ms="<<elapsed
                 <<" decode_ms="<<decode_ms<<" decode_tps="<<decode_tps
                 <<" generated="<<output.size()<<" rootsmap_reload_bytes="<<(source?"0":"n/a")<<" tokens=";
        for(auto t:output)std::cout<<t<<",";
        std::cout<<"\n"<<text<<"\n";outputs.push_back(std::move(output));
    }
    return outputs;
}
 // Actual llama model and context lifetime, independent of request
 // scheduling. No weight relocation or backend pointer adoption here.
class live_session {
    std::string label_;
    options opt_;
    live_weight_trace trace_;
    live_host_ffn stream_;
#ifdef ROOTS_LLAMA_LIVE_GRAPH
    std::unique_ptr<live_paged_weights> paging_;
#endif
    size_t trace_round_=0,trace_decode_=0;
    std::unique_ptr<mapped_model_source> source_;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model_{nullptr,llama_model_free};
    // Reverse destruction: context, binding guard, model, cache.
    live_host_ffn::binding_guard direct_guard_{stream_};
#ifdef ROOTS_LLAMA_LIVE_GRAPH
    live_paged_weights::binding_guard paging_guard_{paging_};
#endif
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx_{nullptr,llama_free};
    std::unique_ptr<llama_sampler,decltype(&llama_sampler_free)> sampler_{nullptr,llama_sampler_free};
    const llama_vocab* vocab_=nullptr;
    sequence prompt_,tokens_;
    uint64_t source_baseline_=0;
    bool done_=true;
    double prefill_ms_=0,decode_ms_=0,first_ms_=0;
public:
    live_session(std::string label,const options& opt,std::ostream* trace=nullptr):label_(std::move(label)),opt_(opt),trace_(trace,label_),stream_(opt.stream_layer,uint64_t(opt.stream_cache_mib)*1048576,opt.stream_direct,opt.stream_park,opt.adaptive_vmm){
        ggml_backend_dev_t devices[2]={nullptr,nullptr};
        auto mp=llama_model_default_params();
        mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.devices=devices;
        mp.n_gpu_layers=opt_.device=="CPU"?0:opt_.layers;
        mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;mp.use_extra_bufts=false;
        if(opt_.device!="CPU"){
            devices[0]=ggml_backend_dev_by_name(opt_.device.c_str());
            if(!devices[0]||ggml_backend_dev_type(devices[0])!=GGML_BACKEND_DEVICE_TYPE_GPU)
                throw std::runtime_error("requested native GPU device unavailable");
        }
        auto begin=clock_type::now();
        if(stream_.enabled())stream_.configure(mp,devices[0]);
#ifdef ROOTS_LLAMA_LIVE_GRAPH
        if(!opt_.page_mode.empty()){
            paging_=std::make_unique<live_paged_weights>(opt_.page_mode,opt_.page_first_b,opt_.page_count_b,uint64_t(opt_.page_budget_b_mib)*1048576,opt_.native_pair,opt_.page_catalog,opt_.page_policy_b,opt_.page_pool_b,opt_.page_dma_b,opt_.page_prefetch_b,uint64_t(opt_.page_window_b_mib)*1048576,opt_.native_stream_b,uint64_t(opt_.page_pin_b_mib)*1048576,opt_.page_pack_b,opt_.native_ffn_b,opt_.global_page,opt_.native_ffn_down_b,opt_.native_ffn_profile_b,opt_.page_batch_b,opt_.page_resident_fast_b,opt_.native_ffn_gate_b,opt_.page_evict_batch_b,opt_.page_auto_b,opt_.page_qwen2_b,opt_.page_resident_only_b,opt_.page_resident_lean_b);
            paging_->configure(mp,devices[0]);
        }
#endif
        if(!opt_.map.empty())source_=std::make_unique<mapped_model_source>(std::filesystem::u8path(opt_.map),opt_.map_read_mib,opt_.map_parallel,opt_.map_pipeline,opt_.map_workers,opt_.map_queue_depth,size_t(opt_.map_io_chunk_kib)*1024);
        model_.reset(source_?source_->load(mp):llama_model_load_from_file(opt_.model.c_str(),mp));
        if(!model_)throw std::runtime_error("session model load failed: "+label_);
        const auto load=ms(begin);
        stream_.check_model(model_.get());
        if(llama_model_has_encoder(model_.get())||!llama_model_has_decoder(model_.get()))
            throw std::runtime_error("decoder-only session required");
        stream_.bind_direct(model_.get());
#ifdef ROOTS_LLAMA_LIVE_GRAPH
        if(paging_)paging_->bind(model_.get(),mp.n_gpu_layers);
#endif
        auto cp=llama_context_default_params();
        cp.n_ctx=opt_.context;cp.n_batch=std::min(256,opt_.context);cp.n_ubatch=std::min(128,opt_.context);
        cp.n_threads=opt_.threads;cp.n_threads_batch=opt_.batch_threads;
        if(opt_.device=="CPU"){cp.offload_kqv=false;cp.op_offload=false;}
        if(stream_.enabled())cp.op_offload=true;
        if(trace_.enabled()){cp.cb_eval=live_weight_trace::callback;cp.cb_eval_user_data=&trace_;}
        begin=clock_type::now();
#ifdef ROOTS_LLAMA_LIVE_GRAPH
        {
            live_paged_weights::scope scope(paging_.get());
            ctx_.reset(llama_init_from_model(model_.get(),cp));
            if(paging_)paging_->check_failure();
        }
#else
        ctx_.reset(llama_init_from_model(model_.get(),cp));
#endif
        if(!ctx_||!llama_get_memory(ctx_.get()))throw std::runtime_error("session context failed: "+label_);
        const auto context=ms(begin);
        vocab_=llama_model_get_vocab(model_.get());prompt_=tokenize(vocab_,opt_.prompt);
        if(prompt_.size()+static_cast<size_t>(opt_.tokens)>llama_n_ctx(ctx_.get()))
            throw std::runtime_error("session context capacity");
        source_baseline_=source_?source_->source_bytes():0;
        std::cout<<"live_session model="<<label_<<" source="<<(source_?"rootsmap":"stock")
            <<" gpu_layers="<<mp.n_gpu_layers<<" load_ms="<<load<<" context_ms="<<context
            <<" prompt_tokens="<<prompt_.size();
        if(source_)std::cout<<" metadata_read_bytes="<<source_->metadata_bytes()<<" weight_read_bytes="<<source_->weight_bytes()
            <<" parallel_reads="<<source_->parallel_reads()<<" raw_read_bytes="<<source_->raw_bytes()<<" read_ahead_bytes="<<source_->ahead_bytes()
            <<" queue_requests="<<source_->queue_requests()<<" queue_fallback_bytes="<<source_->queue_fallback_bytes()<<" queue_peak_pending="<<source_->queue_pending()
            <<" disk_worker_jobs="<<source_->worker_jobs()<<" disk_workers="<<source_->worker_count()<<" pipeline_worker_jobs="<<source_->pipeline_jobs()
            <<" staging_peak_bytes="<<source_->staging_peak()<<" read_publish_overlap_ms="<<source_->overlap_ms();
        std::cout<<std::endl;
    }
    ~live_session(){if(ctx_)llama_synchronize(ctx_.get());}
    void check_source()const{
        if(source_&&source_->source_bytes()!=source_baseline_)throw std::runtime_error("session RootsMap reload");
    }
    void traced_decode(llama_token* tokens,int32_t count,const char* phase){
        trace_.begin(trace_round_,++trace_decode_,phase);
        stream_.install(ctx_.get());
#ifdef ROOTS_LLAMA_LIVE_GRAPH
        live_paged_weights::scope scope(paging_.get());
#endif
        const auto status=llama_decode(ctx_.get(),llama_batch_get_one(tokens,count));
#ifdef ROOTS_LLAMA_LIVE_GRAPH
        if(paging_)paging_->check_failure();
#endif
        if(status!=0)throw std::runtime_error("session decode failed: "+std::string(phase));
#ifdef ROOTS_LLAMA_LIVE_GRAPH
        if(paging_)paging_->check_plan_complete();
#endif
        if(trace_.enabled()){llama_synchronize(ctx_.get());trace_.end();}
    }
    uint64_t selected_charge()const{return stream_.charge();}
    uint64_t selected_backed()const{return stream_.backed();}
    void park_selected(){llama_synchronize(ctx_.get());stream_.park();}
    void retain_selected(uint64_t capacity){llama_synchronize(ctx_.get());stream_.park_except(capacity);}
    uint64_t logical_backed()const{return stream_.logical_backed();}
    uint64_t logical_charge()const{return stream_.logical_charge();}
    uint64_t restored_bytes()const{return stream_.restored_bytes();}
    void resume_selected(){stream_.resume();}
    uint64_t partial_plan(uint64_t available)const{return stream_.partial_plan(available);}
    uint64_t resume_partial(uint64_t capacity){return stream_.resume_partial(capacity);}
    void begin_residency_round(){stream_.reset_counts();}
#ifdef ROOTS_LLAMA_LIVE_GRAPH
    void begin_global_round(){paging_->reset_counts();}
    uint64_t global_backed()const{return paging_->backing();}
    uint64_t global_allowance()const{return paging_->allowance();}
    uint64_t global_restores()const{return paging_->restore_count();}
    uint64_t global_evictions()const{return paging_->cross_evictions();}
    void global_trim(uint64_t cap){llama_synchronize(ctx_.get());paging_->trim_inactive(cap);}
    void global_link(live_session& peer){paging_->link_peer(*peer.paging_);}
    uint64_t global_window_requests()const{return paging_->window_requests();}
    uint64_t global_window_pressure()const{return paging_->window_pressure();}
    uint64_t global_window_reclaimed()const{return paging_->window_reclaimed();}
#endif
    void reset(){
        ++trace_round_;trace_decode_=0;
        if(!opt_.adaptive_vmm)stream_.reset_counts();
        llama_synchronize(ctx_.get());
#ifdef ROOTS_LLAMA_LIVE_GRAPH
        if(paging_&&!opt_.global_page)paging_->reset_counts();
#endif
        llama_memory_clear(llama_get_memory(ctx_.get()),false);
        sampler_.reset(llama_sampler_init_greedy());
        if(!sampler_)throw std::runtime_error("session sampler failed");
        tokens_.clear();done_=false;prefill_ms_=decode_ms_=first_ms_=0;
        const auto begin=clock_type::now();
        stream_.resume();
        for(size_t at=0;at<prompt_.size();){
            const auto n=std::min<size_t>(llama_n_batch(ctx_.get()),prompt_.size()-at);
            traced_decode(prompt_.data()+at,static_cast<int32_t>(n),"prefill");
            at+=n;
        }
        llama_synchronize(ctx_.get());if(!opt_.adaptive_vmm)stream_.park();prefill_ms_=ms(begin);check_source();
    }
    // Retire every sampled nonfinal token into this session's own KV.
    // Switching never clears KV or recreates the model/context/sampler.
    void advance(size_t limit){
        if(done_)return;
        const auto begin=clock_type::now();
        stream_.resume();
        for(size_t n=0;n<limit&&!done_;++n){
            const auto first= tokens_.empty();
            auto token=llama_sampler_sample(sampler_.get(),ctx_.get(),-1);
            if(first)first_ms_=prefill_ms_+ms(begin);
            tokens_.push_back(token);
            done_=llama_vocab_is_eog(vocab_,token)||tokens_.size()==static_cast<size_t>(opt_.tokens);
            if(!done_)traced_decode(&token,1,"decode");
        }
        llama_synchronize(ctx_.get());if(!opt_.adaptive_vmm)stream_.park();decode_ms_+=ms(begin);check_source();
    }
    bool done()const{return done_;}
    const sequence& tokens()const{return tokens_;}
#ifdef ROOTS_LLAMA_LIVE_GRAPH
    uint64_t stock_gpu_aligned_bytes()const{
        auto dev=ggml_backend_dev_by_name(opt_.device.c_str());
        if(!dev)throw std::runtime_error("fit device unavailable");
        auto buft=ggml_backend_dev_buffer_type(dev);
        std::set<const ggml_tensor*> seen;
        uint64_t total=0;
        for(const auto& item:model_->tensors_by_name){
            auto* t=item.second;
            if(!t||!t->buffer||ggml_backend_buffer_is_host(t->buffer)||!seen.insert(t).second)continue;
            if(ggml_backend_buffer_get_type(t->buffer)!=buft||ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
                throw std::runtime_error("unexpected stock GPU buffer");
            auto bytes=roots_cuda_weight_vmm_size(buft,ggml_backend_buft_get_alloc_size(buft,t));
            if(!bytes||bytes>UINT64_MAX-total)throw std::runtime_error("fit stock charge overflow");
            total+=bytes;
        }
        return total;
    }
    std::vector<std::string> stock_gpu_catalog()const{
        auto dev=ggml_backend_dev_by_name(opt_.device.c_str());
        if(!dev)throw std::runtime_error("stock GPU catalog device unavailable");
        auto buft=ggml_backend_dev_buffer_type(dev);
        std::set<std::string> names;
        for(const auto& item:model_->tensors_by_name){
            const auto* t=item.second;
            if(!t||!t->buffer||ggml_backend_buffer_is_host(t->buffer))continue;
            if(ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
                throw std::runtime_error("non-weight GPU model tensor in stock catalog");
            if(ggml_backend_buffer_get_type(t->buffer)!=buft||!t->data||t->view_src||t->extra||!ggml_is_contiguous(t))
                throw std::runtime_error("unsupported stock GPU weight layout: "+item.first);
            names.insert(item.first);
        }
        if(names.empty())throw std::runtime_error("stock GPU weight catalog empty");
        return {names.begin(),names.end()};
    }
#endif
    void report(const char* mode,int round)const{
        std::cout<<"live_generation mode="<<mode<<" round="<<round<<" model="<<label_
            <<" prefill_ms="<<prefill_ms_<<" first_token_active_ms="<<first_ms_
            <<" decode_active_ms="<<decode_ms_<<" generated="<<tokens_.size()
            <<" active_generated_tps="<<(decode_ms_>0?1000.0*tokens_.size()/decode_ms_:0)
            <<" rootsmap_reload_bytes="<<(source_?"0":"n/a")<<" tokens=";
        for(auto token:tokens_)std::cout<<token<<",";
        std::cout<<"\n";
        stream_.report(label_,round);
#ifdef ROOTS_LLAMA_LIVE_GRAPH
        if(paging_)paging_->report(label_,round);
#endif
    }
};
void interleave(const options& o){
    auto b=o;b.model=o.model_b;b.map=o.map_b;b.layers=o.layers_b;
    // Reference runs each own exactly one model; release before admitting
    // both sessions. Placement, prompts and greedy policy remain identical.
    std::array<sequence,2> reference;
#ifdef ROOTS_LLAMA_LIVE_GRAPH
    std::vector<std::string> a_catalog;
    placement_fit fit;
#endif
    for(size_t i=0;i<2;++i){
        auto baseline_opt=i?b:o;
        if(i==1&&!b.map.empty()&&!b.model.empty())baseline_opt.map.clear(); // independent original GGUF reference
        live_session baseline(i?"b":"a",baseline_opt);
        baseline.reset();baseline.advance(static_cast<size_t>(o.tokens));
        baseline.report("isolated",0);reference[i]=baseline.tokens();
#ifdef ROOTS_LLAMA_LIVE_GRAPH
        if(i==0&&o.global_page_mib)a_catalog=baseline.stock_gpu_catalog();
        if(i==0&&o.page_fit_b){
            auto dev=ggml_backend_dev_by_name(o.device.c_str());
            if(!dev)throw std::runtime_error("fit device unavailable");
            size_t free_bytes=0,total_bytes=0;
            ggml_backend_dev_memory(dev,&free_bytes,&total_bytes);
            const uint64_t headroom=uint64_t(o.page_fit_headroom_mib)*1048576;
            if(!total_bytes||free_bytes>total_bytes||free_bytes<=headroom)
                throw std::runtime_error("fit insufficient GPU headroom");
            const uint64_t budget=std::min(uint64_t(o.page_budget_b_mib)*1048576,
                ((uint64_t(free_bytes)-headroom)/1048576)*1048576);
            fit=fit_qwen2_suffix(o.model_b,ggml_backend_dev_buffer_type(dev),o.layers_b,budget);
            b.layers=fit.layers;b.page_budget_b_mib=int(fit.budget/1048576);
            std::cout<<"live_placement_plan selected_layers="<<fit.layers<<" maximum_layers="<<o.layers_b
                <<" estimated_bytes="<<fit.bytes<<" budget_bytes="<<budget<<" free_with_a_bytes="<<free_bytes
                <<" headroom_bytes="<<headroom<<std::endl;
        }
        if(i==1&&o.page_mode_b=="weights"){
            b.page_catalog=baseline.stock_gpu_catalog();
            if(o.page_fit_b){
                const auto actual=baseline.stock_gpu_aligned_bytes();
                if(!actual||actual>fit.bytes||actual>fit.budget){
                    std::cout<<"live_placement_rejected selected_layers="<<fit.layers<<" estimated_bytes="<<fit.bytes<<" actual_aligned_bytes="<<actual<<" budget_bytes="<<fit.budget<<std::endl;
                    throw std::runtime_error("fit stock catalog exceeded estimate");
                }
                std::cout<<"live_placement_fit validated=yes selected_layers="<<fit.layers<<" estimated_bytes="<<fit.bytes
                    <<" actual_aligned_bytes="<<actual<<" budget_bytes="<<fit.budget<<std::endl;
            }
            std::cout<<"live_stock_gpu_catalog names="<<b.page_catalog.size()<<std::endl;
        }
#endif
    }
    std::ofstream trace_file;
    if(!o.trace.empty()){
        const auto path=std::filesystem::u8path(o.trace);
        if(std::filesystem::exists(path)){
            for(const auto* src:{&o.model,&o.map,&o.model_b,&o.map_b})
                if(!src->empty()&&std::filesystem::equivalent(path,std::filesystem::u8path(*src)))
                    throw std::invalid_argument("trace output overlaps model source");
            // Do not truncate a preexisting file (including a map shard).
            throw std::invalid_argument("trace output already exists; choose a new path");
        }
        trace_file.open(path);
        if(!trace_file)throw std::runtime_error("open trace output");
        trace_file<<"kind\tmodel\tround\tphase\tdecode\tnode\top\tweight\ttype\tbuffer\thost\tbytes\tnodes\thost_weight_bytes\tdevice_weight_bytes\n";
    }
    b.stream_layer=o.stream_layer_b;
    b.stream_cache_mib=o.stream_cache_b_mib;
    b.stream_direct=o.stream_direct_b;
    b.stream_park=o.stream_park_b;
    b.page_mode=o.page_mode_b;
    b.native_pair=o.native_pair_b;
    auto aopt=o;
#ifdef ROOTS_LLAMA_LIVE_GRAPH
    std::shared_ptr<live_global_pool> global;
    if(o.global_page_mib){
        global=std::make_shared<live_global_pool>(uint64_t(o.global_page_mib)*1048576);
        aopt.global_page=b.global_page=global;
        aopt.page_mode="weights";aopt.page_catalog=std::move(a_catalog);
    }
#endif
    const uint64_t shared_budget=uint64_t(o.shared_vmm_mib)*1048576;
    if(shared_budget){
        aopt.stream_layer=o.stream_layer_a;
        aopt.stream_cache_mib=b.stream_cache_mib=o.shared_vmm_mib;
        aopt.stream_direct=b.stream_direct=true;
        aopt.stream_park=b.stream_park=true;
        aopt.adaptive_vmm=b.adaptive_vmm=true;
    }
    live_session a("a",aopt,o.trace.empty()?nullptr:&trace_file);
    // Keep the cap even during initialization, when B's aligned charge
    // is not yet known. One conservative setup park, outside timed rounds.
    if(shared_budget)a.park_selected();
#ifdef ROOTS_LLAMA_LIVE_GRAPH
    if(global)a.global_trim(global->budget-uint64_t(o.page_budget_b_mib)*1048576);
#endif
    live_session other("b",b,o.trace.empty()?nullptr:&trace_file);
    std::array<live_session*,2> sessions{&a,&other};
#ifdef ROOTS_LLAMA_LIVE_GRAPH
    if(global&&o.global_window){a.global_link(other);other.global_link(a);}
#endif
    if(shared_budget){
        if(!a.selected_charge()||!other.selected_charge()||
           a.selected_charge()>shared_budget||other.selected_charge()>shared_budget||
           a.selected_backed()||other.selected_backed()!=other.selected_charge())
            throw std::runtime_error("shared VMM initial admission");
        std::cout<<"live_shared_setup budget_bytes="<<shared_budget
            <<" a_charge="<<a.selected_charge()<<" b_charge="<<other.selected_charge()
            <<" backed_bytes="<<other.selected_backed()<<" setup_parks=1"<<std::endl;
    }
    for(int round=1;round<=o.repeat;++round){
        auto start=clock_type::now();
#ifdef ROOTS_LLAMA_LIVE_GRAPH
        std::array<uint64_t,5> global_start{};
        uint64_t global_requests=0;
        if(global){for(auto* session:sessions)session->begin_global_round();global_start=global->stats();}
        auto global_verify=[&](){
            if(global&&global->stats()[1]!=a.global_backed()+other.global_backed())
                throw std::runtime_error("global mapped byte mismatch");
        };
#endif
        size_t requests=0,hits=0,evictions=0,restores=0;
        size_t prefetch_submitted=0,prefetch_blocked=0,prefetch_consumed=0;
        double prefetch_worker_ms=0,prefetch_wait_ms=0,prefetch_overlap_ms=0;
        live_session* prefetched=nullptr;
        live_session* partial_pending=nullptr;
        uint64_t partial_backing=0,partial_bytes=0,partial_pending_bytes=0;
        size_t partial_submitted=0,partial_consumed=0,partial_blocked=0;
        double partial_worker_ms=0,partial_wait_ms=0,partial_overlap_ms=0;
        uint64_t peak=0,retained_reuse=0,forced_restore_bytes=0,actual_restore_bytes=0;
        size_t retained_requests=0;
        double admission_ms=0;
        auto admit=[&](live_session* session){
#ifdef ROOTS_LLAMA_LIVE_GRAPH
            if(global){
                global_verify();
                auto* victim=session==&a?&other:&a;
                if(!o.global_window)victim->global_trim(global->budget-session->global_allowance());
                global_verify();++global_requests;return;
            }
#endif
            if(!shared_budget)return;
            const auto begin=clock_type::now();
            ++requests;
            auto* victim=session==&a?&other:&a;
            auto current=session->selected_backed();
            auto occupied=victim->selected_backed();
            const auto wanted=session->selected_charge();
            if(!o.shared_retain&&current!=0&&current!=wanted&&(partial_pending!=session||current!=partial_backing))
                throw std::runtime_error("unpublished partial selected backing");
            if(current==wanted){
                if(prefetched==session){
                    ++restores;++prefetch_consumed;prefetched=nullptr;
                    if(o.shared_retain){forced_restore_bytes+=session->logical_charge();actual_restore_bytes+=session->logical_charge();}
                }
                else ++hits;
            }
            else{
                if(o.shared_retain){
                    const auto prefetched_logical=partial_pending==session?partial_pending_bytes:0;
                    if(prefetched_logical>session->logical_backed())throw std::runtime_error("prefetch logical extent");
                    const auto logical=session->logical_backed()-prefetched_logical;
                    if(logical>session->logical_charge())throw std::runtime_error("retained logical extent");
                    if(logical)++retained_requests;
                    retained_reuse+=logical;
                    forced_restore_bytes+=session->logical_charge();
                }
                if(occupied>shared_budget-wanted){
                    if(o.shared_retain){
                        auto keep=shared_budget-wanted;
                        if(o.retain_limit_mib>=0)keep=std::min(keep,uint64_t(o.retain_limit_mib)*1048576);
                        victim->retain_selected(keep);
                    }
                    else victim->park_selected();
                    ++evictions;
                    occupied=victim->selected_backed();
                    if(occupied>shared_budget-wanted||(!o.shared_retain&&occupied))
                        throw std::runtime_error("victim retained excess physical backing");
                }
                const auto before=session->restored_bytes();
                session->resume_selected();++restores;
                if(o.shared_retain)actual_restore_bytes+=session->restored_bytes()-before+(partial_pending==session?partial_pending_bytes:0);
                if(partial_pending==session){++partial_consumed;partial_pending=nullptr;partial_backing=partial_pending_bytes=0;}
            }
            const auto total=session->selected_backed()+victim->selected_backed();
            if(session->selected_backed()!=wanted||total>shared_budget)
                throw std::runtime_error("shared VMM capacity violated");
            peak=std::max(peak,total);
            admission_ms+=ms(begin);
        };
        if(shared_budget)for(auto* session:sessions)session->begin_residency_round();
        bool prefills_done=false;
#ifdef ROOTS_LLAMA_WEIGHT_VMM
        if(o.shared_prefetch){
            // A parked set can be restored concurrently only if its FULL
            // physical charge fits alongside the active set. With two
            // sessions this normally happens once, at initial admission.
            live_session* missing=nullptr;
            live_session* resident=nullptr;
            if(!a.selected_backed()&&other.selected_backed()==other.selected_charge()){
                missing=&a;resident=&other;
            }else if(!other.selected_backed()&&a.selected_backed()==a.selected_charge()){
                missing=&other;resident=&a;
            }
            if(missing){
                if(resident->selected_backed()>shared_budget-missing->selected_charge()){
                    ++prefetch_blocked;
                }else{
                    // Both objects stay alive until the worker is joined.
                    // The CUDA primary context is current on this thread
                    // after the VMM setup; explicitly attach it to the worker.
                    CUcontext cuda_context=nullptr;
                    if(cuCtxGetCurrent(&cuda_context)!=CUDA_SUCCESS||!cuda_context)
                        throw std::runtime_error("prefetch requires a current CUDA context");
                    struct interval {clock_type::time_point start,end;};
                    const auto submit=clock_type::now();
                    auto future=std::async(std::launch::async,[missing,cuda_context](){
                        if(cuCtxPushCurrent(cuda_context)!=CUDA_SUCCESS)
                            throw std::runtime_error("prefetch CUDA context attach failed");
                        struct guard {
                            ~guard(){CUcontext popped=nullptr;if(cuCtxPopCurrent(&popped)!=CUDA_SUCCESS)std::terminate();}
                        } context_guard;
                        const auto start=clock_type::now();
                        missing->resume_selected();
                        return interval{start,clock_type::now()};
                    });
                    ++prefetch_submitted;
                    admission_ms+=ms(submit);
                    // Do NOT call admit() while the worker owns missing:
                    // admit inspects both sessions' mapping counters.
                    // Resident was fully backed and the missing charge was
                    // reserved against the cap before launching the worker.
                    ++requests;++hits;
                    const auto compute_start=clock_type::now();
                    resident->reset();
                    const auto compute_end=clock_type::now();
                    const auto wait=clock_type::now();
                    const auto worker=future.get();
                    prefetch_wait_ms=ms(wait);
                    admission_ms+=prefetch_wait_ms;
                    prefetch_worker_ms=std::chrono::duration<double,std::milli>(worker.end-worker.start).count();
                    const auto overlap_start=std::max(worker.start,compute_start);
                    const auto overlap_end=std::min(worker.end,compute_end);
                    if(overlap_end>overlap_start)
                        prefetch_overlap_ms=std::chrono::duration<double,std::milli>(overlap_end-overlap_start).count();
                    prefetched=missing;
                    admit(missing);missing->reset();
                    prefills_done=true;
                }
            }
        }
#endif
        if(!prefills_done)for(auto* session:sessions){admit(session);session->reset();}
        size_t slices=0,switches=0;live_session* previous=nullptr;
        for(;;){
            bool pending=false;
            for(auto* session:sessions)if(!session->done()){
                pending=true;if(previous&&previous!=session)++switches;
                previous=session;++slices;admit(session);
                bool advanced=false;
#ifdef ROOTS_LLAMA_WEIGHT_VMM
                if(o.shared_partial){
                    auto* next=session==&a?&other:&a;
                    if(!next->done()&&next->selected_backed()<next->selected_charge()&&
                       next->selected_charge()>shared_budget-session->selected_backed()){
                        const auto previous_backing=next->selected_backed();
                        const auto capacity=next->partial_plan(shared_budget-session->selected_backed()-previous_backing);
                        if(!capacity)++partial_blocked;
                        else{
                            if(partial_pending)throw std::runtime_error("unconsumed partial prefetch");
                            CUcontext cuda_context=nullptr;
                            if(cuCtxGetCurrent(&cuda_context)!=CUDA_SUCCESS||!cuda_context)
                                throw std::runtime_error("partial prefetch CUDA context unavailable");
                            struct partial_result{uint64_t bytes;clock_type::time_point start,end;};
                            const auto submit=clock_type::now();
                            auto future=std::async(std::launch::async,[next,capacity,cuda_context](){
                                if(cuCtxPushCurrent(cuda_context)!=CUDA_SUCCESS)
                                    throw std::runtime_error("partial worker CUDA context attach failed");
                                struct guard{~guard(){CUcontext popped=nullptr;
                                    if(cuCtxPopCurrent(&popped)!=CUDA_SUCCESS)std::terminate();}} context_guard;
                                const auto start=clock_type::now();
                                const auto bytes=next->resume_partial(capacity);
                                return partial_result{bytes,start,clock_type::now()};
                            });
                            ++partial_submitted;
                            admission_ms+=ms(submit);
                            const auto compute_start=clock_type::now();
                            session->advance(static_cast<size_t>(o.slice));
                            const auto compute_end=clock_type::now();
                            const auto wait=clock_type::now();
                            const auto result=future.get();
                            const auto wait_ms=ms(wait);
                            admission_ms+=wait_ms;partial_wait_ms+=wait_ms;
                            partial_worker_ms+=std::chrono::duration<double,std::milli>(result.end-result.start).count();
                            const auto overlap_start=std::max(result.start,compute_start);
                            const auto overlap_end=std::min(result.end,compute_end);
                            if(overlap_end>overlap_start)
                                partial_overlap_ms+=std::chrono::duration<double,std::milli>(overlap_end-overlap_start).count();
                            if(!result.bytes||next->selected_backed()!=previous_backing+capacity||
                               session->selected_backed()+next->selected_backed()>shared_budget)
                                throw std::runtime_error("partial lookahead publication failed");
                            peak=std::max(peak,session->selected_backed()+next->selected_backed());
                            partial_pending=next;partial_backing=next->selected_backed();partial_pending_bytes=result.bytes;partial_bytes+=result.bytes;
                            advanced=true;
                        }
                    }
                }
#endif
                if(!advanced)session->advance(static_cast<size_t>(o.slice));
            }
            if(!pending)break;
        }
        const auto elapsed=ms(start);
        for(size_t i=0;i<sessions.size();++i){
            if(sessions[i]->tokens()!=reference[i])throw std::runtime_error("interleaved/isolated greedy token parity failed");
            sessions[i]->report("interleaved",round);
        }
#ifdef ROOTS_LLAMA_LIVE_GRAPH
        if(global){
            global_verify();auto stats=global->stats();
            if(global_requests!=slices+2||stats[2]-global_start[2]+stats[3]-global_start[3]!=a.global_restores()+other.global_restores())
                throw std::runtime_error("global residency accounting");
            std::cout<<"live_global_page validated=yes round="<<round<<" budget_bytes="<<global->budget
                <<" physical_bytes="<<stats[0]<<" mapped_bytes="<<stats[1]<<" idle_bytes="<<stats[0]-stats[1]
                <<" requests="<<global_requests<<" cross_evictions="<<a.global_evictions()+other.global_evictions()
                <<" creates="<<stats[2]-global_start[2]<<" reuses="<<stats[3]-global_start[3]
                <<" releases="<<stats[4]-global_start[4]<<std::endl;
            if(o.global_window){
                const auto requests=a.global_window_requests()+other.global_window_requests();
                const auto pressure=a.global_window_pressure()+other.global_window_pressure();
                if(!requests||pressure>requests)throw std::runtime_error("global window coverage");
                std::cout<<"live_global_window validated=yes round="<<round<<" window_requests="<<requests
                    <<" pressure_windows="<<pressure<<" reclaimed_bytes="<<a.global_window_reclaimed()+other.global_window_reclaimed()
                    <<" final_a_bytes="<<a.global_backed()<<" final_b_bytes="<<other.global_backed()<<std::endl;
            }
        }
#endif
        if(shared_budget){
            const bool both_fit=a.selected_charge()<=shared_budget-other.selected_charge();
            if(partial_pending||partial_submitted!=partial_consumed||prefetched||prefetch_submitted!=prefetch_consumed||requests!=hits+restores||requests!=slices+2||peak>shared_budget||
               (both_fit&&(evictions||a.selected_backed()!=a.selected_charge()||
                other.selected_backed()!=other.selected_charge()||(round>1&&restores)))||
               (!both_fit&&(!evictions||!restores)))
                throw std::runtime_error("shared VMM scheduling contract");
            std::cout<<"live_shared_vmm validated=yes round="<<round<<" budget_bytes="<<shared_budget
                <<" peak_backed_bytes="<<peak<<" final_backed_bytes="<<a.selected_backed()+other.selected_backed()
                <<" requests="<<requests<<" hits="<<hits<<" evictions="<<evictions<<" restores="<<restores
                <<" admission_ms="<<admission_ms<<" both_fit="<<(both_fit?"yes":"no")<<std::endl;
            if(o.shared_prefetch)std::cout<<"live_shared_prefetch validated=yes round="<<round
                <<" submitted="<<prefetch_submitted<<" consumed="<<prefetch_consumed
                <<" blocked_by_budget="<<prefetch_blocked<<" worker_ms="<<prefetch_worker_ms
                <<" wait_ms="<<prefetch_wait_ms<<" host_overlap_ms="<<prefetch_overlap_ms<<std::endl;
            if(o.shared_retain){
                if(actual_restore_bytes+retained_reuse!=forced_restore_bytes||
                   actual_restore_bytes!=a.restored_bytes()+other.restored_bytes())
                    throw std::runtime_error("retained residency byte accounting");
                std::cout<<"live_shared_retain validated=yes round="<<round
                    <<" partial_hits="<<retained_requests<<" reused_h2d_bytes="<<retained_reuse
                    <<" restore_h2d_bytes="<<actual_restore_bytes
                    <<" all_or_nothing_h2d_bytes="<<forced_restore_bytes
                    <<" a_backed_bytes="<<a.selected_backed()
                    <<" b_backed_bytes="<<other.selected_backed()<<std::endl;
            }
            if(o.shared_partial)std::cout<<"live_shared_partial validated=yes round="<<round
                <<" submitted="<<partial_submitted<<" consumed="<<partial_consumed
                <<" blocked="<<partial_blocked<<" prefetched_h2d_bytes="<<partial_bytes
                <<" worker_ms="<<partial_worker_ms<<" wait_ms="<<partial_wait_ms
                <<" host_overlap_ms="<<partial_overlap_ms<<std::endl;
        }
        std::cout<<"live_interleave round="<<round<<" wall_ms="<<elapsed<<" slices="<<slices<<" switches="<<switches
            <<" generated="<<a.tokens().size()+other.tokens().size()
            <<" token_parity=yes model_reloads=0 context_recreates=0 validated=yes"<<std::endl;
    }
    if(!o.trace.empty()){
        trace_file.flush();if(!trace_file)throw std::runtime_error("flush trace output");
        std::cout<<"live_trace path="<<o.trace<<" traced=yes timings_include_observation=yes"<<std::endl;
    }
    std::cout<<"live interleave validated=yes sessions=2 rounds="<<o.repeat<<std::endl;
}

}
int main(int argc,char** argv){
    if(argc<2||std::string(argv[1])=="--help"||std::string(argv[1])=="help"){help();return 0;}
    try{
        if(std::string(argv[1])=="probe-shift"){
            if(argc!=3)throw std::invalid_argument("probe-shift requires one file");
            probe_shift_storage(std::filesystem::u8path(argv[2]));return 0;
        }
        if(std::string(argv[1])=="prepare-map"){
            if(argc<6||(argc-4)%2||(argc-4)/2>16)
                throw std::invalid_argument("prepare-map requires source, manifest, directory/weight pairs");
            namespace ss=roots::memory::striped;
            namespace fs=std::filesystem;
            const auto source=fs::u8path(argv[2]),manifest=fs::u8path(argv[3]);
            std::vector<ss::channel> channels;
            std::set<fs::path> unique;
            for(int i=4;i<argc;i+=2){
                const auto dir=fs::canonical(fs::u8path(argv[i]));
                if(!fs::is_directory(dir)||!unique.insert(dir).second)
                    throw std::invalid_argument("prepare-map needs distinct existing directories");
                channels.push_back({dir,static_cast<uint32_t>(number(argv[i+1],1,1000000))});
            }
            if(!fs::is_regular_file(source)||!fs::is_directory(fs::absolute(manifest).parent_path()))
                throw std::invalid_argument("prepare-map source or destination parent");
            // Repeat the exact native weighted planner before writing.
            const auto plan=ss::plan(fs::file_size(source),64*ss::mib,channels);
            std::vector<roots::memory::bytes> need(channels.size());
            for(const auto& r:plan.regions)need[r.lane]+=r.length;
            for(size_t i=0;i<channels.size();++i){
                const auto free=fs::space(channels[i].directory).available;
                if(need[i]>free||free-need[i]<256*ss::mib)
                    throw std::runtime_error("prepare-map insufficient disk headroom");
            }
            const auto stats=ss::prepare(source,manifest,channels);
            std::cout<<"rootsmap_prepared validated=yes logical_bytes="<<stats.written
                <<" read_bytes="<<stats.read<<" raw_read_bytes="<<stats.raw_read
                <<" raw_write_bytes="<<stats.raw_written<<" lanes="<<channels.size()
                <<" elapsed_ms="<<stats.ms<<std::endl;
            return 0;
        }
        auto o=parse(argc,argv);
        if(o.command=="inspect"){
            mapped_model_source s(std::filesystem::u8path(o.map));
            std::cout<<"logical_bytes="<<s.size()<<" directory_tensors="<<s.directory_tensors()
                     <<" metadata_read_bytes="<<s.metadata_bytes()<<" validated=yes\n";
            return 0;
        }
        if(o.quiet)llama_log_set([](ggml_log_level level,const char* message,void*){
            if(level==GGML_LOG_LEVEL_WARN||level==GGML_LOG_LEVEL_ERROR)std::fputs(message,stderr);
        },nullptr);
        llama_backend_init();
        struct backend_guard{~backend_guard(){llama_backend_free();}} guard;
        // Statically registered backends only. Do not discover arbitrary
        // shared libraries from the current working directory.
        if(o.command=="verify"){
            auto stock=run(o,false);auto mapped=run(o,true);
            if(stock!=mapped)throw std::runtime_error("stock/RootsMap greedy token parity failed");
            std::cout<<"stock_rootsmap_token_parity=yes resident_requests="<<o.repeat<<"\n";
        }else if(o.command=="interleave"){interleave(o);}
        else{(void)run(o,!o.map.empty());std::cout<<"resident_requests_validated=yes\n";}
        return 0;
    }catch(const std::exception& e){std::cerr<<"roots-llama: "<<e.what()<<"\n";return 1;}
}
