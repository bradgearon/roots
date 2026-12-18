#pragma once
// Shared dense model connector. RCT and ordinary GGUF use the same immutable
// weight catalog, CUDA VMM pool, next-use scheduler and DMA publication.
#include "../../roots-llama/live-paged-weights.h"
#include "../../roots-llama/model-topology.h"
#include "gguf.h"
#include "../../roots-llama/roots-model-byte-source.h"
#include "../../roots-llama/roots-rct-omit.h"
#include "../residency-policy.h"
#include <filesystem>
#include <regex>
#include <cstdlib>
#include <string_view>

namespace roots::rax2::dense_connector {
namespace rp=roots::rax2::policy;
using DensePager=roots::llama_adapter::live_paged_weights;
inline void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
inline uint64_t worker_budget(uint64_t free,uint64_t resident,uint64_t reserve=0){
    const auto policy=rp::runtime_limits(rp::local_limits(),rp::rule_path());
    const auto available=rp::add_saturated(free,resident);
    const auto floor=rp::add_saturated(policy.floor,reserve);
    return std::min(policy.cap,available>floor?available-floor:0);
}
inline std::unique_ptr<DensePager> make_pager(const std::vector<std::string>& catalog,uint64_t budget){
    auto page=std::make_unique<DensePager>("weights",0,0,budget,false,catalog,"next-use",
        false,true,true,0,false,0,true,false,std::shared_ptr<roots::llama_adapter::live_global_pool>{},
        "generic",false,true,false,"block",true,false,false,false,false);
    page->enable_rct_catalog();
    return page;
}
template<class Owner,class Rax> struct WorkerHooks {
    roots_live_graph_hook native,page;
    Owner& owner;DensePager& pager;Rax* rax;
    ggml_backend_t first_backend=nullptr;
    bool multiple_backends=false,started=false;
    roots_live_graph_hook hook{this,check,window,prepare,dispatch,false,after};
    WorkerHooks(Owner& n,DensePager& p,Rax* r):native(n.hook),page(p.graph_hook()),owner(n),pager(p),rax(r){}
    static bool check(void* u,ggml_backend_t b,ggml_tensor* const* n,int c,ggml_tensor* const* i,int ni)noexcept{
        auto& s=*static_cast<WorkerHooks*>(u);
        if(c>0){
            if(!s.first_backend)s.first_backend=b;
            else if(s.first_backend!=b)s.multiple_backends=true;
        }
        return s.native.check(s.native.user,b,n,c,i,ni)&&s.page.check(s.page.user,b,n,c,i,ni);
    }
    static int window(void* u,ggml_backend_t b,ggml_tensor* const* n,int c)noexcept{
        auto& s=*static_cast<WorkerHooks*>(u);
        try{
            if(!s.started){
                s.started=true;
                // The model connector installs owner.hook, not mux.hook.
                // Only the single-backend, no-remap path can remove
                // scheduler fences. Every other graph retains them.
                const bool ordered=s.native.ordered_only&&s.rax&&!s.multiple_backends&&
                    s.first_backend==b&&s.pager.rct_can_order_graph();
                s.owner.hook.ordered_only=ordered;
                if(ordered)s.pager.rct_note_ordered_graph();
            }
            const int k=s.native.window(s.native.user,b,n,c);
            if(k<=0||k>c)return -1;
            int limit=k;
            if(s.rax)for(int i=0;i<k;++i)if(s.pager.rct_direct_candidate(n[i])){
                limit=i?i:1;break;
            }
            return s.page.window(s.page.user,b,n,limit);
        }catch(...){s.owner.failure=std::current_exception();return -1;}
    }
    static bool prepare(void* u,ggml_backend_t b,ggml_tensor* const* n,int c)noexcept{
        auto& s=*static_cast<WorkerHooks*>(u);
        return s.page.prepare(s.page.user,b,n,c)&&s.native.prepare(s.native.user,b,n,c);
    }
    static int dispatch(void* u,ggml_backend_t b,ggml_tensor* const* n,int c)noexcept{
        auto& s=*static_cast<WorkerHooks*>(u);
        try{
            if(s.rax&&c==1)if(const auto* weights=s.pager.rct_direct_weights(n[0]))
                return s.rax->mapped_dispatch(b,n[0],weights,s.pager.rct_direct_host_weights(n[0]));
            // Excluded weights must never reach an unguarded stock kernel.
            if(s.rax)for(int i=0;i<c;++i)if(s.pager.rct_direct_candidate(n[i]))return -1;
            return s.native.dispatch(s.native.user,b,n,c);
        }catch(...){s.owner.failure=std::current_exception();return -1;}
    }
    static bool after(void* u,ggml_backend_t b,ggml_tensor* const* n,int c)noexcept{
        auto& s=*static_cast<WorkerHooks*>(u);
        return (!s.native.after_stock||s.native.after_stock(s.native.user,b,n,c))&&
            (!s.page.after_stock||s.page.after_stock(s.page.user,b,n,c));
    }
};

template<class Owner,class Rax,class Decode>
inline void worker_decode(Owner& native,DensePager& page,Rax* rax,bool mapped_direct,Decode&& decode){
    DensePager::scope scope(&page);
    if(rax&&mapped_direct)
        page.set_rct_direct([rax](auto buft,const auto* node){return rax->mapped_eligible(buft,node);});
    struct ClearDirect{DensePager& p;~ClearDirect(){p.set_rct_direct({});}} clear{page};
    WorkerHooks<Owner,Rax> mux(native,page,rax);
    struct Restore{Owner& n;roots_live_graph_hook old;~Restore(){n.hook=old;}} restore{native,native.hook};
    native.hook=mux.hook;
    try{decode();}catch(...){page.check_failure();throw;}
    page.check_failure();page.check_plan_complete();
}
inline std::vector<std::string> dense_page_catalog(const std::filesystem::path& base,const roots_rct_omit_state& omit){
    const auto path=base.string();
    std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(roots::model_bytes::metadata(path.c_str(),gguf_init_params{true,nullptr}),gguf_free);
    require(bool(meta),"dense worker metadata");
    const auto structure=roots::model::describe(meta.get());
    require(structure.topology==roots::model::Topology::dense_candidate,"dense worker requires supported dense topology");
    // Backend-specific restrictions remain until generic graph paging is qualified.
    const auto& arch=structure.architecture;
    require(arch=="llama"||arch=="mistral3"||arch=="qwen2"||arch=="gemma4","dense worker backend not qualified");
    const std::regex projection(R"(^blk\.[0-9]+\.(ffn_(gate|up|down)|attn_(q|k|v|qkv|output))\.weight$)");
    std::vector<std::string> names;
    for(int64_t i=0;i<gguf_get_n_tensors(meta.get());++i){
        const std::string name=gguf_get_tensor_name(meta.get(),i);
        if(omit.weights.count(name)||!std::regex_match(name,projection))continue;
        const auto* ne=gguf_get_tensor_ne(meta.get(),i);
        require(ne&&ne[0]>0&&ne[1]>0&&ne[2]==1&&ne[3]==1,"dense worker page tensor geometry");
        names.push_back(name);
    }
    require(!names.empty()&&names.size()<=4096,"dense worker ordinary projection catalog");
    return names;
}
inline std::unique_ptr<llama_model,decltype(&llama_model_free)> open_worker_model(
    const std::filesystem::path& base,DensePager& pager,llama_model_params mp=llama_model_default_params()){
    ggml_backend_dev_t devices[]={ggml_backend_dev_by_name("CUDA0"),nullptr};
    require(devices[0]&&ggml_backend_dev_type(devices[0])==GGML_BACKEND_DEVICE_TYPE_GPU,"dense worker CUDA0");
    mp.devices=devices;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.n_gpu_layers=256;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;mp.use_extra_bufts=false;
    pager.configure(mp,devices[0]);
    const auto path=base.string();
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(path.c_str(),mp),llama_model_free);
    require(bool(model),"dense worker model load");
    return model;
}
} // namespace roots::rax2::dense_connector
