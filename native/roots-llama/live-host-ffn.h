#pragma once
// Pinned b11960 integration. The upstream scheduler owns destination
// addresses, retirement events, graph allocation and compute streams.
// All allocations are GGML-owned or GGML-compatible buffers; the opt-in
// direct path binds immutable cache allocations before context creation.
#include "llama-context.h"
#include "llama-model.h"
#include "ggml-backend.h"
#include "llama.h"
#include <array>
#include <string>
#include <stdexcept>
#include <cstring>
#include <iostream>
#include <cstdint>
#include <limits>
#include <chrono>

#ifdef ROOTS_LLAMA_WEIGHT_VMM
extern "C" size_t roots_cuda_weight_vmm_size(ggml_backend_buffer_type_t,size_t);
extern "C" ggml_backend_buffer_t roots_cuda_weight_vmm_alloc(ggml_backend_buffer_type_t,size_t);
extern "C" bool roots_cuda_weight_vmm_resident(ggml_backend_buffer_t,bool);
extern "C" size_t roots_cuda_weight_vmm_backed(ggml_backend_buffer_t);
#endif
namespace roots::llama_adapter {
class live_host_ffn {
    int layer_;
    ggml_backend_dev_t device_=nullptr;
    ggml_backend_buffer_type_t host_=nullptr,device_buffer_=nullptr;
    std::string pattern_;
    std::array<std::string,3> names_;
    std::array<llama_model_tensor_buft_override,2> overrides_{};
    std::array<uint64_t,3> copies_{},bytes_{};
    bool rejected_=false;
    // Private immutable GPU copies, never alias scheduler scratch. The
    // enclosing session synchronizes and destroys its context before these
    // entries are freed. Cache admission is bounded, with no unsafe eviction.
    struct entry {
        ggml_context* ctx=nullptr;
        ggml_backend_buffer_t buffer=nullptr;
        ggml_tensor* tensor=nullptr;
        const ggml_tensor* source=nullptr;
        bool attempted=false;
        uint64_t physical_charge=0;
        ~entry(){if(buffer)ggml_backend_buffer_free(buffer);if(ctx)ggml_free(ctx);}
        entry()=default;
        entry(const entry&)=delete;
        entry& operator=(const entry&)=delete;
    };
    std::array<entry,3> cache_;
    uint64_t budget_=0,used_=0;
    std::array<uint64_t,3> host_bytes_{},device_bytes_{},fills_{},hits_{},bypasses_{};
    bool cache_failed_=false;
    bool direct_=false,parking_=false,parked_=false,adaptive_=false,round_start_parked_=false;
    uint64_t restores_=0,parks_=0,restore_bytes_=0;
    uint64_t evicted_logical_=0,round_start_logical_=0;
    double restore_ms_=0,park_ms_=0;
    uint64_t direct_upload_=0,direct_calls_=0;
    struct original_binding {
        ggml_tensor* tensor=nullptr;
        ggml_backend_buffer_t buffer=nullptr;
        void* data=nullptr;
    };
    std::array<original_binding,3> original_{};

    void restore_direct()noexcept{
        for(auto& o:original_)if(o.tensor){
            o.tensor->buffer=o.buffer;o.tensor->data=o.data;
            o={};
        }
    }
    void check_direct()const{
        for(size_t i=0;i<original_.size();++i){
            const auto* t=original_[i].tensor;
            const auto* c=cache_[i].tensor;
            if(!t||!c||t->buffer!=c->buffer||t->data!=c->data||
               t->extra||t->view_src||ggml_nbytes(t)!=ggml_nbytes(c))
                throw std::runtime_error("direct immutable weight binding changed");
        }
    }

    bool admit(size_t i,const ggml_tensor* src){
        auto& e=cache_[i];
        if(e.tensor&&e.source==src)return true;
        if(e.source&&e.source!=src){cache_failed_=true;return false;}
        if(e.attempted||!budget_)return false;
        e.attempted=true;
        const auto required=ggml_backend_buft_get_alloc_size(device_buffer_,src);
        size_t charge=required;
#ifdef ROOTS_LLAMA_WEIGHT_VMM
        if(parking_)charge=roots_cuda_weight_vmm_size(device_buffer_,required);
#endif
        if(!charge||charge>budget_-used_)return false;
        ggml_init_params params{};
        params.mem_size=ggml_tensor_overhead();
        params.no_alloc=true;
        e.ctx=ggml_init(params);
        if(!e.ctx){cache_failed_=true;return false;}
        auto* tensor=ggml_dup_tensor(e.ctx,src);
        if(!tensor){cache_failed_=true;return false;}
#ifdef ROOTS_LLAMA_WEIGHT_VMM
        if(parking_)e.buffer=roots_cuda_weight_vmm_alloc(device_buffer_,required);
        else
#endif
        e.buffer=ggml_backend_buft_alloc_buffer(device_buffer_,required);
        if(!e.buffer){cache_failed_=true;return false;}
        const auto allocated=ggml_backend_buffer_get_size(e.buffer);
        if(allocated>budget_-used_||allocated<required){
            ggml_backend_buffer_free(e.buffer);e.buffer=nullptr;
            cache_failed_=true;return false;
        }
        if(parking_){
#ifdef ROOTS_LLAMA_WEIGHT_VMM
            if(roots_cuda_weight_vmm_backed(e.buffer)!=charge){cache_failed_=true;return false;}
#else
            throw std::runtime_error("VMM unavailable");
#endif
        }
        e.physical_charge=parking_?charge:allocated;
        used_+=e.physical_charge;
        ggml_backend_buffer_set_usage(e.buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if(ggml_backend_tensor_alloc(e.buffer,tensor,ggml_backend_buffer_get_base(e.buffer))!=GGML_STATUS_SUCCESS){
            cache_failed_=true;return false;
        }
        // Synchronous first fill publishes fully initialized immutable
        // contents, even if a later decode uses a replacement scheduler.
        ggml_backend_tensor_set(tensor,src->data,0,ggml_nbytes(src));
        e.source=src;e.tensor=tensor;
        ++fills_[i];host_bytes_[i]+=ggml_nbytes(src);
        return true;
    }
    static bool copy(ggml_backend_t backend,const ggml_tensor* src,ggml_tensor* dst,
                     ggml_cgraph*,void* user) noexcept {
        auto& self=*static_cast<live_host_ffn*>(user);
        if(!src)return false;
        size_t i=0;
        for(;i<self.names_.size();++i)
            if(std::strcmp(ggml_get_name(src),self.names_[i].c_str())==0)break;
        if(i==self.names_.size())return false;
        // Any unsupported case uses the ordinary scheduler copy; report
        // the failure rather than claiming native transfer qualification.
        if(!dst||!src->data||!dst->data||!src->buffer||!dst->buffer||
           src->view_src||dst->view_src||
           ggml_backend_get_device(backend)!=self.device_||
           ggml_backend_buffer_get_type(src->buffer)!=self.host_||
           !ggml_backend_buffer_is_host(src->buffer)||
           ggml_backend_buffer_get_type(dst->buffer)!=self.device_buffer_||
           src->type!=dst->type||!ggml_is_contiguous(src)||!ggml_is_contiguous(dst)){
            self.rejected_=true;return false;
        }
        for(int j=0;j<GGML_MAX_DIMS;++j)
            if(src->ne[j]!=dst->ne[j]||src->nb[j]!=dst->nb[j]){
                self.rejected_=true;return false;
            }
        const size_t n=ggml_nbytes(src);
        if(!n||n!=ggml_nbytes(dst)||n>UINT64_MAX-self.bytes_[i]||self.copies_[i]==UINT64_MAX){
            self.rejected_=true;return false;
        }
        // The scheduler has already queued the destination reuse wait on
        // this backend. This upload runs on that SAME stream; graph
        // consumers cannot overtake it. Source model storage is immutable
        // and outlives all decode work. No private CUDA pointer adoption.
        const bool was_cached=self.cache_[i].tensor!=nullptr;
        if(self.admit(i,src)){
            // Same-backend D2D follows GGML's existing destination reuse
            // wait. Cache storage is distinct from graph scratch; we never
            // skip a destination write based on a guessed pointer lifetime.
            ggml_backend_tensor_copy_async(backend,backend,self.cache_[i].tensor,dst);
            self.device_bytes_[i]+=n;
            if(was_cached)++self.hits_[i];
        }else{
            ggml_backend_tensor_set_async(backend,dst,src->data,0,n);
            self.host_bytes_[i]+=n;++self.bypasses_[i];
        }
        ++self.copies_[i];self.bytes_[i]+=n;
        return true;
    }
public:
    explicit live_host_ffn(int layer,uint64_t budget=0,bool direct=false,bool parking=false,bool adaptive=false)
        :layer_(layer),budget_(budget),direct_(direct),parking_(parking),adaptive_(adaptive){}
    // Must be destroyed after all graph consumers, before the model.
    // Also restores bindings during exception unwinding of construction.
    class binding_guard {
        live_host_ffn& owner_;
    public:
        explicit binding_guard(live_host_ffn& owner):owner_(owner){}
        ~binding_guard(){owner_.restore_direct();}
        binding_guard(const binding_guard&)=delete;
        binding_guard& operator=(const binding_guard&)=delete;
    };
    // Called only at retired token-slice boundaries. Retain immutable
    // original host storage; no device-to-host writeback is required.
    uint64_t charge()const noexcept{return used_;}
    uint64_t backed()const{
#ifdef ROOTS_LLAMA_WEIGHT_VMM
        if(parking_){uint64_t total=0;for(const auto& e:cache_)total+=roots_cuda_weight_vmm_backed(e.buffer);return total;}
#endif
        return used_;
    }
    uint64_t logical_backed()const{
#ifdef ROOTS_LLAMA_WEIGHT_VMM
        if(parking_){
            uint64_t total=0;
            for(const auto& e:cache_)if(e.tensor&&roots_cuda_weight_vmm_backed(e.buffer))
                total+=ggml_nbytes(e.tensor);
            return total;
        }
#endif
        return 0;
    }
    uint64_t logical_charge()const noexcept{return direct_upload_;}
    uint64_t restored_bytes()const noexcept{return restore_bytes_;}
    // Select the subset maximizing immutable bytes retained under the
    // physical cap. Only three tensors: exhaustively enumerate masks.
    // Caller has retired the entire model slice before changing mappings.
    void park_except(uint64_t capacity){
#ifdef ROOTS_LLAMA_WEIGHT_VMM
        if(!parking_)return;
        if(parked_){if(backed())throw std::runtime_error("cannot park partially restored set");return;}
        if(capacity>=used_)return;
        const auto start=std::chrono::steady_clock::now();
        check_direct();
        if(backed()!=used_)throw std::runtime_error("incomplete active set");
        unsigned keep=0;
        uint64_t best_logical=0,best_physical=0;
        for(unsigned mask=0;mask<(1u<<cache_.size());++mask){
            uint64_t physical=0,logical=0;
            for(size_t i=0;i<cache_.size();++i)if(mask&(1u<<i)){
                physical+=cache_[i].physical_charge;
                logical+=ggml_nbytes(cache_[i].tensor);
            }
            if(physical<=capacity&&(logical>best_logical||
               (logical==best_logical&&physical<best_physical))){
                keep=mask;best_logical=logical;best_physical=physical;
            }
        }
        for(size_t i=0;i<cache_.size();++i)if(!(keep&(1u<<i))){
            auto& e=cache_[i];
            if(!roots_cuda_weight_vmm_resident(e.buffer,false)||roots_cuda_weight_vmm_backed(e.buffer))
                throw std::runtime_error("VMM park failed");
            evicted_logical_+=ggml_nbytes(e.tensor);
        }
        parked_=true;++parks_;
        if(backed()!=best_physical||logical_backed()!=best_logical)
            throw std::runtime_error("retained tensor backing mismatch");
        park_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
#else
        (void)capacity;
#endif
    }
    void park(){park_except(0);}
    // Plan only unbacked tensors, with no CUDA calls or metadata writes.
    // Caller reserves this capacity before a worker is launched.
    uint64_t partial_plan(uint64_t available)const{
#ifdef ROOTS_LLAMA_WEIGHT_VMM
        if(!parking_||!parked_)return 0;
        const auto existing=backed();
        uint64_t planned=0;
        for(const auto& e:cache_)if(!roots_cuda_weight_vmm_backed(e.buffer)&&e.physical_charge<=available-planned)
            planned+=e.physical_charge;
        return planned<used_-existing?planned:0; // whole-set prefetch has its own path
#else
        (void)available;return 0;
#endif
    }
    uint64_t resume_partial(uint64_t capacity){
#ifdef ROOTS_LLAMA_WEIGHT_VMM
        if(!capacity||partial_plan(capacity)!=capacity)
            throw std::runtime_error("partial VMM reservation changed");
        const auto start=std::chrono::steady_clock::now();
        check_direct();
        const auto existing=backed();
        uint64_t allocated=0,logical=0;
        for(size_t i=0;i<cache_.size();++i){
            auto& e=cache_[i];
            if(roots_cuda_weight_vmm_backed(e.buffer)||e.physical_charge>capacity-allocated)continue;
            restore_tensor(i);
            allocated+=e.physical_charge;
            logical+=ggml_nbytes(e.tensor);
        }
        if(allocated!=capacity||backed()!=existing+capacity||!parked_)
            throw std::runtime_error("partial VMM backing contract");
        restore_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        return logical;
#else
        (void)capacity;throw std::runtime_error("VMM unavailable");
#endif
    }
private:
#ifdef ROOTS_LLAMA_WEIGHT_VMM
    void restore_tensor(size_t i){
        auto& e=cache_[i];auto* t=e.tensor;
        if(roots_cuda_weight_vmm_backed(e.buffer))
            throw std::runtime_error("attempt to restore an already backed tensor");
        if(!roots_cuda_weight_vmm_resident(e.buffer,true)||
           roots_cuda_weight_vmm_backed(e.buffer)!=e.physical_charge)
            throw std::runtime_error("VMM restore failed");
        // Reinitialize quantized padding when physical pages change.
        // The immutable contents are published only after this blocking set.
        ggml_backend_buffer_clear(e.buffer,0);
        ggml_backend_tensor_set(t,original_[i].data,0,ggml_nbytes(t));
        restore_bytes_+=ggml_nbytes(t);
    }
#endif
public:
    void resume(){
#ifdef ROOTS_LLAMA_WEIGHT_VMM
        if(!parking_||!parked_)return;
        const auto start=std::chrono::steady_clock::now();
        check_direct();
        for(size_t i=0;i<cache_.size();++i)
            if(!roots_cuda_weight_vmm_backed(cache_[i].buffer))restore_tensor(i);
        if(backed()!=used_)throw std::runtime_error("incomplete VMM restore");
        parked_=false;++restores_;check_direct();
        restore_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
#endif
    }
    void bind_direct(llama_model* model){
        if(!direct_)return;
        // The pinned model owns the original tensor metadata and RAM
        // buffers; the cache owns the alternate GPU allocations. Admit
        // ALL weights before publishing any pointer. No graph exists yet.
        for(size_t i=0;i<names_.size();++i){
            const auto* src=model->get_tensor(names_[i].c_str());
            if(!src||!src->data||!src->buffer||src->view_src||src->extra||
               ggml_backend_buffer_get_type(src->buffer)!=host_||
               !ggml_backend_buffer_is_host(src->buffer)||
               ggml_backend_buffer_get_usage(src->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS||
               !ggml_is_contiguous(src)||!admit(i,src))
                throw std::runtime_error("direct weight admission failed: "+names_[i]);
            const auto* c=cache_[i].tensor;
            if(!c||c->extra||c->view_src||c->type!=src->type||
               ggml_backend_buffer_get_type(c->buffer)!=device_buffer_)
                throw std::runtime_error("direct weight layout unsupported");
            for(int j=0;j<GGML_MAX_DIMS;++j)
                if(c->ne[j]!=src->ne[j]||c->nb[j]!=src->nb[j])
                    throw std::runtime_error("direct weight stride mismatch");
        }
        for(size_t i=0;i<names_.size();++i){
            // get_tensor exposes a const view of the mutable model-owned
            // metadata. This experimental pinned adapter changes only
            // buffer/data, not dimensions, strides, ownership or contents.
            auto* src=const_cast<ggml_tensor*>(cache_[i].source);
            auto* c=cache_[i].tensor;
            original_[i]={src,src->buffer,src->data};
            src->buffer=c->buffer;src->data=c->data;
            direct_upload_+=ggml_nbytes(c);
        }
        check_direct();
        std::cout<<"live_direct_setup layer="<<layer_<<" allocated_bytes="<<used_
            <<" h2d_bytes="<<direct_upload_<<" bindings=3 lifetime=context"<<std::endl;
    }
    bool enabled()const noexcept{return layer_>=0;}
    void configure(llama_model_params& mp,ggml_backend_dev_t device){
        if(!enabled())return;
        if(!device)throw std::invalid_argument("stream layer requires CUDA");
        device_=device;
        host_=ggml_backend_dev_host_buffer_type(device);
        device_buffer_=ggml_backend_dev_buffer_type(device);
        if(!host_||!device_buffer_)throw std::runtime_error("CUDA host/device buffer type unavailable");
        const auto prefix="blk."+std::to_string(layer_)+".ffn_";
        names_={prefix+"gate.weight",prefix+"up.weight",prefix+"down.weight"};
        pattern_="^blk\\."+std::to_string(layer_)+"\\.ffn_(gate|up|down)\\.weight$";
        overrides_[0]={pattern_.c_str(),host_};
        overrides_[1]={nullptr,nullptr};
        mp.tensor_buft_overrides=overrides_.data();
    }
    void check_model(const llama_model* model)const{
        if(!enabled())return;
        char arch[64]={},experts[64]={};
        if(llama_model_meta_val_str(model,"general.architecture",arch,sizeof(arch))<=0||
            std::strcmp(arch,"gemma4")!=0)
            throw std::runtime_error("host FFN experiment supports dense gemma4 only");
        const int n=llama_model_meta_val_str(model,"gemma4.expert_count",experts,sizeof(experts));
        if(n>=0&&std::strcmp(experts,"0")!=0)
            throw std::runtime_error("expert model cannot replace stock copy callback");
        if(layer_>=llama_model_n_layer(model))throw std::invalid_argument("stream layer outside model");
    }
    void install(llama_context* ctx){
        if(!enabled())return;
        // Pinned internal getter, no upstream patch. Reinstall before
        // decode in case the context reserved a new scheduler earlier.
        if(direct_){if(parked_)throw std::runtime_error("decode on parked weights");check_direct();++direct_calls_;}
        auto sched=ctx->get_sched();
        if(!sched)throw std::runtime_error("live scheduler unavailable");
        ggml_backend_sched_set_copy_callback(sched,copy,this);
    }
    void reset_counts()noexcept{round_start_parked_=parked_;round_start_logical_=logical_backed();evicted_logical_=0;copies_={};bytes_={};host_bytes_={};device_bytes_={};fills_={};hits_={};bypasses_={};rejected_=false;direct_calls_=0;restores_=parks_=restore_bytes_=0;restore_ms_=park_ms_=0;}
    void report(const std::string& label,int round)const{
        if(!enabled())return;
        if(direct_){
            check_direct();
            if(rejected_||cache_failed_||!direct_calls_||copies_[0]||copies_[1]||copies_[2])
                throw std::runtime_error("direct weight copy-free contract failed");
            if(parking_){
#ifdef ROOTS_LLAMA_WEIGHT_VMM
                if(round_start_logical_+restore_bytes_!=logical_backed()+evicted_logical_||
                   parks_+uint64_t(round_start_parked_)!=restores_+uint64_t(parked_)||
                   (!adaptive_&&(!parked_||!parks_||!restores_||
                     restore_bytes_!=restores_*direct_upload_)))
                    throw std::runtime_error("VMM residency cycle accounting");
                if((parked_?(backed()>=used_):backed()!=used_)||
                   (!adaptive_&&backed()))throw std::runtime_error("VMM backing contract");
                std::cout<<"live_vmm validated=yes model="<<label<<" round="<<round
                    <<" reserved_bytes="<<used_<<" backed_bytes="<<backed()<<" parks="<<parks_
                    <<" restores="<<restores_<<" restore_h2d_bytes="<<restore_bytes_
                    <<" logical_backed_bytes="<<logical_backed()<<" evicted_logical_bytes="<<evicted_logical_
                    <<" restore_ms="<<restore_ms_<<" park_ms="<<park_ms_
                    <<" stable_addresses=yes"<<std::endl;
#endif
            }
            std::cout<<"live_direct validated=yes model="<<label<<" round="<<round
                <<" bindings=3 decode_calls="<<direct_calls_<<" allocated_bytes="<<used_
                <<" callback_h2d_bytes=0 callback_d2d_bytes=0 setup_h2d_bytes="<<direct_upload_<<std::endl;
            return;
        }
        if(rejected_||!copies_[0]||!copies_[1]||!copies_[2])
            throw std::runtime_error("host FFN copy callback coverage failed; check GGML_OP_OFFLOAD_MIN_BATCH=1");
        if(cache_failed_)throw std::runtime_error("host FFN cache allocation or source identity failed");
        uint64_t host=0,device=0,hits=0,fills=0,bypasses=0;
        for(size_t i=0;i<names_.size();++i){
            if(hits_[i]+fills_[i]+bypasses_[i]!=copies_[i]||fills_[i]>1||
               (cache_[i].tensor&&(bypasses_[i]||host_bytes_[i]!=fills_[i]*ggml_nbytes(cache_[i].tensor)||
               device_bytes_[i]!=bytes_[i]))||
               (!cache_[i].tensor&&(host_bytes_[i]!=bytes_[i]||device_bytes_[i])))
                throw std::runtime_error("host FFN cache accounting failed");
            host+=host_bytes_[i];device+=device_bytes_[i];hits+=hits_[i];
            fills+=fills_[i];bypasses+=bypasses_[i];
            std::cout<<"live_host_ffn model="<<label<<" round="<<round<<" tensor="<<names_[i]
                <<" copies="<<copies_[i]<<" submitted_bytes="<<bytes_[i]
                <<" h2d_bytes="<<host_bytes_[i]<<" d2d_bytes="<<device_bytes_[i]
                <<" fills="<<fills_[i]<<" hits="<<hits_[i]<<" bypasses="<<bypasses_[i]<<std::endl;
        }
        if(budget_){
            if(used_>budget_||(round>1&&fills))throw std::runtime_error("host FFN cache persistence failed");
            std::cout<<"live_host_cache validated=yes model="<<label<<" round="<<round
                <<" budget_bytes="<<budget_<<" allocated_bytes="<<used_
                <<" h2d_bytes="<<host<<" d2d_bytes="<<device<<" fills="<<fills
                <<" hits="<<hits<<" bypasses="<<bypasses<<std::endl;
        }
        std::cout<<"live_host_ffn validated=yes model="<<label<<" round="<<round
            <<" layer="<<layer_<<" copies="<<copies_[0]+copies_[1]+copies_[2]
            <<" submitted_bytes="<<bytes_[0]+bytes_[1]+bytes_[2]
            <<" backend_stream_ordered=yes"<<std::endl;
    }
};
}
