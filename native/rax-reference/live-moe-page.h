// Included after the live probe's Trial/Compare and geometry helpers.
// Experimental shared-budget omitted-weight paging. No changes to the
// qualified RAX CUDA library. All work retires before releasing leases.
#pragma once
#include "fixture-source.h"
#include "../memory-fabric/native-cuda-provider.h"
#include "gguf.h"
#include <thread>
#include <atomic>
#include <mutex>

namespace rax_page {
namespace mem=roots::memory;
using Source=roots::rax2::fixture::Source;
struct Spec{
    std::string name;
    std::uint64_t offset{},file_bytes{},expert_bytes{},weight_bytes{};
    unsigned type{},rows{},cols{},experts{};
};
static Spec inspect(const gguf_context* meta,std::uint64_t file_bytes,const char* tensor){
    Spec s;s.name=tensor;s.file_bytes=file_bytes;
    need(s.name.starts_with("blk.")&&s.name.ends_with(".ffn_gate_up_exps.weight"),"select exact gate/up expert tensor");
    auto i=gguf_find_tensor(meta,tensor);need(i>=0,"selected tensor not in GGUF");
    const auto* ne=gguf_get_tensor_ne(meta,i);
    s.type=unsigned(gguf_get_tensor_type(meta,i));
    // Only the exact geometry established by 3.2/3.3. A different
    // architecture or datatype requires separate qualification.
    need(ne&&s.type==GGML_TYPE_Q4_K&&ne[0]==2816&&ne[1]==1408&&ne[2]==128&&ne[3]==1,
        "selected tensor is not the qualified Q4_K gate/up geometry");
    s.cols=unsigned(ne[0]);s.rows=unsigned(ne[1]);s.experts=unsigned(ne[2]);
    rt::RoutedPlan p;
    need(rt::prepare_routed(p,s.type,s.rows,s.cols,s.experts,8,1,rt::Route::q8_1_shared),"catalog plan");
    s.expert_bytes=p.matrix.expert_bytes;s.weight_bytes=p.matrix.weight_bytes;
    auto base=gguf_get_data_offset(meta),off=gguf_get_tensor_offset(meta,i);
    need(base<=s.file_bytes&&off<=s.file_bytes-base,"GGUF offset");
    s.offset=base+off;
    need(s.weight_bytes==gguf_get_tensor_size(meta,i),"GGUF extent mismatch");
    mem::check_range(s.file_bytes,s.offset,s.weight_bytes);
    return s;
}
struct Catalog {
    std::vector<Spec> specs;
    std::uint64_t file_bytes{},weight_bytes{},budget=64ull*1024*1024;
    bool warm_ram=false,mapped=false,async_promotions=false,workers=false;
    unsigned reference_layers=0;
    const Spec* find(const ggml_tensor* w)const{
        if(!w)return nullptr;
        const std::string_view name=ggml_get_name(w);
        for(const auto& s:specs)if(s.name==name)return &s;
        return nullptr;
    }
};
static unsigned decimal(std::string_view v,unsigned lo,unsigned hi){
    need(!v.empty()&&v.size()<=10,"page selection numeric field");
    std::uint64_t n=0;
    for(char ch:v){
        need(ch>='0'&&ch<='9',"page selection requires decimal digits");
        n=n*10+unsigned(ch-'0');need(n<=hi,"page selection numeric bounds");
    }
    need(n>=lo,"page selection numeric bounds");return unsigned(n);
}
static Catalog inspect_catalog(const char* path,std::string_view text){
    Catalog out;
    if(text.ends_with("+workers")){out.workers=true;out.mapped=true;out.warm_ram=true;out.async_promotions=true;text.remove_suffix(8);}
    else if(text.ends_with("+async")){out.mapped=true;out.warm_ram=true;out.async_promotions=true;text.remove_suffix(6);}
    else if(text.ends_with("+mapped")){out.mapped=true;out.warm_ram=true;text.remove_suffix(7);}
    else if(text.ends_with("+warm")){out.warm_ram=true;text.remove_suffix(5);}
    const auto tilde=text.find('~');
    if(tilde!=std::string_view::npos){
        need(out.workers,"separate reference placement requires +workers");
        out.reference_layers=decimal(text.substr(tilde+1),1,256);text=text.substr(0,tilde);
    }
    const auto at=text.find('@');
    auto selector=text.substr(0,at);
    if(at!=std::string_view::npos)out.budget=std::uint64_t(decimal(text.substr(at+1),1,8192))*1024*1024;
    std::vector<std::string> names;
    if(selector.starts_with("blk.")){
        constexpr std::string_view suffix=".ffn_gate_up_exps.weight";
        need(selector.ends_with(suffix)&&selector.size()>4+suffix.size(),"select exact gate/up expert tensor");
        auto layer=decimal(selector.substr(4,selector.size()-4-suffix.size()),0,255);
        names.push_back("blk."+std::to_string(layer)+std::string(suffix));
        need(names.back()==selector,"noncanonical tensor name");
    }else{
        auto dash=selector.find('-');
        need(dash!=std::string_view::npos&&at!=std::string_view::npos,"use tensor-name or FIRST-LAST@GPU_MiB[~REFERENCE_LAYERS][+warm|+mapped|+async|+workers]");
        auto first=decimal(selector.substr(0,dash),0,255),last=decimal(selector.substr(dash+1),0,255);
        need(first<=last&&last-first<32,"page layer range bounds (max 32)");
        for(unsigned i=first;i<=last;++i)names.push_back("blk."+std::to_string(i)+".ffn_gate_up_exps.weight");
    }
    out.file_bytes=std::filesystem::file_size(path);
    std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(
        gguf_init_from_file(path,gguf_init_params{true,nullptr}),gguf_free);
    need(bool(meta),"open GGUF metadata");
    const auto split=gguf_find_key(meta.get(),"split.count");
    need(split<0||(gguf_get_kv_type(meta.get(),split)==GGUF_TYPE_UINT16&&gguf_get_val_u16(meta.get(),split)==1),
        "paging fixture requires single GGUF");
    std::vector<std::pair<std::uint64_t,std::uint64_t>> ranges;
    for(const auto& name:names){
        auto spec=inspect(meta.get(),out.file_bytes,name.c_str());
        need(spec.file_bytes==out.file_bytes&&spec.expert_bytes*8<=out.budget,"page source or routed group budget");
        need(spec.weight_bytes<=UINT64_MAX-out.weight_bytes,"page catalog size");
        out.weight_bytes+=spec.weight_bytes;
        ranges.emplace_back(spec.offset,spec.offset+spec.weight_bytes);
        out.specs.push_back(std::move(spec));
    }
    std::sort(ranges.begin(),ranges.end());
    for(std::size_t i=1;i<ranges.size();++i)need(ranges[i-1].second<=ranges[i].first,"overlapping expert source extents");
    need(!out.specs.empty()&&out.budget<out.weight_bytes,"GPU cache budget must be below omitted payload");
    return out;
}
struct Stats {
    std::uint64_t nodes{},slots{},unique_slots{},id_read_bytes{},metadata_bytes{},status_read_bytes{};
    double router_wait_ms=0,lease_wall_ms=0,consumer_wall_ms=0;
    std::map<std::string,std::uint64_t> by_tensor;
};
// Expert IDs are local to each tensor.
static std::string key(const Spec& s,unsigned id){return s.name+":"+std::to_string(id);}
// The ordinary demand adapter and mapped-session adapter share the
// exact graph validation. Token boundaries are explicit retirement points.
struct Executor {
    virtual ~Executor()=default;
    virtual void begin_token(){}
    virtual void execute(const Spec&,ggml_backend_t,ggml_tensor*,const rt::RoutedPlan&)=0;
    virtual void finish_token(){}
};
class Cache final:public Executor{
    // One cache shared by all selected tensors. No native address escapes a lease.
    const Catalog& catalog_;
    std::shared_ptr<Source> source_;
    std::shared_ptr<mem::native_cuda_context> context_;
    std::shared_ptr<mem::native_cuda_engine> engine_;
    std::unique_ptr<mem::tiered_residency> cache_;
    rt::ExpertRegion* table_=nullptr;
    void* scratch_=nullptr;
    std::uint32_t* status_=nullptr;
    rt::ExpertRegion* host_table_=nullptr;
    std::uint32_t* host_status_=nullptr;
    std::uint64_t preload_bytes_=0;
    double preload_ms_=0;
    void cleanup()noexcept{
        if(status_)(void)cudaFree(status_);
        if(scratch_)(void)cudaFree(scratch_);
        if(table_)(void)cudaFree(table_);
        if(host_table_)(void)cudaFreeHost(host_table_);
        if(host_status_)(void)cudaFreeHost(host_status_);
        status_=nullptr;scratch_=nullptr;table_=nullptr;host_table_=nullptr;host_status_=nullptr;
    }
public:
    Stats stats;
    Cache(const Catalog& catalog,std::shared_ptr<Source> source):catalog_(catalog),source_(std::move(source)),
        context_(std::make_shared<mem::native_cuda_context>()),engine_(std::make_shared<mem::native_cuda_engine>(context_)){
        std::size_t entries=0;for(const auto& s:catalog_.specs)entries+=s.experts;
        cache_=std::make_unique<mem::tiered_residency>("ram",std::make_shared<mem::native_cuda_provider>(context_,true),catalog_.weight_bytes,
            "gpu",std::make_shared<mem::native_cuda_provider>(context_,false),catalog_.budget,std::max(std::size_t(1024),entries),
            [engine=engine_](mem::fabric& f,const mem::address& a,const mem::address& b,mem::bytes n){return engine->promote(f,a,b,n);});
        cache_->register_source("live-gguf",catalog_.file_bytes,[source=source_](mem::fabric& f,const std::string& hw,mem::bytes off,mem::bytes n){
            auto addr=f.allocate(hw,n);
            try{
                f.with_allocation(addr,n,[&](mem::allocation& owner,mem::bytes at,mem::bytes len){
                    auto* dst=owner.mapped_write(at,len);need(dst!=nullptr,"live pinned source");
                    source->read(off,dst,len);owner.finish_mapped_write();
                });return addr;
            }catch(...){f.release(addr);throw;}
        }).get();
        for(const auto& spec:catalog_.specs)for(unsigned i=0;i<spec.experts;++i)
            cache_->register_region(key(spec,i),"live-gguf",spec.offset+std::uint64_t(i)*spec.expert_bytes,spec.expert_bytes).get();
        if(catalog_.mapped)return; // mapped session owns its own packets
        mem::native_cuda_context::scope scope(*context_);
        try{
            ck(cudaMalloc(reinterpret_cast<void**>(&table_),128*sizeof(rt::ExpertRegion)));
            ck(cudaMalloc(&scratch_,moe_workspace_cap));
            ck(cudaMalloc(reinterpret_cast<void**>(&status_),8*sizeof(std::uint32_t)));
            ck(cudaMallocHost(reinterpret_cast<void**>(&host_table_),128*sizeof(rt::ExpertRegion)));
            ck(cudaMallocHost(reinterpret_cast<void**>(&host_status_),8*sizeof(std::uint32_t)));
        }catch(...){cleanup();throw;}
    }
    ~Cache(){try{mem::native_cuda_context::scope scope(*context_);cleanup();}catch(...){std::abort();}}
    Cache(const Cache&)=delete;Cache& operator=(const Cache&)=delete;
    void preload(){
        if(!catalog_.warm_ram)return;
        auto begin=Clock::now();
        for(const auto& spec:catalog_.specs){
            std::vector<std::string> keys;keys.reserve(spec.experts);
            for(unsigned id=0;id<spec.experts;++id)keys.push_back(key(spec,id));
            cache_->use_many(std::move(keys),mem::tiered_residency::tier::ram,
                [](mem::fabric&,const std::vector<mem::tiered_residency::region_view>&){}).get();
        }
        auto m=cache_->stats().get();
        need(m.ram_bytes==catalog_.weight_bytes&&m.source_bytes==catalog_.weight_bytes&&
             !m.device_bytes&&!m.promoted_bytes&&!m.ram_evictions,"warm RAM preload accounting");
        preload_bytes_=m.source_bytes;preload_ms_=elapsed(begin);
        std::cout<<"rax_moe_page_preload=yes source_bytes="<<preload_bytes_
            <<" ram_resident_bytes="<<m.ram_bytes<<" wall_ms="<<preload_ms_<<std::endl;
    }
    void execute(const Spec& spec,ggml_backend_t b,ggml_tensor* t,const rt::RoutedPlan& p) override{
        need(p.matrix.experts==spec.experts&&p.matrix.expert_bytes==spec.expert_bytes&&p.slots==8,
            "live cache plan geometry");
        auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
        need(stream!=nullptr,"live paged backend stream");
        cudaStreamCaptureStatus capture{};ck(cudaStreamIsCapturing(stream,&capture));
        need(capture==cudaStreamCaptureStatusNone,"live paged stream capturing");
        // Actual current router IDs, never a trace or prediction.
        // This baseline intentionally waits at the routed boundary;
        // independent streams are not proof that future IDs are known.
        auto router_begin=Clock::now();
        ggml_backend_synchronize(b);
        std::vector<std::int32_t> ids(p.slots);
        ggml_backend_tensor_get(t->src[2],ids.data(),0,p.id_bytes);
        stats.router_wait_ms+=elapsed(router_begin);
        std::vector<unsigned> unique;std::vector<std::string> keys;
        for(auto id:ids){
            need(id>=0&&unsigned(id)<spec.experts,"live routed ID");
            if(std::find(unique.begin(),unique.end(),unsigned(id))==unique.end()){
                unique.push_back(unsigned(id));keys.push_back(key(spec,unsigned(id)));
            }
        }
        const auto tb=std::size_t(spec.experts)*sizeof(rt::ExpertRegion);
        const auto lease_begin=Clock::now();double consumer_ms=0;
        cache_->use_many(keys,mem::tiered_residency::tier::device,[&](mem::fabric& f,const std::vector<mem::tiered_residency::region_view>& regions){
            const auto consumer_begin=Clock::now();
            need(regions.size()==unique.size(),"live expert lease count");
            std::vector<mem::fabric::native_binding> bindings;
            for(const auto& r:regions)bindings.push_back({r.location,r.length,false});
            f.with_allocations(bindings,[&](const std::vector<mem::fabric::native_span>& spans){
                mem::native_cuda_context::scope scope(*context_);
                CUcontext actual=nullptr,owner=nullptr;
                mem::native_cuda_check(cuCtxGetCurrent(&actual),"live fabric context");
                mem::native_cuda_check(cuStreamGetCtx(reinterpret_cast<CUstream>(stream),&owner),"live backend stream context");
                need(actual&&actual==owner,"live fabric and GGML context mismatch");
                std::fill_n(host_table_,spec.experts,rt::ExpertRegion{});
                try{
                    for(std::size_t i=0;i<spans.size();++i){
                        const auto& r=spans[i];auto* gpu=dynamic_cast<mem::native_cuda_buffer*>(r.data);
                        need(gpu&&gpu->context()==context_.get()&&r.length==spec.expert_bytes,"live expert binding");
                        host_table_[unique.at(i)]={std::uint64_t(gpu->native_range(r.offset,r.length)),r.length};
                    }
                    ck(cudaMemcpyAsync(table_,host_table_,tb,cudaMemcpyHostToDevice,stream));
                    ck(rt::submit_routed_indirect(p,table_,tb,static_cast<const float*>(t->src[1]->data),p.input_bytes,
                        static_cast<const std::int32_t*>(t->src[2]->data),p.id_bytes,static_cast<float*>(t->data),p.output_bytes,
                        status_,p.status_bytes,scratch_,moe_workspace_cap,stream));
                    ck(cudaMemsetAsync(table_,0,tb,stream));
                    ck(cudaMemcpyAsync(host_status_,status_,p.status_bytes,cudaMemcpyDeviceToHost,stream));
                    ck(cudaStreamSynchronize(stream));
                    for(unsigned slot=0;slot<p.slots;++slot)need(host_status_[slot]==0,"live expert status");
                    std::fill_n(host_table_,spec.experts,rt::ExpertRegion{});
                }catch(...){
                    // Persistent host packets and leases outlive retirement.
                    if(cudaStreamSynchronize(stream)!=cudaSuccess)std::abort();
                    throw;
                }
            });
            consumer_ms=elapsed(consumer_begin);
        }).get();
        stats.lease_wall_ms+=elapsed(lease_begin);stats.consumer_wall_ms+=consumer_ms;
        ++stats.by_tensor[spec.name];++stats.nodes;stats.slots+=p.slots;stats.unique_slots+=unique.size();
        stats.id_read_bytes+=p.id_bytes;stats.metadata_bytes+=tb;stats.status_read_bytes+=p.status_bytes;
    }
    // One exclusive owner callback keeps every mapped source and the
    // bounded device slot pool live through both prompt contexts.
    // No reentrant cache/fabric access is allowed from the consumer.
    // The pool is scratch owned by this session, not adopted entries.
    template<class F> void with_mapped(F&& fn){
        need(catalog_.mapped&&catalog_.warm_ram,"mapped session requires warm backing");
        const auto before=cache_->stats().get();
        need(before.ram_bytes==catalog_.weight_bytes&&before.source_bytes==preload_bytes_&&
            !before.device_bytes&&!before.promotions,"mapped backing state");
        const auto one=catalog_.specs.front().expert_bytes;
        for(const auto& spec:catalog_.specs)need(spec.expert_bytes==one,"mapped slot geometry");
        const auto capacity=catalog_.budget/one*one;
        need(capacity>=8*one&&capacity<catalog_.weight_bytes,"mapped pool capacity");
        std::vector<std::string> keys;
        for(const auto& spec:catalog_.specs)for(unsigned id=0;id<spec.experts;++id)keys.push_back(key(spec,id));
        cache_->use_many(keys,mem::tiered_residency::tier::ram,[&](mem::fabric& f,const std::vector<mem::tiered_residency::region_view>& regions){
            need(regions.size()==keys.size(),"mapped RAM lease coverage");
            auto pool=f.allocate("gpu",capacity);
            try{
                std::vector<mem::fabric::native_binding> bindings;bindings.reserve(regions.size()+1);
                for(const auto& r:regions){need(r.length==one,"mapped RAM region extent");bindings.push_back({r.location,r.length,false});}
                bindings.push_back({pool,capacity,true});
                f.with_allocations(bindings,[&](const std::vector<mem::fabric::native_span>& spans){
                    mem::native_cuda_context::scope scope(*context_);
                    fn(*context_,spans,capacity);
                });
            }catch(...){f.release(pool);throw;}
            f.release(pool);
        }).get();
        const auto after=cache_->stats().get();
        need(after.source_bytes==before.source_bytes&&after.ram_bytes==before.ram_bytes&&
            !after.device_bytes&&!after.promotions&&!after.ram_evictions,"mapped cache accounting");
        std::cout<<"rax_moe_mapped_backing=yes source_bytes="<<after.source_bytes
            <<" startup_ram_preload_bytes="<<preload_bytes_<<" trial_source_bytes=0 ram_resident_bytes="<<after.ram_bytes
            <<" preload_ms="<<preload_ms_<<" device_pool_released=yes source_leases_retired=yes"<<std::endl;
    }
    void report(std::uint64_t original_bytes) {
        const auto m=cache_->stats().get();
        need(original_bytes==catalog_.weight_bytes&&m.device_bytes<=catalog_.budget&&m.ram_bytes<=catalog_.weight_bytes&&
             m.provider_copy_bytes==m.promoted_bytes&&m.source_bytes>=preload_bytes_,"live residency accounting");
        const auto e=engine_->stats();
        need(e.promoted==m.promoted_bytes&&e.transfers==m.promotions,"native promotion accounting");
        if(catalog_.warm_ram)need(m.source_bytes==preload_bytes_&&!m.ram_evictions,"warm RAM source miss");
        for(const auto& spec:catalog_.specs){
            auto it=stats.by_tensor.find(spec.name);
            need(it!=stats.by_tensor.end()&&it->second>0,"selected tensor not executed");
            std::cout<<"rax_moe_page_tensor name="<<spec.name<<" nodes="<<it->second
                <<" expert_bytes="<<spec.expert_bytes<<" original_bytes="<<spec.weight_bytes<<'\n';
        }
        std::cout<<"rax_moe_page_cache=yes native_nodes="<<stats.nodes<<" selected_slots="<<stats.slots
            <<" unique_slot_requests="<<stats.unique_slots<<" source_bytes="<<m.source_bytes
            <<" uploaded_weight_bytes="<<m.promoted_bytes<<" provider_copy_bytes="<<m.provider_copy_bytes
            <<" gpu_hits="<<m.device_hits<<" gpu_evictions="<<m.device_evictions
            <<" gpu_resident_bytes="<<m.device_bytes<<" gpu_budget_bytes="<<catalog_.budget
            <<" ram_resident_bytes="<<m.ram_bytes<<" original_omitted_bytes="<<original_bytes
            <<" bounded_payload_saving_bytes="<<original_bytes-catalog_.budget
            <<" id_read_bytes="<<stats.id_read_bytes<<" metadata_upload_bytes="<<stats.metadata_bytes
            <<" status_read_bytes="<<stats.status_read_bytes
            <<" tensor_count="<<catalog_.specs.size()<<" shared_cache=yes"
            <<" startup_ram_preload_bytes="<<preload_bytes_<<" trial_source_bytes="<<m.source_bytes-preload_bytes_
            <<" source_loads="<<m.source_loads<<" promotions="<<m.promotions<<" preload_ms="<<preload_ms_
            <<" router_wait_ms="<<stats.router_wait_ms<<" lease_wall_ms="<<stats.lease_wall_ms
            <<" consumer_wall_ms="<<stats.consumer_wall_ms<<" promotion_wall_ms="<<e.transfer_ms
            <<" pinned_metadata=yes live_router=yes serialized_leases=yes physical_traffic_measured=no"<<std::endl;
    }
};
#include "live-moe-mapped.h"
#include "live-moe-workers.h"
class Hook{
    const Catalog& catalog_;
    Executor* cache_;
    std::exception_ptr failure_;
    std::map<std::string,unsigned> seen_,executed_;
    static Hook& self(void* u){return *static_cast<Hook*>(u);}
    bool target(const ggml_tensor* w)const{return catalog_.find(w)!=nullptr;}
    bool node(const ggml_tensor* t)const{return t&&target(t->src[0]);}
    rt::RoutedPlan validate(ggml_backend_t b,ggml_tensor* t)const{
        need(cuda0(b)&&t&&t->op==GGML_OP_MUL_MAT_ID&&node(t),"paged projection placement/op");
        const auto* w=t->src[0];const auto* x=t->src[1];const auto* ids=t->src[2];
        const auto* selected=catalog_.find(w);need(selected!=nullptr,"paged source identity");const auto& spec=*selected;
        need(w&&x&&ids&&!w->view_src&&w->type==spec.type&&w->ne[0]==spec.cols&&
            w->ne[1]==spec.rows&&w->ne[2]==spec.experts&&w->ne[3]==1,"paged weight geometry");
        if(!cache_){
            rt::RoutedPlan p;need(!moe_eligibility(b,t,p),"stock control routed layout");
            need(p.slots==8&&p.input_vectors==1,"stock qualified route shape");
            return p;
        }
        need(roots_rct_omitted(w)&&w->buffer&&w->data&&roots_cuda_weight_vmm_backed(w->buffer)==0,
            "paged weight unexpectedly backed");
        auto bt=ggml_backend_dev_buffer_type(ggml_backend_get_device(b));
        need(ggml_backend_buffer_get_type(w->buffer)==bt&&ggml_backend_buffer_get_base(w->buffer)==w->data&&
            ggml_backend_buffer_get_size(w->buffer)>=spec.weight_bytes,"paged virtual binding");
        need(x->type==GGML_TYPE_F32&&ids->type==GGML_TYPE_I32&&t->type==GGML_TYPE_F32&&
            x->ne[0]==spec.cols&&x->ne[1]==1&&x->ne[2]==1&&x->ne[3]==1&&
            ids->ne[0]==8&&ids->ne[1]==1&&ids->ne[2]==1&&ids->ne[3]==1&&
            t->ne[0]==spec.rows&&t->ne[1]==8&&t->ne[2]==1&&t->ne[3]==1,"paged single-token geometry");
        for(unsigned i=3;i<GGML_MAX_SRC;++i)need(!t->src[i],"extra paged projection source");
        need(ggml_is_contiguous(w)&&ggml_is_contiguous(x)&&ggml_is_contiguous(ids)&&ggml_is_contiguous(t)&&
            owned(x,bt)&&owned(ids,bt)&&owned(t,bt),"paged activation ownership");
        rt::RoutedPlan p;need(rt::prepare_routed(p,spec.type,spec.rows,spec.cols,spec.experts,8,1,rt::Route::q8_1_shared),
            "paged plan");
        need(w->nb[1]==p.matrix.expert_bytes/p.matrix.rows&&w->nb[2]==p.matrix.expert_bytes&&
            ggml_nbytes(w)==p.matrix.weight_bytes&&ggml_nbytes(x)==p.input_bytes&&ggml_nbytes(ids)==p.id_bytes&&
            ggml_nbytes(t)==p.output_bytes&&p.workspace_bytes<=moe_workspace_cap,"paged exact extents");
        need(!tensor_overlap(x,t)&&!tensor_overlap(ids,t),"paged output aliases inputs");
        return p;
    }
    static bool check(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n,ggml_tensor* const* inputs,int ni)noexcept{
        auto& h=self(u);
        try{
            for(int i=0;i<ni;++i)need(!h.target(inputs[i])&&!roots_rct_omitted(inputs[i]),"paged cross-backend weight copy");
            for(int i=0;i<n;++i){
                auto* t=nodes[i];need(t&&!h.target(t)&&!roots_rct_omitted(t),"paged weight output");
                for(unsigned j=0;j<GGML_MAX_SRC;++j){
                    auto* w=t->src[j];
                    if(!h.target(w)&&!roots_rct_omitted(w))continue;
                    need(j==0&&h.target(w)&&cuda0(b)&&t->op==GGML_OP_MUL_MAT_ID&&!w->view_src,
                        "unsupported paged weight consumer");
                    need(bool(h.cache_)==roots_rct_omitted(w),"unexpected omission state");
                    ++h.seen_[ggml_get_name(w)];
                }
            }
            return true;
        }catch(...){h.failure_=std::current_exception();return false;}
    }
    static int window(void* u,ggml_backend_t,ggml_tensor* const* nodes,int n)noexcept{
        auto& h=self(u);for(int i=0;i<n;++i)if(h.node(nodes[i]))return i?i:1;return n;
    }
    static bool prepare(void*,ggml_backend_t,ggml_tensor* const*,int)noexcept{return true;}
    static int dispatch(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& h=self(u);
        try{
            if(!n||!h.node(nodes[0]))return 0;
            need(n==1,"paged window isolation");
            auto p=h.validate(b,nodes[0]);const auto* spec=h.catalog_.find(nodes[0]->src[0]);
            need(spec!=nullptr,"selected projection identity");++h.executed_[spec->name];
            if(!h.cache_)return 0;
            h.cache_->execute(*spec,b,nodes[0],p);return 1;
        }catch(...){h.failure_=std::current_exception();return -1;}
    }
    roots_live_graph_hook hook_{this,check,window,prepare,dispatch,true,nullptr};
public:
    Hook(const Catalog& c,Executor* cache):catalog_(c),cache_(cache){}
    void decode(llama_context* ctx,Token token){
        seen_.clear();executed_.clear();
        if(cache_)cache_->begin_token();
        auto prev=roots_live_graph_set(&hook_);
        struct Restore{roots_live_graph_hook* p;~Restore(){roots_live_graph_set(p);}}restore{prev};
        auto status=llama_decode(ctx,llama_batch_get_one(&token,1));llama_synchronize(ctx);
        if(failure_)std::rethrow_exception(failure_);
        need(status==0&&seen_.size()==catalog_.specs.size()&&executed_.size()==catalog_.specs.size(),
            "paged decode requires complete selected tensor coverage");
        for(const auto& spec:catalog_.specs)need(seen_.at(spec.name)==1&&executed_.at(spec.name)==1,
            "paged decode requires exactly one projection per selected tensor per token");
        if(cache_)cache_->finish_token();
    }
};
// Tokenwise prompt processing on ALL controls so the same single-token
// MMVQ route is compared. Include every prompt logit in exact parity.
// The ordinary stock model is released before loading the omitted model.
static Trial trial(llama_model* model,const char* prompt,unsigned steps,const Trial* teacher,Hook* hook){
    auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=1;cp.n_ubatch=1;
    cp.n_threads=20;cp.n_threads_batch=24;
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model,cp),llama_free);
    need(bool(ctx),"paging context");
    auto* vocab=llama_model_get_vocab(model);unsigned nv=llama_vocab_n_tokens(vocab);
    need(nv&&nv<1000000,"paging vocabulary");
    auto tokens=tokenize(vocab,prompt);Trial r;
    auto decode=[&](Token token){
        if(hook)hook->decode(ctx.get(),token);
        else{
            auto st=llama_decode(ctx.get(),llama_batch_get_one(&token,1));llama_synchronize(ctx.get());need(st==0,"paging stock decode");
        }
        auto* logits=llama_get_logits_ith(ctx.get(),-1);need(logits,"paging logits");
        std::vector<float> z(logits,logits+nv);(void)lse(z);r.steps.push_back({token,std::move(z)});
    };
    auto begin=Clock::now();for(auto t:tokens)decode(t);r.prefill_ms=elapsed(begin);
    for(unsigned i=0;i<steps;++i){
        auto next=teacher?teacher->steps.at(r.steps.size()).fed:Token(top(r.steps.back().logits));
        begin=Clock::now();decode(next);
        if(i){r.decode_ms+=elapsed(begin);++r.timed_steps;}
    }
    return r;
}
static std::size_t free_gpu(){
    ck(cudaSetDevice(0));ck(cudaDeviceSynchronize());std::size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total));return free;
}
} // namespace rax_page

static int roots_rax_moe_page(const char* path,llama_model_params mp,unsigned steps,const char* tensor){
    using namespace rax_page;
    const auto catalog=inspect_catalog(path,tensor);
    auto source=std::make_shared<Source>(path,catalog.file_bytes);
    auto reference_mp=mp;
    if(catalog.reference_layers){
        need(catalog.reference_layers<=unsigned(mp.n_gpu_layers),"reference GPU layers exceed candidate");
        reference_mp.n_gpu_layers=int(catalog.reference_layers);
    }
    const bool placement_change=reference_mp.n_gpu_layers!=mp.n_gpu_layers;
    std::cout<<"rax_moe_page_plan=yes tensors="<<catalog.specs.size()<<" original_bytes="<<catalog.weight_bytes
        <<" gpu_budget_bytes="<<catalog.budget<<" ram_budget_bytes="<<catalog.weight_bytes
        <<" warm_ram="<<(catalog.warm_ram?"yes":"no")<<" mapped_backing="<<(catalog.mapped?"yes":"no")
        <<" async_promotions="<<(catalog.async_promotions?"yes":"no")<<" worker_backing="<<(catalog.workers?"yes":"no")
        <<" reference_gpu_layers="<<reference_mp.n_gpu_layers<<" candidate_gpu_layers="<<mp.n_gpu_layers
        <<" cross_placement="<<(placement_change?"yes":"no")<<" exact_placement_required=yes"<<std::endl;
    const char* prompts[]={"Explain how a river delta forms.","Give an example of binary search."};
    using Model=std::unique_ptr<llama_model,decltype(&llama_model_free)>;
    auto before=free_gpu();Model stock(llama_model_load_from_file(path,reference_mp),llama_model_free);
    need(bool(stock),"paging stock model");auto stock_free=free_gpu();
    std::vector<Trial> teachers;Compare matched,candidate;
    double stock_ms=0,window_ms=0,native_ms=0;unsigned timed=0;
    for(auto prompt:prompts){
        auto t=trial(stock.get(),prompt,steps,nullptr,nullptr);
        if(!placement_change){
            Hook control(catalog,nullptr);auto w=trial(stock.get(),prompt,steps,&t,&control);
            matched.add(t,w);window_ms+=w.decode_ms;
        }
        stock_ms+=t.decode_ms;timed+=t.timed_steps;
        teachers.push_back(std::move(t));
    }
    if(!placement_change)need(matched.total_logits&&matched.exact_logits==matched.total_logits&&matched.matches==matched.steps,"paged matched stock control not exact");
    stock.reset();auto candidate_before=free_gpu();
    roots_rct_omit_state state;
    for(const auto& spec:catalog.specs)
        state.weights.emplace(spec.name,roots_rct_weight_spec{spec.rows,spec.cols,spec.weight_bytes,int(spec.type),4,spec.experts});
    Model model(nullptr,llama_model_free);
    {
        auto prev=roots_rct_omit_set(&state);
        struct Restore{roots_rct_omit_state* p;~Restore(){roots_rct_omit_set(p);}}restore{prev};
        model.reset(llama_model_load_from_file(path,mp));
    }
    need(bool(model)&&state.allocations==catalog.specs.size()&&state.skipped==catalog.specs.size()&&
        state.omitted_bytes==catalog.weight_bytes&&state.skipped_bytes==catalog.weight_bytes,"rank-three omission coverage");
    auto candidate_free=free_gpu();
    std::cout<<"rax_moe_page_omission=yes tensors="<<catalog.specs.size()<<" omitted_bytes="<<state.omitted_bytes
        <<" skipped_original_reads="<<state.skipped_bytes<<" unbacked_virtual_bytes="<<state.reserved_bytes
        <<" stock_load_gpu_bytes="<<std::int64_t(before)-std::int64_t(stock_free)
        <<" omitted_load_gpu_bytes="<<std::int64_t(candidate_before)-std::int64_t(candidate_free)
        <<" stock_model_released=yes"<<std::endl;
    // Keep original no-hook fail-closed contract. No actual read of
    // unbacked weight is allowed by the scheduler preflight.
    {
        auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=1;cp.n_ubatch=1;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
        need(bool(ctx),"omission guard context");auto tokens=tokenize(llama_model_get_vocab(model.get()),"Test.");
        auto st=llama_decode(ctx.get(),llama_batch_get_one(tokens.data(),1));llama_synchronize(ctx.get());
        need(st!=0,"omitted routed graph must fail without hook");
    }
    need(catalog.budget+moe_workspace_cap+256ull*1024*1024<candidate_free,
        "GPU payload budget leaves insufficient context headroom (minimum 256 MiB reserve)");
    std::uint64_t native_nodes=0;
    Compare same_placement;
    std::vector<Trial> placement_teachers;
    double placement_control_ms=0;
    auto run_candidate=[&](Executor& executor){
        for(unsigned i=0;i<2;++i){
            Hook hook(catalog,&executor);auto t=trial(model.get(),prompts[i],steps,&teachers[i],&hook);
            candidate.add(teachers[i],t);native_ms+=t.decode_ms;
            if(placement_change)same_placement.add(placement_teachers.at(i),t);
            std::cout<<"rax_moe_page_prompt prompt="<<i<<" prefill_ms="<<t.prefill_ms
                <<" decode_ms="<<t.decode_ms<<" timed_steps="<<t.timed_steps
                <<" paged_tps="<<(t.decode_ms>0?1000*t.timed_steps/t.decode_ms:0)
                <<" mapped_backing="<<(catalog.mapped?"yes":"no")<<" async_promotions="<<(catalog.async_promotions?"yes":"no")<<std::endl;
        }
    };
    if(catalog.workers){
        with_worker_backing(catalog,source,path,[&](mem::native_cuda_context& context,const std::vector<mem::fabric::native_span>& spans,mem::bytes capacity){
            if(placement_change){
                // Same higher-offload graph and exact arithmetic, but
                // synchronous mapped admission. NOT stock execution.
                Catalog control=catalog;control.async_promotions=false;control.workers=false;
                MappedExecutor executor(control,context,spans,capacity);
                for(unsigned i=0;i<2;++i){
                    Hook hook(control,&executor);
                    auto t=trial(model.get(),prompts[i],steps,&teachers[i],&hook);
                    placement_control_ms+=t.decode_ms;placement_teachers.push_back(std::move(t));
                }
                executor.report();
            }
            MappedExecutor executor(catalog,context,spans,capacity);
            run_candidate(executor);executor.report();native_nodes=executor.stats.nodes;
        });
    }else{
        Cache cache(catalog,source);cache.preload();
        if(catalog.mapped){
            cache.with_mapped([&](mem::native_cuda_context& context,const std::vector<mem::fabric::native_span>& spans,mem::bytes capacity){
                MappedExecutor executor(catalog,context,spans,capacity);
                run_candidate(executor);executor.report();native_nodes=executor.stats.nodes;
            });
        }else{
            run_candidate(cache);cache.report(state.omitted_bytes);native_nodes=cache.stats.nodes;
        }
    }
    source->check();
    const bool coverage=native_nodes==std::uint64_t(candidate.steps)*catalog.specs.size();
    const bool placement_exact=!placement_change||(same_placement.total_logits&&same_placement.exact_logits==same_placement.total_logits&&
        same_placement.matches==same_placement.steps);
    const bool pass=candidate.total_logits&&candidate.exact_logits==candidate.total_logits&&
        candidate.matches==candidate.steps&&coverage&&placement_exact;
    need(timed&&stock_ms>0&&native_ms>0&&(placement_change?placement_control_ms>0:window_ms>0),"page timing");
    if(placement_change)std::cout<<"rax_moe_placement_control="<<(placement_exact?"exact":"not_exact")
        <<" control=synchronous_mapped_not_stock same_placement_exact_logits="<<same_placement.exact_logits
        <<" same_placement_total_logits="<<same_placement.total_logits
        <<" control_tps="<<1000*timed/placement_control_ms
        <<" reference_gpu_layers="<<reference_mp.n_gpu_layers<<" candidate_gpu_layers="<<mp.n_gpu_layers
        <<" cross_placement_stock_exact="<<(candidate.exact_logits==candidate.total_logits?"yes":"no")<<std::endl;
    std::cout<<"rax_moe_page_result="<<(pass?"exact_candidate":"not_qualified")
        <<" exact_logits="<<candidate.exact_logits<<" total_logits="<<candidate.total_logits
        <<" matched_stock_exact="<<(placement_change?"not_tested":"yes")<<" native_nodes="<<native_nodes<<" selected_tensors="<<catalog.specs.size()
        <<" mean_kl="<<candidate.kl/candidate.steps<<" top1_agreement="<<double(candidate.matches)/candidate.steps
        <<" stock_tps="<<1000*timed/stock_ms<<" matched_window_tps="<<(placement_change?0:1000*timed/window_ms)
        <<" paged_tps="<<1000*timed/native_ms
        <<" stock_guard=yes prompt_mode=single_token live_decoder=yes"
        <<" mapped_backing="<<(catalog.mapped?"yes":"no")
        <<" promotion_boundary="<<(catalog.mapped?"token":"projection")
        <<" serialized_promotion="<<(catalog.async_promotions?"no":"yes")
        <<" async_promotions="<<(catalog.async_promotions?"yes":"no")
        <<" worker_backing="<<(catalog.workers?"yes":"no")
        <<" cross_placement="<<(placement_change?"yes":"no")
        <<" same_placement_control_exact="<<(placement_change?(placement_exact?"yes":"no"):"not_applicable")
        <<" full_expert_tensor_backed=no production_enabled=no"<<std::endl;
    return pass?0:2;
}
