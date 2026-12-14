// Included after the live probe's Trial/Compare and geometry helpers.
// Experimental single-tensor omitted-weight paging. No changes to the
// qualified RAX CUDA library. All work retires before releasing leases.
#pragma once
#include "fixture-source.h"
#include "../memory-fabric/native-cuda-provider.h"
#include "gguf.h"

namespace rax_page {
namespace mem=roots::memory;
using Source=roots::rax2::fixture::Source;
struct Spec{
    std::string name;
    std::uint64_t offset{},file_bytes{},expert_bytes{},weight_bytes{};
    unsigned type{},rows{},cols{},experts{};
};
static Spec inspect(const char* path,const char* tensor){
    Spec s;s.name=tensor;s.file_bytes=std::filesystem::file_size(path);
    need(s.name.starts_with("blk.")&&s.name.ends_with(".ffn_gate_up_exps.weight"),"select one exact gate/up expert tensor");
    std::unique_ptr<gguf_context,decltype(&gguf_free)> meta(
        gguf_init_from_file(path,gguf_init_params{true,nullptr}),gguf_free);
    need(bool(meta),"open GGUF metadata");
    auto split=gguf_find_key(meta.get(),"split.count");
    need(split<0||(gguf_get_kv_type(meta.get(),split)==GGUF_TYPE_UINT16&&gguf_get_val_u16(meta.get(),split)==1),
        "paging fixture requires single GGUF");
    auto i=gguf_find_tensor(meta.get(),tensor);need(i>=0,"selected tensor not in GGUF");
    const auto* ne=gguf_get_tensor_ne(meta.get(),i);
    s.type=unsigned(gguf_get_tensor_type(meta.get(),i));
    // Only the exact geometry established by 3.2/3.3. A different
    // architecture or datatype requires separate qualification.
    need(ne&&s.type==GGML_TYPE_Q4_K&&ne[0]==2816&&ne[1]==1408&&ne[2]==128&&ne[3]==1,
        "selected tensor is not the qualified Q4_K gate/up geometry");
    s.cols=unsigned(ne[0]);s.rows=unsigned(ne[1]);s.experts=unsigned(ne[2]);
    rt::RoutedPlan p;
    need(rt::prepare_routed(p,s.type,s.rows,s.cols,s.experts,8,1,rt::Route::q8_1_shared),"catalog plan");
    s.expert_bytes=p.matrix.expert_bytes;s.weight_bytes=p.matrix.weight_bytes;
    auto base=gguf_get_data_offset(meta.get()),off=gguf_get_tensor_offset(meta.get(),i);
    need(base<=s.file_bytes&&off<=s.file_bytes-base,"GGUF offset");
    s.offset=base+off;
    need(s.weight_bytes==gguf_get_tensor_size(meta.get(),i),"GGUF extent mismatch");
    mem::check_range(s.file_bytes,s.offset,s.weight_bytes);
    return s;
}
struct Stats {
    std::uint64_t nodes{},slots{},unique_slots{},id_read_bytes{},metadata_bytes{},status_read_bytes{};
};
static std::string key(unsigned id){return "rax-live-expert:"+std::to_string(id);}
class Cache{
    // All native ranges are used inside an owner callback. A single
    // tensor has at most 128 entries. The RAM tier may retain all 128;
    // GPU cache capacity is deliberately much smaller than the tensor.
    const Spec& spec_;
    std::shared_ptr<Source> source_;
    std::shared_ptr<mem::native_cuda_context> context_;
    std::shared_ptr<mem::native_cuda_engine> engine_;
    std::unique_ptr<mem::tiered_residency> cache_;
    rt::ExpertRegion* table_=nullptr;
    void* scratch_=nullptr;
    std::uint32_t* status_=nullptr;
    static constexpr std::uint64_t budget_=64ull*1024*1024;
    void cleanup()noexcept{
        if(status_)(void)cudaFree(status_);
        if(scratch_)(void)cudaFree(scratch_);
        if(table_)(void)cudaFree(table_);
        status_=nullptr;scratch_=nullptr;table_=nullptr;
    }
public:
    Stats stats;
    Cache(const Spec& spec,std::shared_ptr<Source> source):spec_(spec),source_(std::move(source)),
        context_(std::make_shared<mem::native_cuda_context>()),engine_(std::make_shared<mem::native_cuda_engine>(context_)){
        need(spec_.expert_bytes*8<=budget_&&budget_<spec_.weight_bytes,"GPU expert cache budget");
        cache_=std::make_unique<mem::tiered_residency>("ram",std::make_shared<mem::native_cuda_provider>(context_,true),spec_.weight_bytes,
            "gpu",std::make_shared<mem::native_cuda_provider>(context_,false),budget_,1024,
            [engine=engine_](mem::fabric& f,const mem::address& a,const mem::address& b,mem::bytes n){return engine->promote(f,a,b,n);});
        cache_->register_source("live-gguf",spec_.file_bytes,[source=source_](mem::fabric& f,const std::string& hw,mem::bytes off,mem::bytes n){
            auto addr=f.allocate(hw,n);
            try{
                f.with_allocation(addr,n,[&](mem::allocation& owner,mem::bytes at,mem::bytes len){
                    auto* dst=owner.mapped_write(at,len);need(dst!=nullptr,"live pinned source");
                    source->read(off,dst,len);owner.finish_mapped_write();
                });return addr;
            }catch(...){f.release(addr);throw;}
        }).get();
        for(unsigned i=0;i<spec_.experts;++i)
            cache_->register_region(key(i),"live-gguf",spec_.offset+std::uint64_t(i)*spec_.expert_bytes,spec_.expert_bytes).get();
        mem::native_cuda_context::scope scope(*context_);
        try{
            ck(cudaMalloc(reinterpret_cast<void**>(&table_),spec_.experts*sizeof(rt::ExpertRegion)));
            ck(cudaMalloc(&scratch_,moe_workspace_cap));
            ck(cudaMalloc(reinterpret_cast<void**>(&status_),8*sizeof(std::uint32_t)));
        }catch(...){cleanup();throw;}
    }
    ~Cache(){try{mem::native_cuda_context::scope scope(*context_);cleanup();}catch(...){std::abort();}}
    Cache(const Cache&)=delete;Cache& operator=(const Cache&)=delete;
    void execute(ggml_backend_t b,ggml_tensor* t,const rt::RoutedPlan& p){
        auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
        need(stream!=nullptr,"live paged backend stream");
        cudaStreamCaptureStatus capture{};ck(cudaStreamIsCapturing(stream,&capture));
        need(capture==cudaStreamCaptureStatusNone,"live paged stream capturing");
        // Actual current router IDs, never a trace or prediction.
        // This baseline intentionally waits at the routed boundary;
        // independent streams are not proof that future IDs are known.
        ggml_backend_synchronize(b);
        std::vector<std::int32_t> ids(p.slots);
        ggml_backend_tensor_get(t->src[2],ids.data(),0,p.id_bytes);
        std::vector<unsigned> unique;std::vector<std::string> keys;
        for(auto id:ids){
            need(id>=0&&unsigned(id)<spec_.experts,"live routed ID");
            if(std::find(unique.begin(),unique.end(),unsigned(id))==unique.end()){
                unique.push_back(unsigned(id));keys.push_back(key(unsigned(id)));
            }
        }
        const auto tb=std::size_t(spec_.experts)*sizeof(rt::ExpertRegion);
        cache_->use_many(keys,mem::tiered_residency::tier::device,[&](mem::fabric& f,const std::vector<mem::tiered_residency::region_view>& regions){
            need(regions.size()==unique.size(),"live expert lease count");
            std::vector<mem::fabric::native_binding> bindings;
            for(const auto& r:regions)bindings.push_back({r.location,r.length,false});
            f.with_allocations(bindings,[&](const std::vector<mem::fabric::native_span>& spans){
                mem::native_cuda_context::scope scope(*context_);
                CUcontext actual=nullptr,owner=nullptr;
                mem::native_cuda_check(cuCtxGetCurrent(&actual),"live fabric context");
                mem::native_cuda_check(cuStreamGetCtx(reinterpret_cast<CUstream>(stream),&owner),"live backend stream context");
                need(actual&&actual==owner,"live fabric and GGML context mismatch");
                std::vector<rt::ExpertRegion> table(spec_.experts);
                std::vector<std::uint32_t> flags(p.slots);
                try{
                    for(std::size_t i=0;i<spans.size();++i){
                        const auto& r=spans[i];auto* gpu=dynamic_cast<mem::native_cuda_buffer*>(r.data);
                        need(gpu&&gpu->context()==context_.get()&&r.length==spec_.expert_bytes,"live expert binding");
                        table[unique.at(i)]={std::uint64_t(gpu->native_range(r.offset,r.length)),r.length};
                    }
                    ck(cudaMemcpyAsync(table_,table.data(),tb,cudaMemcpyHostToDevice,stream));
                    ck(rt::submit_routed_indirect(p,table_,tb,static_cast<const float*>(t->src[1]->data),p.input_bytes,
                        static_cast<const std::int32_t*>(t->src[2]->data),p.id_bytes,static_cast<float*>(t->data),p.output_bytes,
                        status_,p.status_bytes,scratch_,moe_workspace_cap,stream));
                    ck(cudaMemsetAsync(table_,0,tb,stream));
                    ck(cudaMemcpyAsync(flags.data(),status_,p.status_bytes,cudaMemcpyDeviceToHost,stream));
                    ck(cudaStreamSynchronize(stream));
                    for(auto flag:flags)need(flag==0,"live expert status");
                }catch(...){
                    // The host vectors and leases outlive this retirement.
                    if(cudaStreamSynchronize(stream)!=cudaSuccess)std::abort();
                    throw;
                }
            });
        }).get();
        ++stats.nodes;stats.slots+=p.slots;stats.unique_slots+=unique.size();
        stats.id_read_bytes+=p.id_bytes;stats.metadata_bytes+=tb;stats.status_read_bytes+=p.status_bytes;
    }
    void report(std::uint64_t original_bytes) {
        const auto m=cache_->stats().get();
        need(m.device_bytes<=budget_&&m.ram_bytes<=spec_.weight_bytes&&
             m.provider_copy_bytes==m.promoted_bytes,"live residency accounting");
        std::cout<<"rax_moe_page_cache=yes native_nodes="<<stats.nodes<<" selected_slots="<<stats.slots
            <<" unique_slot_requests="<<stats.unique_slots<<" source_bytes="<<m.source_bytes
            <<" uploaded_weight_bytes="<<m.promoted_bytes<<" provider_copy_bytes="<<m.provider_copy_bytes
            <<" gpu_hits="<<m.device_hits<<" gpu_evictions="<<m.device_evictions
            <<" gpu_resident_bytes="<<m.device_bytes<<" gpu_budget_bytes="<<budget_
            <<" ram_resident_bytes="<<m.ram_bytes<<" original_omitted_bytes="<<original_bytes
            <<" bounded_payload_saving_bytes="<<original_bytes-budget_
            <<" id_read_bytes="<<stats.id_read_bytes<<" metadata_upload_bytes="<<stats.metadata_bytes
            <<" status_read_bytes="<<stats.status_read_bytes
            <<" live_router=yes serialized_leases=yes physical_traffic_measured=no"<<std::endl;
    }
};
class Hook{
    const Spec& spec_;
    Cache* cache_;
    std::exception_ptr failure_;
    unsigned seen_=0,executed_=0;
    static Hook& self(void* u){return *static_cast<Hook*>(u);}
    bool target(const ggml_tensor* w)const{return w&&spec_.name==ggml_get_name(w);}
    bool node(const ggml_tensor* t)const{return t&&target(t->src[0]);}
    rt::RoutedPlan validate(ggml_backend_t b,ggml_tensor* t)const{
        need(cuda0(b)&&t&&t->op==GGML_OP_MUL_MAT_ID&&node(t),"paged projection placement/op");
        const auto* w=t->src[0];const auto* x=t->src[1];const auto* ids=t->src[2];
        need(w&&x&&ids&&!w->view_src&&w->type==spec_.type&&w->ne[0]==spec_.cols&&
            w->ne[1]==spec_.rows&&w->ne[2]==spec_.experts&&w->ne[3]==1,"paged weight geometry");
        if(!cache_){
            rt::RoutedPlan p;need(!moe_eligibility(b,t,p),"stock control routed layout");
            need(p.slots==8&&p.input_vectors==1,"stock qualified route shape");
            return p;
        }
        need(roots_rct_omitted(w)&&w->buffer&&w->data&&roots_cuda_weight_vmm_backed(w->buffer)==0,
            "paged weight unexpectedly backed");
        auto bt=ggml_backend_dev_buffer_type(ggml_backend_get_device(b));
        need(ggml_backend_buffer_get_type(w->buffer)==bt&&ggml_backend_buffer_get_base(w->buffer)==w->data&&
            ggml_backend_buffer_get_size(w->buffer)>=spec_.weight_bytes,"paged virtual binding");
        need(x->type==GGML_TYPE_F32&&ids->type==GGML_TYPE_I32&&t->type==GGML_TYPE_F32&&
            x->ne[0]==spec_.cols&&x->ne[1]==1&&x->ne[2]==1&&x->ne[3]==1&&
            ids->ne[0]==8&&ids->ne[1]==1&&ids->ne[2]==1&&ids->ne[3]==1&&
            t->ne[0]==spec_.rows&&t->ne[1]==8&&t->ne[2]==1&&t->ne[3]==1,"paged single-token geometry");
        for(unsigned i=3;i<GGML_MAX_SRC;++i)need(!t->src[i],"extra paged projection source");
        need(ggml_is_contiguous(w)&&ggml_is_contiguous(x)&&ggml_is_contiguous(ids)&&ggml_is_contiguous(t)&&
            owned(x,bt)&&owned(ids,bt)&&owned(t,bt),"paged activation ownership");
        rt::RoutedPlan p;need(rt::prepare_routed(p,spec_.type,spec_.rows,spec_.cols,spec_.experts,8,1,rt::Route::q8_1_shared),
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
                    ++h.seen_;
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
            auto p=h.validate(b,nodes[0]);++h.executed_;
            if(!h.cache_)return 0;
            h.cache_->execute(b,nodes[0],p);return 1;
        }catch(...){h.failure_=std::current_exception();return -1;}
    }
    roots_live_graph_hook hook_{this,check,window,prepare,dispatch,true,nullptr};
public:
    Hook(const Spec& s,Cache* c):spec_(s),cache_(c){}
    void decode(llama_context* ctx,Token token){
        seen_=executed_=0;
        auto prev=roots_live_graph_set(&hook_);
        struct Restore{roots_live_graph_hook* p;~Restore(){roots_live_graph_set(p);}}restore{prev};
        auto status=llama_decode(ctx,llama_batch_get_one(&token,1));llama_synchronize(ctx);
        if(failure_)std::rethrow_exception(failure_);
        need(status==0&&seen_==1&&executed_==1,"paged decode requires exactly one selected projection per token");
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
    const auto spec=inspect(path,tensor);
    auto source=std::make_shared<Source>(path,spec.file_bytes);
    const char* prompts[]={"Explain how a river delta forms.","Give an example of binary search."};
    using Model=std::unique_ptr<llama_model,decltype(&llama_model_free)>;
    auto before=free_gpu();Model stock(llama_model_load_from_file(path,mp),llama_model_free);
    need(bool(stock),"paging stock model");auto stock_free=free_gpu();
    std::vector<Trial> teachers;Compare matched,candidate;
    double stock_ms=0,window_ms=0,native_ms=0;unsigned timed=0;
    for(auto prompt:prompts){
        auto t=trial(stock.get(),prompt,steps,nullptr,nullptr);
        Hook control(spec,nullptr);auto w=trial(stock.get(),prompt,steps,&t,&control);
        matched.add(t,w);stock_ms+=t.decode_ms;window_ms+=w.decode_ms;timed+=t.timed_steps;
        teachers.push_back(std::move(t));
    }
    need(matched.total_logits&&matched.exact_logits==matched.total_logits&&matched.matches==matched.steps,"paged matched stock control not exact");
    stock.reset();auto candidate_before=free_gpu();
    roots_rct_omit_state state;
    state.weights.emplace(spec.name,roots_rct_weight_spec{spec.rows,spec.cols,spec.weight_bytes,int(spec.type),4,spec.experts});
    Model model(nullptr,llama_model_free);
    {
        auto prev=roots_rct_omit_set(&state);
        struct Restore{roots_rct_omit_state* p;~Restore(){roots_rct_omit_set(p);}}restore{prev};
        model.reset(llama_model_load_from_file(path,mp));
    }
    need(bool(model)&&state.allocations==1&&state.skipped==1&&state.omitted_bytes==spec.weight_bytes&&
        state.skipped_bytes==spec.weight_bytes,"rank-three omission coverage");
    auto candidate_free=free_gpu();
    std::cout<<"rax_moe_page_omission=yes tensor="<<spec.name<<" omitted_bytes="<<state.omitted_bytes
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
    Cache cache(spec,source);
    for(unsigned i=0;i<2;++i){
        Hook hook(spec,&cache);auto t=trial(model.get(),prompts[i],steps,&teachers[i],&hook);
        candidate.add(teachers[i],t);native_ms+=t.decode_ms;
    }
    source->check();cache.report(state.omitted_bytes);
    const bool pass=candidate.total_logits&&candidate.exact_logits==candidate.total_logits&&
        candidate.matches==candidate.steps&&cache.stats.nodes==candidate.steps;
    need(timed&&stock_ms>0&&window_ms>0&&native_ms>0,"page timing");
    std::cout<<"rax_moe_page_result="<<(pass?"exact_candidate":"not_qualified")
        <<" exact_logits="<<candidate.exact_logits<<" total_logits="<<candidate.total_logits
        <<" matched_stock_exact=yes native_nodes="<<cache.stats.nodes
        <<" mean_kl="<<candidate.kl/candidate.steps<<" top1_agreement="<<double(candidate.matches)/candidate.steps
        <<" stock_tps="<<1000*timed/stock_ms<<" matched_window_tps="<<1000*timed/window_ms
        <<" paged_tps="<<1000*timed/native_ms
        <<" stock_guard=yes prompt_mode=single_token live_decoder=yes serialized_promotion=yes"
        <<" full_expert_tensor_backed=no production_enabled=no"<<std::endl;
    return pass?0:2;
}
