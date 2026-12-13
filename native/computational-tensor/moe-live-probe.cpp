// Actual single-token expert dispatch through the pinned scheduler hook.
// Preserve native GGML quantization; no dense reconstruction or model edit.
#define main rct_original_probe_main
#include "spark-probe.cpp"
#undef main
#include "../roots-llama/roots-live-graph-hook.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include <array>
#include <map>
#include <set>
#include <type_traits>
#include <cstring>
#include <cstdlib>

namespace moe_live {
using u64=std::uint64_t;
using clock_type=std::chrono::steady_clock;
static double elapsed(clock_type::time_point t){
    return std::chrono::duration<double,std::milli>(clock_type::now()-t).count();
}
struct backend_owner {
    ggml_backend_t value=nullptr;
    explicit backend_owner(ggml_backend_dev_t dev){
        require(dev!=nullptr,"expert backend device missing");
        value=ggml_backend_dev_init(dev,nullptr);
        require(value!=nullptr,"expert backend initialization");
    }
    ~backend_owner(){if(value){ggml_backend_synchronize(value);ggml_backend_free(value);}}
    backend_owner(const backend_owner&)=delete;
    backend_owner& operator=(const backend_owner&)=delete;
};
static ggml_backend_dev_t gpu5080(){
    for(size_t i=0;i<ggml_backend_dev_count();++i){
        auto dev=ggml_backend_dev_get(i);
        if(dev&&ggml_backend_dev_type(dev)==GGML_BACKEND_DEVICE_TYPE_GPU&&
            std::string_view(ggml_backend_dev_name(dev)).find("CUDA")==0&&
            std::string_view(ggml_backend_dev_description(dev)).find("RTX 5080")!=std::string_view::npos)
            return dev;
    }
    throw std::runtime_error("RTX 5080 GGML backend unavailable");
}
// Own a private graph and its actual backend allocation. A cache entry
// includes weight, activation and output; source tensor is never rebound.
// Direct graph compute is not a recursive scheduler invocation.
class projection {
    using context_ptr=std::unique_ptr<ggml_context,decltype(&ggml_free)>;
    using buffer_ptr=std::unique_ptr<std::remove_pointer_t<ggml_backend_buffer_t>,decltype(&ggml_backend_buffer_free)>;
    context_ptr ctx_{nullptr,ggml_free};
    buffer_ptr buffer_{nullptr,ggml_backend_buffer_free};
    ggml_backend_t backend_;
    ggml_tensor *w_=nullptr,*x_=nullptr,*y_=nullptr;
    ggml_cgraph* graph_=nullptr;
public:
    projection(ggml_backend_t b,ggml_type type,int64_t k,int64_t rows):backend_(b){
        ggml_init_params p{};
        p.mem_size=4*ggml_tensor_overhead()+ggml_graph_overhead_custom(16,false)+4096;
        p.no_alloc=true;ctx_.reset(ggml_init(p));
        require(bool(ctx_),"expert graph context");
        w_=ggml_new_tensor_2d(ctx_.get(),type,k,rows);
        x_=ggml_new_tensor_2d(ctx_.get(),GGML_TYPE_F32,k,1);
        y_=ggml_mul_mat(ctx_.get(),w_,x_);
        graph_=ggml_new_graph_custom(ctx_.get(),16,false);
        ggml_build_forward_expand(graph_,y_);
    }
    bool compatible(ggml_type t,int64_t k,int64_t rows)const{
        return w_->type==t&&w_->ne[0]==k&&w_->ne[1]==rows;
    }
    bool supported()const{return ggml_backend_supports_op(backend_,y_);}
    size_t required()const{
        return ggml_backend_alloc_ctx_tensors_from_buft_size(ctx_.get(),ggml_backend_get_default_buffer_type(backend_));
    }
    bool allocate(size_t budget){
        const size_t bytes=required();
        if(!bytes||bytes>budget)return false;
        buffer_.reset(ggml_backend_alloc_ctx_tensors(ctx_.get(),backend_));
        if(!buffer_)return false;
        if(charged()>budget||charged()<bytes){buffer_.reset();return false;}
        return true;
    }
    size_t charged()const{return buffer_?ggml_backend_buffer_get_size(buffer_.get()):0;}
    void upload(const void* p,size_t n){
        require(buffer_&&n==ggml_nbytes(w_),"expert upload extent");
        ggml_backend_tensor_set(w_,p,0,n);
        ggml_backend_synchronize(backend_);
    }
    void compute(const float* x,float* y){
        require(bool(buffer_),"expert graph allocation");
        ggml_backend_tensor_set(x_,x,0,ggml_nbytes(x_));
        require(ggml_backend_graph_compute(backend_,graph_)==GGML_STATUS_SUCCESS,"expert native matvec");
        ggml_backend_synchronize(backend_);
        ggml_backend_tensor_get(y_,y,0,ggml_nbytes(y_));
        for(int64_t i=0;i<y_->ne[0];++i)require(std::isfinite(y[i]),"nonfinite expert result");
    }
};
struct cached {
    std::unique_ptr<projection> graph;
    const void* source=nullptr;
    size_t bytes=0;
    u64 touched=0;
};
struct stats {
    u64 nodes=0,cpu=0,gpu=0,hits=0,fills=0,evictions=0;
    u64 cpu_weight_copy=0,gpu_weight_upload=0,activation_h2d=0,output_d2h=0;
    u64 audit_cpu_weight_bytes=0,stock_fallback=0;
    double cpu_ms=0,gpu_ms=0,fill_ms=0,max_audit_nrmse=0;
};
class dispatch {
    backend_owner cpu_{ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)};
    backend_owner gpu_{gpu5080()};
    std::array<std::unique_ptr<projection>,2> work_{};
    std::array<const void*,2> identities_{};
    std::map<std::pair<int,int>,cached> cache_;
    std::map<std::pair<int,int>,unsigned> seen_;
    std::array<bool,2> audited_{};
    u64 tick_=0;
    size_t budget_=0,used_=0,peak_=0,cpu_workspace_=0;
    static constexpr size_t cpu_limit=64u*1024u*1024u;
    static int role(const ggml_tensor* t)noexcept{
        if(!t||t->op!=GGML_OP_MUL_MAT_ID||!t->src[0]||!t->src[1]||!t->src[2]||t->ne[2]!=1)return -1;
        const std::string_view n=ggml_get_name(t->src[0]);
        if(n=="blk.0.ffn_gate_up_exps.weight")return 0;
        if(n=="blk.0.ffn_down_exps.weight")return 1;
        return -1;
    }
    bool eligible(ggml_backend_t b,const ggml_tensor* t)const noexcept{
        if(role(t)<0)return false;
        auto* dev=ggml_backend_get_device(b);
        auto* w=t->src[0];auto* x=t->src[1];auto* ids=t->src[2];
        if(!dev||ggml_backend_dev_type(dev)!=GGML_BACKEND_DEVICE_TYPE_CPU||
           !w->buffer||!w->data||w->view_src||!ggml_backend_buffer_is_host(w->buffer)||
           ggml_backend_buffer_get_type(w->buffer)!=ggml_backend_get_default_buffer_type(cpu_.value)||
           !ggml_is_contiguous(w)||w->ne[3]!=1||w->ne[0]<256||w->ne[0]>8192||
           w->ne[1]<1||w->ne[1]>8192||w->ne[2]<2||w->ne[2]>4096)return false;
        const auto block=ggml_blck_size(w->type);
        if(block<=0||w->ne[0]%block||w->nb[1]!=ggml_row_size(w->type,w->ne[0])||
           w->nb[2]!=size_t(w->ne[1])*w->nb[1]||w->nb[2]>cpu_limit/2||
           ggml_nbytes(w)!=size_t(w->ne[2])*w->nb[2])return false;
        return x->type==GGML_TYPE_F32&&t->type==GGML_TYPE_F32&&ids->type==GGML_TYPE_I32&&
            x->ne[0]==w->ne[0]&&x->ne[1]>=1&&x->ne[2]==1&&x->ne[3]==1&&x->nb[0]==sizeof(float)&&
            ids->ne[0]>=1&&ids->ne[0]<=64&&ids->ne[0]%x->ne[1]==0&&ids->ne[1]==1&&ids->ne[2]==1&&ids->ne[3]==1&&ids->nb[0]==4&&
            t->ne[0]==w->ne[1]&&t->ne[1]==ids->ne[0]&&t->ne[3]==1&&ggml_is_contiguous(t);
    }
    projection* cpu_graph(int r,const ggml_tensor* w){
        if(work_[r]){
            require(work_[r]->compatible(w->type,w->ne[0],w->ne[1]),"expert CPU shape changed");
            return work_[r].get();
        }
        auto p=std::make_unique<projection>(cpu_.value,w->type,w->ne[0],w->ne[1]);
        if(!p->supported()||!p->allocate(cpu_limit-cpu_workspace_))return nullptr;
        cpu_workspace_+=p->charged();
        work_[r]=std::move(p);return work_[r].get();
    }
    projection* gpu_graph(std::pair<int,int> key,const ggml_tensor* w,const void* weight,stats& m){
        const auto found=cache_.find(key);
        if(found!=cache_.end()){
            require(found->second.source==weight&&found->second.graph->compatible(w->type,w->ne[0],w->ne[1]),
                    "resident expert source changed");
            found->second.touched=++tick_;++m.hits;
            return found->second.graph.get();
        }
        auto& uses=seen_[key];if(uses<2)++uses;
        // One-hit experts stay on CPU. Only actual previous requests
        // qualify a later demand promotion. No speculative routing edits.
        if(uses<2||!budget_)return nullptr;
        auto p=std::make_unique<projection>(gpu_.value,w->type,w->ne[0],w->ne[1]);
        if(!p->supported())return nullptr;
        const size_t required=p->required();
        if(!required||required>budget_)return nullptr;
        // All previous calls returned only after backend retirement.
        while(required>budget_-used_){
            auto victim=std::min_element(cache_.begin(),cache_.end(),[](const auto& a,const auto& b){
                return a.second.touched<b.second.touched;
            });
            require(victim!=cache_.end(),"expert cache accounting");
            used_-=victim->second.bytes;cache_.erase(victim);++m.evictions;
        }
        if(!p->allocate(budget_-used_))return nullptr;
        const auto t=clock_type::now();p->upload(weight,w->nb[2]);
        m.fill_ms+=elapsed(t);m.gpu_weight_upload+=w->nb[2];++m.fills;
        const auto charge=p->charged();used_+=charge;peak_=std::max(peak_,used_);
        auto inserted=cache_.emplace(key,cached{std::move(p),weight,charge,++tick_});
        require(inserted.second&&used_<=budget_,"expert cache publication");
        return inserted.first->second.graph.get();
    }
    bool evaluate(ggml_backend_t b,ggml_tensor* t){
        const int r=role(t);if(r<0)return false;
        auto& m=metrics[r];
        if(!eligible(b,t)){++m.stock_fallback;return false;}
        const auto* w=t->src[0];const auto* x=t->src[1];const auto* ids=t->src[2];
        if(identities_[r])require(identities_[r]==w->data,"immutable expert tensor address changed");
        else identities_[r]=w->data;
        auto* cpu=cpu_graph(r,w);
        if(!cpu){++m.stock_fallback;return false;}
        const size_t count=size_t(ids->ne[0]),cols=size_t(w->ne[0]),rows=size_t(w->ne[1]),bytes=w->nb[2];
        std::vector<std::int32_t> selected(count);
        std::vector<float> input(cols),out(rows*count);
        ggml_backend_tensor_get(ids,selected.data(),0,count*sizeof(std::int32_t));
        std::set<int> unique;
        for(int id:selected)require(id>=0&&id<w->ne[2]&&unique.insert(id).second,"invalid live expert IDs");
        for(size_t j=0;j<count;++j){
            const size_t offset=(j%size_t(x->ne[1]))*x->nb[1];
            require(offset<=ggml_nbytes(x)&&cols*sizeof(float)<=ggml_nbytes(x)-offset,"expert activation bounds");
            ggml_backend_tensor_get(x,input.data(),offset,cols*sizeof(float));
            for(float v:input)require(std::isfinite(v),"nonfinite expert activation");
            const auto* weight=static_cast<const unsigned char*>(w->data)+size_t(selected[j])*bytes;
            auto* dst=out.data()+j*rows;
            auto* hot=gpu_graph({r,selected[j]},w,weight,m);
            if(hot){
                const auto start=clock_type::now();hot->compute(input.data(),dst);m.gpu_ms+=elapsed(start);
                ++m.gpu;m.activation_h2d+=cols*sizeof(float);m.output_d2h+=rows*sizeof(float);
                if(!audited_[r]){
                    std::vector<float> reference(rows);cpu->upload(weight,bytes);cpu->compute(input.data(),reference.data());
                    double error=0,norm=0;
                    for(size_t i=0;i<rows;++i){double d=double(dst[i])-reference[i];error+=d*d;norm+=double(reference[i])*reference[i];}
                    m.max_audit_nrmse=std::sqrt(error/std::max(norm,1e-30));
                    require(std::isfinite(m.max_audit_nrmse)&&m.max_audit_nrmse<.08,"native CPU/GPU expert audit");
                    m.audit_cpu_weight_bytes+=bytes;audited_[r]=true;
                }
            }else{
                const auto start=clock_type::now();cpu->upload(weight,bytes);cpu->compute(input.data(),dst);
                m.cpu_ms+=elapsed(start);m.cpu_weight_copy+=bytes;++m.cpu;
            }
        }
        // Publish only the complete MUL_MAT_ID result, in the original
        // router-slot order. Subsequent stock activation/router scaling,
        // shared experts and reduction are unchanged. Prefill stays stock.
        ggml_backend_tensor_set(t,out.data(),0,out.size()*sizeof(float));
        ++m.nodes;return true;
    }
public:
    std::array<stats,2> metrics{};
    std::exception_ptr failure;
    roots_live_graph_hook hook;
    explicit dispatch(size_t budget):hook{this,check,window,prepare,run,false}{
        ggml_backend_cpu_set_n_threads(cpu_.value,8);
        size_t free=0,total=0;
        ggml_backend_dev_memory(ggml_backend_get_device(gpu_.value),&free,&total);
        const size_t reserve=512u*1024u*1024u;
        budget_=std::min(budget,free>reserve?free-reserve:0);
        require(budget_>=8u*1024u*1024u,"insufficient GPU cache headroom");
        std::cout<<"moe_live_cache_budget_bytes="<<budget_<<" gpu_free_bytes="<<free<<" gpu_total_bytes="<<total<<'\n';
    }
    size_t peak()const{return peak_;}
    size_t cpu_workspace()const{return cpu_workspace_;}
    size_t budget()const{return budget_;}
    static bool check(void* u,ggml_backend_t,ggml_tensor* const*,int,ggml_tensor* const*,int)noexcept{
        return !static_cast<dispatch*>(u)->failure;
    }
    static int window(void*,ggml_backend_t,ggml_tensor* const* nodes,int n)noexcept{
        if(n<=0)return 0;
        if(role(nodes[0])>=0)return 1;
        for(int i=1;i<n;++i)if(role(nodes[i])>=0)return i;
        return n;
    }
    static bool prepare(void*,ggml_backend_t,ggml_tensor* const*,int)noexcept{return true;}
    static int run(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& self=*static_cast<dispatch*>(u);
        try{
            if(self.failure)return -1;
            if(n!=1||role(nodes[0])<0)return 0;
            return self.evaluate(b,nodes[0])?1:0;
        }catch(...){self.failure=std::current_exception();return -1;}
    }
    void decode(llama_context* c,std::vector<Token>& one){
        require(one.size()==1,"live expert single token only");
        struct scope {roots_live_graph_hook* previous;~scope(){roots_live_graph_set(previous);}} guard{roots_live_graph_set(&hook)};
        const int status=llama_decode(c,llama_batch_get_one(one.data(),1));
        llama_synchronize(c);
        if(failure)std::rethrow_exception(failure);
        require(status==0,"live expert decode status");
    }
};
struct result {std::vector<Step> steps;double decode_ms=0;};
static result trial(llama_model* model,const char* prompt,dispatch* live,const result* teacher){
    auto c=context(model,nullptr);
    auto* vocab=llama_model_get_vocab(model);
    auto input=tokens(vocab,prompt);
    require(!input.empty()&&input.size()<=128,"expert prompt extent");
    decode_checked(c.get(),input,nullptr);
    unsigned nv=llama_vocab_n_tokens(vocab);require(nv&&nv<1000000,"expert vocabulary");
    result out;
    for(unsigned i=0;i<12;++i){
        auto* logits=llama_get_logits_ith(c.get(),-1);require(logits!=nullptr,"expert logits");
        std::vector<float> values(logits,logits+nv);
        const auto next=teacher?teacher->steps.at(i).next:Token(top(values));
        out.steps.push_back({std::move(values),next});
        if(i<11){
            std::vector<Token> one{next};auto start=clock_type::now();
            if(live)live->decode(c.get(),one);else decode_checked(c.get(),one,nullptr);
            out.decode_ms+=elapsed(start);
        }
    }
    return out;
}
}
int main(int argc,char** argv)try{
    using namespace moe_live;
    require(argc==2,"usage: rct-moe-live-probe gemma.gguf");
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct backend_guard{~backend_guard(){llama_backend_free();}} guard;
    auto mp=llama_model_default_params();ggml_backend_dev_t devices[1]={nullptr};
    mp.devices=devices;mp.n_gpu_layers=0;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;mp.use_extra_bufts=false;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    require(bool(model),"CPU stock MoE model load");
    char arch[128]{},experts[64]{};
    require(llama_model_meta_val_str(model.get(),"general.architecture",arch,sizeof(arch))>0&&
        std::string_view(arch)=="gemma4"&&llama_model_meta_val_str(model.get(),"gemma4.expert_count",experts,sizeof(experts))>0&&
        std::string_view(experts)=="128","qualified Gemma 128-expert model required");
    dispatch live(64u*1024u*1024u);
    double stock_ms=0,live_ms=0,kl=0,nll=0;
    unsigned correct=0,count=0;
    for(const char* prompt:{"Explain why database indexes improve searches.","Write a short explanation of how tides change."}){
        auto a=trial(model.get(),prompt,nullptr,nullptr),b=trial(model.get(),prompt,&live,&a);
        stock_ms+=a.decode_ms;live_ms+=b.decode_ms;
        // First logits are from unchanged prefill; exclude from metrics.
        for(unsigned i=1;i<a.steps.size();++i){
            const auto& x=a.steps[i].logits;const auto& y=b.steps[i].logits;
            require(x.size()==y.size(),"expert logits geometry");
            const double zx=lse(x),zy=lse(y);const unsigned token=unsigned(a.steps[i].next);
            require(std::isfinite(zx)&&std::isfinite(zy)&&token<x.size(),"expert logits finite");
            correct+=top(x)==top(y);++count;nll+=(zy-y[token])-(zx-x[token]);
            for(size_t j=0;j<x.size();++j)kl+=std::exp(double(x[j])-zx)*(double(x[j])-zx-double(y[j])+zy);
        }
    }
    require(count==22,"live expert teacher token coverage");
    for(unsigned r=0;r<2;++r){
        const auto& s=live.metrics[r];
        require(s.nodes==count&&s.cpu+s.gpu==count*8&&s.cpu&&s.gpu&&s.hits&&s.fills&&
            s.gpu==s.fills+s.hits&&s.stock_fallback==0&&s.audit_cpu_weight_bytes,"live expert route coverage");
        std::cout<<std::setprecision(9)<<"moe_live_projection=yes role="<<(r?"down":"gate_up")
            <<" nodes="<<s.nodes<<" cpu_experts="<<s.cpu<<" gpu_experts="<<s.gpu
            <<" resident_hits="<<s.hits<<" promotions="<<s.fills<<" evictions="<<s.evictions
            <<" cpu_packed_copy_bytes="<<s.cpu_weight_copy<<" weight_h2d_bytes="<<s.gpu_weight_upload
            <<" activation_h2d_bytes="<<s.activation_h2d<<" output_d2h_bytes="<<s.output_d2h
            <<" cpu_ms="<<s.cpu_ms<<" gpu_ms="<<s.gpu_ms<<" gpu_fill_ms="<<s.fill_ms
            <<" audit_cpu_weight_bytes="<<s.audit_cpu_weight_bytes<<" audit_nrmse="<<s.max_audit_nrmse
            <<" stock_projection_skipped=yes\n";
    }
    const double agreement=double(correct)/count,mean_kl=kl/count,nll_delta=nll/count;
    require(live.peak()<=live.budget()&&std::isfinite(mean_kl)&&std::isfinite(nll_delta)&&
        agreement>=.90&&mean_kl<=.05&&std::fabs(nll_delta)<=.10,"live native expert decoder quality gate");
    std::cout<<std::setprecision(9)<<"moe_live_dispatch_validated=yes teacher_tokens="<<count
        <<" top1_agreement="<<agreement<<" mean_kl="<<mean_kl<<" teacher_nll_delta="<<nll_delta
        <<" stock_decode_tps="<<count*1000/stock_ms<<" live_decode_tps="<<count*1000/live_ms
        <<" peak_gpu_cache_bytes="<<live.peak()<<" gpu_cache_budget_bytes="<<live.budget()
        <<" cpu_workspace_bytes="<<live.cpu_workspace()
        <<" original_weights_retained=yes native_quantization=yes routed_layers=1 prefill_stock=yes"
        <<" dense_weight_materializations=0 rix_live=no validated=yes\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"rct-moe-live-probe: "<<e.what()<<'\n';return 1;}
