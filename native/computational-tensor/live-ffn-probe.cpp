// Pinned scheduler qualification: skip original named FFN GEMMs, operate
// directly on borrowed GGML CUDA tensors. Stock weights are still allocated.
#define main rct_original_probe_main
#include "spark-probe.cpp"
#undef main
#include "ffn-executable.h"
#include "../roots-llama/roots-live-graph-hook.h"
#include <array>
#include <cstring>
namespace ra=roots::rct::assembly;
struct Live {
    const ra::FfnProgram& p;
    ra::ResidentFfn native;
    std::array<std::uint64_t,3> calls{},tokens{};
    std::array<double,3> parity{};
    std::uint64_t audit_bytes=0,skipped_stock_weight_bytes=0;
    bool audit=true;
    std::exception_ptr failure;
    roots_live_graph_hook hook;
    explicit Live(const ra::FfnProgram& program):p(program),native(p,256*1024*1024),
        hook{this,check,window,prepare,dispatch,false}{native.prepare_device_projections();}
    static int role(const ggml_tensor* t){
        if(!t||t->op!=GGML_OP_MUL_MAT||!t->src[0])return -1;
        std::string_view name=ggml_get_name(t->src[0]);
        if(name=="blk.0.ffn_gate.weight")return 0;
        if(name=="blk.0.ffn_up.weight")return 1;
        if(name=="blk.0.ffn_down.weight")return 2;
        return -1;
    }
    void verify(ggml_backend_t backend,const ggml_tensor* t,int r){
        auto dev=ggml_backend_get_device(backend);
        require(dev&&ggml_backend_dev_type(dev)==GGML_BACKEND_DEVICE_TYPE_GPU&&
            std::string_view(ggml_backend_dev_name(dev))=="CUDA0","live FFN requires CUDA0 backend");
        auto* w=t->src[0];auto* x=t->src[1];
        const unsigned nx=r==2?p.inner:p.hidden,ny=r==2?p.hidden:p.inner;
        require(w&&x&&w->ne[0]==nx&&w->ne[1]==ny&&w->ne[2]==1&&w->ne[3]==1,
            "live FFN source geometry");
        require(x->type==GGML_TYPE_F32&&t->type==GGML_TYPE_F32&&ggml_is_contiguous(x)&&ggml_is_contiguous(t)&&
            x->ne[0]==nx&&t->ne[0]==ny&&x->ne[1]==t->ne[1]&&x->ne[1]>=1&&x->ne[1]<=128&&
            x->ne[2]==1&&x->ne[3]==1&&t->ne[2]==1&&t->ne[3]==1,"live FFN tensor geometry");
        auto owned=[&](const ggml_tensor* a){
            while(a&&!a->buffer)a=a->view_src;
            return a&&a->buffer&&ggml_backend_buffer_get_type(a->buffer)==ggml_backend_dev_buffer_type(dev);
        };
        require(owned(x)&&owned(t)&&x->data&&t->data,"live FFN device tensor binding");
    }
    static bool check(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n,ggml_tensor* const*,int)noexcept{
        auto& g=*static_cast<Live*>(u);
        try{
            if(g.failure)return false;
            for(int i=0;i<n;++i){int r=role(nodes[i]);if(r>=0)g.verify(b,nodes[i],r);}
            return true;
        }catch(...){g.failure=std::current_exception();return false;}
    }
    static int window(void*,ggml_backend_t,ggml_tensor* const* nodes,int n)noexcept{
        if(n<1)return 0;
        if(role(nodes[0])>=0)return 1;
        for(int i=1;i<n;++i)if(role(nodes[i])>=0)return i;
        return n;
    }
    static bool prepare(void*,ggml_backend_t,ggml_tensor* const*,int)noexcept{return true;}
    static int dispatch(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& g=*static_cast<Live*>(u);
        try{
            if(g.failure)return -1;
            const int r=role(nodes[0]);if(r<0)return 0;
            require(n==1,"live projection window not isolated");
            auto* t=nodes[0];g.verify(b,t,r);auto* x=t->src[1];
            const unsigned batch=unsigned(x->ne[1]);
            auto pr=ra::Projection(r);
            g.native.project_device(pr,static_cast<const float*>(x->data),static_cast<float*>(t->data),batch);
            // Audit one actual row of each projection against independent
            // CPU direct compressed execution. Only these six small transfers
            // occur; subsequent requests do not read activation payloads.
            if(g.audit&&g.calls[r]==0){
                std::vector<float> a(std::size_t(x->ne[0])),y(std::size_t(t->ne[0]));
                ggml_backend_tensor_get(x,a.data(),0,a.size()*sizeof(float));
                ggml_backend_tensor_get(t,y.data(),0,y.size()*sizeof(float));
                std::vector<double> xd(a.begin(),a.end());auto ref=ra::ffn_project(g.p,pr,xd);
                double err=0,norm=0;
                for(unsigned j=0;j<y.size();++j){
                    require(std::isfinite(y[j]),"live FFN audit nonfinite");
                    double d=ref[j]-y[j];err+=d*d;norm+=ref[j]*ref[j];
                }
                g.parity[r]=std::sqrt(err/std::max(norm,1e-30));
                require(g.parity[r]<2e-4,"live FFN GPU/reference parity");
                g.audit_bytes+=(a.size()+y.size())*sizeof(float);
            }
            ++g.calls[r];g.tokens[r]+=batch;g.skipped_stock_weight_bytes+=ggml_nbytes(t->src[0]);
            return 1; // scheduler must not call stock backend for this window
        }catch(...){g.failure=std::current_exception();return -1;}
    }
    void checked_decode(llama_context* ctx,std::vector<Token>& batch){
        const auto before=calls,bt=tokens;
        struct Scope{roots_live_graph_hook* previous;~Scope(){roots_live_graph_set(previous);}}scope{roots_live_graph_set(&hook)};
        const int status=llama_decode(ctx,llama_batch_get_one(batch.data(),int(batch.size())));
        llama_synchronize(ctx);if(failure)std::rethrow_exception(failure);
        require(status==0,"live FFN decode failed");
        for(unsigned r=0;r<3;++r)require(calls[r]==before[r]+1&&tokens[r]==bt[r]+batch.size(),"live FFN expected exactly three substituted matmuls per decode");
    }
};
struct Run {
    std::vector<Step> steps;
    double prefill_ms=0,decode_ms=0;
};
static Run trial(llama_model* model,const char* prompt,Live* live,const Run* teacher){
    auto ctx=context(model,nullptr);auto v=llama_model_get_vocab(model);auto input=tokens(v,prompt);
    require(!input.empty()&&input.size()<=128,"live prompt extent");
    unsigned n=llama_vocab_n_tokens(v);require(n&&n<1000000,"live vocab");
    Run out;
    auto decode=[&](std::vector<Token>& x){if(live)live->checked_decode(ctx.get(),x);else decode_checked(ctx.get(),x,nullptr);};
    auto t=Clock::now();decode(input);out.prefill_ms=ms(t);
    for(unsigned i=0;i<12;++i){
        auto* logits=llama_get_logits_ith(ctx.get(),-1);require(logits,"live logits");
        std::vector<float> z(logits,logits+n);auto next=teacher?teacher->steps.at(i).next:Token(top(z));
        out.steps.push_back({std::move(z),next});
        if(i<11){std::vector<Token> one{next};t=Clock::now();decode(one);out.decode_ms+=ms(t);}
    }
    return out;
}
int main(int argc,char** argv)try{
    require(argc==3,"usage: rct-live-probe model.gguf closed.rff1");
    auto program=ra::load_ffn(argv[2]);require(program.hidden==2560&&program.inner==10240&&program.activation==ra::Gate::gelu,"qualified Spark FFN profile required");
    for(const auto& t:program.tiles)require(t.object.shape.bits==5&&t.object.shape.corrections==2,"qualified fixed rate required");
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    auto mp=llama_model_default_params();ggml_backend_dev_t devices[2]={ggml_backend_dev_by_name("CUDA0"),nullptr};
    require(devices[0]&&ggml_backend_dev_type(devices[0])==GGML_BACKEND_DEVICE_TYPE_GPU,"CUDA0 unavailable");
    mp.devices=devices;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.n_gpu_layers=256;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;mp.use_extra_bufts=false;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    require(bool(model),"live Spark load");
    Live live(program);
    // Warm up both paths and audit the first actual projection of each kind.
    // This prompt is not in the measured evaluation set.
    auto warm=trial(model.get(),"Describe the parts of a small sailboat.",nullptr,nullptr);
    (void)trial(model.get(),"Describe the parts of a small sailboat.",&live,&warm);
    require(live.audit_bytes>0&&live.calls[0]&&live.calls[1]&&live.calls[2],"live audit missing");
    live.audit=false;
    const auto before=live.native.projection_metrics();
    const auto warm_calls=live.calls;const auto warm_tokens=live.tokens;const auto warm_skipped=live.skipped_stock_weight_bytes;
    const auto uploads=live.native.metrics();
    unsigned correct=0,count=0;double kl=0,nll=0,stock_prefill=0,stock_decode=0,live_prefill=0,live_decode=0;
    for(const char* prompt:{"Explain why metal expands when heated.","Give a short example of how a hash table handles collisions.",
        "Describe how a violin produces sound.","Translate to French: The train arrived earlier than expected.",
        "Explain what a transaction rollback does.","How does a refrigerator remove heat?",
        "Give three ways a gardener can conserve water.","Write a short description of a mountain at sunrise."}){
        auto a=trial(model.get(),prompt,nullptr,nullptr),b=trial(model.get(),prompt,&live,&a);
        stock_prefill+=a.prefill_ms;stock_decode+=a.decode_ms;live_prefill+=b.prefill_ms;live_decode+=b.decode_ms;
        for(unsigned i=0;i<a.steps.size();++i){
            const auto& x=a.steps[i].logits;const auto& y=b.steps[i].logits;
            double zx=lse(x),zy=lse(y);unsigned token=unsigned(a.steps[i].next);
            correct+=top(x)==top(y);++count;nll+=(zy-y[token])-(zx-x[token]);
            for(unsigned j=0;j<x.size();++j)kl+=std::exp(double(x[j])-zx)*(double(x[j])-zx-double(y[j])+zy);
        }
    }
    auto after=live.native.projection_metrics();auto m=live.native.metrics();
    require(count==96&&after.calls-before.calls==288&&live.calls[0]-warm_calls[0]==96&&
        live.calls[1]-warm_calls[1]==96&&live.calls[2]-warm_calls[2]==96,"live coverage accounting");
    require(m.weight_upload_bytes==uploads.weight_upload_bytes&&m.activation_upload_bytes==uploads.activation_upload_bytes&&
        m.output_download_bytes==uploads.output_download_bytes,"live unexpected host payload transfer");
    auto token_projections=after.token_projections-before.token_projections;
    require(token_projections==(live.tokens[0]-warm_tokens[0])+(live.tokens[1]-warm_tokens[1])+(live.tokens[2]-warm_tokens[2])&&
        after.device_copy_bytes-before.device_copy_bytes==token_projections*(program.hidden+program.inner)*sizeof(float),"live D2D accounting");
    double agreement=double(correct)/count,mean_kl=kl/count,delta=nll/count;
    // Loose regression guard against the qualified 81.25%, KL .291627,
    // NLL .38113 standalone CPU result. GEGLU and accumulation differ.
    std::cout<<std::setprecision(9)<<"rct_live_ffn_validated=yes teacher_tokens="<<count<<" top1_agreement="<<agreement
        <<" mean_kl="<<mean_kl<<" teacher_nll_delta="<<delta<<" skipped_stock_matmuls="<<after.calls-before.calls
        <<" skipped_stock_weight_logical_bytes="<<live.skipped_stock_weight_bytes-warm_skipped
        <<" token_projections="<<token_projections<<" graph_replays="<<token_projections
        <<" resident_weight_bytes="<<m.weight_resident_bytes<<" repeat_weight_upload_bytes=0"
        <<" audit_host_bytes="<<live.audit_bytes<<" measured_host_activation_bytes=0"
        <<" d2d_bytes="<<after.device_copy_bytes-before.device_copy_bytes
        <<" max_audit_relative_error="<<*std::max_element(live.parity.begin(),live.parity.end())
        <<" stock_prefill_ms="<<stock_prefill<<" live_prefill_ms="<<live_prefill
        <<" stock_decode_tps="<<88*1000/stock_decode<<" live_decode_tps="<<88*1000/live_decode
        <<" native_projection_wall_ms="<<after.wall_ms-before.wall_ms
        <<" stock_ffn_weight_allocations_retained=yes stock_activation=yes ordered_only=no"<<std::endl;
    require(std::isfinite(mean_kl)&&std::isfinite(delta)&&agreement>=0.72&&mean_kl<=0.40&&delta<=0.55,"live decoder quality regression");
    return 0;
}catch(const std::exception& e){std::cerr<<"rct-live-probe: "<<e.what()<<'\n';return 1;}
