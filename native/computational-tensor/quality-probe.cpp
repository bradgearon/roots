// Bounded quality recovery: reuse the existing 1.38 bpw matrices,
// combine a measured subset with a conventional packed Q4_K_M base.
#include "rct-whole-shared.h"
#include "gguf.h"

namespace quality {
struct Score {
    unsigned count=0,correct=0;
    double kl=0,nll=0,prefill=0,decode=0;
    double agreement()const{return count?double(correct)/count:0;}
    double mean_kl()const{return count?kl/count:0;}
    double delta()const{return count?nll/count:0;}
    bool passes()const{return count&&agreement()>=.72&&mean_kl()<=.40&&delta()<=.55;}
    void add(const Trial& a,const Trial& b){
        require(a.steps.size()==b.steps.size(),"quality trial length");
        prefill+=b.prefill;decode+=b.decode;
        for(unsigned j=0;j<a.steps.size();++j){
            auto& x=a.steps[j].logits;auto& y=b.steps[j].logits;
            require(x.size()==y.size(),"quality vocabulary mismatch");
            auto token=unsigned(a.steps[j].next);require(token<x.size(),"quality teacher token");
            double zx=lse(x),zy=lse(y);++count;correct+=top(x)==top(y);
            nll+=(zy-y[token])-(zx-x[token]);
            for(unsigned k=0;k<x.size();++k)kl+=std::exp(double(x[k])-zx)*(double(x[k])-zx-double(y[k])+zy);
        }
        require(std::isfinite(kl)&&std::isfinite(nll),"quality scores finite");
    }
};
static std::vector<Spec> adapt(const std::vector<Spec>& list,const char* path){
    gguf_init_params params{};params.no_alloc=true;params.ctx=nullptr;
    std::unique_ptr<gguf_context,decltype(&gguf_free)> g(gguf_init_from_file(path,params),gguf_free);
    require(bool(g),"quality base GGUF metadata");
    std::vector<Spec> out;
    for(auto s:list){
        auto i=gguf_find_tensor(g.get(),s.name.c_str());
        require(i>=0,"quality base missing named tensor");
        auto ne=gguf_get_tensor_ne(g.get(),i);
        require(ne&&ne[0]==s.cols&&ne[1]==s.rows&&ne[2]==1&&ne[3]==1,"quality base matrix geometry");
        s.type=unsigned(gguf_get_tensor_type(g.get(),i));s.bytes=gguf_get_tensor_size(g.get(),i);
        s.offset=gguf_get_data_offset(g.get())+gguf_get_tensor_offset(g.get(),i);
        require(s.bytes==std::uint64_t(s.rows)*ggml_row_size(ggml_type(s.type),s.cols)&&
            s.offset<=fs::file_size(path)&&s.bytes<=fs::file_size(path)-s.offset,"quality base extent");
        out.push_back(std::move(s));
    }
    return out;
}
static std::vector<Spec> ranked(const std::vector<Spec>& all,const fs::path& ranking){
    std::ifstream f(ranking);std::string name;double proxy=0;
    std::set<std::string> names;std::vector<Spec> out;double prev=-1;
    while(f>>name>>proxy){
        require(std::isfinite(proxy)&&proxy>=prev&&names.insert(name).second,"quality rank order");prev=proxy;
        auto i=std::find_if(all.begin(),all.end(),[&](const Spec& s){return s.name==name;});
        if(i==all.end())continue;
        require(i->ops==1&&name.find("blk.")==0&&name.find(".ffn_")!=std::string::npos,"quality rank family");
        out.push_back(*i);
        if(out.size()==32)break;
    }
    require(!out.empty(),"quality ranking empty");return out;
}
static std::vector<Spec> prefix(const std::vector<Spec>& all,unsigned n){
    require(n<=all.size(),"quality prefix extent");return {all.begin(),all.begin()+n};
}
// Screening keeps the Q4 stock weights resident, avoiding a reload for each
// candidate. Native kernels replace only the chosen nodes. The final test
// separately verifies actual omission on a newly loaded model.
struct Screen {
    Whole resident;
    unsigned active=0;
    std::exception_ptr failure;
    roots_live_graph_hook hook;
    explicit Screen(const std::vector<Spec>& list,const fs::path& dir):resident(list,dir),
        hook{this,check,window,prepare,dispatch,true}{}
    std::size_t match(const ggml_tensor* t)const{
        auto i=resident.match(t);return i<active?i:SIZE_MAX;
    }
    void verify(ggml_backend_t b,ggml_tensor* t,std::size_t i){
        auto& e=resident.entries.at(i);
        require(valid_op(e.s,t)==1&&!roots_rct_omitted(t->src[0]),"quality screen weight shape");
        auto dev=ggml_backend_get_device(b);
        require(dev&&std::string_view(ggml_backend_dev_name(dev))=="CUDA0","quality screen CUDA0");
        auto owned=[&](const ggml_tensor* x){
            while(x&&!x->buffer)x=x->view_src;
            return x&&x->buffer&&ggml_backend_buffer_get_type(x->buffer)==ggml_backend_dev_buffer_type(dev);
        };
        require(owned(t->src[1])&&owned(t)&&t->src[1]->data&&t->data,"quality screen device tensors");
    }
    static bool check(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n,ggml_tensor* const*,int)noexcept{
        auto& g=*static_cast<Screen*>(u);
        try{
            for(int j=0;j<n;++j){auto i=g.match(nodes[j]);if(i!=SIZE_MAX)g.verify(b,nodes[j],i);}return true;
        }catch(...){g.failure=std::current_exception();return false;}
    }
    static int window(void* u,ggml_backend_t,ggml_tensor* const* nodes,int n)noexcept{
        auto& g=*static_cast<Screen*>(u);if(n<=0)return 0;
        if(g.match(nodes[0])!=SIZE_MAX)return 1;
        for(int j=1;j<n;++j)if(g.match(nodes[j])!=SIZE_MAX)return j;
        return n;
    }
    static bool prepare(void*,ggml_backend_t,ggml_tensor* const*,int)noexcept{return true;}
    static int dispatch(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& g=*static_cast<Screen*>(u);
        try{
            auto i=g.match(nodes[0]);if(i==SIZE_MAX)return 0;
            require(n==1,"quality screen window");
            auto* t=nodes[0];g.verify(b,t,i);auto* x=t->src[1];
            auto stream=roots_cuda_backend_compute_stream(b);require(stream,"quality screen stream");
            auto& e=g.resident.entries[i];
            e.gpu->matmul(static_cast<const float*>(x->data),static_cast<float*>(t->data),unsigned(x->ne[1]),stream);
            ++e.seen;return 1;
        }catch(...){g.failure=std::current_exception();return -1;}
    }
    Trial run(llama_model* model,const char* prompt,const Trial& teacher){
        auto ctx=context(model,nullptr);auto* v=llama_model_get_vocab(model);auto x=tokens(v,prompt);
        require(x.size()<=128,"quality screen prompt");unsigned nv=llama_vocab_n_tokens(v);require(nv&&nv<1000000,"quality screen vocab");
        auto decode=[&](std::vector<Token>& a){
            auto previous=roots_live_graph_set(&hook);
            struct Restore{roots_live_graph_hook* p;~Restore(){roots_live_graph_set(p);}}restore{previous};
            auto st=llama_decode(ctx.get(),llama_batch_get_one(a.data(),int(a.size())));
            llama_synchronize(ctx.get());if(failure)std::rethrow_exception(failure);require(st==0,"quality screen decode");
        };
        Trial out;auto start=Clock::now();decode(x);out.prefill=ms(start);
        for(unsigned j=0;j<teacher.steps.size();++j){
            auto* ptr=llama_get_logits_ith(ctx.get(),-1);require(ptr,"quality screen logits");
            auto t=teacher.steps[j].next;out.steps.push_back({std::vector<float>(ptr,ptr+nv),t});
            if(j+1<teacher.steps.size()){x={t};start=Clock::now();decode(x);out.decode+=ms(start);}
        }
        return out;
    }
};
static std::uint64_t savings(const std::vector<Spec>& list,const fs::path& dir){
    std::uint64_t bytes=0;for(auto& s:list){
        auto n=fs::file_size(image_path(dir,s.id));require(n<s.bytes,"quality candidate must save bytes");bytes+=s.bytes-n;
    }return bytes;
}
static void report(const char* event,unsigned n,const Score& s,std::uint64_t bytes,bool accepted){
    std::cout<<std::setprecision(9)<<event<<" matrices="<<n<<" teacher_tokens="<<s.count
        <<" top1_agreement="<<s.agreement()<<" mean_kl="<<s.mean_kl()<<" teacher_nll_delta="<<s.delta()
        <<" logical_weight_bytes="<<bytes<<" quality_gate="<<(s.passes()?"pass":"fail")
        <<" accepted="<<(accepted?"yes":"no")
        <<" decode_tps="<<(s.decode>0?1000*(s.count-s.count/12)/s.decode:0)<<std::endl;
}
static bool acceptable(const Score& candidate,const Score& baseline){
    return candidate.passes()&&candidate.agreement()+.10>=baseline.agreement()&&
        candidate.mean_kl()<=baseline.mean_kl()+.12&&candidate.delta()<=baseline.delta()+.15;
}
static void test(const char* original,const char* q4,const std::vector<Spec>& list,
                 const fs::path& dir,const fs::path& ranking,const fs::path& output){
    const char* selection[]={"Describe how a bicycle gear changes the effort needed to pedal.",
        "Write a short explanation of an SQL left join.",
        "Translate to German: The garden was quiet after the rain."};
    const char* heldout[]={"Explain why metal expands when heated.","Give a short example of how a hash table handles collisions.",
        "Describe how a violin produces sound.","Translate to French: The train arrived earlier than expected.",
        "Explain what a transaction rollback does.","How does a refrigerator remove heat?",
        "Give three ways a gardener can conserve water.","Write a short description of a mountain at sunrise."};
    const char* warm="Describe the parts of a small sailboat.";
    std::vector<Trial> dev,validation;double original_decode=0;
    {
        auto stock=open_model(original);(void)trial(stock.get(),warm,nullptr,nullptr);
        for(auto p:selection)dev.push_back(trial(stock.get(),p,nullptr,nullptr));
        for(auto p:heldout){auto x=trial(stock.get(),p,nullptr,nullptr);original_decode+=x.decode;validation.push_back(std::move(x));}
    }
    auto candidates=ranked(adapt(list,q4),ranking);
    std::uint64_t q4_bytes=0;
    unsigned chosen=0,tests=0;
    Score baseline;
    {
        auto model=open_model(q4);q4_bytes=llama_model_size(model.get());
        (void)trial(model.get(),warm,nullptr,nullptr);
        for(unsigned i=0;i<3;++i)baseline.add(dev[i],trial(model.get(),selection[i],nullptr,&dev[i]));
        report("rct_quality_q4_screen=yes",0,baseline,q4_bytes,baseline.passes());
        if(baseline.passes()){
            Screen screen(candidates,dir);
            std::set<unsigned> tested;
            auto attempt=[&](unsigned n){
                require(n>0&&n<=candidates.size()&&tests<6&&tested.insert(n).second,"quality screen bound");
                ++tests;screen.active=n;for(auto& e:screen.resident.entries)e.seen=0;
                Score score;for(unsigned i=0;i<3;++i)score.add(dev[i],screen.run(model.get(),selection[i],dev[i]));
                for(unsigned j=0;j<n;++j)require(screen.resident.entries[j].seen==36,"quality screen native coverage");
                bool ok=acceptable(score,baseline);
                report("rct_quality_hybrid_screen=yes",n,score,q4_bytes-savings(prefix(candidates,n),dir),ok);
                if(ok)chosen=std::max(chosen,n);return ok;
            };
            // Exponential search then a bounded refinement; no full rate sweep.
            unsigned lo=0,hi=unsigned(candidates.size())+1;
            unsigned n=std::min<unsigned>(4,unsigned(candidates.size()));
            for(;;){
                bool ok=attempt(n);
                if(ok){lo=n;if(n==candidates.size()||tests>=6)break;n=std::min<unsigned>(n*2,unsigned(candidates.size()));}
                else{hi=n;break;}
            }
            while(tests<6&&hi>lo+1&&hi<=candidates.size()){
                n=lo+(hi-lo)/2;if(attempt(n))lo=n;else hi=n;
            }
        }
    }
    // Final end-to-end qualification with physical omission, one selected
    // profile. If it fails, evaluate the Q4-only fallback once.
    auto final_test=[&](unsigned n){
        auto chosen_specs=prefix(candidates,n);roots_rct_omit_state state;
        std::uint64_t omitted=0,archive=0,covered=0;
        for(auto& s:chosen_specs){
            state.weights.emplace(s.name,roots_rct_weight_spec{s.rows,s.cols,s.bytes,int(s.type),s.ops});
            omitted+=s.bytes;archive+=fs::file_size(image_path(dir,s.id));covered+=std::uint64_t(s.rows)*s.cols;
        }
        auto free_before=free_gpu();
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(nullptr,llama_model_free);
        {auto prev=roots_rct_omit_set(n?&state:nullptr);
            struct Restore{roots_rct_omit_state* p;~Restore(){roots_rct_omit_set(p);}}restore{prev};
            model=open_model(q4);}
        require(state.allocations==n&&state.skipped==n&&state.omitted_bytes==omitted&&state.skipped_bytes==omitted,"quality omission coverage");
        std::unique_ptr<Whole> native;
        if(n)native=std::make_unique<Whole>(chosen_specs,dir);
        auto free_after=free_gpu();
        (void)trial(model.get(),warm,native.get(),nullptr);
        if(native){
            for(auto& e:native->entries)require(e.seen==e.s.ops,"quality final audit coverage");
            native->audit=false;
        }
        Score final;
        for(unsigned i=0;i<8;++i)final.add(validation[i],trial(model.get(),heldout[i],native.get(),&validation[i]));
        report("rct_quality_final=yes",n,final,q4_bytes-omitted+archive,final.passes());
        std::cout<<"rct_quality_memory=yes matrices="<<n<<" original_q4_weight_bytes="<<q4_bytes
            <<" low_rate_parameters="<<covered<<" omitted_q4_bytes="<<omitted<<" archive_bytes="<<archive
            <<" combined_logical_weight_bytes="<<q4_bytes-omitted+archive
            <<" model_vram_delta="<<std::int64_t(free_before)-std::int64_t(free_after)
            <<" original_q8_decode_tps="<<88000/original_decode
            <<" audit_max_relative_error="<<(native?native->max_rel:0)<<" source_gguf_retained=yes"<<std::endl;
        if(final.passes()){
            auto smoke=trial(model.get(),"Explain what a tree needs to grow.",native.get(),nullptr);
            require(smoke.steps.size()==12,"quality free-running smoke");
            std::ofstream f(output,std::ios::trunc);f<<"RQH1 "<<n<<'\n';
            for(auto& s:chosen_specs)f<<s.id<<' '<<s.name<<' '<<s.bytes<<'\n';
            f.close();require(bool(f),"quality selection write");
            std::cout<<"rct_quality_profile_selected=yes matrices="<<n<<" heldout_tokens="<<final.count
                <<" logical_weight_bytes="<<q4_bytes-omitted+archive<<" free_running_tokens=12\n";
        }
        return final.passes();
    };
    bool pass=final_test(chosen);
    if(!pass&&chosen){std::cout<<"rct_quality_fallback=yes reason=heldout_gate_failed\n";pass=final_test(0);}
    std::cout<<"rct_quality_completed=yes screening_trials="<<tests<<" quality_qualified="<<(pass?"yes":"no")
        <<" original_low_rate_archive_unchanged=yes\n";
}
}
 #include "dense-residual.h"
#include "runtime-speed.h"
int main(int argc,char** argv)try{
    require(argc==4||argc==5||argc==7||argc==8,"usage: rct-quality-probe quantize source.gguf q4.gguf | test original q4 selected.txt cache rank.txt output.txt");
    std::string mode=argv[1];
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    if(mode=="runtime-test"){
        require(argc==7,"runtime test args");
        llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
        runtime_speed::test(argv[2],argv[3],specs(argv[4]),argv[5],argv[6]);return 0;
    }
    if(mode=="dense-capture"){
        require(argc==5,"dense capture args");capture(argv[2],argv[3],argv[4]);return 0;
    }
    if(mode=="dense-encode"){
        require(argc==8,"dense encode args");
        auto list=specs(argv[3]);unsigned id=unsigned(std::stoul(argv[4]));
        auto it=std::find_if(list.begin(),list.end(),[&](const Spec& s){return s.id==id;});
        require(it!=list.end(),"dense matrix ID");
        dense::encode(argv[2],*it,argv[5],argv[6],argv[7]);return 0;
    }
    if(mode=="dense-test"){
        require(argc==7,"dense test args");
        llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
        dense::test(argv[2],argv[3],specs(argv[4]),argv[5],argv[6]);return 0;
    }
    if(mode=="quantize"){
        require(argc==4,"quality quantize args");
        auto p=llama_model_quantize_default_params();p.nthread=20;p.ftype=LLAMA_FTYPE_MOSTLY_Q4_K_M;
        p.allow_requantize=true;p.quantize_output_tensor=true;p.token_embedding_type=GGML_TYPE_Q6_K;p.output_tensor_type=GGML_TYPE_Q6_K;
        require(llama_model_quantize(argv[2],argv[3],&p)==0,"quality Q4_K_M quantization failed");
        std::cout<<"rct_quality_q4_created=yes file_bytes="<<fs::file_size(argv[3])<<" embedding_type=Q6_K output_type=Q6_K\n";return 0;
    }
    require(mode=="test"&&argc==8,"quality test args");
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
    quality::test(argv[2],argv[3],specs(argv[4]),argv[5],argv[6],argv[7]);return 0;
}catch(const std::exception& e){std::cerr<<"rct-quality-probe: "<<e.what()<<'\n';return 1;}
