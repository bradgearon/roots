// Pinned llama.cpp diagnostic integration. No private ABI or model rewrite.
#define RCT_REFINE_NO_MAIN
#include "refine-bench.cpp"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <exception>
#include <cstdio>
#include <memory>
#include <string>
using Token=llama_token;
static constexpr const char* tensor_name="blk.0.ffn_down.weight";
struct Probe {
    unsigned rows=0,cols=0;
    std::vector<float> source;
    const Packed* packed=nullptr;
    std::vector<std::vector<float>> samples;
    std::size_t callbacks=0,changed=0;
    std::exception_ptr failure;
    bool match(const ggml_tensor* t) const{
        return t && t->op==GGML_OP_MUL_MAT && t->src[0] && t->src[1] &&
            std::string_view(ggml_get_name(t->src[0]))==tensor_name;
    }
    void evaluate(ggml_tensor* t){
        auto* x=t->src[1];
        require(x->type==GGML_TYPE_F32 && t->type==GGML_TYPE_F32 &&
                ggml_is_contiguous(x) && ggml_is_contiguous(t),"probe requires contiguous F32 activations/output");
        require(x->ne[0]>=cols && t->ne[0]>=rows && x->ne[1]==t->ne[1] &&
                x->ne[2]==1 && x->ne[3]==1 && t->ne[2]==1 && t->ne[3]==1 &&
                x->ne[0]<=65536 && t->ne[0]<=65536 && x->ne[1]>=1 && x->ne[1]<=128,"unsupported probe shape");
        ++callbacks;
        const unsigned tokens=unsigned(x->ne[1]);
        const std::size_t stride=std::size_t(x->ne[0]),out_stride=std::size_t(t->ne[0]);
        std::vector<float> a(stride*tokens);
        ggml_backend_tensor_get(x,a.data(),0,a.size()*sizeof(float));
        if(!packed){
            for(unsigned n=0;n<tokens && samples.size()<2048;++n)
                samples.emplace_back(a.begin()+n*stride,a.begin()+n*stride+cols);
            return;
        }
        std::vector<float> y(out_stride*tokens);
        ggml_backend_tensor_get(t,y.data(),0,y.size()*sizeof(float));
        for(unsigned n=0;n<tokens;++n){
            const auto* input=a.data()+n*stride;
            auto compressed=execute_float(*packed,input);
            for(unsigned r=0;r<rows;++r){
                double original=0;
                for(unsigned k=0;k<cols;++k)original+=double(source[std::size_t(r)*cols+k])*input[k];
                float before=y[n*out_stride+r];
                float after=float(double(before)+compressed[r]-original);
                require(std::isfinite(after),"nonfinite injected result");
                changed+=before!=after;y[n*out_stride+r]=after;
            }
        }
        ggml_backend_tensor_set(t,y.data(),0,y.size()*sizeof(float));
    }
    static bool callback(ggml_tensor* t,bool ask,void* user) noexcept {
        auto& p=*static_cast<Probe*>(user);
        if(ask)return !p.failure && p.match(t);
        try{if(!p.failure && p.match(t))p.evaluate(t);}catch(...){p.failure=std::current_exception();}
        return !p.failure;
    }
    void check() const{if(failure)std::rethrow_exception(failure);}
};
static std::vector<Token> tokens(const llama_vocab* v,const std::string& prompt){
    std::vector<Token> out(prompt.size()+64);
    int n=llama_tokenize(v,prompt.data(),int(prompt.size()),out.data(),int(out.size()),true,false);
    require(n>0,"prompt tokenization failed");out.resize(n);return out;
}
static void decode_checked(llama_context* c,std::vector<Token>& x,Probe* p){
    require(llama_decode(c,llama_batch_get_one(x.data(),int(x.size())))==0,"Spark decode failed");
    llama_synchronize(c);if(p)p->check();
}
static std::unique_ptr<llama_context,decltype(&llama_free)> context(llama_model* model,Probe* p){
    auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=128;cp.n_ubatch=128;cp.n_threads=20;cp.n_threads_batch=24;
    if(p){cp.cb_eval=Probe::callback;cp.cb_eval_user_data=p;}
    std::unique_ptr<llama_context,decltype(&llama_free)> c(llama_init_from_model(model,cp),llama_free);
    require(bool(c),"Spark context failed");return c;
}
static unsigned top(const std::vector<float>& v){return unsigned(std::max_element(v.begin(),v.end())-v.begin());}
static double lse(const std::vector<float>& v){
    float mx=*std::max_element(v.begin(),v.end());double z=0;
    for(float x:v){require(std::isfinite(x),"nonfinite logit");z+=std::exp(double(x)-mx);}
    return double(mx)+std::log(z);
}
struct Step{std::vector<float> logits;Token next;};
static std::vector<Step> run(llama_model* model,const std::string& prompt,Probe* probe,const std::vector<Step>* teacher){
    auto c=context(model,probe);auto v=llama_model_get_vocab(model);auto input=tokens(v,prompt);
    require(input.size()<=128,"prompt too long");
    decode_checked(c.get(),input,probe);
    const unsigned n=llama_vocab_n_tokens(v);require(n>0 && n<1000000,"bad vocabulary");
    std::vector<Step> out;
    for(unsigned i=0;i<12;++i){
        auto* ptr=llama_get_logits_ith(c.get(),-1);require(ptr!=nullptr,"no logits");
        std::vector<float> logits(ptr,ptr+n);Token next=teacher?teacher->at(i).next:Token(top(logits));
        out.push_back({std::move(logits),next});
        if(i<11){std::vector<Token> one{next};decode_checked(c.get(),one,probe);}
    }
    return out;
}
int main(int argc,char** argv) try{
    require(argc==5 || argc==6,"usage: rct-spark-probe capture model fixture activations | compare model fixture packed label");
    const bool capture=std::string_view(argv[1])=="capture";
    require((capture && argc==5)||(!capture && argc==6 && std::string_view(argv[1])=="compare"),"bad mode");
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    auto mp=llama_model_default_params();
    ggml_backend_dev_t devices[2]={ggml_backend_dev_by_name("CUDA0"),nullptr};
    require(devices[0] && ggml_backend_dev_type(devices[0])==GGML_BACKEND_DEVICE_TYPE_GPU,"CUDA0 unavailable");
    mp.devices=devices;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.n_gpu_layers=256;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;mp.use_extra_bufts=false;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[2],mp),llama_model_free);
    require(bool(model),"Spark load failed");
    Probe p;std::ifstream f(argv[3],std::ios::binary);
    f.read(reinterpret_cast<char*>(&p.rows),4);f.read(reinterpret_cast<char*>(&p.cols),4);
    require(bool(f)&&p.rows && p.rows<=2048 && p.cols>=256 && p.cols<=4096 && p.cols%256==0,"invalid fixture dimensions");
    if(capture){
        for(const char* prompt:{
            "Explain how a database index improves a lookup query. Give a short example.",
            "Translate this sentence to Japanese: The morning light falls over the quiet river.",
            "Write a C++ function that computes the sum of an integer vector.",
            "Explain the difference between weather and climate in simple language."})
            (void)run(model.get(),prompt,&p,nullptr);
        require(p.callbacks && p.samples.size()>=8,"no real Spark FFN activations captured");
        std::ofstream o(argv[4],std::ios::binary|std::ios::trunc);
        const std::uint32_t h[]={0x31484352,unsigned(p.samples.size()),p.cols};
        o.write(reinterpret_cast<const char*>(h),sizeof(h));for(auto& x:p.samples)write(o,x);
        o.close();require(bool(o),"activation write failed");
        std::cout<<"spark_activation_capture=yes tensor="<<tensor_name<<" samples="<<p.samples.size()<<" cols="<<p.cols<<" callbacks="<<p.callbacks<<"\n";
    }else{
        read(f,p.source,std::size_t(p.rows)*p.cols);require(f.peek()==std::char_traits<char>::eof(),"invalid fixture size");
        auto packed=load(argv[4]);require(packed.s.rows==p.rows && packed.s.cols==p.cols,"packed shape mismatch");p.packed=&packed;
        unsigned correct=0,count=0;double kl=0,nll0=0,nll1=0,stock_ms=0,injected_ms=0;
        for(const char* prompt:{"Why do leaves change color in autumn?","Show a simple example of a binary search algorithm.","Summarize the purpose of a mutual exclusion lock."}){
            auto t=Clock::now();auto baseline=run(model.get(),prompt,nullptr,nullptr);stock_ms+=ms(t);
            t=Clock::now();auto candidate=run(model.get(),prompt,&p,&baseline);injected_ms+=ms(t);
            for(unsigned i=0;i<baseline.size();++i){
                auto& a=baseline[i].logits;auto& b=candidate[i].logits;double za=lse(a),zb=lse(b);
                auto k=unsigned(baseline[i].next);require(k<a.size(),"invalid teacher token");
                correct+=top(a)==top(b);++count;nll0+=za-a[k];nll1+=zb-b[k];
                for(unsigned j=0;j<a.size();++j)kl+=std::exp(double(a[j])-za)*(double(a[j])-za-double(b[j])+zb);
            }
        }
        require(p.callbacks && p.changed && count,"compressed projection did not execute");
        std::cout<<"spark_decoder_probe=yes label="<<argv[5]<<" teacher_tokens="<<count
                 <<" top1_agreement="<<double(correct)/count<<" mean_kl="<<kl/count
                 <<" teacher_nll_delta="<<(nll1-nll0)/count<<" stock_wall_ms="<<stock_ms
                 <<" instrumented_wall_ms="<<injected_ms<<" projection_callbacks="<<p.callbacks
                 <<" changed_output_values="<<p.changed<<" compressed_projection_slice=yes full_model_stock_weights=yes\n";
    }
    return 0;
}catch(const std::exception&e){std::cerr<<"spark-probe: "<<e.what()<<"\n";return 1;}
