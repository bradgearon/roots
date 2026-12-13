// Full first-layer FFN diagnostic and real routed-expert trace on the pinned ABI.
// Reuse the previously qualified reference primitives, not its single-slice main.
#define main rct_single_probe_main
#include "spark-probe.cpp"
#undef main
#include <filesystem>
#include <map>
#include <set>
#include <sstream>
#include <cstring>
#include "row-feedback.h"
namespace fs=std::filesystem;
struct Tile {
    unsigned r,c,rows,cols;
    std::vector<float> original;
    Packed packed;
};
struct Matrix {
    std::string name;
    unsigned rows,cols;
    std::vector<Tile> tiles;
    std::vector<std::vector<float>> samples;
    std::size_t calls=0,changed=0;
};
static fs::path file(const fs::path& dir,const char* kind,unsigned m,unsigned r,unsigned c){
    return dir/(std::string(kind)+"-"+std::to_string(m)+"-"+std::to_string(r)+"-"+std::to_string(c)+".bin");
}
static std::vector<Matrix> catalog(const fs::path& dir){
    std::ifstream f(dir/"manifest.txt");std::string magic;unsigned n=0;
    require(bool(f>>magic>>n)&&magic=="RCTL1"&&n>=2&&n<=4,"invalid FFN manifest");
    std::vector<Matrix> m;std::set<std::string> names;
    std::uint64_t weights=0,tiles=0;
    for(unsigned i=0;i<n;++i){
        Matrix p;
        require(bool(f>>p.name>>p.rows>>p.cols)&&p.rows&&p.rows<=65536&&p.cols>=256&&p.cols<=65536&&p.cols%256==0,
                "invalid FFN projection extent");
        require(p.name=="blk.0.ffn_gate.weight"||p.name=="blk.0.ffn_up.weight"||
                p.name=="blk.0.ffn_gate_up.weight"||p.name=="blk.0.ffn_down.weight","invalid FFN projection name");
        require(names.insert(p.name).second,"duplicate FFN projection");
        weights+=std::uint64_t(p.rows)*p.cols;require(weights<=128000000,"FFN weight budget");
        for(unsigned r=0;r<p.rows;r+=2048)for(unsigned c=0;c<p.cols;c+=4096){
            require(++tiles<=64,"FFN tile budget");
            p.tiles.push_back({r,c,std::min(2048u,p.rows-r),std::min(4096u,p.cols-c),{},{}});
        }
        m.push_back(std::move(p));
    }
    require(!(f>>magic),"trailing manifest data");
    return m;
}
static std::vector<float> source_tile(const fs::path& dir,unsigned m,const Tile& t){
    std::ifstream f(file(dir,"w",m,t.r,t.c),std::ios::binary);
    unsigned r=0,c=0;f.read(reinterpret_cast<char*>(&r),4);f.read(reinterpret_cast<char*>(&c),4);
    require(bool(f)&&r==t.rows&&c==t.cols,"FFN source tile shape");
    std::vector<float> w;read(f,w,std::size_t(r)*c);
    require(f.peek()==std::char_traits<char>::eof(),"FFN source tile trailing data");
    return w;
}
static void encode_layer(const fs::path& dir){
    auto matrices=catalog(dir);std::uint64_t total=0,small_bytes=0,quality_bytes=0;
    double small_err=0,quality_err=0;
    for(unsigned m=0;m<matrices.size();++m){
        auto& p=matrices[m];
        // Column activations are reused across every row tile.
        for(unsigned c=0;c<p.cols;c+=4096){
            const unsigned cols=std::min(4096u,p.cols-c);
            auto actpath=file(dir,"a",m,0,c).string();auto samples=read_activations(actpath.c_str(),cols);
            calibrate(samples,cols);
            for(auto& t:p.tiles)if(t.c==c){
                auto w=source_tile(dir,m,t);
                double se=std::numeric_limits<double>::infinity(),qe=se;
                Packed small,quality;
                for(unsigned bits:{4u,5u}){
                    auto variants=compress(w,{t.rows,t.cols,bits,0});
                    for(auto& v:variants){
                        double bpw=8.0*v.bytes()/w.size();
                        if(bpw>2.35)continue;
                        const double err=calibrated_error(v,w,samples);
                        if(bpw<=120.0*8/671&&err<se){se=err;small=v;}
                        if(err<qe){qe=err;quality=v;}
                    }
                }
                require(std::isfinite(se)&&std::isfinite(qe),"no FFN tile budget candidate");
                auto sp=file(dir,"budget",m,t.r,t.c).string(),qp=file(dir,"quality",m,t.r,t.c).string();
                save(small,sp.c_str());save(quality,qp.c_str());
                small_bytes+=small.bytes();quality_bytes+=quality.bytes();total+=w.size();
                small_err+=se*w.size();quality_err+=qe*w.size();
                std::cout<<"spark_full_ffn_tile=yes tensor="<<p.name<<" row="<<t.r<<" col="<<t.c
                    <<" rows="<<t.rows<<" cols="<<t.cols<<" budget_bpw="<<8.0*small.bytes()/w.size()
                    <<" budget_calibration_l2="<<se<<" quality_bpw="<<8.0*quality.bytes()/w.size()
                    <<" quality_calibration_l2="<<qe<<std::endl;
            }
        }
    }
    std::cout<<"spark_full_ffn_encoded=yes projections="<<matrices.size()<<" weights="<<total
        <<" budget_bytes="<<small_bytes<<" budget_bpw="<<8.0*small_bytes/total
        <<" quality_bytes="<<quality_bytes<<" quality_bpw="<<8.0*quality_bytes/total
        <<" weighted_tile_calibration_l2_budget="<<small_err/total
        <<" weighted_tile_calibration_l2_quality="<<quality_err/total<<std::endl;
}

static void feedback_layer(const fs::path& dir){
    auto matrices=catalog(dir);
    std::uint64_t weights=0,stored=0,changed=0,scale_changed=0;
    unsigned selected=0,tiles=0;
    double base_val=0,final_val=0;
    for(unsigned m=0;m<matrices.size();++m){
        auto& mat=matrices[m];
        for(unsigned c=0;c<mat.cols;c+=4096){
            unsigned cols=std::min(4096u,mat.cols-c);
            auto path=file(dir,"a",m,0,c).string();auto samples=read_activations(path.c_str(),cols);
            require(samples.size()>=32,"feedback requires more calibration rows");
            const std::size_t split=samples.size()*3/4;
            const std::size_t n=std::min<std::size_t>(32,split);
            std::vector<std::vector<float>> train,validation(samples.begin()+split,samples.end());
            for(std::size_t i=0;i<n;++i)train.push_back(samples[i*split/n]);
            for(const auto& t:mat.tiles)if(t.c==c){
                auto w=source_tile(dir,m,t);
                auto bp=file(dir,"budget",m,t.r,t.c).string();auto initial=load(bp.c_str());
                double before=calibrated_error(initial,w,validation),best=before;
                Packed chosen=initial;double picked_lambda=0,obj_ratio=1;
                std::uint64_t picked_changes=0,picked_scales=0;
                // Select conservatively using rows not used in the feedback
                // optimizer. The original budget encoder did see all rows.
                for(double lambda:{0.5,2.0}){
                    auto start=Clock::now();auto trial=feedback::refine(initial,w,train,lambda,2);
                    double val=calibrated_error(trial.p,w,validation);
                    double ratio=trial.after/std::max(trial.before,1e-30);
                    std::cout<<"spark_row_feedback_candidate=yes tensor="<<mat.name<<" row="<<t.r<<" col="<<t.c
                        <<" lambda="<<lambda<<" objective_ratio="<<ratio<<" validation_l2="<<val
                        <<" baseline_validation_l2="<<before<<" code_updates="<<trial.changed
                        <<" scale_updates="<<trial.scale_changed<<" encode_ms="<<ms(start)<<std::endl;
                    if(val<best){
                        best=val;chosen=std::move(trial.p);picked_lambda=lambda;obj_ratio=ratio;
                        picked_changes=trial.changed;picked_scales=trial.scale_changed;
                    }
                }
                auto dst=file(dir,"feedback",m,t.r,t.c).string();save(chosen,dst.c_str());
                require(chosen.bytes()==initial.bytes(),"feedback tile budget");
                weights+=w.size();stored+=chosen.bytes();++tiles;selected+=picked_lambda>0;
                changed+=picked_changes;scale_changed+=picked_scales;
                base_val+=before*w.size();final_val+=best*w.size();
                std::cout<<"spark_row_feedback_tile=yes tensor="<<mat.name<<" row="<<t.r<<" col="<<t.c
                    <<" train_rows="<<train.size()<<" validation_rows="<<validation.size()
                    <<" chosen_lambda="<<picked_lambda<<" objective_ratio="<<obj_ratio
                    <<" baseline_validation_l2="<<before<<" selected_validation_l2="<<best
                    <<" same_bytes=yes"<<std::endl;
            }
        }
    }
    require(weights&&tiles,"empty feedback layer");
    std::cout<<"spark_row_feedback_encoded=yes weights="<<weights<<" stored_bytes="<<stored
        <<" bpw="<<8.0*stored/weights<<" tiles="<<tiles<<" selected_tiles="<<selected
        <<" code_updates="<<changed<<" scale_updates="<<scale_changed
        <<" weighted_baseline_validation_l2="<<base_val/weights
        <<" weighted_selected_validation_l2="<<final_val/weights
        <<" same_rvq_format=yes additional_weight_bytes=0"<<std::endl;
}

struct RouteRow {unsigned prompt,step,layer,row,rows,experts;std::vector<int> ids;};
struct LayerProbe {
    std::vector<Matrix> matrices;
    bool inject=false,route=false;
    unsigned prompt=0,step=0;
    std::set<unsigned> seen;
    std::vector<RouteRow> routes;
    std::exception_ptr failure;
    Matrix* match(const ggml_tensor* t){
        if(!t||t->op!=GGML_OP_MUL_MAT||!t->src[0]||!t->src[1])return nullptr;
        for(auto& m:matrices)if(m.name==ggml_get_name(t->src[0]))return &m;
        return nullptr;
    }
    int route_layer(const ggml_tensor* t) const{
        if(!route||!t||t->op!=GGML_OP_MUL_MAT_ID||!t->src[0]||!t->src[2])return -1;
        std::string_view name=ggml_get_name(t->src[0]);
        if(name.substr(0,4)!="blk."||name.find("_exps.weight")==std::string_view::npos)return -1;
        std::size_t p=4;unsigned layer=0;
        for(;p<name.size()&&name[p]>='0'&&name[p]<='9';++p){
            layer=layer*10+unsigned(name[p]-'0');if(layer>4096)return -1;
        }
        return p>4&&p<name.size()&&name[p]=='.'?int(layer):-1;
    }
    void capture_route(ggml_tensor* t,unsigned layer){
        if(!seen.insert(layer).second)return;
        const auto* ids=t->src[2];const auto* w=t->src[0];
        require(ids->type==GGML_TYPE_I32&&ids->ne[0]>=1&&ids->ne[0]<=64&&ids->ne[1]>=1&&ids->ne[1]<=128&&
                ids->ne[2]==1&&ids->ne[3]==1&&ids->nb[0]==4&&w->ne[2]>=ids->ne[0]&&w->ne[2]<=4096,
                "unsupported real router ID geometry");
        const auto count=ggml_nbytes(ids);require(count<=1024*1024,"router trace extent");
        std::vector<unsigned char> data(count);
        ggml_backend_tensor_get(ids,data.data(),0,data.size());
        for(unsigned r=0;r<unsigned(ids->ne[1]);++r){
            RouteRow row{prompt,step,layer,r,unsigned(ids->ne[1]),unsigned(w->ne[2]),{}};
            std::set<int> unique;
            for(unsigned i=0;i<unsigned(ids->ne[0]);++i){
                const auto off=r*ids->nb[1]+i*ids->nb[0];
                require(off<=data.size()&&sizeof(int)<=data.size()-off,"router ID extent");
                int id=0;std::memcpy(&id,data.data()+off,sizeof(id));
                require(id>=0&&unsigned(id)<row.experts&&unique.insert(id).second,"invalid actual expert ID");
                row.ids.push_back(id);
            }
            require(routes.size()<20000,"router trace row budget");routes.push_back(std::move(row));
        }
    }
    void evaluate(Matrix& m,ggml_tensor* t){
        auto* x=t->src[1];auto* w=t->src[0];
        require(w->ne[0]==m.cols&&w->ne[1]==m.rows&&w->ne[2]==1&&w->ne[3]==1&&
                x->type==GGML_TYPE_F32&&t->type==GGML_TYPE_F32&&ggml_is_contiguous(x)&&ggml_is_contiguous(t)&&
                x->ne[0]==m.cols&&t->ne[0]==m.rows&&x->ne[1]==t->ne[1]&&x->ne[1]>=1&&x->ne[1]<=128&&
                x->ne[2]==1&&x->ne[3]==1&&t->ne[2]==1&&t->ne[3]==1,"full FFN projection shape");
        ++m.calls;const unsigned tokens=unsigned(x->ne[1]);
        std::vector<float> a(std::size_t(m.cols)*tokens);
        ggml_backend_tensor_get(x,a.data(),0,a.size()*sizeof(float));
        if(!inject){
            for(unsigned n=0;n<tokens&&m.samples.size()<256;++n)
                m.samples.emplace_back(a.begin()+std::size_t(n)*m.cols,a.begin()+std::size_t(n+1)*m.cols);
            return;
        }
        std::vector<float> y(std::size_t(m.rows)*tokens);ggml_backend_tensor_get(t,y.data(),0,y.size()*sizeof(float));
        for(unsigned n=0;n<tokens;++n){
            const auto* v=a.data()+std::size_t(n)*m.cols;
            std::vector<double> delta(m.rows);
            for(const auto& tile:m.tiles){
                const auto* input=v+tile.c;auto z=execute_float(tile.packed,input);
                for(unsigned r=0;r<tile.rows;++r){
                    const auto* src=tile.original.data()+std::size_t(r)*tile.cols;
                    double exact=0;for(unsigned k=0;k<tile.cols;++k)exact+=double(src[k])*input[k];
                    delta[tile.r+r]+=z[r]-exact;
                }
            }
            for(unsigned r=0;r<m.rows;++r){
                auto& out=y[std::size_t(n)*m.rows+r];float after=float(double(out)+delta[r]);
                require(std::isfinite(after),"nonfinite full FFN output");
                m.changed+=out!=after;out=after;
            }
        }
        ggml_backend_tensor_set(t,y.data(),0,y.size()*sizeof(float));
    }
    static bool callback(ggml_tensor* t,bool ask,void* user)noexcept{
        auto& p=*static_cast<LayerProbe*>(user);
        if(ask)return !p.failure&&(p.match(t)||p.route_layer(t)>=0);
        try{
            if(!p.failure){
                if(auto* m=p.match(t))p.evaluate(*m,t);
                int layer=p.route_layer(t);if(layer>=0)p.capture_route(t,unsigned(layer));
            }
        }catch(...){p.failure=std::current_exception();}
        return !p.failure;
    }
};
static std::vector<Step> run_layer(llama_model* model,const std::string& prompt,LayerProbe* p,
                                  const std::vector<Step>* teacher,unsigned prompt_id){
    auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=128;cp.n_ubatch=128;cp.n_threads=20;cp.n_threads_batch=24;
    if(p){cp.cb_eval=LayerProbe::callback;cp.cb_eval_user_data=p;p->prompt=prompt_id;p->step=0;}
    std::unique_ptr<llama_context,decltype(&llama_free)> c(llama_init_from_model(model,cp),llama_free);
    require(bool(c),"full FFN context");
    auto* vocab=llama_model_get_vocab(model);auto input=tokens(vocab,prompt);
    auto decode=[&](std::vector<Token>& v){
        if(p)p->seen.clear();
        require(llama_decode(c.get(),llama_batch_get_one(v.data(),int(v.size())))==0,"full FFN decode");
        llama_synchronize(c.get());
        if(p){if(p->failure)std::rethrow_exception(p->failure);++p->step;}
    };
    require(input.size()<=128,"full FFN prompt extent");decode(input);
    unsigned nv=llama_vocab_n_tokens(vocab);require(nv&&nv<1000000,"full FFN vocab");
    std::vector<Step> result;
    for(unsigned i=0;i<12;++i){
        auto* ptr=llama_get_logits_ith(c.get(),-1);require(ptr!=nullptr,"full FFN logits");
        std::vector<float> logits(ptr,ptr+nv);Token next=teacher?teacher->at(i).next:Token(top(logits));
        result.push_back({std::move(logits),next});
        if(i<11){std::vector<Token> one{next};decode(one);}
    }
    return result;
}
static void write_capture(const fs::path& dir,const LayerProbe& p){
    for(unsigned i=0;i<p.matrices.size();++i){
        const auto& m=p.matrices[i];require(m.calls&&m.samples.size()>=8,"missing full FFN projection activations");
        for(unsigned c=0;c<m.cols;c+=4096){
            unsigned cols=std::min(4096u,m.cols-c);
            std::ofstream f(file(dir,"a",i,0,c),std::ios::binary|std::ios::trunc);
            std::uint32_t h[]={0x31484352,unsigned(m.samples.size()),cols};
            f.write(reinterpret_cast<const char*>(h),sizeof(h));
            for(const auto& x:m.samples)f.write(reinterpret_cast<const char*>(x.data()+c),cols*sizeof(float));
            f.close();require(bool(f),"full FFN activation write");
        }
        std::cout<<"spark_full_ffn_capture=yes tensor="<<m.name<<" rows="<<m.rows<<" cols="<<m.cols
            <<" samples="<<m.samples.size()<<" calls="<<m.calls<<std::endl;
    }
}
static unsigned expert_count(llama_model* model){
    char arch[128]{},value[64]{};
    auto n=llama_model_meta_val_str(model,"general.architecture",arch,sizeof(arch));
    if(n<=0||n>=int(sizeof(arch)))return 0;
    std::string key=std::string(arch)+".expert_count";
    n=llama_model_meta_val_str(model,key.c_str(),value,sizeof(value));
    if(n<=0||n>=int(sizeof(value)))return 0;
    auto x=std::stoul(value);require(x<=4096,"expert count limit");return unsigned(x);
}
int main(int argc,char** argv)try{
    require(argc>=3,"usage: rct-layer-probe encode|feedback dir | capture model dir | compare model dir budget|quality|feedback | routes model trace");
    std::string mode=argv[1];
    if(mode=="encode"){require(argc==3,"encode args");encode_layer(argv[2]);return 0;}
    if(mode=="feedback"){require(argc==3,"feedback args");feedback_layer(argv[2]);return 0;}
    require((argc==4&&(mode=="capture"||mode=="routes"))||(argc==5&&mode=="compare"),"layer probe args");
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    auto mp=llama_model_default_params();ggml_backend_dev_t devices[2]={ggml_backend_dev_by_name("CUDA0"),nullptr};
    require(devices[0]&&ggml_backend_dev_type(devices[0])==GGML_BACKEND_DEVICE_TYPE_GPU,"CUDA0 unavailable");
    mp.devices=devices;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.n_gpu_layers=256;
    mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;mp.use_extra_bufts=false;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[2],mp),llama_model_free);
    require(bool(model),"full FFN model load");
    LayerProbe p;
    if(mode=="routes"){
        unsigned experts=expert_count(model.get());
        if(experts<2){std::cout<<"rct_router_capture_skipped=yes reason=dense_model\n";return 0;}
        p.route=true;unsigned i=0;
        for(const char* prompt:{"Explain a database index with a small example.","Translate this to Japanese: A river flows through the forest.",
            "Write a short C++ binary search function.","Explain why leaves change color in autumn.","Describe the difference between RAM and storage."})
            (void)run_layer(model.get(),prompt,&p,nullptr,i++);
        require(!p.routes.empty(),"MoE metadata present but no actual router operations captured");
        std::ofstream f(argv[3],std::ios::trunc);f<<"RCTR1\n";
        std::set<unsigned> layers;std::uint64_t requests=0;
        for(const auto& r:p.routes){
            require(r.experts==experts,"router expert count mismatch");layers.insert(r.layer);requests+=r.ids.size();
            f<<r.prompt<<' '<<r.step<<' '<<r.layer<<' '<<r.row<<' '<<r.rows<<' '<<r.experts<<' '<<r.ids.size();
            for(int id:r.ids)f<<' '<<id;f<<'\n';
        }
        f.close();require(bool(f),"router trace write");
        std::cout<<"rct_router_capture=yes actual_model_routes=yes layers="<<layers.size()<<" experts="<<experts
            <<" rows="<<p.routes.size()<<" requests="<<requests<<" prompts=5\n";return 0;
    }
    fs::path dir=argv[3];p.matrices=catalog(dir);
    if(mode=="capture"){
        unsigned i=0;
        for(const char* prompt:{"Explain how a database index improves a lookup query. Give a short example.",
            "Translate this sentence to Japanese: The morning light falls over the quiet river.",
            "Write a C++ function that computes the sum of an integer vector.",
            "Explain the difference between weather and climate in simple language."})
            (void)run_layer(model.get(),prompt,&p,nullptr,i++);
        write_capture(dir,p);return 0;
    }
    std::string label=argv[4];require(label=="budget"||label=="quality"||label=="feedback","invalid FFN tier");
    p.inject=true;std::uint64_t count_weights=0,stored=0;
    for(unsigned i=0;i<p.matrices.size();++i)for(auto& t:p.matrices[i].tiles){
        t.original=source_tile(dir,i,t);auto path=file(dir,label.c_str(),i,t.r,t.c).string();
        t.packed=load(path.c_str());require(t.packed.s.rows==t.rows&&t.packed.s.cols==t.cols,"full FFN packed shape");
        count_weights+=t.original.size();stored+=t.packed.bytes();
    }
    unsigned count=0,correct=0,i=0;double kl=0,nll=0,stock_ms=0,probe_ms=0;
    for(const char* prompt:{"Why do leaves change color in autumn?","Show a simple example of a binary search algorithm.",
        "Summarize the purpose of a mutual exclusion lock."}){
        auto t=Clock::now();auto baseline=run_layer(model.get(),prompt,nullptr,nullptr,i);stock_ms+=ms(t);
        t=Clock::now();auto candidate=run_layer(model.get(),prompt,&p,&baseline,i++);probe_ms+=ms(t);
        for(unsigned k=0;k<baseline.size();++k){
            auto& a=baseline[k].logits;auto& b=candidate[k].logits;double za=lse(a),zb=lse(b);
            unsigned token=unsigned(baseline[k].next);require(token<a.size(),"teacher token");
            correct+=top(a)==top(b);++count;nll+=(zb-b[token])-(za-a[token]);
            for(unsigned j=0;j<a.size();++j)kl+=std::exp(double(a[j])-za)*(double(a[j])-za-double(b[j])+zb);
        }
    }
    std::uint64_t changed=0,calls=0;
    for(const auto& m:p.matrices){
        require(m.calls&&m.changed,"full FFN projection not injected");
        changed+=m.changed;calls+=m.calls;
        std::cout<<"spark_full_ffn_injected=yes tensor="<<m.name<<" rows="<<m.rows<<" cols="<<m.cols
            <<" callbacks="<<m.calls<<" changed="<<m.changed<<" complete_weight_extent=yes\n";
    }
    std::cout<<"spark_full_ffn_decoder=yes label="<<label<<" projections="<<p.matrices.size()
        <<" weights="<<count_weights<<" stored_bytes="<<stored<<" bpw="<<8.0*stored/count_weights
        <<" teacher_tokens="<<count<<" top1_agreement="<<double(correct)/count<<" mean_kl="<<kl/count
        <<" teacher_nll_delta="<<nll/count<<" callbacks="<<calls<<" changed_output_values="<<changed
        <<" stock_wall_ms="<<stock_ms<<" diagnostic_wall_ms="<<probe_ms
        <<" stock_matmul_still_executed=yes attention_unchanged=yes\n";return 0;
}catch(const std::exception& e){std::cerr<<"rct-layer-probe: "<<e.what()<<'\n';return 1;}
