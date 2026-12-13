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
#include <cstdlib>
#include "row-feedback.h"
#include "ffn-executable.h"
namespace ra=roots::rct::assembly;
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
#include "mixed-budget.h"
static void encode_layer(const fs::path& dir,bool preferred=false){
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
                for(unsigned bits:preferred?std::vector<unsigned>{5}:std::vector<unsigned>{4,5}){
                    auto variants=compress(w,{t.rows,t.cols,bits,0},preferred?2:-1);
                    for(auto& v:variants){
                        double bpw=8.0*v.bytes()/w.size();
                        if(bpw>2.35)continue;
                        if(!preferred&&(v.s.corrections<=16||v.s.corrections==64)){auto k=mixed_rate::key(v.s.bits,v.s.corrections);auto path=file(dir,k.c_str(),m,t.r,t.c).string();save(v,path.c_str());}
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

static void feedback_layer(const fs::path& dir,bool preferred=false){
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
                for(double lambda:preferred?std::vector<double>{2.0}:std::vector<double>{0.5,2.0}){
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


static void pack_layer(const fs::path& dir,const std::string& label,const fs::path& out){
    auto matrices=catalog(dir);ra::FfnProgram p;
    std::ifstream gate_file(dir/"ffn-activation.txt");std::string activation;require(bool(gate_file>>activation),"missing observed FFN activation");
    p.activation=ra::gate_from_name(activation);
    for(auto role:{ra::Projection::gate,ra::Projection::up,ra::Projection::down}){
        auto name=role==ra::Projection::gate?"blk.0.ffn_gate.weight":role==ra::Projection::up?"blk.0.ffn_up.weight":"blk.0.ffn_down.weight";
        unsigned i=0;while(i<matrices.size()&&matrices[i].name!=name)++i;
        require(i<matrices.size(),"RFF1 requires separate gate/up/down");
        const auto& m=matrices[i];
        if(role==ra::Projection::gate){p.hidden=m.cols;p.inner=m.rows;}
        std::vector<float> input;
        for(const auto& t:m.tiles){
            auto path=file(dir,label.c_str(),i,t.r,t.c).string();auto q=load(path.c_str());
            require(q.s.rows==t.rows&&q.s.cols==t.cols,"RFF1 packed tile shape");
            auto o=ra::bind(q.s,q.dict,q.residual,q.scales,q.codes,q.extra);
            auto act=file(dir,"a",i,0,t.c).string();auto rows=read_activations(act.c_str(),t.cols);
            auto x=rows.front();std::vector<double> xd(x.begin(),x.end());
            auto a=execute_float(q,x.data()),b=ra::project_float(o,xd,false);
            double err=0,norm=0;for(unsigned r=0;r<a.size();++r){double d=a[r]-b[r];err+=d*d;norm+=a[r]*a[r];}
            require(std::sqrt(err/std::max(norm,1e-30))<1e-12,"RFF1 RCP binding parity");
            p.tiles.push_back({role,t.r,t.c,std::move(o)});
        }
    }
    auto bytes=ra::save_ffn(p,out);
    auto copy=ra::load_ffn(out);
    std::vector<float> input(p.hidden,0.125f);
    require(ra::execute_ffn(p,input)==ra::execute_ffn(copy,input),"RFF1 archive roundtrip");
    std::cout<<"rff1_compiled=yes tier="<<label<<" tiles="<<p.tiles.size()<<" activation="<<activation
        <<" archive_bytes="<<bytes<<" executable_bpw="<<8.0*bytes/(3.0*p.hidden*p.inner)
        <<" direct_rcp_streams=yes original_weights_required=no\n";
}

struct RouteRow {unsigned prompt,step,layer,row,rows,experts;std::vector<int> ids;};
struct LayerProbe {
    std::vector<Matrix> matrices;
    bool inject=false,route=false,collect_down=false,observe_gate=false;
    std::string gate_kind;bool unsupported_gate=false;
    const ra::FfnProgram* native_ffn=nullptr;
    std::vector<float> native_input;
    std::size_t native_calls=0;
    std::vector<std::array<unsigned,3>> paired_keys;
    unsigned prompt=0,step=0;
    std::set<unsigned> seen;
    std::vector<RouteRow> routes;
    std::map<unsigned,std::map<std::string,std::uint64_t>> route_sizes;
    std::map<unsigned,std::vector<RouteRow>> route_current;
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
        const bool first=seen.insert(layer).second;
        const auto* ids=t->src[2];const auto* w=t->src[0];
        require(w->ne[3]==1&&w->nb[2]>0&&w->nb[2]<=std::uint64_t(1)<<40,"expert stride geometry");
        auto& sizes=route_sizes[layer];
        auto entry=sizes.emplace(ggml_get_name(w),std::uint64_t(w->nb[2]));
        require(entry.second||entry.first->second==w->nb[2],"expert stride changed");
        auto& current=route_current[layer];
        if(first)current.clear();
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
            if(first){
                require(routes.size()<20000,"router trace row budget");
                current.push_back(row);routes.push_back(std::move(row));
            }else{
                require(r<current.size()&&row.rows==current[r].rows&&row.experts==current[r].experts&&row.ids==current[r].ids,
                    "different expert IDs across projections; grouped replay unsupported");
            }
        }
    }

    bool gate_node(const ggml_tensor* t)const{
        if(!observe_gate||!t)return false;
        std::string_view n=ggml_get_name(t);
        return n=="ffn_swiglu-0"||n=="ffn_geglu-0"||n=="ffn_geglu_erf-0"||n=="ffn_reglu-0"||
            n=="ffn_swiglu_limited-0"||n=="ffn_swiglu_oai-0"||n=="ffn_up_b-0"||n=="ffn_up_s-0"||
            n=="ffn_gate_b-0"||n=="ffn_gate_s-0"||n=="ffn_down_s-0";
    }
    void observe(const ggml_tensor* t){
        std::string n=ggml_get_name(t);
        std::string kind;
        for(const char* k:{"swiglu","geglu","geglu_erf","reglu"})if(n==std::string("ffn_")+k+"-0")kind=k;
        if(kind.empty()||!t->src[0]||!t->src[1]||
           std::string_view(ggml_get_name(t->src[0]))!="ffn_gate-0"||
           std::string_view(ggml_get_name(t->src[1]))!="ffn_up-0"){unsupported_gate=true;return;}
        if(!gate_kind.empty()&&gate_kind!=kind)unsupported_gate=true;
        gate_kind=kind;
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
        if(native_ffn){
            if(m.name!="blk.0.ffn_down.weight"){
                if(native_input.empty())native_input=a;
                else require(native_input==a,"native FFN gate/up input mismatch");
                return;
            }
            require(native_input.size()==std::size_t(tokens)*native_ffn->hidden&&m.rows==native_ffn->hidden,"native FFN input alignment");
            std::vector<float> y(std::size_t(m.rows)*tokens);
            for(unsigned n=0;n<tokens;++n){
                std::vector<float> input(native_input.begin()+std::size_t(n)*m.rows,native_input.begin()+std::size_t(n+1)*m.rows);
                auto z=ra::execute_ffn(*native_ffn,input);
                for(unsigned r=0;r<m.rows;++r){float v=float(z[r]);require(std::isfinite(v),"native FFN output");y[std::size_t(n)*m.rows+r]=v;}
            }
            ggml_backend_tensor_set(t,y.data(),0,y.size()*sizeof(float));
            m.changed+=y.size();++native_calls;return;
        }
        if(collect_down&&m.name=="blk.0.ffn_down.weight"){
            require(m.samples.size()+tokens<=768,"paired down activation limit");
            for(unsigned n=0;n<tokens;++n){
                paired_keys.push_back({prompt,step,n});
                m.samples.emplace_back(a.begin()+std::size_t(n)*m.cols,a.begin()+std::size_t(n+1)*m.cols);
            }
            return; // the down output itself remains stock during paired capture
        }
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
        if(ask)return !p.failure&&(p.match(t)||p.route_layer(t)>=0||p.gate_node(t));
        try{
            if(!p.failure){
                if(p.gate_node(t))p.observe(t);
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
        if(p){p->seen.clear();p->native_input.clear();}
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

namespace closed_loop {
using Samples=std::vector<std::vector<float>>;
struct Paired {Samples teacher,student;};
struct Target {
    // All arrays are row-major [output row][sample].
    std::vector<double> y,bias;
};
static Paired subset(const Paired& source,unsigned col,unsigned cols){
    Paired out;
    for(std::size_t j=0;j<source.teacher.size();++j){
        const auto& a=source.teacher[j];const auto& b=source.student[j];
        require(a.size()==b.size()&&col<=a.size()&&cols<=a.size()-col,"paired column slice");
        out.teacher.emplace_back(a.begin()+col,a.begin()+col+cols);
        out.student.emplace_back(b.begin()+col,b.begin()+col+cols);
    }
    return out;
}
static Target targets(const std::vector<float>& w,Shape shape,const Paired& p){
    require(!p.teacher.empty()&&p.teacher.size()==p.student.size()&&w.size()==std::size_t(shape.rows)*shape.cols,"paired targets shape");
    const auto n=p.teacher.size();
    Target t;t.y.resize(std::size_t(shape.rows)*n);t.bias.resize(t.y.size());
    for(unsigned r=0;r<shape.rows;++r){
        const float* row=w.data()+std::size_t(r)*shape.cols;
        for(std::size_t j=0;j<n;++j){
            const auto& a=p.teacher[j];const auto& b=p.student[j];
            require(a.size()==shape.cols&&b.size()==shape.cols,"paired target columns");
            double y=0,d=0;
            for(unsigned k=0;k<shape.cols;++k){
                y+=double(row[k])*a[k];
                d+=double(row[k])*(double(b[k])-a[k]);
            }
            const auto i=std::size_t(r)*n+j;
            require(std::isfinite(y)&&std::isfinite(d),"paired target finite");
            t.y[i]=y;t.bias[i]=d;
        }
    }
    return t;
}
static std::vector<double> residual(const Packed& p,const Samples& x,const Target& t){
    const auto n=x.size();require(t.y.size()==std::size_t(p.s.rows)*n,"paired residual shape");
    std::vector<double> out(t.y.size());
    for(std::size_t j=0;j<n;++j){
        require(x[j].size()==p.s.cols,"paired residual columns");
        auto y=execute_float(p,x[j].data());
        for(unsigned r=0;r<p.s.rows;++r){
            auto i=std::size_t(r)*n+j;out[i]=y[r]-t.y[i];
            require(std::isfinite(out[i]),"paired residual finite");
        }
    }
    return out;
}
static double sumsq(const std::vector<double>& v){double z=0;for(double x:v)z+=x*x;return z;}
static void add(std::vector<double>& a,const std::vector<double>& b,double scale=1){
    require(a.size()==b.size(),"paired sum shape");for(std::size_t i=0;i<a.size();++i)a[i]+=scale*b[i];
}
struct Part {
    unsigned row=0,col=0;
    Packed p;
    std::vector<float> w;
    Paired train,val;
    Target train_target,val_target;
    std::vector<double> train_err,val_err;
};
static const Matrix& down(const LayerProbe& p){
    for(const auto& m:p.matrices)if(m.name=="blk.0.ffn_down.weight")return m;
    throw std::runtime_error("paired down projection missing");
}
static Paired select(const LayerProbe& teacher,const LayerProbe& student,bool validation){
    const auto& a=down(teacher).samples;const auto& b=down(student).samples;
    require(teacher.paired_keys==student.paired_keys&&a.size()==b.size()&&a.size()==teacher.paired_keys.size(),"teacher/student token alignment");
    std::vector<std::size_t> ix;
    for(std::size_t i=0;i<a.size();++i)if((teacher.paired_keys[i][0]>=8)==validation)ix.push_back(i);
    require(ix.size()>=16,"paired prompt split");
    Paired out;const auto n=std::min<std::size_t>(validation?48:64,ix.size());
    for(std::size_t j=0;j<n;++j){const auto k=ix[j*ix.size()/n];out.teacher.push_back(a[k]);out.student.push_back(b[k]);}
    return out;
}
static void encode(llama_model* model,const fs::path& dir,bool preferred=false){
    auto catalogued=catalog(dir);
    LayerProbe teacher,student;
    teacher.collect_down=true;student.collect_down=true;student.inject=true;
    unsigned down_idx=0;bool found=false;
    student.matrices=catalogued;
    std::uint64_t bytes=0,weights=0;
    for(unsigned i=0;i<student.matrices.size();++i){
        auto& m=student.matrices[i];
        if(m.name=="blk.0.ffn_down.weight"){
            require(!found,"duplicate down projection");found=true;down_idx=i;
            teacher.matrices.push_back(catalogued[i]);continue;
        }
        for(auto& t:m.tiles){
            t.original=source_tile(dir,i,t);auto path=file(dir,"feedback",i,t.r,t.c).string();
            t.packed=load(path.c_str());require(t.packed.s.rows==t.rows&&t.packed.s.cols==t.cols,"paired upstream shape");
            auto dst=file(dir,"closed",i,t.r,t.c).string();save(t.packed,dst.c_str());
            bytes+=t.packed.bytes();weights+=t.original.size();
        }
    }
    require(found,"missing down projection");
    // Train and validation prompts are disjoint and separate from decoder
    // evaluation prompts. Match every token using stock teacher forcing.
    const char* prompts[]={
        "Describe the process of making bread from flour and yeast.",
        "Write a short explanation of a mutex in a multithreaded program.",
        "Translate to Spanish: The library closes at six in the evening.",
        "Explain why ocean tides change during the day.",
        "Give an example of a recursive function and explain its base case.",
        "Write a polite response to an invitation to a meeting.",
        "How do plants convert sunlight into chemical energy?",
        "Explain the difference between a debit card and a credit card.",
        "Describe how a railway signal keeps trains separated.",
        "Write a brief summary of the water cycle.",
        "Explain what an operating system does when an application opens.",
        "Translate to Japanese: A small bird landed on a branch."
    };
    for(unsigned i=0;i<12;++i){
        auto stock=run_layer(model,prompts[i],&teacher,nullptr,i);
        (void)run_layer(model,prompts[i],&student,&stock,i);
    }
    auto train=select(teacher,student,false),val=select(teacher,student,true);
    const auto& mat=catalogued[down_idx];
    std::cout<<"spark_closed_loop_capture=yes paired_rows="<<teacher.paired_keys.size()
        <<" train_rows="<<train.teacher.size()<<" validation_rows="<<val.teacher.size()
        <<" train_prompts=8 validation_prompts=4 aligned_teacher_tokens=yes compressed_upstream=yes\n";
    double global_before=0,global_after=0,global_norm=0;
    unsigned selected=0,tiles=0;std::uint64_t updates=0,scales=0;
    for(unsigned row0=0;row0<mat.rows;row0+=2048){
        std::vector<Part> parts;
        for(const auto& t:mat.tiles)if(t.r==row0){
            Part part;part.row=t.r;part.col=t.c;part.w=source_tile(dir,down_idx,t);
            auto path=file(dir,"feedback",down_idx,t.r,t.c).string();part.p=load(path.c_str());
            require(part.p.s.rows==t.rows&&part.p.s.cols==t.cols,"paired down tile shape");
            part.train=subset(train,t.c,t.cols);part.val=subset(val,t.c,t.cols);
            part.train_target=targets(part.w,part.p.s,part.train);
            part.val_target=targets(part.w,part.p.s,part.val);
            part.train_err=residual(part.p,part.train.student,part.train_target);
            part.val_err=residual(part.p,part.val.student,part.val_target);
            parts.push_back(std::move(part));
        }
        require(!parts.empty(),"empty paired row block");
        std::vector<double> train_sum(parts[0].train_err.size()),val_sum(parts[0].val_err.size()),teacher_sum(val_sum.size());
        for(const auto& p:parts){
            add(train_sum,p.train_err);add(val_sum,p.val_err);add(teacher_sum,p.val_target.y);
        }
        const double before=sumsq(val_sum),norm=sumsq(teacher_sum);
        require(norm>0&&std::isfinite(norm),"paired reference norm");
        for(auto& p:parts){
            // Optimize one column tile while all other tiles remain fixed.
            // The offset makes the sample-space objective the complete
            // projection row, rather than the isolated tile contribution.
            auto offset=train_sum;add(offset,p.train_err,-1);add(offset,p.train_target.bias);
            auto other=val_sum;add(other,p.val_err,-1);
            double best=sumsq(val_sum),lambda_chosen=0;
            std::vector<double> best_val=p.val_err;
            Packed best_p=p.p;std::uint64_t best_codes=0,best_scales=0;
            const auto original_bytes=p.p.bytes();
            for(double lambda:preferred?std::vector<double>{8.0}:std::vector<double>{2.0,8.0}){
                auto start=Clock::now();
                auto trial=feedback::refine(p.p,p.w,p.train.student,lambda,2,&offset);
                auto e=residual(trial.p,p.val.student,p.val_target);
                auto candidate=other;add(candidate,e);
                double score=sumsq(candidate);
                std::cout<<"spark_closed_loop_candidate=yes row="<<row0<<" col="<<p.col<<" lambda="<<lambda
                    <<" full_row_validation_l2="<<std::sqrt(score/norm)
                    <<" objective_ratio="<<trial.after/std::max(trial.before,1e-30)
                    <<" encode_ms="<<ms(start)<<std::endl;
                if(score<best){
                    best=score;lambda_chosen=lambda;best_val=std::move(e);
                    best_p=std::move(trial.p);best_codes=trial.changed;best_scales=trial.scale_changed;
                }
            }
            add(train_sum,p.train_err,-1);add(val_sum,p.val_err,-1);
            p.p=std::move(best_p);
            p.train_err=residual(p.p,p.train.student,p.train_target);p.val_err=std::move(best_val);
            add(train_sum,p.train_err);add(val_sum,p.val_err);
            require(p.p.bytes()==original_bytes,"paired down byte budget");
            auto dst=file(dir,"closed",down_idx,p.row,p.col).string();save(p.p,dst.c_str());
            weights+=p.w.size();bytes+=p.p.bytes();++tiles;selected+=lambda_chosen>0;updates+=best_codes;scales+=best_scales;
            std::cout<<"spark_closed_loop_tile=yes row="<<row0<<" col="<<p.col
                <<" selected_lambda="<<lambda_chosen<<" full_row_validation_l2="<<std::sqrt(sumsq(val_sum)/norm)
                <<" same_bytes=yes\n";
        }
        const double after=sumsq(val_sum);
        require(after<=before+1e-9*std::max(1.0,before),"paired validation regression");
        global_before+=before;global_after+=after;global_norm+=norm;
    }
    require(tiles&&weights&&global_norm>0,"paired closed loop empty");
    std::cout<<"spark_closed_loop_encoded=yes weights="<<weights<<" stored_bytes="<<bytes<<" bpw="<<8.0*bytes/weights
        <<" down_tiles="<<tiles<<" selected_tiles="<<selected<<" code_updates="<<updates<<" scale_updates="<<scales
        <<" paired_down_baseline_l2="<<std::sqrt(global_before/global_norm)
        <<" paired_down_selected_l2="<<std::sqrt(global_after/global_norm)
        <<" same_rvq_format=yes additional_weight_bytes=0 full_row_cross_tile_error=yes\n";
}
} // namespace closed_loop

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
    require(argc>=3,"usage: rct-layer-probe encode|feedback dir | capture|closed-loop model dir | compare|compare-expanded model dir budget|quality|feedback|closed | routes model trace");
    std::string mode=argv[1];
    if(mode=="encode"||mode=="encode-preferred"){require(argc==3,"encode args");encode_layer(argv[2],mode=="encode-preferred");return 0;}
    if(mode=="feedback"||mode=="feedback-preferred"){require(argc==3,"feedback args");feedback_layer(argv[2],mode=="feedback-preferred");return 0;}
    if(mode=="mixed"){require(argc==3,"mixed args");mixed_rate::encode(argv[2]);return 0;}
    if(mode=="pack"){require(argc==5,"pack args");pack_layer(argv[2],argv[3],argv[4]);return 0;}
    require((argc==4&&(mode=="capture"||mode=="routes"||mode=="closed-loop"||mode=="closed-preferred"))||(argc==5&&(mode=="compare"||mode=="compare-expanded"||mode=="compare-native")),"layer probe args");
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    auto mp=llama_model_default_params();ggml_backend_dev_t devices[2]={ggml_backend_dev_by_name("CUDA0"),nullptr};
    int gpu_layers=256;
    // This option changes only the route probe. Default behavior of
    // the existing Spark calibration/live tests is untouched.
    if(mode=="routes"){
        if(const char* value=std::getenv("ROOTS_MOE_GPU_LAYERS")){
            std::string v(value);std::size_t end=0;gpu_layers=std::stoi(v,&end);
            require(end==v.size()&&gpu_layers>=0&&gpu_layers<=256,"invalid MoE GPU layers");
        }
    }
    if(gpu_layers){
        require(devices[0]&&ggml_backend_dev_type(devices[0])==GGML_BACKEND_DEVICE_TYPE_GPU,"CUDA0 unavailable");
        mp.devices=devices;
    }else{
        devices[0]=nullptr;mp.devices=devices;
    }
    mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.n_gpu_layers=gpu_layers;
    if(mode=="routes")std::cout<<"rct_router_gpu_layers="<<gpu_layers<<"\n";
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
        std::ofstream sizes(std::string(argv[3])+".bytes",std::ios::trunc);sizes<<"RCTS1\n";
        for(const auto& layer:p.route_sizes){
            std::uint64_t total=0;
            for(const auto& projection:layer.second){
                require(projection.second<=UINT64_MAX-total,"expert size overflow");
                total+=projection.second;
            }
            sizes<<layer.first<<' '<<total<<' '<<layer.second.size()<<'\n';
        }
        sizes.close();require(bool(sizes),"router size manifest write");
        std::cout<<"rct_router_capture=yes actual_model_routes=yes layers="<<layers.size()<<" experts="<<experts
            <<" rows="<<p.routes.size()<<" requests="<<requests<<" prompts=5\n";return 0;
    }
    fs::path dir=argv[3];
    if(mode=="closed-loop"||mode=="closed-preferred"){closed_loop::encode(model.get(),dir,mode=="closed-preferred");return 0;}
    p.matrices=catalog(dir);
    if(mode=="capture"){
        p.observe_gate=true;
        unsigned i=0;
        for(const char* prompt:{"Explain how a database index improves a lookup query. Give a short example.",
            "Translate this sentence to Japanese: The morning light falls over the quiet river.",
            "Write a C++ function that computes the sum of an integer vector.",
            "Explain the difference between weather and climate in simple language."})
            (void)run_layer(model.get(),prompt,&p,nullptr,i++);
        write_capture(dir,p);
        const Matrix* gate=nullptr;const Matrix* up=nullptr;
        for(const auto& m:p.matrices){if(m.name=="blk.0.ffn_gate.weight")gate=&m;if(m.name=="blk.0.ffn_up.weight")up=&m;}
        bool supported=gate&&up&&!p.unsupported_gate&&!p.gate_kind.empty()&&gate->samples==up->samples;
        std::ofstream f(dir/"ffn-activation.txt");f<<(supported?p.gate_kind:"unsupported")<<'\n';f.close();require(bool(f),"FFN activation file");
        std::cout<<"rff1_gate_observed=yes supported="<<supported<<" activation="<<(supported?p.gate_kind:"unsupported")<<'\n';return 0;
    }
    std::string label=argv[4];require(label=="budget"||label=="quality"||label=="feedback"||label=="closed"||label=="mixed","invalid FFN tier");
    std::unique_ptr<ra::FfnProgram> native;
    p.inject=true;std::uint64_t count_weights=0,stored=0;
    if(mode=="compare-native"){
        auto path=dir/(label+".rff1");native=std::make_unique<ra::FfnProgram>(ra::load_ffn(path));p.native_ffn=native.get();
        count_weights=3ull*native->hidden*native->inner;stored=fs::file_size(path);
    }else for(unsigned i=0;i<p.matrices.size();++i)for(auto& t:p.matrices[i].tiles){
        t.original=source_tile(dir,i,t);auto path=file(dir,label.c_str(),i,t.r,t.c).string();
        t.packed=load(path.c_str());require(t.packed.s.rows==t.rows&&t.packed.s.cols==t.cols,"full FFN packed shape");
        count_weights+=t.original.size();stored+=t.packed.bytes();
    }
    unsigned count=0,correct=0,i=0;double kl=0,nll=0,stock_ms=0,probe_ms=0;
    const std::vector<const char*> prompts=(mode=="compare-expanded"||mode=="compare-native")?std::vector<const char*>{
        "Explain why metal expands when heated.","Give a short example of how a hash table handles collisions.",
        "Describe how a violin produces sound.","Translate to French: The train arrived earlier than expected.",
        "Explain what a transaction rollback does.","How does a refrigerator remove heat?",
        "Give three ways a gardener can conserve water.","Write a short description of a mountain at sunrise."}:
        std::vector<const char*>{"Why do leaves change color in autumn?","Show a simple example of a binary search algorithm.",
        "Summarize the purpose of a mutual exclusion lock."};
    for(const char* prompt:prompts){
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
        require(m.calls&&(native||m.changed),"full FFN projection not injected");
        changed+=m.changed;calls+=m.calls;
        std::cout<<"spark_full_ffn_injected=yes tensor="<<m.name<<" rows="<<m.rows<<" cols="<<m.cols
            <<" callbacks="<<m.calls<<" changed="<<m.changed<<" complete_weight_extent=yes\n";
    }
    if(native)require(p.native_calls&&changed,"native FFN did not execute");
    std::cout<<"spark_full_ffn_decoder=yes label="<<label<<" evaluation="<<((mode=="compare-expanded"||mode=="compare-native")?"expanded":"original")<<" projections="<<p.matrices.size()
        <<" weights="<<count_weights<<" stored_bytes="<<stored<<" bpw="<<8.0*stored/count_weights
        <<" teacher_tokens="<<count<<" top1_agreement="<<double(correct)/count<<" mean_kl="<<kl/count
        <<" teacher_nll_delta="<<nll/count<<" callbacks="<<calls<<" changed_output_values="<<changed
        <<" stock_wall_ms="<<stock_ms<<" diagnostic_wall_ms="<<probe_ms
        <<" stock_matmul_still_executed=yes attention_unchanged=yes native_ffn_output_replacement="<<(native?"yes":"no")
        <<" native_calls="<<p.native_calls<<" original_weights_used_by_candidate="<<(native?"no":"yes")<<"\n";return 0;
}catch(const std::exception& e){std::cerr<<"rct-layer-probe: "<<e.what()<<'\n';return 1;}
