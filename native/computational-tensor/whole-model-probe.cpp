// Full local model calibration, bounded packed matrix encoder, and actual
// scheduler replacement. Stock tensors outside the observed supported
// matrix operations remain unchanged; no hidden full-model quality claim.
#define main rct_single_probe_main
#include "spark-probe.cpp"
#undef main
#include "row-feedback.h"
#include "whole-matrix.h"
#include "runtime-batch-workspace.h"
#include "../roots-llama/roots-live-graph-hook.h"
#include "../roots-llama/roots-rct-omit.h"
#include <cuda_runtime.h>
#include <cuda.h>
#include <filesystem>
#include <map>
#include <set>
#include <iomanip>
#include <cstring>
#include <array>
#include <limits>
#include <cstdlib>
#include <string_view>
namespace fs=std::filesystem;
namespace ra=roots::rct::assembly;
extern "C" CUstream roots_cuda_backend_compute_stream(ggml_backend_t);
struct Spec{
    unsigned id=0,rows=0,cols=0,type=0,ops=0;
    std::uint64_t offset=0,bytes=0;
    std::string name;
};
static std::vector<Spec> specs(const fs::path& path){
    std::ifstream f(path);std::string magic;unsigned n=0;
    require(bool(f>>magic>>n)&&magic=="RWC1"&&n&&n<=2048,"RWC1 manifest");
    std::vector<Spec> out;std::set<unsigned> ids;std::set<std::string> names;
    for(unsigned i=0;i<n;++i){
        Spec s;require(bool(f>>s.id>>s.rows>>s.cols>>s.type>>s.offset>>s.bytes>>s.ops>>s.name),"RWC1 record");
        require(s.id<2048&&s.rows&&s.rows<=1048576&&s.cols>=256&&s.cols<=65536&&s.cols%256==0&&
            s.ops<=3&&s.bytes&&s.bytes<=2ull*1024*1024*1024&&
            (s.type==0||s.type==1||s.type==8||s.type==30)&&
            ids.insert(s.id).second&&names.insert(s.name).second,"RWC1 extent");
        require(s.bytes==std::uint64_t(s.rows)*ggml_row_size(ggml_type(s.type),s.cols),"RWC1 byte geometry");
        out.push_back(std::move(s));
    }
    require(!(f>>magic),"RWC1 trailing data");return out;
}
static void save_specs(const std::vector<Spec>& specs,const fs::path& path){
    std::ofstream f(path,std::ios::trunc);f<<"RWC1 "<<specs.size()<<'\n';
    for(auto& s:specs)f<<s.id<<' '<<s.rows<<' '<<s.cols<<' '<<s.type<<' '<<s.offset<<' '<<s.bytes<<' '<<s.ops<<' '<<s.name<<'\n';
    f.close();require(bool(f),"RWC1 write");
}
static fs::path act_path(const fs::path& dir,unsigned id){return dir/(std::to_string(id)+".rch");}
static fs::path image_path(const fs::path& dir,unsigned id){return dir/(std::to_string(id)+".rwm");}
static std::size_t name_index(const std::map<std::string,std::size_t>& names,const ggml_tensor* t){
    if(!t)return SIZE_MAX;auto it=names.find(ggml_get_name(t));return it==names.end()?SIZE_MAX:it->second;
}
static bool weight_shape(const Spec& s,const ggml_tensor* w){
    return w&&w->ne[0]==s.cols&&w->ne[1]==s.rows&&w->ne[2]==1&&w->ne[3]==1&&int(w->type)==int(s.type)&&ggml_nbytes(w)==s.bytes;
}
static unsigned valid_op(const Spec& s,const ggml_tensor* t){
    auto* x=t->src[1];if(!weight_shape(s,t->src[0])||!x||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)||!ggml_is_contiguous(x))return 0;
    if(t->op==GGML_OP_MUL_MAT&&x->type==GGML_TYPE_F32&&x->ne[0]==s.cols&&t->ne[0]==s.rows&&
        x->ne[1]==t->ne[1]&&x->ne[1]>=1&&x->ne[1]<=128&&x->ne[2]==1&&x->ne[3]==1&&t->ne[2]==1&&t->ne[3]==1)return 1;
    if(t->op==GGML_OP_GET_ROWS&&x->type==GGML_TYPE_I32&&x->ne[0]>=1&&x->ne[0]<=128&&x->ne[1]==1&&x->ne[2]==1&&x->ne[3]==1&&
        t->ne[0]==s.cols&&t->ne[1]==x->ne[0]&&t->ne[2]==1&&t->ne[3]==1)return 2;
    return 0;
}
struct Capture{
    std::vector<Spec> all;
    std::map<std::string,std::size_t> names;
    std::vector<bool> bad;
    std::vector<std::vector<std::vector<float>>> samples;
    unsigned sample_limit=64;
    std::exception_ptr failure;
    explicit Capture(std::vector<Spec> s):all(std::move(s)),bad(all.size()),samples(all.size()){
        for(std::size_t i=0;i<all.size();++i)names.emplace(all[i].name,i);
    }
    bool match(const ggml_tensor* t)const{
        if(!t)return false;
        for(auto* src:t->src)if(name_index(names,src)!=SIZE_MAX)return true;
        return false;
    }
    void observe(ggml_tensor* t){
        for(unsigned k=0;k<GGML_MAX_SRC;++k){
            auto i=name_index(names,t->src[k]);if(i==SIZE_MAX)continue;
            auto& s=all[i];auto op=k==0?valid_op(s,t):0;
            if(!op){bad[i]=true;continue;}
            s.ops|=op;
            if(op!=1||samples[i].size()>=sample_limit)continue;
            auto* x=t->src[1];unsigned n=unsigned(x->ne[1]);
            std::vector<float> a(std::size_t(s.cols)*n);
            ggml_backend_tensor_get(x,a.data(),0,a.size()*sizeof(float));
            for(unsigned j=0;j<n&&samples[i].size()<sample_limit;++j){
                auto it=a.begin()+std::size_t(j)*s.cols;
                for(auto p=it;p!=it+s.cols;++p)require(std::isfinite(*p),"RWC1 calibration finite");
                samples[i].emplace_back(it,it+s.cols);
            }
        }
    }
    static bool cb(ggml_tensor* t,bool ask,void* u)noexcept{
        auto& p=*static_cast<Capture*>(u);
        if(ask)return !p.failure&&p.match(t);
        try{if(!p.failure)p.observe(t);}catch(...){p.failure=std::current_exception();}
        return !p.failure;
    }
};
static std::unique_ptr<llama_model,decltype(&llama_model_free)> open_model(const char* path,int override_layers=0){
    auto mp=llama_model_default_params();ggml_backend_dev_t devs[2]={ggml_backend_dev_by_name("CUDA0"),nullptr};
    require(devs[0]&&ggml_backend_dev_type(devs[0])==GGML_BACKEND_DEVICE_TYPE_GPU,"CUDA0 unavailable");
    mp.devices=devs;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.n_gpu_layers=256;
    if(override_layers)mp.n_gpu_layers=override_layers;
    else if(const char* value=std::getenv("ROOTS_RCT_GPU_LAYERS")){
        std::size_t used=0;auto layers=std::stoi(value,&used);
        require(used==std::strlen(value)&&layers>=2&&layers<=256,"RCT reference placement");
        mp.n_gpu_layers=layers;
    }
    mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;mp.use_extra_bufts=false;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> m(llama_model_load_from_file(path,mp),llama_model_free);
    require(bool(m),"whole model load");return m;
}
static void capture(const char* model,const fs::path& list,const fs::path& dir){
    Capture p(specs(list));auto m=open_model(model);
    auto* vocab=llama_model_get_vocab(m.get());
    unsigned prompt_index=0;
    const bool balanced=std::getenv("ROOTS_RCT_BALANCED_CAPTURE")&&std::string_view(std::getenv("ROOTS_RCT_BALANCED_CAPTURE"))=="1";
    for(const char* prompt:{"Explain how a database index improves a lookup query. Give a short example.",
        "Translate this sentence to Japanese: The morning light falls over the quiet river.",
        "Write a C++ function that computes the sum of an integer vector.",
        "Explain the difference between weather and climate in simple language."}){
        ++prompt_index;if(balanced)p.sample_limit=std::min(64u,prompt_index*16);
        auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=128;cp.n_ubatch=128;cp.n_threads=20;cp.n_threads_batch=24;
        cp.cb_eval=Capture::cb;cp.cb_eval_user_data=&p;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(m.get(),cp),llama_free);
        require(bool(ctx),"whole capture context");
        auto x=tokens(vocab,prompt);require(x.size()<=128,"whole capture prompt");
        for(unsigned j=0;j<12;++j){
            int st=llama_decode(ctx.get(),llama_batch_get_one(x.data(),int(x.size())));
            llama_synchronize(ctx.get());if(p.failure)std::rethrow_exception(p.failure);
            require(st==0,"whole capture decode");
            auto* l=llama_get_logits_ith(ctx.get(),-1);require(l,"whole capture logits");
            unsigned n=llama_vocab_n_tokens(vocab);
            x={Token(std::max_element(l,l+n)-l)};
        }
    }
    std::vector<Spec> selected;std::uint64_t weights=0,bytes=0;
    for(unsigned i=0;i<p.all.size();++i){
        auto s=p.all[i];
        if(p.bad[i]||!s.ops||((s.ops&1)&&p.samples[i].size()<16)){
            std::cout<<"rct_whole_stock_retained=yes tensor="<<s.name<<" reason="<<(p.bad[i]?"unsupported_consumer":!s.ops?"not_observed":"insufficient_calibration")<<'\n';continue;
        }
        if(s.ops&1){
            std::ofstream f(act_path(dir,s.id),std::ios::binary|std::ios::trunc);
            std::uint32_t h[]={0x31484352,unsigned(p.samples[i].size()),s.cols};
            f.write(reinterpret_cast<char*>(h),sizeof(h));for(const auto& x:p.samples[i])write(f,x);
            f.close();require(bool(f),"whole activation write");
        }
        selected.push_back(s);weights+=std::uint64_t(s.rows)*s.cols;bytes+=s.bytes;
    }
    require(!selected.empty(),"no eligible model matrices");
    save_specs(selected,dir/"selected.txt");
    std::cout<<"rct_whole_capture=yes original_model_bytes="<<llama_model_size(m.get())<<" original_parameters="<<llama_model_n_params(m.get())
        <<" selected_matrices="<<selected.size()<<" selected_weights="<<weights<<" selected_source_bytes="<<bytes
        <<" exact_model_file_bytes="<<fs::file_size(model)<<std::endl;
}
static std::vector<float> read_tile(std::ifstream& f,const Spec& s,unsigned r,unsigned c,unsigned rows,unsigned cols){
    auto type=ggml_type(s.type);unsigned block=unsigned(ggml_blck_size(type));auto width=ggml_type_size(type);
    require(c%block==0&&cols%block==0,"whole tile alignment");
    auto stride=ggml_row_size(type,s.cols);auto n=ggml_row_size(type,cols);
    std::vector<unsigned char> raw(n);std::vector<float> w(std::size_t(rows)*cols);
    auto* traits=ggml_get_type_traits(type);
    for(unsigned j=0;j<rows;++j){
        f.seekg(std::streamoff(s.offset+std::uint64_t(r+j)*stride+std::uint64_t(c/block)*width));
        f.read(reinterpret_cast<char*>(raw.data()),std::streamsize(n));require(bool(f),"whole tile source read");
        auto* dest=w.data()+std::size_t(j)*cols;
        if(type==GGML_TYPE_F32)std::memcpy(dest,raw.data(),n);
        else{require(traits&&traits->to_float,"whole source codec");traits->to_float(raw.data(),dest,cols);}
    }
    for(float v:w)require(std::isfinite(v),"whole source finite");return w;
}
static void encode(const char* model,const Spec& s,const fs::path& acts,const fs::path& out){
    require(s.ops&&s.offset<=fs::file_size(model)&&s.bytes<=fs::file_size(model)-s.offset,"whole source bounds");
    // GGML initialization supplies the FP16 conversion tables used by its quant codecs.
    ggml_init_params ip{};ip.mem_size=1024*1024;ip.no_alloc=true;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> init(ggml_init(ip),ggml_free);
    require(bool(init),"whole codec initialization");
    std::vector<std::vector<float>> full;
    if(s.ops&1)full=read_activations(act_path(acts,s.id).string().c_str(),s.cols);
    std::ifstream f(model,std::ios::binary);require(bool(f),"whole source file");
    ra::MatrixProgram p{s.rows,s.cols,s.ops,{}};
    unsigned feedback_tiles=0;double proxy=0;std::uint64_t weights=0;
    std::array<unsigned,65> rates{};
    std::array<unsigned,9> widths{};
    double target=0;
    if(const char* env=std::getenv("ROOTS_RCT_ADAPTIVE_ERROR")){
        std::size_t used=0;target=std::stod(env,&used);
        require(used==std::strlen(env)&&std::isfinite(target)&&target>=.01&&target<=1,"RCT adaptive error target");
    }
    // Canonical row-major tile order. Keep only one source tile in memory.
    for(unsigned r=0;r<s.rows;r+=2048)for(unsigned c=0;c<s.cols;c+=4096){
        unsigned rows=std::min(2048u,s.rows-r),cols=std::min(4096u,s.cols-c);
        auto w=read_tile(f,s,r,c,rows,cols);
        std::vector<std::vector<float>> samples,train,val;
        double energy=0;
        for(auto& x:full){
            samples.emplace_back(x.begin()+c,x.begin()+c+cols);
            for(float v:samples.back())energy+=double(v)*v;
        }
        hessian.clear();
        if(samples.size()>=16&&energy>0){
            if(target>0){std::vector<std::vector<float>> calibration(samples.begin(),samples.begin()+samples.size()*3/4);calibrate(calibration,cols);}
            else calibrate(samples,cols);
        }
        auto variants=compress(w,{rows,cols,5,0},target>0&&samples.size()>=16&&energy>0?-2:2);
        require(!variants.empty(),"whole preferred quota");
        std::size_t chosen=0;
        if(variants.size()>1){
            std::vector<std::vector<float>> validation(samples.begin()+samples.size()*3/4,samples.end());
            double best=std::numeric_limits<double>::infinity();
            for(std::size_t k=0;k<variants.size();++k){
                const auto& candidate=variants[k];
                double score=calibrated_error(candidate,w,validation);
                if(score<best){best=score;chosen=k;}
                if(score<=target){chosen=k;break;}
            }
        }
        auto q=std::move(variants[chosen]);
        if(samples.size()>=16&&energy>0){
            auto split=samples.size()*3/4, n=std::min<std::size_t>(32,split);
            for(std::size_t j=0;j<n;++j)train.push_back(samples[j*split/n]);
            val.assign(samples.begin()+split,samples.end());
            double train_energy=0,val_energy=0;
            for(auto& x:train)for(float v:x)train_energy+=double(v)*v;
            for(auto& x:val)for(float v:x)val_energy+=double(v)*v;
            if(train_energy>0&&val_energy>0&&val.size()>=4){
                double before=calibrated_error(q,w,val);
                auto trial=feedback::refine(q,w,train,2.0,2);
                double after=calibrated_error(trial.p,w,val);
                if(after<before){q=std::move(trial.p);++feedback_tiles;before=after;}
                proxy+=before*double(w.size());
            }
        }
        ++rates[q.s.corrections];++widths.at(q.s.bits);
        auto o=ra::bind(q.s,q.dict,q.residual,q.scales,q.codes,q.extra);
        // Per-tile parity on one real (or deterministic lookup-only) input.
        std::vector<float> x(cols,.125f);if(!samples.empty())x=samples.front();
        auto y=execute_float(q,x.data());std::vector<double> xd(x.begin(),x.end());
        auto z=ra::project_float(o,xd,false);double err=0,norm=0;
        for(unsigned j=0;j<rows;++j){double d=y[j]-z[j];err+=d*d;norm+=y[j]*y[j];}
        require(std::sqrt(err/std::max(norm,1e-30))<1e-10,"whole packed parity");
        p.tiles.push_back({r,c,std::move(o)});weights+=w.size();
    }
    auto bytes=ra::save_matrix(p,out);
    std::cout<<"rct_whole_matrix_encoded=yes id="<<s.id<<" tensor="<<s.name<<" weights="<<weights<<" stored_bytes="<<bytes
        <<" bpw="<<8.0*bytes/weights<<" tiles="<<p.tiles.size()<<" feedback_tiles="<<feedback_tiles
        <<" calibration_proxy="<<proxy/weights<<" ops="<<s.ops
        <<" adaptive_error_target="<<target<<" quota2_tiles="<<rates[2]<<" quota8_tiles="<<rates[8]
        <<" quota16_tiles="<<rates[16]<<" quota64_tiles="<<rates[64]
        <<" bits5_tiles="<<widths[5]<<" bits6_tiles="<<widths[6]<<" bits8_tiles="<<widths[8]<<std::endl;
}
static void import_first(const std::vector<Spec>& list,const fs::path& archive,const fs::path& out){
    auto p=ra::load_ffn(archive);
    for(auto role:{ra::Projection::gate,ra::Projection::up,ra::Projection::down}){
        std::string name=role==ra::Projection::gate?"blk.0.ffn_gate.weight":role==ra::Projection::up?"blk.0.ffn_up.weight":"blk.0.ffn_down.weight";
        auto it=std::find_if(list.begin(),list.end(),[&](const Spec& s){return s.name==name;});
        if(it==list.end())continue;
        ra::MatrixProgram m{it->rows,it->cols,it->ops,{}};
        for(const auto& t:p.tiles)if(t.role==role)m.tiles.push_back({t.row,t.col,t.object});
        auto bytes=ra::save_matrix(m,image_path(out,it->id));
        std::cout<<"rct_whole_first_reused=yes tensor="<<name<<" stored_bytes="<<bytes<<std::endl;
    }
}
struct Whole{
    struct Entry{Spec s;ra::MatrixProgram program;std::unique_ptr<ra::ResidentMatrix> gpu;unsigned seen=0;};
    std::vector<Entry> entries;
    std::map<std::string,std::size_t> names;
    std::exception_ptr failure;
    bool audit=true;double max_rel=0;std::uint64_t audit_bytes=0,requests=0,matmuls=0,lookups=0;
    // Group only graph-proven independent projections. Cache the compiled
    // descriptors by matrix identity, not by activation address or model name.
    std::map<std::vector<std::size_t>,std::unique_ptr<ra::ResidentProjectionGroup>> projection_groups;
    std::uint64_t grouped_windows=0,grouped_projections=0,grouped_saved_pairs=0,grouped_shared_tables=0;
    // The measured default on independent dictionaries is faster without
    // grouping. Keep the experimental route available for A/B comparisons.
    bool group_enabled=[](){const auto* v=std::getenv("ROOTS_RCT_GROUPED");return v&&std::string_view(v)=="1";}();
    roots_live_graph_hook hook;
    explicit Whole(const std::vector<Spec>& list,const fs::path& dir):hook{this,check,window,prepare,dispatch,true}{
        std::size_t budget=12ull*1024*1024*1024;
        for(auto& s:list){
            auto p=ra::load_matrix(image_path(dir,s.id));
            require(p.rows==s.rows&&p.cols==s.cols&&p.ops==s.ops,"whole image binding");
            auto gpu=std::make_unique<ra::ResidentMatrix>(p,budget);auto m=gpu->metrics();
            require(m.weight_bytes<=budget&&m.scratch_bytes<=budget-m.weight_bytes,"whole aggregate GPU budget");
            budget-=m.weight_bytes+m.scratch_bytes;names.emplace(s.name,entries.size());
            entries.push_back({s,std::move(p),std::move(gpu),0});
        }
    }
    std::size_t match(const ggml_tensor* t)const{return t?name_index(names,t->src[0]):SIZE_MAX;}
    unsigned verify(ggml_backend_t b,const ggml_tensor* t,std::size_t i){
        auto& e=entries.at(i);auto op=valid_op(e.s,t);
        require(op&&(e.s.ops&op)&&roots_rct_omitted(t->src[0])&&roots_cuda_weight_vmm_backed(t->src[0]->buffer)==0,"whole omitted projection binding");
        auto dev=ggml_backend_get_device(b);
        require(dev&&std::string_view(ggml_backend_dev_name(dev))=="CUDA0","whole native CUDA0");
        auto owned=[&](const ggml_tensor* a){
            while(a&&!a->buffer)a=a->view_src;
            return a&&a->buffer&&ggml_backend_buffer_get_type(a->buffer)==ggml_backend_dev_buffer_type(dev);
        };
        require(owned(t->src[1])&&owned(t)&&t->src[1]->data&&t->data,"whole native device tensors");
        return op;
    }
    static bool check(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n,ggml_tensor* const*,int)noexcept{
        auto& g=*static_cast<Whole*>(u);
        try{
            if(g.failure)return false;
            for(int i=0;i<n;++i){
                auto idx=g.match(nodes[i]);if(idx!=SIZE_MAX)g.verify(b,nodes[i],idx);
                else for(auto* src:nodes[i]->src)require(!roots_rct_omitted(src),"whole unknown omitted consumer");
            }
            return true;
        }catch(...){g.failure=std::current_exception();return false;}
    }
    static bool overlap(const ggml_tensor* a,const ggml_tensor* b){
        if(!a||!b||!a->data||!b->data)return true;
        auto x=reinterpret_cast<std::uintptr_t>(a->data),y=reinterpret_cast<std::uintptr_t>(b->data);
        return x<=y?y-x<ggml_nbytes(a):x-y<ggml_nbytes(b);
    }
    int group_window(ggml_tensor* const* nodes,int n)const{
        if(!group_enabled||audit||n<2)return 1;
        auto* x=nodes[0]->src[1];if(!x)return 1;
        int k=0;
        for(;k<std::min(n,3);++k){
            auto* t=nodes[k];const auto i=match(t);
            if(i==SIZE_MAX||t->src[1]!=x||valid_op(entries[i].s,t)!=1||
                !(entries[i].seen&1)||overlap(x,t))break;
            bool independent=true;
            for(int j=0;j<k;++j){
                if(match(nodes[j])==i||overlap(nodes[j],t))independent=false;
                // Omitted src[0] has no physical weight allocation: it is
                // not read by the packed kernel. Check its dependency identity
                // but never mistake its placeholder address for an activation.
                for(unsigned s=0;s<GGML_MAX_SRC;++s){
                    auto* a=t->src[s];auto* b=nodes[j]->src[s];
                    if(a==nodes[j]||b==t)independent=false;
                    if(s!=0&&((a&&overlap(a,nodes[j]))||(b&&overlap(b,t))))independent=false;
                }
            }
            if(!independent)break;
        }
        return std::max(1,k);
    }
    static int window(void* u,ggml_backend_t,ggml_tensor* const* nodes,int n)noexcept{
        auto& g=*static_cast<Whole*>(u);if(n<=0)return 0;
        if(g.match(nodes[0])!=SIZE_MAX)return g.group_window(nodes,n);
        for(int j=1;j<n;++j)if(g.match(nodes[j])!=SIZE_MAX)return j;return n;
    }
    static bool prepare(void*,ggml_backend_t,ggml_tensor* const*,int)noexcept{return true;}
    static int dispatch(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& g=*static_cast<Whole*>(u);
        try{
            auto i=g.match(nodes[0]);if(i==SIZE_MAX)return 0;
            if(n>1){
                require(n<=3&&g.group_window(nodes,n)==n,"whole independent projection group");
                std::vector<std::size_t> key;
                std::vector<ra::ResidentMatrix*> matrices;
                std::vector<const ra::MatrixProgram*> programs;
                std::array<float*,3> outputs{};
                for(int j=0;j<n;++j){
                    const auto idx=g.match(nodes[j]);require(g.verify(b,nodes[j],idx)==1,"grouped projection binding");
                    auto& e=g.entries[idx];key.push_back(idx);matrices.push_back(e.gpu.get());programs.push_back(&e.program);
                    outputs[j]=static_cast<float*>(nodes[j]->data);
                }
                auto* x=nodes[0]->src[1];
                auto stream=roots_cuda_backend_compute_stream(b);require(stream,"grouped projection stream");
                auto it=g.projection_groups.find(key);
                if(it==g.projection_groups.end()&&g.projection_groups.size()<512)
                    it=g.projection_groups.emplace(key,std::make_unique<ra::ResidentProjectionGroup>(matrices,programs)).first;
                if(it!=g.projection_groups.end()){
                    auto& plan=*it->second;const auto before=plan.launch_pairs_saved();
                    if(plan.matmul(static_cast<const float*>(x->data),outputs.data(),unsigned(x->ne[1]),stream)){
                        ++g.grouped_windows;g.grouped_projections+=n;
                        g.grouped_saved_pairs+=plan.launch_pairs_saved()-before;g.grouped_shared_tables+=plan.shared_tables();
                        g.requests+=n;g.matmuls+=n;return 1;
                    }
                }
                // The scheduler has already assigned this window to the
                // compressed runtime. Never fall through to omitted weights.
                for(int j=0;j<n;++j)if(dispatch(u,b,nodes+j,1)!=1)return -1;
                return 1;
            }
            require(n==1,"whole native isolated window");
            auto* t=nodes[0];auto* x=t->src[1];unsigned op=g.verify(b,t,i);
            auto& e=g.entries[i];auto stream=roots_cuda_backend_compute_stream(b);require(stream,"whole ordered backend stream");
            if(op==1){e.gpu->matmul(static_cast<const float*>(x->data),static_cast<float*>(t->data),unsigned(x->ne[1]),stream);++g.matmuls;}
            else{e.gpu->lookup(static_cast<const int32_t*>(x->data),static_cast<float*>(t->data),unsigned(x->ne[0]),stream);++g.lookups;}
            if(!(e.seen&op)){
                // Exactly one audit per observed operation, outside measured inference.
                require(g.audit,"whole new operation after audit");
                ggml_backend_synchronize(b);
                std::vector<double> ref;
                if(op==1){
                    std::vector<float> a(e.s.cols);ggml_backend_tensor_get(x,a.data(),0,a.size()*sizeof(float));
                    g.audit_bytes+=a.size()*sizeof(float);ref=ra::matrix_project(e.program,a);
                }else{
                    int32_t id=-1;ggml_backend_tensor_get(x,&id,0,sizeof(id));
                    require(id>=0&&unsigned(id)<e.s.rows,"whole lookup audit ID");g.audit_bytes+=sizeof(id);
                    ref=ra::matrix_row(e.program,unsigned(id));
                }
                std::vector<float> y(ref.size());ggml_backend_tensor_get(t,y.data(),0,y.size()*sizeof(float));g.audit_bytes+=y.size()*sizeof(float);
                double err=0,norm=0;for(unsigned j=0;j<y.size();++j){
                    require(std::isfinite(y[j]),"whole native audit finite");double d=y[j]-ref[j];err+=d*d;norm+=ref[j]*ref[j];
                }
                double rel=std::sqrt(err/std::max(norm,1e-30));require(rel<2e-4,"whole native audit parity");g.max_rel=std::max(g.max_rel,rel);
                e.seen|=op;
            }
            ++g.requests;return 1;
        }catch(...){g.failure=std::current_exception();return -1;}
    }
    void decode(llama_context* ctx,std::vector<Token>& x){
        auto prev=roots_live_graph_set(&hook);
        struct Scope{roots_live_graph_hook* prev;~Scope(){roots_live_graph_set(prev);}}scope{prev};
        auto before=requests;
        auto st=llama_decode(ctx,llama_batch_get_one(x.data(),int(x.size())));
        llama_synchronize(ctx);if(failure)std::rethrow_exception(failure);
        require(st==0&&requests>before,"whole native decode");
    }
};
struct Trial {std::vector<Step> steps;double prefill=0,decode=0;};
static Trial trial(llama_model* model,const char* prompt,Whole* native,const Trial* teacher,unsigned steps=12){
    require(steps>=2&&steps<=12,"quality trial step count");
    auto ctx=context(model,nullptr);auto* v=llama_model_get_vocab(model);auto x=tokens(v,prompt);
    require(x.size()<=128,"whole trial prompt");unsigned nv=llama_vocab_n_tokens(v);require(nv&&nv<1000000,"whole vocab");
    auto go=[&](std::vector<Token>& a){if(native)native->decode(ctx.get(),a);else decode_checked(ctx.get(),a,nullptr);};
    Trial r;auto start=Clock::now();go(x);r.prefill=ms(start);
    for(unsigned j=0;j<steps;++j){
        auto* l=llama_get_logits_ith(ctx.get(),-1);require(l,"whole trial logits");
        std::vector<float> logits(l,l+nv);(void)lse(logits);
        Token t=teacher?teacher->steps.at(j).next:Token(top(logits));
        r.steps.push_back({std::move(logits),t});
        if(j+1<steps){x={t};start=Clock::now();go(x);r.decode+=ms(start);}
    }
    return r;
}
static std::size_t free_gpu(){
    require(cudaSetDevice(0)==cudaSuccess&&cudaDeviceSynchronize()==cudaSuccess,"whole GPU synchronize");
    std::size_t free=0,total=0;require(cudaMemGetInfo(&free,&total)==cudaSuccess,"whole GPU memory");return free;
}
static void evaluate(const char* model,const std::vector<Spec>& list,const fs::path& dir){
    std::uint64_t omitted=0,covered=0,archive_bytes=0;
    roots_rct_omit_state state;
    for(auto& s:list){
        require(s.ops,"whole unselected manifest");omitted+=s.bytes;covered+=std::uint64_t(s.rows)*s.cols;
        archive_bytes+=fs::file_size(image_path(dir,s.id));
        state.weights.emplace(s.name,roots_rct_weight_spec{s.rows,s.cols,s.bytes,int(s.type),s.ops});
    }
    const char* prompts[]={"Explain why metal expands when heated.","Give a short example of how a hash table handles collisions.",
        "Describe how a violin produces sound.","Translate to French: The train arrived earlier than expected.",
        "Explain what a transaction rollback does.","How does a refrigerator remove heat?",
        "Give three ways a gardener can conserve water.","Write a short description of a mountain at sunrise."};
    const char* warm="Describe the parts of a small sailboat.";
    const char* policy=std::getenv("ROOTS_RCT_QUALIFICATION");
    const bool quick=policy&&std::string_view(policy)=="quick";
    const unsigned prompt_count=quick?2:8,steps=quick?8:12;
    int candidate_layers=0;
    if(const char* value=std::getenv("ROOTS_RCT_CANDIDATE_GPU_LAYERS")){
        std::size_t used=0;candidate_layers=std::stoi(value,&used);
        require(used==std::strlen(value)&&candidate_layers>=2&&candidate_layers<=256,"RCT candidate placement");
    }
    std::vector<Trial> teacher;double stock_prefill=0,stock_decode=0;
    auto stock_before=free_gpu();auto stock=open_model(model);auto stock_after=free_gpu();
    auto model_bytes=llama_model_size(stock.get()),params=llama_model_n_params(stock.get());
    (void)trial(stock.get(),warm,nullptr,nullptr);
    for(unsigned i=0;i<prompt_count;++i){
        auto t=trial(stock.get(),prompts[i],nullptr,nullptr,steps);stock_prefill+=t.prefill;stock_decode+=t.decode;teacher.push_back(std::move(t));
    }
    stock.reset();
    auto candidate_before=free_gpu();
    std::unique_ptr<llama_model,decltype(&llama_model_free)> candidate(nullptr,llama_model_free);
    {auto prev=roots_rct_omit_set(&state);
        struct Restore{roots_rct_omit_state* p;~Restore(){roots_rct_omit_set(p);}}restore{prev};
        candidate=open_model(model,candidate_layers);}
    auto candidate_after=free_gpu();
    require(state.allocations==list.size()&&state.skipped==list.size()&&state.omitted_bytes==omitted&&state.skipped_bytes==omitted,
        "whole omitted loader coverage");
    // Full qualification retains the deliberate unbacked-kernel failure
    // test. Quick quality measures logits without executing a known-invalid graph.
    if(!quick){auto ctx=context(candidate.get(),nullptr);auto x=tokens(llama_model_get_vocab(candidate.get()),"Test.");
        auto status=llama_decode(ctx.get(),llama_batch_get_one(x.data(),int(x.size())));llama_synchronize(ctx.get());
        require(status!=0,"whole omission must fail closed without hook");}
    std::shared_ptr<ra::BatchWorkspace> quality_workspace;
    auto holder=[&]{ra::BatchBuildScope scope(quality_workspace);return std::make_unique<Whole>(list,dir);}();
    auto& native=*holder;auto ready=free_gpu();
    if(quick){native.audit=false;for(auto& e:native.entries)e.seen=e.s.ops;}
    auto warm_run=trial(candidate.get(),warm,&native,nullptr);
    (void)warm_run;
    for(auto& e:native.entries)require(e.seen==e.s.ops,"whole native audit coverage");
    native.audit=false;auto start_requests=native.requests,start_matmuls=native.matmuls,start_lookups=native.lookups;
    std::uint64_t replay0=0,d2d0=0,packed_gpu=0,scratch=0;
    for(auto& e:native.entries){auto m=e.gpu->metrics();replay0+=m.graph_replays;d2d0+=m.d2d_bytes;packed_gpu+=m.weight_bytes;scratch+=m.scratch_bytes;}
    unsigned count=0,correct=0;double kl=0,nll=0,prefill=0,decode=0;
    for(unsigned i=0;i<prompt_count;++i){
        auto t=trial(candidate.get(),prompts[i],&native,&teacher[i],steps);prefill+=t.prefill;decode+=t.decode;
        for(unsigned j=0;j<t.steps.size();++j){
            const auto& a=teacher[i].steps[j].logits;const auto& b=t.steps[j].logits;
            double za=lse(a),zb=lse(b);auto token=unsigned(teacher[i].steps[j].next);
            ++count;correct+=top(a)==top(b);nll+=(zb-b[token])-(za-a[token]);
            for(unsigned k=0;k<a.size();++k)kl+=std::exp(double(a[k])-za)*(double(a[k])-za-double(b[k])+zb);
        }
    }
    std::uint64_t replays=0,d2d=0;
    for(auto& e:native.entries){auto m=e.gpu->metrics();replays+=m.graph_replays;d2d+=m.d2d_bytes;}
    require(count==prompt_count*steps&&native.requests>start_requests&&std::isfinite(kl)&&std::isfinite(nll),"whole measured decoder");
    auto agreement=double(correct)/count,mean_kl=kl/count,delta=nll/count;
    bool qualified=agreement>=.72&&mean_kl<=.40&&delta<=.55;
    auto signed_delta=[](std::size_t a,std::size_t b){return std::int64_t(a)-std::int64_t(b);};
    std::cout<<std::setprecision(10)<<"rct_whole_validated=yes full_decoder_execution=yes exact_model_file_bytes="<<fs::file_size(model)
        <<" original_model_bytes="<<model_bytes<<" original_parameters="<<params<<" selected_matrices="<<list.size()
        <<" compressed_parameters="<<covered<<" parameter_coverage="<<double(covered)/params
        <<" omitted_original_bytes="<<omitted<<" skipped_original_reads="<<state.skipped_bytes
        <<" unbacked_virtual_bytes="<<state.reserved_bytes<<" original_selected_physical_bytes=0"
        <<" remaining_stock_logical_bytes="<<(model_bytes>=omitted?model_bytes-omitted:0)
        <<" archive_bytes="<<archive_bytes<<" packed_gpu_bytes="<<packed_gpu<<" scratch_bytes="<<scratch
        <<" compressed_bpw="<<8.0*archive_bytes/covered<<" combined_logical_weight_bytes="<<(model_bytes>=omitted?model_bytes-omitted:0)+archive_bytes
        <<" stock_load_vram_delta="<<signed_delta(stock_before,stock_after)
        <<" omitted_model_vram_delta="<<signed_delta(candidate_before,candidate_after)
        <<" combined_model_vram_delta="<<signed_delta(candidate_before,ready)
        <<" no_hook_rejection="<<(quick?"not_requested":"yes")<<" quality_policy="<<(quick?"quick":"full")<<" projection_audit="<<(quick?"not_requested":"full")<<" teacher_tokens="<<count<<" top1_agreement="<<agreement<<" mean_kl="<<mean_kl
        <<" teacher_nll_delta="<<delta<<" quality_qualified="<<(qualified?"yes":"no")
        <<" native_matmuls="<<native.matmuls-start_matmuls<<" native_lookups="<<native.lookups-start_lookups
        <<" graph_replays="<<replays-replay0<<" d2d_bytes="<<d2d-d2d0<<" audit_host_bytes="<<native.audit_bytes
        <<" measured_native_host_activation_bytes=0 max_audit_relative_error="<<native.max_rel
        <<" stock_prefill_ms="<<stock_prefill<<" compressed_prefill_ms="<<prefill
        <<" stock_decode_tps="<<1000.0*prompt_count*(steps-1)/stock_decode<<" compressed_decode_tps="<<1000.0*prompt_count*(steps-1)/decode<<std::endl;
    // Free-running decoder smoke test, not a claim that its generated text is useful.
    auto generated=trial(candidate.get(),"Explain what a tree needs to grow.",&native,nullptr);
    require(generated.steps.size()==12,"whole free running smoke");
    std::cout<<"rct_whole_free_running=yes tokens="<<generated.steps.size()<<" quality_qualified="<<(qualified?"yes":"no")<<std::endl;
}
int main(int argc,char** argv)try{
    require(argc>=2,"usage: rct-whole-probe capture model candidates dir | encode model selected id acts out | import-first selected rff1 dir | test model selected dir");
    std::string mode=argv[1];
    if(mode=="encode"){
        require(argc==7,"whole encode args");auto list=specs(argv[3]);unsigned id=unsigned(std::stoul(argv[4]));
        auto it=std::find_if(list.begin(),list.end(),[&](const Spec& s){return s.id==id;});require(it!=list.end(),"whole matrix ID");
        encode(argv[2],*it,argv[5],argv[6]);return 0;
    }
    if(mode=="import-first"){require(argc==5,"whole import args");import_first(specs(argv[2]),argv[3],argv[4]);return 0;}
    require(argc==5&&(mode=="capture"||mode=="test"),"whole mode args");
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_WARN||l==GGML_LOG_LEVEL_ERROR)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    if(mode=="capture")capture(argv[2],argv[3],argv[4]);else evaluate(argv[2],specs(argv[3]),argv[4]);return 0;
}catch(const std::exception& e){std::cerr<<"rct-whole-probe: "<<e.what()<<'\n';return 1;}
