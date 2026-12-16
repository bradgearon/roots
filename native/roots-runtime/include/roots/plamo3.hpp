#pragma once
// PLaMo-3 graph lowering into the existing Roots typed assembly.
// Weights are resident registered ranges. Scratch and KV buffers are
// reused, local attention has a mirrored bounded ring, and only the
// current embedding row and logits cross the host boundary.
#include "roots/plamo-tokenizer.hpp"
#include "roots/projection.hpp"
#include <chrono>
#include <functional>
#include <span>
#include "../../../rax-reference/prompt-memo.h"
#include <numbers>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
namespace roots::runtime {
namespace plamo {
namespace mem=roots::memory;
inline void need(bool b,std::string_view m){if(!b)throw std::invalid_argument(std::string(m));}
class Metadata {
    const gguf_context* g_;
public:
    explicit Metadata(const GgufDirectory& d):g_(d.metadata()){}
    int64_t key(const std::string& s)const{return gguf_find_key(g_,s.c_str());}
    uint32_t u32(const std::string& s,uint32_t def=UINT32_MAX)const{
        auto i=key(s);if(i<0){need(def!=UINT32_MAX,"missing metadata "+s);return def;}
        need(gguf_get_kv_type(g_,i)==GGUF_TYPE_UINT32,"metadata integer "+s);return gguf_get_val_u32(g_,i);
    }
    float f32(const std::string& s,float def)const{
        auto i=key(s);if(i<0)return def;
        need(gguf_get_kv_type(g_,i)==GGUF_TYPE_FLOAT32,"metadata float "+s);
        auto f=gguf_get_val_f32(g_,i);need(std::isfinite(f),"nonfinite metadata "+s);return f;
    }
    std::string str(const std::string& s,std::string def={})const{
        auto i=key(s);if(i<0)return def;
        need(gguf_get_kv_type(g_,i)==GGUF_TYPE_STRING,"metadata string "+s);return gguf_get_val_str(g_,i);
    }
    std::vector<uint32_t> layers(const std::string& s,unsigned n,uint32_t def=UINT32_MAX)const{
        auto i=key(s);
        if(i<0||gguf_get_kv_type(g_,i)!=GGUF_TYPE_ARRAY)return std::vector<uint32_t>(n,u32(s,def));
        need(gguf_get_arr_type(g_,i)==GGUF_TYPE_UINT32&&gguf_get_arr_n(g_,i)==n,"per-layer metadata "+s);
        auto* p=static_cast<const uint32_t*>(gguf_get_arr_data(g_,i));return {p,p+n};
    }
    std::vector<bool> windows(unsigned n,unsigned window)const{
        std::vector<bool> flags(n,false);if(!window)return flags;
        const std::string name="plamo3.attention.sliding_window_pattern";auto i=key(name);
        if(i>=0&&gguf_get_kv_type(g_,i)==GGUF_TYPE_ARRAY){
            need(gguf_get_arr_n(g_,i)==n,"SWA layer count");
            if(gguf_get_arr_type(g_,i)==GGUF_TYPE_BOOL){
                auto* p=static_cast<const bool*>(gguf_get_arr_data(g_,i));for(unsigned j=0;j<n;++j)flags[j]=p[j];
            }else if(gguf_get_arr_type(g_,i)==GGUF_TYPE_UINT32){
                auto* p=static_cast<const uint32_t*>(gguf_get_arr_data(g_,i));for(unsigned j=0;j<n;++j){need(p[j]<=1,"SWA flag");flags[j]=p[j]!=0;}
            }else throw std::invalid_argument("SWA pattern array type");
        }else{
            auto period=u32(name,8);for(unsigned j=0;j<n;++j)flags[j]=period==0||(j+1)%period!=0;
        }
        return flags;
    }
};
struct Config{
    uint32_t dim,layers,head,context,window,orig;
    float eps,base,local_base,factor,attn_factor,beta_fast,beta_slow;
    std::string scaling;
    std::vector<uint32_t> heads,kv,ff;
    std::vector<bool> local;
    Config(const GgufDirectory& model,unsigned requested){
        need(model.architecture()=="plamo3","expected native plamo3 GGUF");
        Metadata m(model);
        dim=m.u32("plamo3.embedding_length");layers=m.u32("plamo3.block_count");
        need(dim&&dim<=8192&&layers&&layers<=64,"PLaMo dimension/layer limit");
        heads=m.layers("plamo3.attention.head_count",layers);
        kv=m.layers("plamo3.attention.head_count_kv",layers,heads.front());
        ff=m.layers("plamo3.feed_forward_length",layers);
        need(heads.front()>0,"PLaMo head count");
        head=m.u32("plamo3.attention.key_length",dim/heads.front());
        need(head&&head<=256&&head%2==0&&m.u32("plamo3.attention.value_length",head)==head&&
            m.u32("plamo3.attention.key_length_swa",head)==head&&m.u32("plamo3.attention.value_length_swa",head)==head&&
            m.u32("plamo3.rope.dimension_count",head)==head&&m.u32("plamo3.rope.dimension_count_swa",head)==head,"PLaMo full-head RoPE geometry");
        auto trained=m.u32("plamo3.context_length");
        need(requested>=8&&requested<=8192&&requested<=trained,"PLaMo context limit (8..8192, model bounded)");context=requested;
        window=m.u32("plamo3.attention.sliding_window",0);local=m.windows(layers,window);
        eps=m.f32("plamo3.attention.layer_norm_rms_epsilon",1e-6f);
        base=m.f32("plamo3.rope.freq_base",10000);local_base=m.f32("plamo3.rope.freq_base_swa",10000);
        scaling=m.str("plamo3.rope.scaling.type","linear");
        factor=m.f32("plamo3.rope.scaling.factor",1);if(scaling=="none")factor=1;
        orig=m.u32("plamo3.rope.scaling.original_context_length",trained);
        attn_factor=m.f32("plamo3.rope.scaling.attn_factor",1);
        beta_fast=m.f32("plamo3.rope.scaling.yarn_beta_fast",32);beta_slow=m.f32("plamo3.rope.scaling.yarn_beta_slow",1);
        need((scaling=="none"||scaling=="linear"||scaling=="yarn")&&eps>0&&base>1&&local_base>1&&factor>=1&&factor<=65536&&orig&&attn_factor>0&&beta_fast>beta_slow&&beta_slow>0,"PLaMo RoPE configuration");
        need(m.f32("plamo3.rope.scaling.yarn_log_multiplier",0)==0,"unsupported PLaMo YaRN log multiplier");
        for(unsigned i=0;i<layers;++i)need(heads[i]&&heads[i]<=64&&kv[i]&&kv[i]<=heads[i]&&heads[i]%kv[i]==0&&ff[i]&&ff[i]<=32768,"PLaMo per-layer dimensions");
        // No approximate interpretation of extra transformed weights.
        need(m.key("prism.hadamard.weight_blocks")<0,"transformed GGUF requires its native lowering");
    }
    std::vector<float> rope(unsigned position,bool sliding,unsigned repeat)const{
        const float theta=sliding?local_base:base,scale=sliding?1.f:1.f/factor;
        const float corr0=std::max(0.f,std::floor(float(head)*std::log(float(orig)/(beta_fast*2.f*std::numbers::pi_v<float>))/(2.f*std::log(theta))));
        const float corr1=std::min(float(head-1),std::ceil(float(head)*std::log(float(orig)/(beta_slow*2.f*std::numbers::pi_v<float>))/(2.f*std::log(theta))));
        const bool yarn=scaling=="yarn";
        const float magnitude=attn_factor*(yarn?1.f+0.1f*std::log(1.f/scale):1.f);
        std::vector<float> table(size_t(repeat)*head);
        float angle=float(position),step=std::pow(theta,-2.f/float(head));
        for(unsigned j=0;j<head/2;++j){
            float mix=yarn?1.f-std::clamp((float(j)-corr0)/std::max(0.001f,corr1-corr0),0.f,1.f):0.f;
            float t=angle*(scale*(1-mix)+mix),c=std::cos(t)*magnitude,s=std::sin(t)*magnitude;
            for(unsigned i=0;i<repeat;++i){table[size_t(i)*head+2*j]=c;table[size_t(i)*head+2*j+1]=s;}
            angle*=step;
        }
        return table;
    }
};
struct Ref {isa::view v;mixed::Binding b;};
inline Ref slice(Ref r,uint64_t byte_offset,isa::dtype type,uint64_t rows,uint64_t cols,bool vector=false){
    need(rows&&cols&&rows<=isa::max_work/cols,"PLaMo view shape");
    auto n=isa::storage_bytes(type,rows*cols);mem::check_range(r.v.address.bytes,byte_offset,n);
    r.v={{r.b.object,r.v.address.offset+byte_offset,n},type,uint8_t(vector?1:2),vector?std::array<uint64_t,4>{cols,0,0,0}:std::array<uint64_t,4>{rows,cols,0,0}};
    (void)r.v.elements();return r;
}
class Buffers{
    mem::fabric& f_;std::string endpoint_;std::vector<mem::address> owned_;
public:
    uint64_t bytes=0;
    Buffers(mem::fabric& f,std::string ep):f_(f),endpoint_(std::move(ep)){}
    ~Buffers(){for(auto a:owned_)try{f_.release(a);}catch(...){}}
    Ref make(isa::dtype type,uint64_t rows,uint64_t cols,bool writable=true,bool vector=false,const std::string& endpoint={}){
        need(rows&&cols&&rows<=isa::max_work/cols,"PLaMo buffer geometry");
        auto n=isa::storage_bytes(type,rows*cols),aligned=(n+3)/4*4;
        auto a=f_.allocate(endpoint.empty()?endpoint_:endpoint,endpoint.empty()?aligned:n);
        try{owned_.push_back(a);}catch(...){f_.release(a);throw;}
        bytes+=aligned;
        mixed::Binding b{a.registration_id,a,n,writable};
        return slice({{{b.object,0,n},type,2,{rows,cols,0,0}},b},0,type,rows,cols,vector);
    }
};
class Stage{
    mixed::Program p_;std::vector<mixed::Binding> b_;isa::program pending_;
    uint16_t bind(isa::program& p,const Ref& r){
        if(std::none_of(b_.begin(),b_.end(),[&](auto& x){return x.object==r.b.object;}))b_.push_back(r.b);
        for(size_t j=0;j<p.registers.size();++j)if(isa::same_view(p.registers[j],r.v))return uint16_t(j);
        p.registers.push_back(r.v);return uint16_t(p.registers.size()-1);
    }
    void flush(){
        if(pending_.code.empty())return;
        p_.push_back(mixed::Tensor{std::move(pending_),true});pending_=isa::program{};
    }
public:
    void emit(isa::op op,const Ref& dst,const Ref& src,std::optional<Ref> weight={},float imm=0){
        // Keep small nonprojection operators in one native program rather
        // than a separate mixed dependency graph and fabric lease each.
        if(pending_.registers.size()+3>isa::max_registers||pending_.code.size()>=64)flush();
        auto& p=pending_;p.work_budget=isa::max_program_work;
        auto d=bind(p,dst),a=bind(p,src),b=weight?bind(p,*weight):isa::none;
        p.code.push_back({op,d,a,b,imm});
    }
    void project(const Ref& dst,const Ref& input,const Ref& weight){
        flush();auto t=weight.v.type;
        emit(isa::is_quantized(t)?isa::op::matmul_quantized:t==isa::dtype::f16?isa::op::matmul_f16_weight:isa::op::matmul_f32_t,dst,input,weight);flush();
    }
    void run(Runtime& rt,mem::fabric& f,mixed::TensorProvider& provider){
        flush();
        // This graph is generated locally in explicit program order. The
        // mixed DAG planner is useful for independent mesh reads and moves,
        // but rebuilding its hazard graph for every transformer token
        // duplicates the provider's checked tensor lowering. Preserve
        // serial order and the native provider's geometry/binding checks.
        (void)rt;
        for(const auto& op:p_){
            const auto& t=std::get<mixed::Tensor>(op);
            auto bindings=mixed::tensor_bindings(t,b_);
            if(!provider.supports(t,bindings))throw std::invalid_argument("PLaMo ordered tensor provider");
            provider.execute(f,t,bindings);
        }
    }
};
class Model {
    const GgufDirectory& dir_;
    Config c_;
    mem::fabric& owner_;mixed::TensorProvider& provider_;
    Runtime runtime_;Buffers buffers_;
    std::function<std::string(isa::dtype,uint64_t)> weight_endpoint_;
    GgufDirectory::Tensor embedding_;
    std::optional<Ref> embedding_resident_;
    Ref output_,final_norm_;
    struct Layer{Ref attn_norm,qkv,q_norm,k_norm,out,post_attn,ff_norm,up,down,post_ff,keys,values;uint32_t ring,stride;std::vector<std::array<Ref,2>> extra_kv;};
    std::vector<Layer> layer_;
    Ref hidden_,norm_,qkv_,attn_,projected_,up_,gate_,logits_,prob_,rope_global_,rope_local_;
    unsigned maxheads_=0,maxff_=0,maxqkv_=0;
    std::vector<unsigned> positions_;
    struct BatchRange{unsigned lane,offset,count;};
    static const Ref& key_ref(const Layer& l,unsigned lane){return lane?l.extra_kv.at(lane-1)[0]:l.keys;}
    static const Ref& value_ref(const Layer& l,unsigned lane){return lane?l.extra_kv.at(lane-1)[1]:l.values;}
    unsigned batch_=1;
    uint64_t kv_bytes_=0;
    bool reference_attention_=false;
    std::vector<float> attention_scores_;
    double attention_ms_=0;
    std::function<void(unsigned,unsigned)> projection_memo_hint_;
    static std::string name(unsigned i,std::string_view s){return "blk."+std::to_string(i)+"."+std::string(s);}
    std::string norm_name(unsigned i,std::string_view s)const{
        auto n=name(i,s);if(dir_.contains(n))return n;return n+".weight";
    }
    Ref weight(const std::string& name,uint64_t rows,uint64_t cols){
        auto t=dir_.matrix(name);need(t.rows==rows&&t.cols==cols,"weight geometry "+name);
        auto endpoint=weight_endpoint_?weight_endpoint_(t.type,cols):std::string{};
        auto r=buffers_.make(t.type,rows,cols,false,false,endpoint);dir_.load(owner_,r.b.base,name);return r;
    }
    Ref norm_weight(const std::string& name,uint32_t dim){
        auto t=dir_.matrix(name);
        need(t.rows==1&&t.cols==dim&&(t.type==isa::dtype::f32||t.type==isa::dtype::f16),"normalization weight "+name);
        auto r=buffers_.make(isa::dtype::f32,1,dim,false,true);
        if(t.type==isa::dtype::f32)dir_.load(owner_,r.b.base,name);
        else{std::vector<unsigned char> raw(t.bytes);std::vector<float> x(dim);dir_.read(t,0,raw.data(),raw.size());for(unsigned j=0;j<dim;++j)x[j]=isa::read_f16(raw.data(),j);owner_.upload(r.b.base,x.data(),x.size()*4);}
        return r;
    }
    static Ref f(Ref r,uint64_t rows,uint64_t cols,uint64_t offset=0){return slice(r,offset*4,isa::dtype::f32,rows,cols);}
    void embedding(uint32_t token,unsigned row_index){
        need(token<embedding_.rows,"token outside embedding");
        auto bytes=isa::storage_bytes(embedding_.type,embedding_.cols);
        std::vector<unsigned char> row(mem::host_size(bytes));std::vector<float> x(c_.dim);
        if(embedding_resident_)owner_.download(mem::fabric::offset(embedding_resident_->b.base,uint64_t(token)*bytes),row.data(),row.size());
        else dir_.read(embedding_,uint64_t(token)*bytes,row.data(),row.size());
        for(unsigned j=0;j<c_.dim;++j)x[j]=embedding_.type==isa::dtype::f32?isa::read_f32(row.data(),j):
            embedding_.type==isa::dtype::f16?isa::read_f16(row.data(),j):isa::read_quantized(embedding_.type,row.data(),j);
        owner_.upload(mem::fabric::offset(hidden_.b.base,uint64_t(row_index)*c_.dim*4),x.data(),x.size()*4);
    }
    // Keep Q/K normalization, RoPE, causal KV updates and GQA within
    // one checked Fabric lease per layer. The arithmetic follows the
    // existing tensor assembly reference: sequential FP32 reductions,
    // explicit rounding, identical ring slots, no context-sized copies.
    void attention(unsigned i,unsigned count,unsigned offset,unsigned lane){
        auto& l=layer_[i];const unsigned h=c_.head,nq=c_.heads[i],nk=c_.kv[i],qw=nq*h,kw=nk*h,qkvw=qw+2*kw;
        const auto rope=c_.local[i]?rope_local_:rope_global_;
        const std::array<Ref,7> refs{f(qkv_,count,qkvw,uint64_t(offset)*qkvw),l.q_norm,l.k_norm,
            f(rope,count,maxheads_*h,uint64_t(offset)*maxheads_*h),key_ref(l,lane),value_ref(l,lane),f(attn_,count,qw,uint64_t(offset)*qw)};
        std::vector<mem::fabric::native_binding> req;req.reserve(refs.size());
        for(unsigned j=0;j<refs.size();++j){
            const auto& r=refs[j];const bool write=j==0||j>=4;
            need(!write||r.b.writable,"attention destination");
            mem::check_range(r.b.extent,r.v.address.offset,r.v.address.bytes);
            req.push_back({mem::fabric::offset(r.b.base,r.v.address.offset),r.v.address.bytes,write});
        }
        owner_.with_allocations(req,[&](const auto& spans){
            std::array<unsigned char*,7> ptr{};
            for(unsigned j=0;j<ptr.size();++j){
                const auto& span=spans[j];
                auto* data=span.data->direct_host_destination(span.offset,span.length);
                // Legacy direct-Vulkan provider uses coherent mapped
                // memory for nonprojection operators; the elastic owner
                // normally binds these buffers in ordinary RAM.
                if(!data)data=span.data->mapped_write(span.offset,span.length);
                ptr[j]=static_cast<unsigned char*>(data);
                need(ptr[j]!=nullptr,"attention mapped binding");
            }
            struct Finish{
                const std::vector<mem::fabric::native_span>& spans;
                ~Finish(){for(unsigned j:{0u,4u,5u,6u})spans[j].data->finish_mapped_write();}
            } finish{spans};
            using isa::read_f32;using isa::write_f32;using isa::rounded;
            auto norm_rope=[&](unsigned char* row,const unsigned char* weight,const unsigned char* rotation){
                float sum=0;
                for(unsigned j=0;j<h;++j){auto x=read_f32(row,j);sum=rounded(sum+rounded(x*x));}
                const float inv=rounded(1.f/std::sqrt(rounded(rounded(sum/float(h))+c_.eps)));
                for(unsigned j=0;j<h;++j)write_f32(row,j,rounded(rounded(read_f32(row,j)*inv)*read_f32(weight,j)));
                for(unsigned j=0;j<h/2;++j){
                    const auto x=read_f32(row,j),y=read_f32(row,j+h/2);
                    const auto a=read_f32(rotation,2*j),b=read_f32(rotation,2*j+1);
                    write_f32(row,j,rounded(rounded(x*a)-rounded(y*b)));
                    write_f32(row,j+h/2,rounded(rounded(x*b)+rounded(y*a)));
                }
            };
            const float scale=1.f/std::sqrt(float(h));
            for(unsigned token=0;token<count;++token){
                auto* q=ptr[0]+uint64_t(token)*qkvw*4;
                auto* k=q+uint64_t(qw)*4;auto* v=k+uint64_t(kw)*4;
                const auto* rotation=ptr[3]+uint64_t(token)*maxheads_*h*4;
                for(unsigned j=0;j<nq;++j)norm_rope(q+uint64_t(j)*h*4,ptr[1],rotation+uint64_t(j)*h*4);
                for(unsigned j=0;j<nk;++j)norm_rope(k+uint64_t(j)*h*4,ptr[2],rotation+uint64_t(j)*h*4);
                const unsigned pos=positions_[lane]+token,slot=pos%l.ring,active=std::min(pos+1,l.ring),begin=(pos+1-active)%l.ring;
                const size_t row_bytes=size_t(h)*4;
                for(unsigned j=0;j<nk;++j){
                    const uint64_t at=(uint64_t(j)*l.stride+slot)*row_bytes;
                    std::memcpy(ptr[4]+at,k+j*row_bytes,row_bytes);
                    std::memcpy(ptr[5]+at,v+j*row_bytes,row_bytes);
                    if(l.stride==2*l.ring){
                        std::memcpy(ptr[4]+at+uint64_t(l.ring)*row_bytes,k+j*row_bytes,row_bytes);
                        std::memcpy(ptr[5]+at+uint64_t(l.ring)*row_bytes,v+j*row_bytes,row_bytes);
                    }
                }
                attention_scores_.resize(active);
                for(unsigned j=0;j<nq;++j){
                    const uint64_t at=(uint64_t(j/(nq/nk))*l.stride+begin)*row_bytes;
                    const auto* keys=ptr[4]+at;const auto* values=ptr[5]+at;
                    const auto* query=q+j*row_bytes;
                    auto* target=ptr[6]+(uint64_t(token)*qw+uint64_t(j)*h)*4;
                    float mx=-std::numeric_limits<float>::infinity();
                    for(unsigned z=0;z<active;++z){
                        float acc=0;const auto* key=keys+z*row_bytes;
                        for(unsigned u=0;u<h;++u)acc=std::fma(read_f32(query,u),read_f32(key,u),acc);
                        const float score=rounded(acc*scale);attention_scores_[z]=score;mx=std::max(mx,score);
                    }
                    float total=0;
                    // Evaluate each exp only once, retaining the original
                    // FP32 reduction and division boundaries.
                    for(auto& score:attention_scores_){score=std::exp(rounded(score-mx));total=rounded(total+score);}
                    for(auto& score:attention_scores_)score=rounded(score/total);
#ifdef __aarch64__
                    // SIMD across independent output channels, not across
                    // the reduction dimension. Each lane preserves the
                    // original causal FMA order.
                    unsigned u=0;
                    for(;u+4<=h;u+=4){
                        float32x4_t acc=vdupq_n_f32(0);
                        for(unsigned z=0;z<active;++z){
                            float32x4_t row;std::memcpy(&row,values+z*row_bytes+u*4,16);
                            acc=vfmaq_n_f32(acc,row,attention_scores_[z]);
                        }
                        std::memcpy(target+u*4,&acc,16);
                    }
#else
                    unsigned u=0;
#endif
                    for(;u<h;++u){
                        float acc=0;
                        for(unsigned z=0;z<active;++z)acc=std::fma(attention_scores_[z],read_f32(values+z*row_bytes,u),acc);
                        write_f32(target,u,acc);
                    }
                }
            }
        });
    }
    // Layer-major prefill: four weight projections for a whole token
    // batch. Attention still visits each token in causal order, preserving
    // the same per-layer ring and the same Roots assembly operations.
    void layer_step(unsigned i,unsigned count,std::span<const BatchRange> ranges){
        auto& l=layer_[i];const auto h=c_.head,nq=c_.heads[i],nk=c_.kv[i],ff=c_.ff[i],d=c_.dim;
        const unsigned qw=nq*h,kw=nk*h,qkvw=qw+2*kw;
        auto norm=f(norm_,count,d),hidden=f(hidden_,count,d),out=f(projected_,count,d);
        auto rope=c_.local[i]?rope_local_:rope_global_;
        Stage before;
        before.emit(isa::op::rmsnorm,norm,hidden,l.attn_norm,c_.eps);
        before.project(f(qkv_,count,qkvw),norm,l.qkv);
        before.run(runtime_,owner_,provider_);
        auto attention_start=std::chrono::steady_clock::now();
        if(!reference_attention_){for(auto range:ranges)attention(i,range.count,range.offset,range.lane);}
        else{
        for(unsigned token=0;token<count;++token){
            uint64_t qoffset=uint64_t(token)*qkvw,roffset=uint64_t(token)*maxheads_*h;
            auto q=f(qkv_,nq,h,qoffset),k=f(qkv_,nk,h,qoffset+qw),v=f(qkv_,nk,h,qoffset+qw+kw);
            Stage s;
            s.emit(isa::op::rmsnorm,q,q,l.q_norm,c_.eps);s.emit(isa::op::rmsnorm,k,k,l.k_norm,c_.eps);
            s.emit(isa::op::rope_split,q,q,f(rope,nq,h,roffset));s.emit(isa::op::rope_split,k,k,f(rope,nk,h,roffset));
            const unsigned pos=positions_[0]+token;
            const unsigned slot=pos%l.ring,active=std::min(pos+1,l.ring),begin=(pos+1-active)%l.ring;
            for(unsigned j=0;j<nk;++j){
                uint64_t base=uint64_t(j)*l.stride,offset=(base+slot)*h;
                auto ks=f(k,1,h,uint64_t(j)*h),vs=f(v,1,h,uint64_t(j)*h);
                s.emit(isa::op::copy,f(l.keys,1,h,offset),ks);s.emit(isa::op::copy,f(l.values,1,h,offset),vs);
                if(l.stride==2*l.ring){
                    s.emit(isa::op::copy,f(l.keys,1,h,offset+uint64_t(l.ring)*h),ks);
                    s.emit(isa::op::copy,f(l.values,1,h,offset+uint64_t(l.ring)*h),vs);
                }
            }
            for(unsigned j=0;j<nq;++j){
                uint64_t at=(uint64_t(j/(nq/nk))*l.stride+begin)*h;
                auto keys=f(l.keys,active,h,at),values=f(l.values,active,h,at);
                auto p=f(prob_,1,active),query=f(q,1,h,uint64_t(j)*h);
                auto target=f(attn_,1,h,uint64_t(token)*qw+uint64_t(j)*h);
                s.emit(isa::op::matmul_f32_t,p,query,keys);
                s.emit(isa::op::scale,p,p,{},1.f/std::sqrt(float(h)));
                s.emit(isa::op::softmax,p,p);
                s.emit(isa::op::matmul_f32,target,p,values);
            }
            s.run(runtime_,owner_,provider_);
        }
        }
        attention_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-attention_start).count();
        Stage after;
        after.project(out,f(attn_,count,qw),l.out);
        after.emit(isa::op::rmsnorm,out,out,l.post_attn,c_.eps);
        after.emit(isa::op::add,hidden,hidden,out);
        after.emit(isa::op::rmsnorm,norm,hidden,l.ff_norm,c_.eps);
        after.project(f(up_,count,2*ff),norm,l.up);
        // The gate/up halves are contiguous within each token row.
        for(unsigned token=0;token<count;++token){
            uint64_t offset=uint64_t(token)*2*ff;
            auto gate=f(gate_,1,ff,uint64_t(token)*ff);
            after.emit(isa::op::silu,gate,f(up_,1,ff,offset));
            after.emit(isa::op::mul,gate,gate,f(up_,1,ff,offset+ff));
        }
        after.project(out,f(gate_,count,ff),l.down);
        after.emit(isa::op::rmsnorm,out,out,l.post_ff,c_.eps);
        after.emit(isa::op::add,hidden,hidden,out);
        after.run(runtime_,owner_,provider_);
    }
public:
    Model(const GgufDirectory& dir,mem::fabric& owner,const std::string& endpoint,mixed::TensorProvider& provider,unsigned context,size_t vocab,
          unsigned batch_limit=32,std::function<std::string(isa::dtype,uint64_t)> weight_endpoint={},bool reference_attention=false,unsigned lanes=1):
        dir_(dir),c_(dir,context),owner_(owner),provider_(provider),buffers_(owner,endpoint),weight_endpoint_(std::move(weight_endpoint)),embedding_(dir.matrix("token_embd.weight")){
        need(lanes>=1&&lanes<=8&&(!reference_attention||lanes==1),"PLaMo sequence capacity");
        positions_.resize(lanes);
        reference_attention_=reference_attention;
        const auto d=c_.dim,h=c_.head;
        need(embedding_.cols==d&&embedding_.rows==vocab&&vocab<=262144,"PLaMo vocabulary/embedding geometry");
        if(dir_.contains("output.weight"))output_=weight("output.weight",vocab,d);
        else{embedding_resident_=weight("token_embd.weight",vocab,d);output_=*embedding_resident_;}
        final_norm_=norm_weight("output_norm.weight",d);
        for(unsigned i=0;i<c_.layers;++i){
            auto nq=c_.heads[i],nk=c_.kv[i],ff=c_.ff[i],qw=nq*h,kw=nk*h;
            maxheads_=std::max(maxheads_,nq);maxff_=std::max(maxff_,ff);maxqkv_=std::max(maxqkv_,qw+2*kw);
            Layer l;
            l.attn_norm=norm_weight(name(i,"attn_norm.weight"),d);
            l.qkv=weight(name(i,"attn_qkv.weight"),qw+2*kw,d);
            l.q_norm=norm_weight(name(i,"attn_q_norm.weight"),h);
            l.k_norm=norm_weight(name(i,"attn_k_norm.weight"),h);
            l.out=weight(name(i,"attn_output.weight"),d,qw);
            l.post_attn=norm_weight(norm_name(i,"post_attention_norm"),d);
            l.ff_norm=norm_weight(name(i,"ffn_norm.weight"),d);
            l.up=weight(name(i,"ffn_up.weight"),2*ff,d);
            l.down=weight(name(i,"ffn_down.weight"),d,ff);
            l.post_ff=norm_weight(norm_name(i,"post_ffw_norm"),d);
            l.ring=c_.local[i]?std::min(c_.window,c_.context):c_.context;
            l.stride=l.ring<c_.context?2*l.ring:l.ring;
            l.keys=buffers_.make(isa::dtype::f32,uint64_t(nk)*l.stride,h);
            l.values=buffers_.make(isa::dtype::f32,uint64_t(nk)*l.stride,h);
            kv_bytes_+=uint64_t(lanes)*(l.keys.b.extent+l.values.b.extent);
            for(unsigned lane=1;lane<lanes;++lane)l.extra_kv.push_back({
                buffers_.make(isa::dtype::f32,uint64_t(nk)*l.stride,h),
                buffers_.make(isa::dtype::f32,uint64_t(nk)*l.stride,h)});
            layer_.push_back(std::move(l));
        }
        batch_=std::min(batch_limit,c_.context);need(batch_&&batch_<=2048,"PLaMo microbatch limit");
        auto alloc=[&](uint64_t n){return buffers_.make(isa::dtype::f32,1,n);};
        auto batched=[&](uint64_t n){return alloc(uint64_t(batch_)*n);};
        hidden_=batched(d);norm_=batched(d);projected_=batched(d);qkv_=batched(maxqkv_);attn_=batched(maxheads_*h);
        up_=batched(2*maxff_);gate_=batched(maxff_);logits_=alloc(vocab*lanes);prob_=alloc(c_.context);
        rope_global_=batched(maxheads_*h);rope_local_=batched(maxheads_*h);
    }
    const Config& config()const{return c_;}
    uint64_t resident_bytes()const{return buffers_.bytes;}uint64_t kv_bytes()const{return kv_bytes_;}
    unsigned sequence_capacity()const{return unsigned(positions_.size());}
    unsigned position(unsigned lane=0)const{return positions_.at(lane);}
    // Compact full sequence state: only valid rows, in chronological
    // order per layer/head. No stale KV from earlier requests, pointers,
    // sampled answer bodies, or context-sized zero padding.
    bool checkpoint_possible(unsigned pos,unsigned lane=0)const{
        if(lane>=positions_.size()||!pos||pos>positions_[lane])return false;
        for(auto& l:layer_){
            unsigned first=pos>l.ring?pos-l.ring:0;
            unsigned oldest=positions_[lane]>l.ring?positions_[lane]-l.ring:0;
            if(first<oldest)return false;
        }
        return true;
    }
    size_t checkpoint_bytes(unsigned pos,bool logits)const{
        if(!pos||pos>c_.context)return 0;
        uint64_t bytes=8+(logits?embedding_.rows*4:0);
        for(unsigned i=0;i<c_.layers;++i)
            bytes+=uint64_t(std::min(pos,layer_[i].ring))*c_.kv[i]*c_.head*8;
        return mem::host_size(bytes);
    }
    bool checkpoint_valid(unsigned pos,const unsigned char* state,size_t bytes,bool* logits=nullptr)const{
        if(!state||bytes<8)return false;
        uint32_t header[2];std::memcpy(header,state,8);
        if(header[0]!=pos||header[1]>1||checkpoint_bytes(pos,header[1]!=0)!=bytes)return false;
        if(logits)*logits=header[1]!=0;
        return true;
    }
    size_t save_checkpoint(unsigned pos,unsigned char* state,size_t bytes,const std::vector<float>* logits=nullptr,unsigned lane=0){
        if(!checkpoint_possible(pos,lane)||bytes!=checkpoint_bytes(pos,logits!=nullptr)||
           !state||(logits&&(pos!=positions_[lane]||logits->size()!=embedding_.rows)))return 0;
        uint32_t header[2]{pos,logits?1u:0u};std::memcpy(state,header,8);
        size_t at=8;const uint64_t row_bytes=uint64_t(c_.head)*4;
        for(unsigned i=0;i<c_.layers;++i){
            const auto& l=layer_[i];const unsigned active=std::min(pos,l.ring),first=(pos-active)%l.ring;
            for(const auto* ref:{&key_ref(l,lane),&value_ref(l,lane)})for(unsigned j=0;j<c_.kv[i];++j){
                const uint64_t base=uint64_t(j)*l.stride;
                const unsigned n=std::min(active,l.ring-first);
                owner_.download(mem::fabric::offset(ref->b.base,(base+first)*row_bytes),state+at,mem::host_size(n*row_bytes));at+=n*row_bytes;
                if(active>n){
                    owner_.download(mem::fabric::offset(ref->b.base,base*row_bytes),state+at,mem::host_size((active-n)*row_bytes));at+=(active-n)*row_bytes;
                }
            }
        }
        if(logits){std::memcpy(state+at,logits->data(),logits->size()*4);at+=logits->size()*4;}
        return at;
    }
    // A saved KV state can be sliced to an earlier exact prefix only
    // while every required row is still retained in every layer.
    bool reusable_checkpoint(unsigned stored,unsigned pos)const noexcept{
        if(!pos||pos>stored||stored>c_.context)return false;
        for(auto& l:layer_)
            if(pos<stored&&stored>l.ring)return false;
        return true;
    }
    bool restore_checkpoint_prefix(unsigned stored,unsigned pos,const unsigned char* state,size_t bytes,std::vector<float>& logits,unsigned lane=0){
        if(lane>=positions_.size())return false;
        bool has_logits=false;
        if(!reusable_checkpoint(stored,pos)||!checkpoint_valid(stored,state,bytes,&has_logits))return false;
        const bool terminal=has_logits&&stored==pos;
        // Validate the terminal logit payload before altering any live KV.
        logits.clear();
        if(terminal){
            logits.resize(embedding_.rows);std::memcpy(logits.data(),state+bytes-logits.size()*4,logits.size()*4);
            if(std::any_of(logits.begin(),logits.end(),[](float x){return !std::isfinite(x);}))return false;
        }
        size_t at=8;const uint64_t row_bytes=uint64_t(c_.head)*4;
        for(unsigned i=0;i<c_.layers;++i){
            const auto& l=layer_[i];const unsigned active=std::min(pos,l.ring),first=(pos-active)%l.ring;
            const unsigned saved=std::min(stored,l.ring);
            for(const auto* ref:{&key_ref(l,lane),&value_ref(l,lane)})for(unsigned j=0;j<c_.kv[i];++j){
                const uint64_t base=uint64_t(j)*l.stride;
                auto upload=[&](unsigned slot,unsigned n){
                    if(!n)return;
                    auto count=mem::host_size(n*row_bytes);
                    owner_.upload(mem::fabric::offset(ref->b.base,(base+slot)*row_bytes),state+at,count);
                    if(l.stride==2*l.ring)owner_.upload(mem::fabric::offset(ref->b.base,(base+slot+l.ring)*row_bytes),state+at,count);
                    at+=count;
                };
                const auto n=std::min(active,l.ring-first);upload(first,n);upload(0,active-n);
                at+=mem::host_size(uint64_t(saved-active)*row_bytes);
            }
        }
        positions_[lane]=pos;
        return at+(has_logits?embedding_.rows*4:0)==bytes;
    }
    bool restore_checkpoint(unsigned pos,const unsigned char* state,size_t bytes,std::vector<float>& logits,unsigned lane=0){
        return restore_checkpoint_prefix(pos,pos,state,bytes,logits,lane);
    }
    void reset(unsigned lane=0){positions_.at(lane)=0;} // stale KV rows are never selected by the new sequence.
    using LayerProgress=std::function<void(unsigned,unsigned)>;
    void projection_memo_hint(std::function<void(unsigned,unsigned)> fn){projection_memo_hint_=std::move(fn);}
    unsigned batch_capacity()const{return batch_;}
    double attention_ms()const{return attention_ms_;}
    std::vector<float> step(uint32_t token,bool logits=true,const LayerProgress& progress={}){
        return advance(std::span<const uint32_t>(&token,1),logits,progress);
    }
    struct SequenceInput{unsigned lane;std::span<const uint32_t> tokens;bool logits=true;};
    // All lanes share the immutable weights and projection scratch. Tokens
    // are flattened for GEMM, but each lane owns distinct position and KV.
    // Only the final hidden row of lanes requesting logits is projected.
    std::vector<std::vector<float>> advance_many(std::span<const SequenceInput> inputs,const LayerProgress& progress={},unsigned decode_prefix=UINT32_MAX){
        need(!inputs.empty()&&inputs.size()<=positions_.size(),"PLaMo sequence batch");
        unsigned count=0,seen=0;
        std::vector<BatchRange> ranges;ranges.reserve(inputs.size());
        for(auto& in:inputs){
            need(in.lane<positions_.size()&&!(seen&(1u<<in.lane))&&!in.tokens.empty()&&
                 in.tokens.size()<=batch_-count&&in.tokens.size()<=c_.context-positions_[in.lane],"PLaMo context or batch exhausted");
            seen|=1u<<in.lane;
            ranges.push_back({in.lane,count,unsigned(in.tokens.size())});
            count+=unsigned(in.tokens.size());
        }
        need(decode_prefix==UINT32_MAX||decode_prefix<=count,"projection decode prefix");
        struct ClearHint{std::function<void(unsigned,unsigned)>& fn;~ClearHint(){if(fn)fn(0,0);}} clear_hint{projection_memo_hint_};
        if(projection_memo_hint_&&decode_prefix!=UINT32_MAX)projection_memo_hint_(count,decode_prefix);
        for(size_t j=0;j<inputs.size();++j){
            auto& in=inputs[j];auto range=ranges[j];
            for(unsigned i=0;i<range.count;++i){
                auto row=range.offset+i;embedding(in.tokens[i],row);
                auto rg=c_.rope(positions_[in.lane]+i,false,maxheads_),rl=c_.rope(positions_[in.lane]+i,true,maxheads_);
                auto offset=uint64_t(row)*maxheads_*c_.head*4;
                owner_.upload(mem::fabric::offset(rope_global_.b.base,offset),rg.data(),rg.size()*4);
                owner_.upload(mem::fabric::offset(rope_local_.b.base,offset),rl.data(),rl.size()*4);
            }
        }
        for(unsigned i=0;i<c_.layers;++i){
            layer_step(i,count,ranges);
            if(progress)progress(i+1,c_.layers);
        }
        for(auto range:ranges)positions_[range.lane]+=range.count;
        std::vector<std::vector<float>> result(inputs.size());
        std::vector<size_t> output_indices;
        Stage s;
        for(size_t j=0;j<inputs.size();++j)if(inputs[j].logits){
            auto range=ranges[j];
            auto last=f(hidden_,1,c_.dim,uint64_t(range.offset+range.count-1)*c_.dim);
            auto norm=f(norm_,1,c_.dim,uint64_t(output_indices.size())*c_.dim);
            s.emit(isa::op::rmsnorm,norm,last,final_norm_,c_.eps);
            output_indices.push_back(j);
        }
        if(output_indices.empty())return result;
        const uint64_t rows=embedding_.rows,cols=c_.dim,m=output_indices.size();
        if(projection_memo_hint_&&decode_prefix!=UINT32_MAX){
            unsigned eligible=0;
            for(auto j:output_indices)if(ranges[j].offset+ranges[j].count<=decode_prefix)++eligible;
            projection_memo_hint_(unsigned(m),eligible);
        }
        auto type=output_.v.type;auto row_bytes=isa::storage_bytes(type,cols);
        if(weight_endpoint_||rows<=16384){
            s.project(f(logits_,m,rows),f(norm_,m,cols),output_);
        }else{
            // Preserve bounded direct-Vulkan descriptors for the legacy
            // reference provider. The elastic provider above handles its
            // own largest-fit row chunks with a shared multi-lane input.
            for(uint64_t j=0;j<m;++j)for(uint64_t first=0;first<rows;first+=16384){
                auto n=std::min<uint64_t>(16384,rows-first);
                s.project(f(logits_,1,n,j*rows+first),f(norm_,1,cols,j*cols),slice(output_,first*row_bytes,type,n,cols));
            }
        }
        s.run(runtime_,owner_,provider_);
        for(size_t j=0;j<m;++j){
            auto& out=result[output_indices[j]];out.resize(rows);
            owner_.download(mem::fabric::offset(logits_.b.base,j*rows*4),out.data(),out.size()*4);
            need(std::all_of(out.begin(),out.end(),[](float x){return std::isfinite(x);}),"PLaMo nonfinite logits");
        }
        return result;
    }
    std::vector<float> advance(std::span<const uint32_t> tokens,bool logits=true,const LayerProgress& progress={},unsigned decode_prefix=UINT32_MAX){
        const SequenceInput in{0,tokens,logits};
        auto out=advance_many(std::span<const SequenceInput>(&in,1),progress,decode_prefix);
        return std::move(out.front());
    }
};
struct Completion{std::string text;std::vector<uint32_t> prompt_tokens,tokens;double prefill_ms=0,decode_ms=0,tokenize_ms=0,first_token_ms=0;unsigned decoded=0,prefill_tokens_reused=0;bool stopped=false;double cache_restore_ms=0,cache_save_ms=0,persist_ms=0;};
struct CompletionProgress {
    const char* phase;
    size_t completed,total;
    unsigned layers_completed,layers_total;
};
using ProgressCallback=std::function<void(const CompletionProgress&)>;
using TextCallback=std::function<void(std::string_view)>;
class Session {
    GgufDirectory dir_;PlamoTokenizer tokenizer_;Model model_;
    using Memo=roots::rax2::prompt::MultiMemo;
    std::unique_ptr<Memo> prefixes_,complete_prompts_;
    uint64_t prompt_hits_=0,checkpoint_revision_=0;
    std::function<void(const roots::rax2::prompt::Memo&)> persist_;
    void capture(Memo& memo,const std::vector<int32_t>& ids,unsigned pos,const std::vector<float>* logits=nullptr,unsigned lane=0){
        if(!model_.checkpoint_possible(pos,lane))return;
        try{
            const auto bytes=model_.checkpoint_bytes(pos,logits!=nullptr);
            if(memo.touch_exact(ids,pos,bytes))return;
            if(memo.prepare(ids,pos,bytes,logits!=nullptr)){
                if(memo.commit(model_.save_checkpoint(pos,memo.write_data(),bytes,logits,lane),checkpoint_revision_+1)){
                    ++checkpoint_revision_;if(persist_)persist_(*memo.selected());
                }
            }
        }catch(const std::bad_alloc&){memo.clear();}
    }
    size_t restore_longest(const std::vector<int32_t>& ids,std::vector<float>& logits,unsigned lane,size_t already=0){
        if(!prefixes_)return 0;
        auto usable=[&](size_t stored,size_t pos){return model_.reusable_checkpoint(unsigned(stored),unsigned(pos));};
        auto a=prefixes_->match_shared(ids,false,usable);
        auto b=complete_prompts_->match_shared(ids,true,usable);
        auto* entry=b>=a?complete_prompts_->selected():prefixes_->selected();
        auto count=std::max(a,b);
        if(count<=already||!entry)return 0;
        if(model_.restore_checkpoint_prefix(unsigned(entry->prefix_size()),unsigned(count),entry->data(),entry->state_size(),logits,lane)&&
            (count<ids.size()||!logits.empty())){++prompt_hits_;return count;}
        return 0;
    }
    static size_t common_prefix(const std::vector<int32_t>& a,const std::vector<int32_t>& b){
        size_t i=0,end=std::min(a.size(),b.size());
        while(i<end&&a[i]==b[i])++i;
        return i;
    }
public:
    Session(const std::filesystem::path& path,mem::fabric& f,const std::string& endpoint,mixed::TensorProvider& provider,unsigned context,unsigned batch_limit=32,
            std::function<std::string(isa::dtype,uint64_t)> weight_endpoint={},bool reference_attention=false,unsigned lanes=1):
        dir_(path),tokenizer_(dir_),model_(dir_,f,endpoint,provider,context,tokenizer_.size(),batch_limit,std::move(weight_endpoint),reference_attention,lanes){}
    Model& model(){return model_;}const PlamoTokenizer& tokenizer()const{return tokenizer_;}
    void check_source()const{dir_.check_source();}
    void enable_prompt_memo(size_t bytes){
        prefixes_=std::make_unique<Memo>(bytes/3);
        complete_prompts_=std::make_unique<Memo>(bytes-bytes/3);
    }
    uint64_t prompt_hits()const{return prompt_hits_;}
    uint64_t checkpoint_revision()const{return checkpoint_revision_;}
    template<class F> void visit_checkpoints(F&& fn,uint64_t after=0)const{
        if(!prefixes_)return;
        std::vector<const roots::rax2::prompt::Memo*> entries;
        prefixes_->visit([&](const auto& x){if(x.revision()>after)entries.push_back(&x);});
        const size_t split=entries.size();
        complete_prompts_->visit([&](const auto& x){if(x.revision()>after)entries.push_back(&x);});
        // Complete prompts have priority over partial prefixes when the
        // archive compacts. Write older entries before newer entries.
        std::reverse(entries.begin(),entries.begin()+split);
        std::reverse(entries.begin()+split,entries.end());
        for(auto* x:entries)fn(*x);
    }
    size_t prompt_memo_bytes()const{return prefixes_?prefixes_->bytes()+complete_prompts_->bytes():0;}
    void on_checkpoint(std::function<void(const roots::rax2::prompt::Memo&)> f){persist_=std::move(f);}
    bool import_checkpoint(const std::vector<int32_t>& ids,size_t count,const unsigned char* data,size_t bytes){
        bool logits=false;
        if(!prefixes_||count>UINT32_MAX||!model_.checkpoint_valid(unsigned(count),data,bytes,&logits))return false;
        auto& memo=logits?*complete_prompts_:*prefixes_;
        if(!memo.prepare(ids,count,bytes,logits))return false;
        std::memcpy(memo.write_data(),data,bytes);return memo.commit(bytes);
    }
    using BatchTextCallback=std::function<void(size_t,std::string_view)>;
    using BatchDoneCallback=std::function<void(size_t,const Completion&)>;
    // Independent greedy sequences, packed together at every projection.
    // Do not join sentences into a single translation prompt: each has
    // its own causal attention, EOS, prompt checkpoints and output.
    std::vector<Completion> complete_many(std::span<const std::string> prompts,std::span<const unsigned> limits,
            const BatchTextCallback& text_callback={},const BatchDoneCallback& done={}){
        using clock=std::chrono::steady_clock;
        const size_t n=prompts.size();
        need(n&&n<=model_.sequence_capacity()&&n==limits.size()&&n<=model_.batch_capacity(),"completion batch size");
        if(n==1){
            auto result=complete(prompts[0],limits[0],{},[&](std::string_view text){if(text_callback)text_callback(0,text);});
            if(done)done(0,result);
            return {std::move(result)};
        }
        struct Lane{std::vector<int32_t> ids;std::vector<float> logits;size_t pos=0,header=0;uint32_t next=0;bool finished=false;clock::time_point decode_start{};};
        std::vector<Lane> lanes(n);std::vector<Completion> results(n);
        const auto started=clock::now();
        auto ms=[](auto begin){return std::chrono::duration<double,std::milli>(clock::now()-begin).count();};
        for(size_t i=0;i<n;++i){
            auto& r=results[i];auto& l=lanes[i];auto start=clock::now();
            r.prompt_tokens=tokenizer_.encode(prompts[i],true,true);r.tokenize_ms=ms(start);
            need(limits[i]&&limits[i]<=1024&&!r.prompt_tokens.empty()&&r.prompt_tokens.size()<model_.config().context&&
                 limits[i]<=model_.config().context-r.prompt_tokens.size(),"completion context or token limit");
            l.ids.assign(r.prompt_tokens.begin(),r.prompt_tokens.end());model_.reset(unsigned(i));start=clock::now();
            if(prefixes_){
                constexpr std::string_view marker="<|plamo:tag|>input",msg="<|plamo:msg|>";
                auto at=prompts[i].find(marker);
                if(at!=std::string::npos)at=prompts[i].find(msg,at+marker.size());
                if(at!=std::string::npos){
                    auto h=tokenizer_.encode(std::string_view(prompts[i]).substr(0,at+msg.size()),true,true);
                    if(h.size()<l.ids.size()&&std::equal(h.begin(),h.end(),r.prompt_tokens.begin()))l.header=h.size();
                }
                auto count=restore_longest(l.ids,l.logits,unsigned(i));
                if(count){l.pos=count;r.prefill_tokens_reused=unsigned(count);}
                else{model_.reset(unsigned(i));l.logits.clear();}
            }
            r.cache_restore_ms=ms(start);
        }
        std::vector<Model::SequenceInput> inputs;
        std::vector<size_t> indices,pending;
        auto finish=[&](size_t i){
            auto& l=lanes[i];if(l.finished)return;l.finished=true;
            results[i].decode_ms=ms(l.decode_start);
            if(done)done(i,results[i]);
        };
        auto ready=[&](size_t i){
            auto& l=lanes[i];
            if(l.decode_start==clock::time_point{}){
                results[i].prefill_ms=ms(started);
                l.decode_start=clock::now();
            }
        };
        // A large all-prefill barrier held every lane until the longest
        // prompt was ready. Schedule short remaining prompts first, and
        // pack a decode token from each ready lane into the same projection
        // as a bounded slice of unfinished prefill. This is a latency policy,
        // not a smaller allocation or context; each lane still uses its
        // own positions, KV and greedy stopping conditions.
        constexpr size_t first_prefill_budget=32,streaming_prefill_budget=16;
        for(;;){
            inputs.clear();indices.clear();pending.clear();
            for(size_t i=0;i<n;++i){
                auto& l=lanes[i];auto& r=results[i];if(l.finished)continue;
                if(l.pos<l.ids.size()){
                    // A neighbor may have created a new reusable checkpoint
                    // during the preceding packed projection. Restore it
                    // before allocating more work to this lane.
                    if(prefixes_){
                        auto t=clock::now();
                        auto count=restore_longest(l.ids,l.logits,unsigned(i),l.pos);
                        if(count>l.pos){r.prefill_tokens_reused+=unsigned(count-l.pos);l.pos=count;}
                        r.cache_restore_ms+=ms(t);
                    }
                    if(l.pos<l.ids.size()){pending.push_back(i);continue;}
                }
                ready(i);
                need(!l.logits.empty(),"missing sequence logits");
                auto next=uint32_t(std::max_element(l.logits.begin(),l.logits.end())-l.logits.begin());
                if(tokenizer_.stop(next)){r.stopped=true;finish(i);continue;}
                r.tokens.push_back(next);r.text+=tokenizer_.piece(next);
                if(auto marker=r.text.find("<|plamo:");marker!=std::string::npos){r.text.resize(marker);r.stopped=true;finish(i);continue;}
                if(r.tokens.size()==1)r.first_token_ms=ms(started);
                if(text_callback)text_callback(i,r.text);
                if(r.tokens.size()==limits[i]){finish(i);continue;}
                l.next=next;
                inputs.push_back({unsigned(i),std::span<const uint32_t>(&l.next,1),true});
                indices.push_back(i);
            }
            const size_t decode_count=inputs.size();
            // Once only one unfinished prompt remains, with no other
            // sequence decoding, there is no streaming lane to protect.
            size_t budget=model_.batch_capacity()-decode_count;
            if(decode_count)budget=std::min(budget,streaming_prefill_budget);
            else if(pending.size()>1)budget=std::min(budget,first_prefill_budget);
            std::stable_sort(pending.begin(),pending.end(),[&](size_t a,size_t b){
                return lanes[a].ids.size()-lanes[a].pos<lanes[b].ids.size()-lanes[b].pos;
            });
            for(auto i:pending){
                if(!budget)break;
                auto& l=lanes[i];auto& r=results[i];
                const size_t count=std::min(l.ids.size()-l.pos,budget);
                // If another scheduled prompt will produce a usable shared
                // prefix, defer this lane instead of projecting those rows
                // twice. The next iteration can restore its checkpoint.
                bool shared=false;
                if(prefixes_)for(size_t j=decode_count;j<inputs.size();++j){
                    auto& lead=lanes[indices[j]];
                    const auto end=lead.pos+inputs[j].tokens.size();
                    auto common=std::min(common_prefix(l.ids,lead.ids),end);
                    if(common==l.ids.size()&&!(common==lead.ids.size()&&end==common))--common;
                    if(common>l.pos&&common-l.pos>=4&&model_.reusable_checkpoint(unsigned(end),unsigned(common))){
                        const auto bytes=model_.checkpoint_bytes(unsigned(end),end==lead.ids.size());
                        const auto cap=end==lead.ids.size()?complete_prompts_->limit():prefixes_->limit();
                        if(bytes+end*sizeof(int32_t)<=cap){shared=true;break;}
                    }
                }
                if(shared)continue;
                inputs.push_back({unsigned(i),std::span<const uint32_t>(r.prompt_tokens).subspan(l.pos,count),l.pos+count==l.ids.size()});
                indices.push_back(i);budget-=count;
            }
            if(inputs.empty())break;
            auto out=model_.advance_many(inputs,{},unsigned(decode_count));
            for(size_t j=0;j<inputs.size();++j){
                auto i=indices[j];auto& l=lanes[i];auto& r=results[i];l.logits=std::move(out[j]);
                if(j<decode_count){++r.decoded;continue;}
                const auto first=l.pos;l.pos+=inputs[j].tokens.size();
                if(prefixes_){
                    auto t=clock::now();
                    for(size_t p=8;p<=l.pos&&p<l.ids.size();p*=2)if(p>first)capture(*prefixes_,l.ids,unsigned(p),nullptr,unsigned(i));
                    if(l.header>first&&l.header<=l.pos&&(l.header<8||(l.header&(l.header-1))!=0))
                        capture(*prefixes_,l.ids,unsigned(l.header),nullptr,unsigned(i));
                    if(l.pos==l.ids.size())capture(*complete_prompts_,l.ids,unsigned(l.pos),&l.logits,unsigned(i));
                    else capture(*prefixes_,l.ids,unsigned(l.pos),nullptr,unsigned(i));
                    r.cache_save_ms+=ms(t);
                }
                if(l.pos==l.ids.size())ready(i);
            }
        }
        return results;
    }
    Completion complete(const std::string& prompt,unsigned limit,const ProgressCallback& progress={},const TextCallback& text_callback={}){
        auto notify=[&](const char* phase,size_t done,size_t total,unsigned layer=0,unsigned layers=0){
            if(progress)progress({phase,done,total,layer,layers});
        };
        using clock=std::chrono::steady_clock;
        notify("tokenizing",0,0);auto tokenize_start=clock::now();
        Completion r;r.prompt_tokens=tokenizer_.encode(prompt,true,true);
        r.tokenize_ms=std::chrono::duration<double,std::milli>(clock::now()-tokenize_start).count();
        need(limit&&limit<=1024&&!r.prompt_tokens.empty()&&r.prompt_tokens.size()<model_.config().context&&limit<=model_.config().context-r.prompt_tokens.size(),"completion context or token limit");
        model_.reset();std::vector<float> logits;
        auto start=clock::now();
        std::vector<int32_t> ids(r.prompt_tokens.begin(),r.prompt_tokens.end());
        // Save the exact stable translation template boundary in addition
        // to geometric prefixes. Verify token equality because unigram
        // segmentation can otherwise merge across a textual boundary.
        size_t header_tokens=0;
        if(prefixes_){
            constexpr std::string_view input="<|plamo:tag|>input",msg="<|plamo:msg|>";
            const auto marker=prompt.find(input);
            const auto at=marker==std::string::npos?std::string::npos:prompt.find(msg,marker+input.size());
            if(at!=std::string::npos){
                auto header=tokenizer_.encode(std::string_view(prompt).substr(0,at+msg.size()),true,true);
                if(header.size()<ids.size()&&std::equal(header.begin(),header.end(),r.prompt_tokens.begin()))
                    header_tokens=header.size();
            }
        }
        size_t reused=0;
        if(prefixes_){
            reused=restore_longest(ids,logits,0);
            if(reused)r.prefill_tokens_reused=unsigned(reused);
            else{model_.reset();logits.clear();}
        }
        r.cache_restore_ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        notify("prefill",reused,r.prompt_tokens.size());
        for(size_t i=reused;i<r.prompt_tokens.size();){
            auto n=std::min<size_t>(model_.batch_capacity(),r.prompt_tokens.size()-i);
            Model::LayerProgress layers;
            if(progress)layers=[&](unsigned done,unsigned total){notify("prefill",i,r.prompt_tokens.size(),done,total);};
            logits=model_.advance(std::span<const uint32_t>(r.prompt_tokens).subspan(i,n),i+n==r.prompt_tokens.size(),layers,0);
            const auto first=i;i+=n;
            if(prefixes_){
                auto began=clock::now();
                // Take geometric checkpoints from already-computed KV,
                // with no extra prompt split or repeated model execution.
                for(size_t pos=8;pos<=i&&pos<ids.size();pos*=2)
                    if(pos>first)capture(*prefixes_,ids,unsigned(pos));
                if(header_tokens>first&&header_tokens<=i&&(header_tokens<8||(header_tokens&(header_tokens-1))!=0))
                    capture(*prefixes_,ids,unsigned(header_tokens));
                if(i==ids.size())capture(*complete_prompts_,ids,unsigned(i),&logits);
                else capture(*prefixes_,ids,unsigned(i));
                r.cache_save_ms+=std::chrono::duration<double,std::milli>(clock::now()-began).count();
            }
            notify("prefill",i,r.prompt_tokens.size());
        }
        r.prefill_ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        start=clock::now();
        notify("decode",0,limit);
        for(unsigned i=0;i<limit;++i){
            auto next=uint32_t(std::max_element(logits.begin(),logits.end())-logits.begin());
            if(tokenizer_.stop(next)){r.stopped=true;break;}
            r.tokens.push_back(next);r.text+=tokenizer_.piece(next);
            if(auto marker=r.text.find("<|plamo:");marker!=std::string::npos){r.text.resize(marker);r.stopped=true;break;}
            if(r.tokens.size()==1)r.first_token_ms=r.prefill_ms+std::chrono::duration<double,std::milli>(clock::now()-start).count();
            if(text_callback)text_callback(r.text);
            notify("decode",r.tokens.size(),limit);
            if(i+1==limit)break;
            Model::LayerProgress layers;
            if(progress)layers=[&](unsigned done,unsigned total){notify("decode",r.tokens.size(),limit,done,total);};
            logits=model_.step(next,true,layers);++r.decoded;
        }
        r.decode_ms=std::chrono::duration<double,std::milli>(clock::now()-start).count();
        notify("complete",r.tokens.size(),limit);return r;
    }
};
inline std::string translation_prompt(std::string_view text,std::string_view target,std::string_view source={}){
    auto lang=[](std::string_view v){return v.size()>=2&&v.size()<=16&&std::all_of(v.begin(),v.end(),[](char c){return (c>='a'&&c<='z')||(c>='A'&&c<='Z')||c=='-';});};
    need(lang(target)&&(source.empty()||lang(source))&&text.find("<|plamo:")==std::string_view::npos,"translation language or embedded control marker");
    std::string p="<|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input";
    if(!source.empty())p+="<|plamo:key|>lang<|plamo:val|>"+std::string(source);
    p+="<|plamo:msg|>"+std::string(text)+"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>"+std::string(target)+"<|plamo:msg|>";return p;
}
}
}
