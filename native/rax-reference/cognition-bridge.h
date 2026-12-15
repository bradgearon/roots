#pragma once
// Opt-in capture at real scheduler window boundaries. Read only backed,
// contiguous FP32 activations, never quantized or omitted weight tensors.
#include "cognition-trace.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstring>
#include <limits>
#include <utility>

namespace roots::rax2::cognition {
namespace bridges {
inline constexpr std::uint64_t file_cap=64ull*1024*1024;
inline constexpr std::uint64_t tensor_cap=2ull*1024*1024;
inline constexpr std::uint32_t record_cap=4096;
// Distinct from the global runtime need() to avoid GGML ADL collisions.
inline void bridge_require(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
template<class T> inline void write(std::ostream& out,const T* p,std::size_t n){
    out.write(reinterpret_cast<const char*>(p),std::streamsize(n*sizeof(T)));bridge_require(bool(out),"bridge write");
}
template<class T> inline void read(std::istream& in,T* p,std::size_t n){
    bridge_require(bool(in.read(reinterpret_cast<char*>(p),std::streamsize(n*sizeof(T)))),"truncated bridge record");
}
struct Tensor{
    std::uint32_t slot{};
    std::array<std::int64_t,4> shape{};
    std::vector<float> values;
};
inline std::size_t elements(const std::array<std::int64_t,4>& shape){
    std::uint64_t n=1;
    for(auto v:shape){bridge_require(v>0&&std::uint64_t(v)<=tensor_cap/4/n,"bridge tensor extent");n*=std::uint64_t(v);}
    return std::size_t(n);
}
struct Record{
    std::uint32_t op{};
    std::array<std::int32_t,GGML_MAX_OP_PARAMS/sizeof(std::int32_t)> params{};
    std::string name;
    std::vector<Tensor> inputs;
    Tensor output;
};
inline bool allowed(ggml_op op) noexcept{
    return op==GGML_OP_ADD||op==GGML_OP_MUL||op==GGML_OP_DIV||
        op==GGML_OP_SCALE||op==GGML_OP_RMS_NORM||op==GGML_OP_GLU;
}
inline bool shape_matches(const Tensor& a,const Tensor& b){return a.shape==b.shape;}
inline void validate(const Record& r){
    bridge_require(allowed(ggml_op(r.op))&&r.name.size()<=255&&r.output.slot&&
        r.inputs.size()>=1&&r.inputs.size()<=2,"unsupported bridge operation");
    auto tensor=[](const Tensor& t){
        bridge_require(t.slot&&elements(t.shape)==t.values.size(),"bridge value extent");
        for(auto v:t.values)bridge_require(std::isfinite(v),"nonfinite bridge activation");
    };
    tensor(r.output);for(const auto& t:r.inputs)tensor(t);
    const auto& a=r.inputs[0];const auto& y=r.output;
    const auto op=ggml_op(r.op);
    if(op==GGML_OP_ADD||op==GGML_OP_MUL||op==GGML_OP_DIV){
        bridge_require(r.inputs.size()==2&&shape_matches(a,y),"binary bridge geometry");
        for(unsigned j=0;j<4;++j)bridge_require(y.shape[j]%r.inputs[1].shape[j]==0,"binary broadcast geometry");
    }else if(op==GGML_OP_SCALE||op==GGML_OP_RMS_NORM){
        bridge_require(r.inputs.size()==1&&shape_matches(a,y),"unary bridge geometry");
        float parameter=0;std::memcpy(&parameter,r.params.data(),sizeof(float));
        bridge_require(std::isfinite(parameter)&&(op!=GGML_OP_RMS_NORM||parameter>0),"bridge scalar parameter");
    }else{
        bridge_require(r.params[0]==GGML_GLU_OP_SWIGLU||r.params[0]==GGML_GLU_OP_GEGLU,"unsupported GLU variant");
        bridge_require(r.params[1]==0||r.params[1]==1,"invalid GLU ordering");
        if(r.inputs.size()==2)bridge_require(shape_matches(a,y)&&shape_matches(r.inputs[1],y),"two-input GLU geometry");
        else{
            bridge_require(a.shape[0]==2*y.shape[0],"split GLU width");
            for(unsigned j=1;j<4;++j)bridge_require(a.shape[j]==y.shape[j],"split GLU geometry");
        }
    }
}
inline std::uint64_t bytes(const Tensor& t){return 4+32+4ull*t.values.size();}
inline std::uint64_t bytes(const Record& r){
    std::uint64_t n=12+sizeof(r.params)+r.name.size()+bytes(r.output);
    for(const auto& t:r.inputs)n+=bytes(t);return n;
}
inline void store(std::ostream& out,const Tensor& t){
    write(out,&t.slot,1);write(out,t.shape.data(),4);write(out,t.values.data(),t.values.size());
}
inline void store(std::ostream& out,const Record& r){
    validate(r);const std::uint32_t h[]={r.op,std::uint32_t(r.inputs.size()),std::uint32_t(r.name.size())};
    write(out,h,3);write(out,r.params.data(),r.params.size());write(out,r.name.data(),r.name.size());
    for(const auto& t:r.inputs)store(out,t);store(out,r.output);
}
inline Tensor load_tensor(std::istream& in){
    Tensor t;read(in,&t.slot,1);read(in,t.shape.data(),4);
    t.values.resize(elements(t.shape));read(in,t.values.data(),t.values.size());return t;
}
inline Record load(std::istream& in){
    Record r;std::uint32_t h[3];read(in,h,3);
    bridge_require(allowed(ggml_op(h[0]))&&h[1]>=1&&h[1]<=2&&h[2]<=255,"bridge record header");
    r.op=h[0];read(in,r.params.data(),r.params.size());r.name.resize(h[2]);read(in,r.name.data(),r.name.size());
    for(unsigned i=0;i<h[1];++i)r.inputs.push_back(load_tensor(in));
    r.output=load_tensor(in);validate(r);return r;
}
inline bool capture_enabled() noexcept{
    auto* t=active;return t&&t->intervention.bridges&&t->prompt_tokens&&t->position==t->prompt_tokens-1;
}
inline bool accessible(const ggml_tensor* t,ggml_backend_t b) noexcept{
    if(!t||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)||!t->buffer||!t->data)return false;
    const auto n=ggml_nbytes(t);
    if(!n||n>tensor_cap)return false;
    if(!ggml_backend_buffer_is_host(t->buffer)&&
        ggml_backend_buffer_get_type(t->buffer)!=ggml_backend_dev_buffer_type(ggml_backend_get_device(b)))return false;
    const auto base=reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(t->buffer));
    const auto address=reinterpret_cast<std::uintptr_t>(t->data);
    const auto extent=ggml_backend_buffer_get_size(t->buffer);
    return base&&address>=base&&address-base<=extent&&n<=extent-(address-base);
}
inline bool candidate(ggml_backend_t b,const ggml_tensor* t) noexcept{
    if(!capture_enabled()||!t||!allowed(t->op)||!accessible(t,b))return false;
    if(const auto* match=std::getenv("ROOTS_RAX_COGNITION_BRIDGE_MATCH");match&&*match&&
       std::string_view(t->name).find(match)==std::string_view::npos)return false;
    if(t->op==GGML_OP_GLU){
        const auto kind=ggml_get_glu_op(t);
        if(kind!=GGML_GLU_OP_SWIGLU&&kind!=GGML_GLU_OP_GEGLU)return false;
    }
    if(!accessible(t->src[0],b))return false;
    const bool binary=t->op==GGML_OP_ADD||t->op==GGML_OP_MUL||t->op==GGML_OP_DIV;
    if(binary&&!t->src[1])return false;
    if(t->src[1]&&(!accessible(t->src[1],b)||(!binary&&t->op!=GGML_OP_GLU)))return false;
    for(unsigned i=2;i<GGML_MAX_SRC;++i)if(t->src[i])return false;
    return true;
}
inline int limit(ggml_backend_t b,ggml_tensor* const* nodes,int n) noexcept{
    if(capture_enabled())for(int i=0;i<n;++i)if(candidate(b,nodes[i]))return i?i:1;
    return n;
}
inline Tensor describe(Trace& trace,const ggml_tensor* t){
    Tensor out;out.slot=trace.tensor(t);
    for(unsigned i=0;i<4;++i)out.shape[i]=t->ne[i];
    out.values.resize(elements(out.shape));
    bridge_require(out.slot&&out.values.size()*sizeof(float)==ggml_nbytes(t),"bridge contiguous extent");
    return out;
}
inline void snapshot(const ggml_tensor* t,Tensor& dest){
    ggml_backend_tensor_get(t,dest.values.data(),0,dest.values.size()*sizeof(float));
}
struct Capture {
    const ggml_tensor* pending=nullptr;
    Record r;
    void before(ggml_backend_t b,ggml_tensor* const* nodes,int n){
        bridge_require(!pending,"unretired bridge observation");
        if(n!=1||!candidate(b,nodes[0]))return;
        auto& trace=*active;auto* node=nodes[0];
        if(trace.bridge_records>=record_cap||trace.bridge_bytes>=file_cap){
            ++trace.bridge_budget_skips;return;
        }
        Record next;next.op=unsigned(node->op);next.name=node->name;
        static_assert(sizeof(next.params)==sizeof(node->op_params));
        std::memcpy(next.params.data(),node->op_params,sizeof(next.params));
        next.output=describe(trace,node);
        for(unsigned j=0;j<2&&node->src[j];++j)next.inputs.push_back(describe(trace,node->src[j]));
        // The upcoming op may be in-place. Capture inputs before dispatch.
        if(bytes(next)+trace.bridge_bytes+8>file_cap){++trace.bridge_budget_skips;return;}
        ggml_backend_synchronize(b);
        for(unsigned j=0;j<next.inputs.size();++j)snapshot(node->src[j],next.inputs[j]);
        r=std::move(next);pending=node;
    }
    void after(ggml_backend_t b,ggml_tensor* const* nodes,int n){
        if(!pending)return;
        bridge_require(active&&n==1&&nodes[0]==pending,"bridge output window identity");
        ggml_backend_synchronize(b);snapshot(pending,r.output);pending=nullptr;
        auto& trace=*active;
        // Some otherwise eligible stock operations have nonfinite values or
        // unsupported scalar/layout parameters. Retain no executable claim.
        try{validate(r);}catch(const std::exception&){++trace.bridge_budget_skips;r={};return;}
        const auto* dir=std::getenv("ROOTS_RAX_COGNITION_BRIDGE_DIR");
        bridge_require(dir&&*dir,"bridge plan requires ROOTS_RAX_COGNITION_BRIDGE_DIR");
        auto folder=std::filesystem::u8path(dir);std::filesystem::create_directories(folder);
        if(trace.bridge_file.empty()){
            trace.bridge_file="bridge-"+std::to_string(trace.started.time_since_epoch().count())+".rxb";
            const auto p=folder/trace.bridge_file;
            bridge_require(!std::filesystem::exists(p),"bridge capture destination exists");
            std::ofstream header(p,std::ios::binary);
            write(header,"RAXBRG01",8);header.flush();bridge_require(bool(header),"bridge header flush");
            trace.bridge_bytes=8;
        }
        std::ofstream out(folder/trace.bridge_file,std::ios::binary|std::ios::app);
        store(out,r);out.flush();bridge_require(bool(out),"bridge record flush");
        trace.bridge_bytes+=bytes(r);++trace.bridge_records;r={};
    }
};
}
}
