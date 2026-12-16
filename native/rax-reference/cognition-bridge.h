#pragma once
// Opt-in capture at real scheduler window boundaries. Read only backed,
// contiguous FP32 activations, never quantized or omitted weight tensors.
#include "cognition-topology.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "../roots-llama/roots-rax-backend-hook.h"
#include "../roots-llama/roots-rct-omit.h"
#include <exception>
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
inline bool native_capture(bool mapped) noexcept{
    if(!capture_enabled())return false;
    const char* mode=std::getenv("ROOTS_RAX_COGNITION_BRIDGE_MODE");
    if(mode&&std::string_view(mode)=="split")return false;
    return mapped||(mode&&std::string_view(mode)=="native");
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
template<class Accessible>
inline bool candidate_if(const ggml_tensor* t,Accessible accessible_tensor) noexcept{
    if(!capture_enabled()||!t||!allowed(t->op)||!accessible_tensor(t))return false;
    if(const auto* match=std::getenv("ROOTS_RAX_COGNITION_BRIDGE_MATCH");match&&*match&&
       std::string_view(t->name).find(match)==std::string_view::npos)return false;
    if(t->op==GGML_OP_GLU){
        const auto kind=ggml_get_glu_op(t);
        if(kind!=GGML_GLU_OP_SWIGLU&&kind!=GGML_GLU_OP_GEGLU)return false;
    }
    if(!accessible_tensor(t->src[0]))return false;
    const bool binary=t->op==GGML_OP_ADD||t->op==GGML_OP_MUL||t->op==GGML_OP_DIV;
    if(binary&&!t->src[1])return false;
    if(t->src[1]&&(!accessible_tensor(t->src[1])||(!binary&&t->op!=GGML_OP_GLU)))return false;
    for(unsigned i=2;i<GGML_MAX_SRC;++i)if(t->src[i])return false;
    return true;
}
inline bool candidate(ggml_backend_t b,const ggml_tensor* t) noexcept{
    return candidate_if(t,[b](const ggml_tensor* x){return accessible(x,b);});
}
inline bool native_accessible(const ggml_tensor* t,ggml_backend_buffer_type_t bt) noexcept{
    if(!t||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t)||!t->buffer||!t->data||
        roots_rct_omitted(t)||ggml_backend_buffer_is_host(t->buffer)||
        ggml_backend_buffer_get_type(t->buffer)!=bt)return false;
    const auto n=ggml_nbytes(t);
    const auto base=reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(t->buffer));
    const auto address=reinterpret_cast<std::uintptr_t>(t->data);
    const auto extent=ggml_backend_buffer_get_size(t->buffer);
    return n&&n<=tensor_cap&&base&&address>=base&&address-base<=extent&&n<=extent-(address-base);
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
    template<class Snapshot>
    void begin(const ggml_tensor* node,Snapshot take){
        bridge_require(!pending,"unretired bridge observation");
        auto& trace=*active;
        if(trace.bridge_records>=record_cap||trace.bridge_bytes>=file_cap){
            ++trace.bridge_budget_skips;return;
        }
        capture_topology(trace,node);
        Record next;next.op=unsigned(node->op);next.name=node->name;
        static_assert(sizeof(next.params)==sizeof(node->op_params));
        std::memcpy(next.params.data(),node->op_params,sizeof(next.params));
        next.output=describe(trace,node);
        for(unsigned j=0;j<2&&node->src[j];++j)next.inputs.push_back(describe(trace,node->src[j]));
        // The upcoming op may be in-place. Capture inputs before dispatch.
        if(bytes(next)+trace.bridge_bytes+8>file_cap){++trace.bridge_budget_skips;return;}
        for(unsigned j=0;j<next.inputs.size();++j)take(node->src[j],next.inputs[j]);
        r=std::move(next);pending=node;
    }
    template<class Snapshot>
    void end(const ggml_tensor* node,Snapshot take){
        if(!pending)return;
        bridge_require(active&&node==pending,"bridge output identity");
        take(pending,r.output);pending=nullptr;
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
        trace.bridge_bytes+=bytes(r);++trace.bridge_records;
        trace.bridge_observations.push_back({r.output.slot,trace.observation_count++});r={};
    }
    void before(ggml_backend_t b,ggml_tensor* const* nodes,int n){
        bridge_require(!pending,"unretired bridge observation");
        if(n!=1||!candidate(b,nodes[0]))return;
        ggml_backend_synchronize(b);
        begin(nodes[0],snapshot);
    }
    void after(ggml_backend_t b,ggml_tensor* const* nodes,int n){
        if(!pending)return;
        bridge_require(n==1,"bridge output window identity");
        ggml_backend_synchronize(b);
        end(nodes[0],snapshot);
    }
};
inline void cuda_snapshot(cudaStream_t stream,const ggml_tensor* t,Tensor& dest){
    auto status=cudaMemcpyAsync(dest.values.data(),t->data,dest.values.size()*sizeof(float),
        cudaMemcpyDeviceToHost,stream);
    bridge_require(status==cudaSuccess,"bridge CUDA readback submission");
    bridge_require(cudaStreamSynchronize(stream)==cudaSuccess,"bridge CUDA readback completion");
}
// Capture all routed inputs/outputs only in the explicit research mode.
// Stock operations are never inserted into the native event inventory.
inline bool routed_enabled() noexcept{
    const auto* flag=std::getenv("ROOTS_RAX_COGNITION_ROUTED_CAPTURE");
    return capture_enabled()&&flag&&std::string_view(flag)=="on";
}
inline bool routed_buffer(const ggml_tensor* t,ggml_backend_buffer_type_t bt) noexcept{
    if(!t||!t->buffer||!t->data||roots_rct_omitted(t)||
        ggml_backend_buffer_is_host(t->buffer)||ggml_backend_buffer_get_type(t->buffer)!=bt)return false;
    const auto base=reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(t->buffer));
    const auto address=reinterpret_cast<std::uintptr_t>(t->data);
    const auto size=ggml_backend_buffer_get_size(t->buffer);
    const auto n=ggml_nbytes(t);
    return n&&base&&address>=base&&address-base<=size&&n<=size-(address-base);
}
inline bool routed_shape(const ggml_tensor* t,std::int64_t width,std::int64_t height,ggml_type type,
                         ggml_backend_buffer_type_t bt) noexcept{
    return t&&t->type==type&&t->ne[0]==width&&t->ne[1]==height&&t->ne[2]==1&&t->ne[3]==1&&
        width>0&&height>0&&t->nb[0]==4&&t->nb[1]>=std::uint64_t(width)*4&&routed_buffer(t,bt);
}
inline void routed_copy(const ggml_tensor* t,void* host,std::size_t width,std::size_t height,cudaStream_t stream){
    bridge_require(cudaMemcpy2DAsync(host,width,t->data,t->nb[1],width,height,
        cudaMemcpyDeviceToHost,stream)==cudaSuccess,"routed capture readback");
    bridge_require(cudaStreamSynchronize(stream)==cudaSuccess,"routed capture sync");
}
struct RoutedCapture{
    const ggml_tensor* pending=nullptr;
    Trace::RoutedBoundary record;
    void begin(const ggml_tensor* t,ggml_backend_buffer_type_t bt,cudaStream_t stream,
               bool mapped=false,unsigned route=0){
        if(!routed_enabled()||!t||t->op!=GGML_OP_MUL_MAT_ID)return;
        bridge_require(!pending,"unretired routed boundary");
        auto& trace=*active;
        const auto* w=t->src[0];const auto* x=t->src[1];const auto* ids=t->src[2];
        if(!w||!x||!ids||w->view_src||!ggml_is_contiguous(w)||
            (!mapped&&!routed_buffer(w,bt))||w->ne[0]<=0||w->ne[0]>65536||
            w->ne[1]<=0||w->ne[1]>65536||w->ne[2]<=1||w->ne[2]>1024||w->ne[3]!=1||
            ids->ne[0]<=0||ids->ne[0]>32||ids->ne[0]>w->ne[2]||
            (x->ne[1]!=1&&x->ne[1]!=ids->ne[0])||
            !routed_shape(x,w->ne[0],x->ne[1],GGML_TYPE_F32,bt)||
            !routed_shape(ids,ids->ne[0],1,GGML_TYPE_I32,bt)||
            !routed_shape(t,w->ne[1],ids->ne[0],GGML_TYPE_F32,bt)){
            ++trace.routed_capture_skips;return;
        }
        for(unsigned j=3;j<GGML_MAX_SRC;++j)if(t->src[j]){
            ++trace.routed_capture_skips;return;
        }
        const auto nx=std::uint64_t(x->ne[0])*x->ne[1],ny=std::uint64_t(t->ne[0])*t->ne[1];
        const auto bytes=4*(nx+ny+std::uint64_t(ids->ne[0]));
        constexpr std::uint64_t cap=32ull*1024*1024;
        if(nx>tensor_cap/4||ny>tensor_cap/4||trace.routed_boundaries.size()>=256||
            bytes>cap-trace.routed_capture_bytes){++trace.routed_capture_skips;return;}
        capture_topology(trace,t);
        Trace::RoutedBoundary next;
        next.binding=w->name;next.origin=mapped?"mapped_rax":"stock_cuda";
        next.type=unsigned(w->type);next.rows=unsigned(w->ne[1]);next.cols=unsigned(w->ne[0]);
        next.experts=unsigned(w->ne[2]);next.slots=unsigned(ids->ne[0]);next.input_vectors=unsigned(x->ne[1]);
        next.route=route;next.input_slot=trace.tensor(x);next.output_slot=trace.tensor(t);
        next.weight_slot=trace.tensor(w);next.ids_slot=trace.tensor(ids);
        next.ids.resize(next.slots);next.input.resize(std::size_t(nx));next.output.resize(std::size_t(ny));
        routed_copy(ids,next.ids.data(),next.slots*4ull,1,stream);
        routed_copy(x,next.input.data(),next.cols*4ull,next.input_vectors,stream);
        for(auto i:next.ids)bridge_require(i>=0&&unsigned(i)<next.experts,"routed capture ID");
        for(auto v:next.input)bridge_require(std::isfinite(v),"nonfinite routed capture input");
        record=std::move(next);pending=t;
    }
    void end(const ggml_tensor* t,cudaStream_t stream,bool ok){
        if(!pending)return;
        bridge_require(t==pending&&active,"routed capture identity");
        pending=nullptr;
        if(!ok){record={};return;}
        routed_copy(t,record.output.data(),record.rows*4ull,record.slots,stream);
        for(auto v:record.output)bridge_require(std::isfinite(v),"nonfinite routed capture output");
        auto& trace=*active;
        trace.routed_capture_bytes+=4ull*(record.ids.size()+record.input.size()+record.output.size());
        record.observation_order=trace.observation_count++;
        trace.routed_boundaries.push_back(std::move(record));record={};
    }
};
// Separate lifetime from the scheduler hook. No graph cuts; only capture
// actual serial unfused dispatch with backed device operands.
struct NativeCaptureScope {
    Capture capture;
    RoutedCapture routed;
    std::exception_ptr failure;
    roots_bridge_backend_hook hook{
        this,
        [](void* u,ggml_backend_buffer_type_t bt,ggml_tensor* node,cudaStream_t stream)noexcept{
            auto& self=*static_cast<NativeCaptureScope*>(u);
            if(self.failure)return;
            const bool is_routed=routed_enabled()&&node&&node->op==GGML_OP_MUL_MAT_ID;
            if(!is_routed&&!candidate_if(node,[bt](const ggml_tensor* x){return native_accessible(x,bt);}))return;
            try{
                cudaStreamCaptureStatus state{};
                bridge_require(cudaStreamIsCapturing(stream,&state)==cudaSuccess,"bridge CUDA capture state");
                if(state!=cudaStreamCaptureStatusNone)return;
                if(is_routed)self.routed.begin(node,bt,stream);
                else self.capture.begin(node,[stream](const ggml_tensor* t,Tensor& value){cuda_snapshot(stream,t,value);});
            }catch(...){self.failure=std::current_exception();}
        },
        [](void* u,ggml_tensor* node,cudaStream_t stream,bool ok)noexcept{
            auto& self=*static_cast<NativeCaptureScope*>(u);
            if(!self.capture.pending&&!self.routed.pending)return;
            try{
                if(self.routed.pending){self.routed.end(node,stream,ok);return;}
                if(!ok){self.capture.pending=nullptr;self.capture.r={};return;}
                self.capture.end(node,[stream](const ggml_tensor* t,Tensor& value){cuda_snapshot(stream,t,value);});
            }catch(...){self.capture.pending=nullptr;self.failure=std::current_exception();}
        }};
    roots_bridge_backend_hook* previous;
    explicit NativeCaptureScope(bool enabled):previous(roots_bridge_backend_set(enabled?&hook:nullptr)){}
    ~NativeCaptureScope(){roots_bridge_backend_set(previous);}
    NativeCaptureScope(const NativeCaptureScope&)=delete;
    NativeCaptureScope& operator=(const NativeCaptureScope&)=delete;
    void check()const{if(failure)std::rethrow_exception(failure);
        bridge_require(!capture.pending&&!routed.pending,"unfinished native bridge capture");}
};
}
}
