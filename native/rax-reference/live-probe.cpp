// Opt-in live decoder qualification against pinned Roots GGML scheduler.
// Never replaces prefill or unsupported tensor layouts. MoE shadow is
// read-only; the explicit MoE-native experiment substitutes only exact
// shadow-qualified resident shapes and validates held-out decoder logits.
// All model weights remain backed by their original GGUF storage.
#include "rax-runtime.h"
#include "../roots-llama/roots-live-graph-hook.h"
#include "../roots-llama/roots-rct-omit.h"
#include "llama.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <fstream>
#include <filesystem>
#include <limits>
#include <array>
#include <bit>
#include <utility>
#include <tuple>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

extern "C" CUstream roots_cuda_backend_compute_stream(ggml_backend_t);
namespace rt=roots::rax2::runtime;
using Clock=std::chrono::steady_clock;
using Token=llama_token;
static void need(bool b,const char* why){if(!b)throw std::runtime_error(why);}
static void ck(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
static double elapsed(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
static unsigned arg_uint(const char* s,unsigned lo,unsigned hi){
    std::size_t used=0;std::string str(s);unsigned long n=std::stoul(str,&used);
    need(used==str.size()&&n>=lo&&n<=hi,"argument out of range");return unsigned(n);
}
enum class Mode {stock,windowed,fp32,residual,shadow,compat,ordered,shared,paired,moe_windowed,moe_shadow,moe_native,moe_access};
static bool moe_mode(Mode m){return m==Mode::moe_windowed||m==Mode::moe_shadow||m==Mode::moe_native;}
static bool shared_mode(Mode m){return m==Mode::shared||m==Mode::paired;}
static const char* label(Mode m){
    switch(m){case Mode::stock:return "stock";case Mode::windowed:return "windowed_stock";
    case Mode::fp32:return "rax_fp32";case Mode::residual:return "rax_residual_mixed";
    case Mode::shadow:return "shadow_stock";case Mode::compat:return "rax_q8_1_compat";case Mode::ordered:return "rax_q8_1_ordered";case Mode::shared:return "rax_q8_1_shared";case Mode::paired:return "rax_q8_1_paired";
    case Mode::moe_windowed:return "moe_windowed_stock";case Mode::moe_shadow:return "moe_shadow_stock";case Mode::moe_native:return "moe_native_shared";case Mode::moe_access:return "moe_access_stock";}
    return "unknown";
}
static bool cuda0(ggml_backend_t b){
    auto d=ggml_backend_get_device(b);
    return d&&std::string_view(ggml_backend_dev_name(d))=="CUDA0";
}
static bool matrix_2d(const ggml_tensor* t){
    return t&&t->ne[0]>0&&t->ne[1]>0&&t->ne[0]<=65536&&t->ne[1]<=65536&&
        t->ne[2]==1&&t->ne[3]==1&&ggml_is_contiguous(t);
}
static bool owned(const ggml_tensor* t,ggml_backend_buffer_type_t bt){
    if(!t||!t->buffer||!t->data||roots_rct_omitted(t)||
       ggml_backend_buffer_is_host(t->buffer)||ggml_backend_buffer_get_type(t->buffer)!=bt)return false;
    auto base=reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(t->buffer));
    auto ptr=reinterpret_cast<std::uintptr_t>(t->data);
    auto extent=ggml_backend_buffer_get_size(t->buffer),bytes=ggml_nbytes(t);
    return base&&ptr>=base&&ptr-base<=extent&&bytes&&bytes<=extent-(ptr-base)&&
        bytes<=std::numeric_limits<std::uintptr_t>::max()-ptr;
}
// Scope is deliberately narrow. Native GGML MoE dispatch and all other
// operations remain stock. Use FP32 for short inputs (notably 704-wide
// Q8_0 expert-down if a future adapter can support it).
static rt::Route route(Mode mode,unsigned cols){
    if(mode==Mode::paired)return rt::Route::q8_1_paired;
    if(mode==Mode::shared)return rt::Route::q8_1_shared;
    if(mode==Mode::ordered)return rt::Route::q8_1_ordered;
    if(mode==Mode::compat)return rt::Route::q8_1_compat;
    return mode==Mode::residual&&cols>=1024?rt::Route::digit8_residual:rt::Route::fp32;
}
static bool eligible(ggml_backend_t b,const ggml_tensor* t,Mode mode,rt::Plan& p){
    if(!cuda0(b)||!t||t->op!=GGML_OP_MUL_MAT)return false;
    auto* w=t->src[0];auto* x=t->src[1];
    if(!matrix_2d(w)||!matrix_2d(x)||!matrix_2d(t)||w->view_src||
       x->type!=GGML_TYPE_F32||t->type!=GGML_TYPE_F32||
       x->ne[1]!=1||t->ne[1]!=1||w->ne[0]!=x->ne[0]||w->ne[1]!=t->ne[0])return false;
    for(unsigned i=2;i<GGML_MAX_SRC;++i)if(t->src[i])return false;
    auto bt=ggml_backend_dev_buffer_type(ggml_backend_get_device(b));
    if(!owned(w,bt)||!owned(x,bt)||!owned(t,bt))return false;
    if(mode==Mode::paired&&reinterpret_cast<std::uintptr_t>(w->data)%4)return false;
    if(!rt::prepare(p,unsigned(w->type),unsigned(w->ne[1]),unsigned(w->ne[0]),1,route(mode,unsigned(w->ne[0]))))return false;
    return p.weight_bytes==ggml_nbytes(w)&&ggml_nbytes(x)==std::size_t(p.cols)*4&&ggml_nbytes(t)==std::size_t(p.rows)*4;
}
// A single-token GGML MUL_MAT_ID has weights [K,M,E,1],
// input [K,V,1,1], ids [S,1,1,1], output [M,S,1,1].
// The pinned GGML contract permits general divisors V of S; the
// resident RAX primitive deliberately accepts only V=1 or V=S.
// All byte extents must agree with the primitive, not just shapes.
static constexpr std::size_t moe_workspace_cap=512*1024;
static constexpr std::size_t moe_output_cap=2*1024*1024;
static constexpr unsigned moe_status_cap=1024,moe_observation_cap=512;
static bool tensor_overlap(const ggml_tensor* a,const ggml_tensor* b){
    // Used only after owned() has validated non-overflowing extents.
    const auto x=reinterpret_cast<std::uintptr_t>(a->data),y=reinterpret_cast<std::uintptr_t>(b->data);
    return x<y+ggml_nbytes(b)&&y<x+ggml_nbytes(a);
}
static const char* moe_eligibility(ggml_backend_t b,const ggml_tensor* t,rt::RoutedPlan& p){
    if(!cuda0(b)||!t||t->op!=GGML_OP_MUL_MAT_ID)return "not_cuda_moe";
    const auto* w=t->src[0];const auto* x=t->src[1];const auto* ids=t->src[2];
    if(!w||!x||!ids)return "missing_source";
    if(w->type!=GGML_TYPE_Q4_K&&w->type!=GGML_TYPE_Q5_K)return "unsupported_type";
    if(x->type!=GGML_TYPE_F32||t->type!=GGML_TYPE_F32||ids->type!=GGML_TYPE_I32)return "unsupported_activation_or_id_type";
    for(unsigned i=3;i<GGML_MAX_SRC;++i)if(t->src[i])return "extra_source";
    if(w->ne[0]<=0||w->ne[0]>65536||w->ne[1]<=0||w->ne[1]>65536||
       w->ne[2]<=0||w->ne[2]>1024||w->ne[3]!=1||
       x->ne[0]!=w->ne[0]||x->ne[2]!=1||x->ne[3]!=1||
       ids->ne[0]<=0||ids->ne[0]>w->ne[2]||ids->ne[1]!=1||ids->ne[2]!=1||ids->ne[3]!=1||
       t->ne[0]!=w->ne[1]||t->ne[1]!=ids->ne[0]||t->ne[2]!=1||t->ne[3]!=1)
        return "not_supported_single_token_shape";
    if(x->ne[1]!=1&&x->ne[1]!=ids->ne[0])return "unsupported_broadcast";
    if(!ggml_is_contiguous(w)||!ggml_is_contiguous(x)||!ggml_is_contiguous(ids)||!ggml_is_contiguous(t))
        return "noncontiguous";
    if(!rt::prepare_routed(p,unsigned(w->type),unsigned(w->ne[1]),unsigned(w->ne[0]),
                           unsigned(w->ne[2]),unsigned(ids->ne[0]),unsigned(x->ne[1]),rt::Route::q8_1_shared))
        return "invalid_routed_plan";
    if(p.workspace_bytes>moe_workspace_cap||p.output_bytes>moe_output_cap||p.slots>moe_status_cap)
        return "diagnostic_capacity";
    auto bt=ggml_backend_dev_buffer_type(ggml_backend_get_device(b));
    if(!owned(w,bt)||!owned(x,bt)||!owned(ids,bt)||!owned(t,bt))return "not_owned_cuda0";
    if(w->nb[0]!=ggml_type_size(w->type)||w->nb[1]!=p.matrix.expert_bytes/p.matrix.rows||
       (p.matrix.experts>1&&w->nb[2]!=p.matrix.expert_bytes)||
       x->nb[0]!=4||(p.input_vectors>1&&x->nb[1]!=std::size_t(p.matrix.cols)*4)||
       ids->nb[0]!=4||t->nb[0]!=4||(p.slots>1&&t->nb[1]!=std::size_t(p.matrix.rows)*4)||
       ggml_nbytes(w)!=p.matrix.weight_bytes||ggml_nbytes(x)!=p.input_bytes||
       ggml_nbytes(ids)!=p.id_bytes||ggml_nbytes(t)!=p.output_bytes)
        return "stride_or_extent";
    if(reinterpret_cast<std::uintptr_t>(x->data)%4||reinterpret_cast<std::uintptr_t>(ids->data)%4||
       reinterpret_cast<std::uintptr_t>(t->data)%4)return "unaligned";
    if(tensor_overlap(w,t)||tensor_overlap(x,t)||tensor_overlap(ids,t))return "stock_output_alias";
    return nullptr;
}
// A qualification key is a type and exact matrix geometry, not a
// pointer or the identity of a tensor from a previous graph.
using Shape=std::tuple<unsigned,unsigned,unsigned>;
using ShapePolicy=std::set<Shape>;
static Shape shape(const rt::Plan& p){return {p.type,p.rows,p.cols};}
struct Counters{
    std::uint64_t projections{},source_bytes{},expert_stock{},stream_fallback{},windowed{},adjacent_pairs{},potential_preparation_bytes{},preparation_launches{},preparation_reuses{};
    std::map<unsigned,std::uint64_t> by_type;
    void merge(const Counters& b){
        projections+=b.projections;source_bytes+=b.source_bytes;expert_stock+=b.expert_stock;
        stream_fallback+=b.stream_fallback;windowed+=b.windowed;
        adjacent_pairs+=b.adjacent_pairs;potential_preparation_bytes+=b.potential_preparation_bytes;
        preparation_launches+=b.preparation_launches;preparation_reuses+=b.preparation_reuses;
        for(auto [t,n]:b.by_type)by_type[t]+=n;
    }
};
// Per-format errors for identical live activations. Aggregate squared
// error and signal energy instead of averaging unstable per-row ratios.
// Independent double math is sampled at the first, middle and last row.
struct ShadowError{
    double se=0,ss=0,max_abs=0,worst_l2=0;
    std::string worst_tensor;
    std::uint64_t exact_values{},total_values{},exact_nodes{},total_nodes{};
    void add(const std::vector<float>& stock,const std::vector<float>& candidate,const char* name){
        need(stock.size()==candidate.size(),"shadow output shape");
        double e=0,s=0;bool exact=true;
        for(std::size_t i=0;i<stock.size();++i){
            bool same=std::bit_cast<std::uint32_t>(stock[i])==std::bit_cast<std::uint32_t>(candidate[i]);
            exact_values+=same;++total_values;exact&=same;
            need(std::isfinite(stock[i])&&std::isfinite(candidate[i]),"shadow output finite");
            double d=double(stock[i])-candidate[i];
            e+=d*d;s+=double(stock[i])*stock[i];max_abs=std::max(max_abs,std::abs(d));
        }
        exact_nodes+=exact;++total_nodes;
        se+=e;ss+=s;
        double rel=std::sqrt(e/std::max(s,1e-30));
        if(rel>worst_l2||worst_tensor.empty()){worst_l2=rel;worst_tensor=name;}
    }
    void merge(const ShadowError& b){
        exact_values+=b.exact_values;total_values+=b.total_values;
        exact_nodes+=b.exact_nodes;total_nodes+=b.total_nodes;
        se+=b.se;ss+=b.ss;max_abs=std::max(max_abs,b.max_abs);
        if(b.worst_l2>worst_l2||worst_tensor.empty()){worst_l2=b.worst_l2;worst_tensor=b.worst_tensor;}
    }
    double rel()const{return std::sqrt(se/std::max(ss,1e-30));}
};
struct ShadowStat{
    unsigned nodes{},math_rows{};
    std::uint64_t outputs{};
    ShadowError error[5];
    unsigned compat_nodes{};
    double stock_math_max{},native_math_max{};
    void merge(const ShadowStat& b){
        nodes+=b.nodes;math_rows+=b.math_rows;outputs+=b.outputs;
        compat_nodes+=b.compat_nodes;
        for(unsigned i=0;i<5;++i)error[i].merge(b.error[i]);
        stock_math_max=std::max(stock_math_max,b.stock_math_max);
        native_math_max=std::max(native_math_max,b.native_math_max);
    }
};
using ShadowStats=std::map<unsigned,ShadowStat>;
using ShapeStats=std::map<Shape,ShadowError>;
// Ordered router observations for offline residency planning. No GPU
// addresses or executable state are persisted. Gate/up AND down nodes
// are recorded, including formats not admitted to native RAX.
struct ExpertAccess {
    unsigned step{},type{},cols{},rows{},experts{},vectors{};
    std::size_t expert_bytes{};
    std::string name;
    std::vector<std::int32_t> ids;
    bool cpu=false; // diagnostic counter only; RMT1 is placement-independent
};
static bool access_cpu(ggml_backend_t b){
    const auto d=ggml_backend_get_device(b);
    return d&&ggml_backend_dev_type(d)==GGML_BACKEND_DEVICE_TYPE_CPU;
}
static bool access_node(ggml_backend_t b,const ggml_tensor* t){
    return (cuda0(b)||access_cpu(b))&&t&&t->op==GGML_OP_MUL_MAT_ID;
}
// Trace-only ownership. Native execution still uses the strict CUDA
// owned() predicate. CPU may consume ordinary or pinned host buffers;
// do not require its weights to use the CPU default buffer type.
static bool access_owned(ggml_backend_t b,const ggml_tensor* t){
    if(cuda0(b))return owned(t,ggml_backend_dev_buffer_type(ggml_backend_get_device(b)));
    if(!access_cpu(b)||!t||!t->buffer||!t->data||roots_rct_omitted(t)||
       !ggml_backend_buffer_is_host(t->buffer))return false;
    const auto base=reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(t->buffer));
    const auto ptr=reinterpret_cast<std::uintptr_t>(t->data);
    const auto extent=ggml_backend_buffer_get_size(t->buffer),bytes=ggml_nbytes(t);
    return base&&ptr>=base&&ptr-base<=extent&&bytes&&bytes<=extent-(ptr-base)&&
        bytes<=std::numeric_limits<std::uintptr_t>::max()-ptr;
}
static constexpr std::size_t access_cap=65536;
using MoeShape=std::tuple<unsigned,unsigned,unsigned,unsigned,unsigned,unsigned>;
using MoePolicy=std::set<MoeShape>;
static MoeShape moe_shape(const rt::RoutedPlan& p){
    return {p.matrix.type,p.matrix.rows,p.matrix.cols,p.matrix.experts,p.slots,p.input_vectors};
}
// Status is never reused inside a decode: every routed slot receives a
// separate location. Retire once at the token boundary, not per layer.
static constexpr unsigned moe_native_status_cap=32768;
struct MoeExecution{
    std::uint64_t windows{},native_nodes{},fallbacks{},slots{},checked_slots{},selected_bytes{};
    std::map<MoeShape,std::uint64_t> coverage;
    void merge(const MoeExecution& b){
        windows+=b.windows;native_nodes+=b.native_nodes;fallbacks+=b.fallbacks;
        slots+=b.slots;checked_slots+=b.checked_slots;selected_bytes+=b.selected_bytes;
        for(const auto& [k,v]:b.coverage)coverage[k]+=v;
    }
};
struct MoeShapeStat{
    ShadowError error;
    std::uint64_t selected_slots{},distinct_experts{},selected_bytes{},unique_selected_bytes{},resident_bytes{};
    void merge(const MoeShapeStat& b){
        error.merge(b.error);selected_slots+=b.selected_slots;distinct_experts+=b.distinct_experts;
        selected_bytes+=b.selected_bytes;unique_selected_bytes+=b.unique_selected_bytes;resident_bytes+=b.resident_bytes;
    }
};
struct MoeTrace{
    unsigned observed{},eligible{},compared{},skipped{};
    std::map<MoeShape,MoeShapeStat> shapes;
    std::map<std::pair<unsigned,std::string>,unsigned> rejected;
    // One hit per distinct expert per observed projection. This is a
    // tiny diagnostic trace, not a representative residency profile.
    std::map<std::string,std::map<unsigned,std::uint64_t>> hits;
    void merge(const MoeTrace& b){
        observed+=b.observed;eligible+=b.eligible;compared+=b.compared;skipped+=b.skipped;
        for(const auto& [k,v]:b.shapes)shapes[k].merge(v);
        for(const auto& [k,v]:b.rejected)rejected[k]+=v;
        for(const auto& [name,h]:b.hits)for(auto [id,n]:h)hits[name][id]+=n;
    }
};
struct MoeBuffers{
    void* scratch=nullptr;
    float* output=nullptr;
    std::uint32_t* status=nullptr;
    void allocate(bool native=false){
        ck(cudaSetDevice(0));
        ck(cudaMalloc(&scratch,moe_workspace_cap));
        if(!native)ck(cudaMalloc(reinterpret_cast<void**>(&output),moe_output_cap));
        ck(cudaMalloc(reinterpret_cast<void**>(&status),(native?moe_native_status_cap:moe_status_cap)*sizeof(std::uint32_t)));
    }
    ~MoeBuffers(){if(status)(void)cudaFree(status);if(output)(void)cudaFree(output);if(scratch)(void)cudaFree(scratch);}
    MoeBuffers()=default;
    MoeBuffers(const MoeBuffers&)=delete;MoeBuffers& operator=(const MoeBuffers&)=delete;
};
static const char* digit_label(unsigned k){
    static const char* n[]={"fp32","digit8","digit8_residual","q8_1_compat","q8_1_ordered","q8_1_shared","q8_1_paired"};return n[k];
}
struct Live {
    Mode mode;
    unsigned only_type; // zero means all; valid quantized types are nonzero
    const ShapePolicy* policy; // borrowed for this trial only
    const MoePolicy* moe_policy; // calibrated in this model session only
    roots_live_graph_hook hook;
    std::exception_ptr failure;
    void* scratch=nullptr;
    float* shadow_out=nullptr;
    static constexpr std::size_t scratch_bytes=512*1024;
    static constexpr unsigned shadow_rows=65536,shadow_limit=512;
    ShadowStats shadow_stats;
    ShapeStats ordered_shapes;
    MoeTrace moe;
    MoeBuffers moe_buffers;
    MoeExecution moe_execution;
    std::vector<ExpertAccess> accesses;
    unsigned access_step=0,access_skipped=0,access_other_device=0,access_cpu_nodes=0;
    unsigned moe_status_used=0;
    unsigned shadow_seen=0,shadow_skipped=0;
    cudaStream_t previous_stream=nullptr;
    ggml_tensor* const* next_slot=nullptr;
    ggml_tensor* const* reusable_slot=nullptr;
    ggml_backend_t reusable_backend=nullptr;
    ggml_tensor* reusable_input=nullptr;
    const void* reusable_data=nullptr;
    unsigned reusable_cols=0;
    cudaStream_t reusable_stream=nullptr;
    bool audit=false;
    std::set<unsigned> audited;
    Counters count;
    explicit Live(Mode m,unsigned type=0,const ShapePolicy* shapes=nullptr,const MoePolicy* routed=nullptr):mode(m),only_type(type),policy(shapes),moe_policy(routed),
        hook{this,check,window,prepare,dispatch,true,(m==Mode::shadow||m==Mode::moe_shadow||m==Mode::moe_access)?after_stock:nullptr}{
        if(m==Mode::moe_shadow||m==Mode::moe_native)moe_buffers.allocate(m==Mode::moe_native);
        need(m!=Mode::moe_native||(moe_policy&&!moe_policy->empty()),"native MoE requires a nonempty calibrated policy");
        if(m==Mode::residual||m==Mode::shadow||m==Mode::compat||m==Mode::ordered||shared_mode(m)){
            ck(cudaSetDevice(0));ck(cudaMalloc(&scratch,scratch_bytes));
        }
        if(m==Mode::shadow){
            auto e=cudaMalloc(reinterpret_cast<void**>(&shadow_out),shadow_rows*sizeof(float));
            if(e!=cudaSuccess){(void)cudaFree(scratch);scratch=nullptr;ck(e);}
        }
    }
    ~Live(){if(shadow_out)(void)cudaFree(shadow_out);if(scratch)(void)cudaFree(scratch);}
    bool match(ggml_backend_t b,const ggml_tensor* t,rt::Plan& p)const{
        return eligible(b,t,mode,p)&&(!only_type||p.type==only_type)&&(!policy||policy->contains(shape(p)));
    }
    bool match_moe(ggml_backend_t b,const ggml_tensor* t,rt::RoutedPlan& p)const{
        return !moe_eligibility(b,t,p)&&(!moe_policy||moe_policy->contains(moe_shape(p)));
    }
    Live(const Live&)=delete;Live& operator=(const Live&)=delete;
    static bool check(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n,ggml_tensor* const*,int)noexcept{
        auto& s=*static_cast<Live*>(u);
        if(s.failure)return false;
        if(cuda0(b))for(int i=0;i<n;++i)if(nodes[i]&&nodes[i]->op==GGML_OP_MUL_MAT_ID)++s.count.expert_stock;
        if(s.mode==Mode::moe_access&&!cuda0(b))for(int i=0;i<n;++i){
            if(!nodes[i]||nodes[i]->op!=GGML_OP_MUL_MAT_ID)continue;
            if(access_cpu(b))++s.access_cpu_nodes;
            else ++s.access_other_device;
        }
        return true;
    }
    static int window(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& s=*static_cast<Live*>(u);
        s.next_slot=nullptr;
        if(n<=0)return 0;
        if(s.mode==Mode::moe_access){
            for(int i=0;i<n;++i)if(access_node(b,nodes[i]))return i?i:1;
            return n;
        }
        if(moe_mode(s.mode)){
            // Isolate only eligible routed nodes, so the observer can
            // compare live output before allocator reuse. The matched
            // control has exactly the same window policy.
            if(!s.audit&&!s.moe_policy)return n;
            rt::RoutedPlan p;
            for(int i=0;i<n;++i)if(s.match_moe(b,nodes[i],p))return i?i:1;
            return n;
        }
        rt::Plan p;
        if(s.match(b,nodes[0],p)){
            // Count only adjacent nodes within the same scheduler split,
            // on a selected numerical policy. No input identity survives
            // a stock window, decode, or allocator reuse. This is a
            // potential saving, not an implemented or measured cache.
            if((s.mode==Mode::ordered||shared_mode(s.mode))&&n>=2){
                rt::Plan next;
                auto* a=nodes[0]->src[1];
                auto* z=nodes[1];
                if(s.match(b,z,next)&&a&&a==z->src[1]&&
                   p.cols==next.cols&&p.route==next.route){
                    ++s.count.adjacent_pairs;
                    s.count.potential_preparation_bytes+=next.workspace_bytes;
                    if(shared_mode(s.mode))s.next_slot=nodes+1;
                }
            }
            return 1;
        }
        for(int i=1;i<n;++i)if(s.match(b,nodes[i],p))return i;
        return n;
    }
    static bool prepare(void*,ggml_backend_t,ggml_tensor* const*,int)noexcept{return true;}
    // Bounded independent GGML dequantization audit on the actual live
    // input and first eight rows. This is only enabled for warmup.
    void observe(ggml_backend_t b,ggml_tensor* t,const rt::Plan& p){
        if(!audited.insert(p.type).second)return;
        auto* w=t->src[0];auto* x=t->src[1];
        ggml_backend_synchronize(b);
        const unsigned rows=std::min(8u,p.rows);
        const auto stride=ggml_row_size(w->type,p.cols);
        std::vector<std::uint8_t> raw(std::size_t(rows)*stride);
        std::vector<float> a(p.cols),y(rows),f(p.cols);
        ggml_backend_tensor_get(w,raw.data(),0,raw.size());
        ggml_backend_tensor_get(x,a.data(),0,a.size()*4);
        ggml_backend_tensor_get(t,y.data(),0,y.size()*4);
        auto* traits=ggml_get_type_traits(w->type);
        need(traits&&traits->to_float,"GGML audit decoder");
        double max_a=0,max_abs=0,max_norm=0,ss=0,se=0;
        for(float v:a){need(std::isfinite(v),"nonfinite live activation");max_a=std::max(max_a,std::abs(double(v)));}
        for(unsigned r=0;r<rows;++r){
            traits->to_float(raw.data()+std::size_t(r)*stride,f.data(),p.cols);
            double dot=0,bound=0;
            for(unsigned j=0;j<p.cols;++j){
                need(std::isfinite(f[j]),"nonfinite source weight");
                double z=double(f[j])*a[j];dot+=z;bound+=std::abs(z);
            }
            need(std::isfinite(y[r]),"nonfinite native output");
            double d=double(y[r])-dot;max_abs=std::max(max_abs,std::abs(d));
            max_norm=std::max(max_norm,std::abs(d)/std::max(1.0,bound));ss+=dot*dot;se+=d*d;
        }
        if(p.route==rt::Route::fp32)need(max_norm<=2e-5,"live FP32 projection audit");
        std::cout<<"rax_live_activation=yes mode="<<label(mode)<<" type="<<p.type
            <<" tensor="<<ggml_get_name(w)<<" rows_checked="<<rows<<" cols="<<p.cols
            <<" route="<<digit_label(unsigned(p.route))
            <<" activation_max_abs="<<max_a<<" projection_max_abs_error="<<max_abs
            <<" projection_normalized_error="<<max_norm
            <<" projection_relative_l2="<<std::sqrt(se/std::max(1e-30,ss))<<std::endl;
    }
    void observe_moe(ggml_backend_t b,ggml_tensor* const* nodes,int n){
        if(!audit||!cuda0(b))return;
        for(int i=0;i<n;++i){
            auto* t=nodes[i];
            if(!t||t->op!=GGML_OP_MUL_MAT_ID)continue;
            ++moe.observed;
            auto* w=t->src[0];auto* x=t->src[1];auto* ids=t->src[2];
            const unsigned type=w?unsigned(w->type):999u;
            rt::RoutedPlan p;
            if(const char* reason=moe_eligibility(b,t,p)){
                auto& count=moe.rejected[{type,reason}];
                if(!count&&w&&x&&ids){
                    std::cout<<"rax_moe_rejected_layout type="<<type<<" reason="<<reason
                        <<" weight="<<ggml_get_name(w)<<" w_shape="<<w->ne[0]<<','<<w->ne[1]<<','<<w->ne[2]<<','<<w->ne[3]
                        <<" x_shape="<<x->ne[0]<<','<<x->ne[1]<<','<<x->ne[2]<<','<<x->ne[3]
                        <<" ids_shape="<<ids->ne[0]<<','<<ids->ne[1]
                        <<" w_strides="<<w->nb[0]<<','<<w->nb[1]<<','<<w->nb[2]
                        <<" x_strides="<<x->nb[0]<<','<<x->nb[1]<<','<<x->nb[2]<<std::endl;
                }
                ++count;continue;
            }
            ++moe.eligible;
            if(n!=1||moe.compared>=moe_observation_cap){++moe.skipped;continue;}
            auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
            if(!stream){++moe.skipped;continue;}
            cudaStreamCaptureStatus capture{};
            ck(cudaStreamIsCapturing(stream,&capture));
            if(capture!=cudaStreamCaptureStatusNone){++moe.skipped;continue;}
            // Explicit synchronization is for the read-only diagnostic,
            // not part of the normal routed primitive. Source pointers
            // still belong to this isolated node and cannot alias output.
            ggml_backend_synchronize(b);
            const auto values=p.output_bytes/sizeof(float);
            std::vector<float> stock(values),native(values);
            std::vector<std::int32_t> selected(p.slots);
            std::vector<std::uint32_t> flags(p.slots);
            ggml_backend_tensor_get(t,stock.data(),0,p.output_bytes);
            ggml_backend_tensor_get(ids,selected.data(),0,p.id_bytes);
            std::set<unsigned> distinct;
            for(auto id:selected){
                need(id>=0&&unsigned(id)<p.matrix.experts,"stock routed ID outside expert table");
                distinct.insert(unsigned(id));
            }
            ck(rt::submit_routed(p,w->data,ggml_nbytes(w),static_cast<const float*>(x->data),ggml_nbytes(x),
                static_cast<const std::int32_t*>(ids->data),ggml_nbytes(ids),
                moe_buffers.output,moe_output_cap,moe_buffers.status,moe_status_cap*sizeof(std::uint32_t),
                moe_buffers.scratch,moe_workspace_cap,stream));
            ck(cudaStreamSynchronize(stream));
            ck(cudaMemcpy(native.data(),moe_buffers.output,p.output_bytes,cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(flags.data(),moe_buffers.status,p.status_bytes,cudaMemcpyDeviceToHost));
            for(auto flag:flags)need(flag==0,"routed shadow device status");
            auto key=MoeShape{type,p.matrix.rows,p.matrix.cols,p.matrix.experts,p.slots,p.input_vectors};
            auto& st=moe.shapes[key];
            st.error.add(stock,native,ggml_get_name(w));
            st.selected_slots+=p.slots;st.distinct_experts+=distinct.size();
            st.selected_bytes+=std::uint64_t(p.slots)*p.matrix.expert_bytes;
            st.unique_selected_bytes+=std::uint64_t(distinct.size())*p.matrix.expert_bytes;
            st.resident_bytes+=p.matrix.weight_bytes;
            for(unsigned id:distinct)++moe.hits[ggml_get_name(w)][id];
            ++moe.compared;
        }
    }
    void observe_access(ggml_backend_t b,ggml_tensor* const* nodes,int n){
        // Isolate each CPU or CUDA expert projection. Read
        // IDs while the stock node's input buffers are still live.
        for(int i=0;i<n;++i){
            auto* t=nodes[i];
            if(!access_node(b,t))continue;
            auto* w=t->src[0];auto* x=t->src[1];auto* ids=t->src[2];
            auto skip=[&](const char* why){
                if(++access_skipped<=8){
                    std::cout<<"rax_moe_access_skipped backend="<<(access_cpu(b)?"CPU":"CUDA0")
                        <<" reason="<<why<<" tensor="<<(w?ggml_get_name(w):"(missing)")<<std::endl;
                }
            };
            if(n!=1||accesses.size()>=access_cap||!w||!x||!ids||
               w->ne[0]<=0||w->ne[0]>65536||w->ne[1]<=0||w->ne[1]>65536||
               w->ne[2]<=0||w->ne[2]>1024||w->ne[3]!=1||
               ids->type!=GGML_TYPE_I32||ids->ne[0]<=0||ids->ne[0]>w->ne[2]||
               ids->ne[1]!=1||ids->ne[2]!=1||ids->ne[3]!=1||ids->nb[0]!=4||
               x->ne[0]!=w->ne[0]||x->ne[1]<=0||ids->ne[0]%x->ne[1]!=0||
               x->ne[2]!=1||x->ne[3]!=1||
               t->ne[0]!=w->ne[1]||t->ne[1]!=ids->ne[0]||t->ne[2]!=1||t->ne[3]!=1||
               !ggml_is_contiguous(w)||!ggml_is_contiguous(ids)||
               w->ne[0]%ggml_blck_size(w->type)!=0){
                skip("shape_or_layout");continue;
            }
            if(!access_owned(b,w)||!access_owned(b,ids)||!access_owned(b,t)){
                skip("buffer_ownership");continue;
            }
            if(tensor_overlap(ids,t)){skip("ids_alias_output");continue;}
            const auto one=ggml_row_size(w->type,w->ne[0])*std::size_t(w->ne[1]);
            if(w->nb[2]!=one||ggml_nbytes(w)!=one*std::size_t(w->ne[2])||
               ggml_nbytes(ids)!=std::size_t(ids->ne[0])*4){
                skip("extent");continue;
            }
            ExpertAccess a;
            a.step=access_step;a.type=unsigned(w->type);a.cols=unsigned(w->ne[0]);
            a.rows=unsigned(w->ne[1]);a.experts=unsigned(w->ne[2]);a.vectors=unsigned(x->ne[1]);
            a.expert_bytes=one;a.name=ggml_get_name(w);a.cpu=access_cpu(b);
            if(a.name.empty()||a.name.find_first_of("\t\r\n")!=std::string::npos){
                skip("invalid_tensor_name");continue;
            }
            // Diagnostic only; no timing claim. No data written to graph.
            ggml_backend_synchronize(b);
            a.ids.resize(std::size_t(ids->ne[0]));
            ggml_backend_tensor_get(ids,a.ids.data(),0,a.ids.size()*4);
            for(auto id:a.ids)need(id>=0&&unsigned(id)<a.experts,"trace invalid expert ID");
            accesses.push_back(std::move(a));
        }
    }
    // Read the stock result before any next node can reuse it. Candidate
    // results are written only to our independent scratch output buffer.
    // Never substitute a candidate while gathering these comparisons.
    static bool after_stock(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& s=*static_cast<Live*>(u);
        try{
            if(s.failure)return false;
            if(s.mode==Mode::moe_access){s.observe_access(b,nodes,n);return true;}
            if(s.mode==Mode::moe_shadow){s.observe_moe(b,nodes,n);return true;}
            rt::Plan p;
            if(s.mode!=Mode::shadow||!s.audit||n!=1||!s.match(b,nodes[0],p))return true;
            if(s.shadow_seen>=shadow_limit){++s.shadow_skipped;return true;}
            auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
            if(!stream){++s.shadow_skipped;return true;}
            cudaStreamCaptureStatus status{};
            ck(cudaStreamIsCapturing(stream,&status));
            if(status!=cudaStreamCaptureStatusNone){++s.shadow_skipped;return true;}
            ggml_backend_synchronize(b);
            auto* t=nodes[0];auto* w=t->src[0];auto* x=t->src[1];
            // Reject an input that could have been overwritten by stock.
            auto overlap=[](const ggml_tensor* a,const ggml_tensor* z){
                auto x=reinterpret_cast<std::uintptr_t>(a->data),y=reinterpret_cast<std::uintptr_t>(z->data);
                return x<y+ggml_nbytes(z)&&y<x+ggml_nbytes(a);
            };
            if(overlap(x,t)||overlap(w,t)){++s.shadow_skipped;return true;}
            std::vector<float> stock(p.rows),input(p.cols),native(p.rows),fp(p.rows);
            ggml_backend_tensor_get(t,stock.data(),0,stock.size()*sizeof(float));
            ggml_backend_tensor_get(x,input.data(),0,input.size()*sizeof(float));
            auto& stat=s.shadow_stats[p.type];
            const rt::Route routes[]={rt::Route::fp32,rt::Route::digit8,rt::Route::digit8_residual,rt::Route::q8_1_compat,rt::Route::q8_1_ordered};
            for(unsigned k=0;k<5;++k){
                rt::Plan q;
                if(!rt::prepare(q,p.type,p.rows,p.cols,1,routes[k])){need(k>=3,"shadow plan");continue;}
                if(k==3)++stat.compat_nodes;
                need(q.workspace_bytes<=scratch_bytes&&q.rows<=shadow_rows,"shadow capacity");
                ck(rt::submit(q,0,w->data,ggml_nbytes(w),static_cast<const float*>(x->data),ggml_nbytes(x),
                              s.shadow_out,shadow_rows*sizeof(float),s.scratch,scratch_bytes,stream));
                ck(cudaStreamSynchronize(stream));
                ck(cudaMemcpy(native.data(),s.shadow_out,native.size()*sizeof(float),cudaMemcpyDeviceToHost));
                stat.error[k].add(stock,native,ggml_get_name(w));
                if(k==4)s.ordered_shapes[shape(q)].add(stock,native,ggml_get_name(w));
                if(!k)fp=native;
            }
            // Independent audit of packed source bytes at multiple row
            // positions. This differentiates stock approximation from
            // incorrect reference indexing/weight decoding.
            const auto stride=ggml_row_size(w->type,p.cols);
            auto* traits=ggml_get_type_traits(w->type);
            need(traits&&traits->to_float,"shadow GGML codec");
            std::vector<std::uint8_t> raw(stride);
            std::vector<float> decoded(p.cols);
            std::set<unsigned> rows{0,p.rows/2,p.rows-1};
            for(unsigned r:rows){
                ggml_backend_tensor_get(w,raw.data(),std::size_t(r)*stride,stride);
                traits->to_float(raw.data(),decoded.data(),p.cols);
                double dot=0,bound=0;
                for(unsigned j=0;j<p.cols;++j){
                    need(std::isfinite(input[j])&&std::isfinite(decoded[j]),"shadow finite input/weight");
                    double v=double(decoded[j])*input[j];dot+=v;bound+=std::abs(v);
                }
                double den=std::max(1.0,bound);
                stat.stock_math_max=std::max(stat.stock_math_max,std::abs(double(stock[r])-dot)/den);
                stat.native_math_max=std::max(stat.native_math_max,std::abs(double(fp[r])-dot)/den);
                ++stat.math_rows;
            }
            ++s.shadow_seen;++stat.nodes;stat.outputs+=p.rows;
            return true;
        }catch(...){s.failure=std::current_exception();return false;}
    }
    static int dispatch(void* u,ggml_backend_t b,ggml_tensor* const* nodes,int n)noexcept{
        auto& s=*static_cast<Live*>(u);
        try{
            if(s.failure)return -1;
            if(s.mode==Mode::moe_access)return 0;
            if(moe_mode(s.mode)){
                if(!s.moe_policy)return 0; // existing warmup-only shadow/control
                rt::RoutedPlan p;
                if(n!=1||!s.match_moe(b,nodes[0],p))return 0;
                auto& count=s.moe_execution;
                ++count.windows;
                ++count.coverage[moe_shape(p)];
                if(s.mode!=Mode::moe_native)return 0; // identical window control
                auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
                if(!stream||(s.previous_stream&&s.previous_stream!=stream)||
                   p.slots>moe_native_status_cap-s.moe_status_used){
                    ++count.fallbacks;return 0;
                }
                cudaStreamCaptureStatus capture{};
                ck(cudaStreamIsCapturing(stream,&capture));
                if(capture!=cudaStreamCaptureStatusNone){++count.fallbacks;return 0;}
                s.previous_stream=stream;
                auto* t=nodes[0];auto* w=t->src[0];auto* x=t->src[1];auto* ids=t->src[2];
                // Same qualified packed route as shadow. IDs stay on
                // device. Each output is written in its original slot.
                // Scratch is reused in order on the one borrowed stream;
                // distinct status slices survive until decode retirement.
                ck(rt::submit_routed(p,w->data,ggml_nbytes(w),
                    static_cast<const float*>(x->data),ggml_nbytes(x),
                    static_cast<const std::int32_t*>(ids->data),ggml_nbytes(ids),
                    static_cast<float*>(t->data),ggml_nbytes(t),
                    s.moe_buffers.status+s.moe_status_used,p.status_bytes,
                    s.moe_buffers.scratch,moe_workspace_cap,stream));
                s.moe_status_used+=p.slots;
                ++count.native_nodes;count.slots+=p.slots;
                count.selected_bytes+=std::uint64_t(p.slots)*p.matrix.expert_bytes;
                return 1;
            }
            auto expected_slot=std::exchange(s.reusable_slot,nullptr);
            rt::Plan p;
            if(n!=1||!s.match(b,nodes[0],p))return 0;
            ++s.count.windowed;
            if(s.mode==Mode::windowed||s.mode==Mode::shadow)return 0;
            auto stream=reinterpret_cast<cudaStream_t>(roots_cuda_backend_compute_stream(b));
            if(!stream||(s.previous_stream&&s.previous_stream!=stream)){
                ++s.count.stream_fallback;return 0;
            }
            cudaStreamCaptureStatus status{};
            ck(cudaStreamIsCapturing(stream,&status));
            if(status!=cudaStreamCaptureStatusNone){++s.count.stream_fallback;return 0;}
            s.previous_stream=stream;
            need(p.workspace_bytes<=scratch_bytes&&(!p.workspace_bytes||s.scratch),"live workspace");
            auto* t=nodes[0];auto* w=t->src[0];auto* x=t->src[1];
            // A reusable activation may cross only the exact next node
            // slot in this split. Every dispatch consumes the capability;
            // stock, fallback, stream change or new decode invalidates it.
            bool reuse=shared_mode(s.mode)&&expected_slot==nodes&&s.reusable_backend==b&&
                s.reusable_input==x&&s.reusable_data==x->data&&s.reusable_cols==p.cols&&s.reusable_stream==stream;
            auto fn=reuse?rt::submit_prepared:rt::submit;
            ck(fn(p,0,w->data,ggml_nbytes(w),static_cast<const float*>(x->data),ggml_nbytes(x),
                        static_cast<float*>(t->data),ggml_nbytes(t),s.scratch,s.scratch?scratch_bytes:0,stream));
            if(shared_mode(s.mode)){
                if(reuse)++s.count.preparation_reuses;
                else ++s.count.preparation_launches;
                s.reusable_slot=s.next_slot;
                s.reusable_backend=b;s.reusable_input=x;s.reusable_data=x->data;
                s.reusable_cols=p.cols;s.reusable_stream=stream;
            }
            ++s.count.projections;s.count.source_bytes+=p.weight_bytes;++s.count.by_type[p.type];
            if(s.audit)s.observe(b,t,p);
            return 1;
        }catch(...){s.failure=std::current_exception();return -1;}
    }
    void decode(llama_context* c,std::vector<Token>& tokens,bool warm){
        audit=warm;
        previous_stream=nullptr; // prior call retired at llama_synchronize
        moe_status_used=0;
        next_slot=nullptr;reusable_slot=nullptr;reusable_backend=nullptr;
        reusable_input=nullptr;reusable_data=nullptr;reusable_stream=nullptr;reusable_cols=0;
        auto* prev=roots_live_graph_set(mode==Mode::stock||(moe_mode(mode)&&!moe_policy&&!warm)?nullptr:&hook);
        struct Scope{roots_live_graph_hook* p;~Scope(){roots_live_graph_set(p);}}scope{prev};
        auto status=llama_decode(c,llama_batch_get_one(tokens.data(),int(tokens.size())));
        llama_synchronize(c);
        if(failure)std::rethrow_exception(failure);
        need(status==0,"live decode");
        if(moe_status_used){
            need(mode==Mode::moe_native&&previous_stream,"routed retirement");
            // Qualification only: one bounded status read per token
            // after the context's normal synchronization. No ID or
            // activation copy, no per-projection host wait.
            ck(cudaStreamSynchronize(previous_stream));
            std::vector<std::uint32_t> flags(moe_status_used);
            ck(cudaMemcpy(flags.data(),moe_buffers.status,flags.size()*sizeof(std::uint32_t),cudaMemcpyDeviceToHost));
            for(auto v:flags)need(v==0,"native routed ID status");
            moe_execution.checked_slots+=flags.size();
        }
        audit=false;
        if(mode==Mode::moe_access)++access_step;
    }
};
static std::vector<Token> tokenize(const llama_vocab* v,const char* prompt){
    std::string s(prompt);std::vector<Token> x(s.size()+64);
    int n=llama_tokenize(v,s.data(),int(s.size()),x.data(),int(x.size()),true,false);
    need(n>0&&n<=128,"prompt tokenization");x.resize(n);return x;
}
static unsigned top(const std::vector<float>& x){
    return unsigned(std::max_element(x.begin(),x.end())-x.begin());
}
static double lse(const std::vector<float>& x){
    double m=x[top(x)],sum=0;
    for(float v:x){need(std::isfinite(v),"nonfinite logits");sum+=std::exp(double(v)-m);}
    return m+std::log(sum);
}
struct Step {Token fed;std::vector<float> logits;};
struct Trial {std::vector<Step> steps;Counters count;ShadowStats shadow;ShapeStats ordered_shapes;MoeTrace moe;MoeExecution moe_execution;std::vector<ExpertAccess> accesses;unsigned access_skipped{},access_other_device{},access_cpu_nodes{};double prefill_ms{},decode_ms{};unsigned timed_steps{},shadow_skipped{};};
static Trial run(llama_model* model,const char* prompt,unsigned steps,Mode mode,const Trial* teacher,unsigned only_type=0,const ShapePolicy* policy=nullptr,const MoePolicy* routed=nullptr){
    // Live outlives the context, and the context is destroyed before
    // freeing scratch. Warmup uses real decode activations but is not timed.
    Live native(mode,only_type,policy,routed);
    auto cp=llama_context_default_params();cp.n_ctx=512;cp.n_batch=128;cp.n_ubatch=128;
    cp.n_threads=20;cp.n_threads_batch=24;
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model,cp),llama_free);
    need(bool(ctx),"llama context");
    const auto* v=llama_model_get_vocab(model);unsigned nv=llama_vocab_n_tokens(v);
    need(nv&&nv<1000000,"vocabulary bounds");
    auto prompt_tokens=tokenize(v,prompt);Trial out;
    auto start=Clock::now();
    need(llama_decode(ctx.get(),llama_batch_get_one(prompt_tokens.data(),int(prompt_tokens.size())))==0,"stock prefill");
    llama_synchronize(ctx.get());out.prefill_ms=elapsed(start);
    auto logits=[&]{
        const float* p=llama_get_logits_ith(ctx.get(),-1);need(p!=nullptr,"no logits");
        std::vector<float> z(p,p+nv);(void)lse(z);return z;
    };
    auto z=logits();
    for(unsigned i=0;i<steps;++i){
        Token next=teacher?teacher->steps.at(i).fed:Token(top(z));
        std::vector<Token> x{next};start=Clock::now();
        native.decode(ctx.get(),x,i==0);
        double ms=elapsed(start);z=logits();
        if(i){out.decode_ms+=ms;++out.timed_steps;}
        out.steps.push_back({next,std::move(z)});z=out.steps.back().logits;
    }
    out.count=std::move(native.count);
    out.shadow=std::move(native.shadow_stats);out.ordered_shapes=std::move(native.ordered_shapes);out.shadow_skipped=native.shadow_skipped;
    out.moe=std::move(native.moe);out.moe_execution=std::move(native.moe_execution);
    out.accesses=std::move(native.accesses);out.access_skipped=native.access_skipped;out.access_other_device=native.access_other_device;out.access_cpu_nodes=native.access_cpu_nodes;
    return out;
}
struct Compare{
    unsigned steps{},matches{};double kl{},nll_delta{},max_diff{},relative_l2{};
    std::uint64_t exact_logits{},total_logits{};
    void add(const Trial& a,const Trial& b){
        need(a.steps.size()==b.steps.size(),"teacher length");
        for(unsigned i=0;i<a.steps.size();++i){
            const auto& x=a.steps[i];const auto& y=b.steps[i];
            need(x.fed==y.fed&&x.logits.size()==y.logits.size(),"teacher mismatch");
            double za=lse(x.logits),zb=lse(y.logits),k=0,se=0,ss=0;
            unsigned expected=top(x.logits);
            matches+=expected==top(y.logits);++steps;
            nll_delta+=(zb-y.logits[expected])-(za-x.logits[expected]);
            for(unsigned j=0;j<x.logits.size();++j){
                exact_logits+=std::bit_cast<std::uint32_t>(x.logits[j])==std::bit_cast<std::uint32_t>(y.logits[j]);
                ++total_logits;
                double p=double(x.logits[j])-za,q=double(y.logits[j])-zb;
                k+=std::exp(p)*(p-q);
                double d=double(x.logits[j])-y.logits[j];max_diff=std::max(max_diff,std::abs(d));
                se+=d*d;ss+=double(x.logits[j])*x.logits[j];
            }
            kl+=std::max(0.0,k);
            relative_l2=std::max(relative_l2,std::sqrt(se/std::max(1e-30,ss)));
        }
    }
};
// Independent calibration, then joint validation on unseen prompts.
// All rows must match for every observed projection of a type. Restrict
// the policy further to shapes observed at least twice. Nothing is
// persisted or enabled in the installed host.
static bool exact(const ShadowError& e){
    return e.total_nodes&&e.total_values&&e.exact_nodes==e.total_nodes&&e.exact_values==e.total_values;
}
static double median(std::vector<double> x){
    need(!x.empty(),"empty timing samples");std::sort(x.begin(),x.end());return x[x.size()/2];
}
static int qualify_policy(llama_model* model,unsigned steps,const ShadowStats& stats,
                          const ShapeStats& shapes,unsigned skipped,bool shared=false,bool paired=false){
    ShapePolicy policy;
    std::set<unsigned> types;
    for(const auto& [key,e]:shapes){
        auto [type,rows,cols]=key;
        auto it=stats.find(type);
        bool type_exact=it!=stats.end()&&exact(it->second.error[4])&&
            it->second.error[4].total_nodes==it->second.nodes;
        bool admit=!skipped&&type_exact&&exact(e)&&e.total_nodes>=2&&(!shared||type==12||type==13);
        if(admit){policy.insert(key);types.insert(type);}
        std::cout<<"rax_policy_shape type="<<type<<" rows="<<rows<<" cols="<<cols
            <<" exact_projections="<<e.exact_nodes<<" total_projections="<<e.total_nodes
            <<" type_all_exact="<<(type_exact?"yes":"no")
            <<" candidate="<<(admit?"yes":"no")<<'\n';
    }
    std::cout<<"rax_policy_calibration=yes candidate_types="<<types.size()
        <<" candidate_shapes="<<policy.size()<<" shadow_skipped="<<skipped<<std::endl;
    if(policy.empty()){
        std::cout<<"rax_policy_result=stock_only reason=no_fully_qualified_shapes production_enabled=no"<<std::endl;
        return 0;
    }
    const char* prompts[]={
        "Explain how a river delta forms, in three concise sentences.",
        "Write a small example of binary search and explain its loop invariant."
    };
    std::vector<double> stock_times,window_times,native_times;
    bool quality=true;
    std::uint64_t total_projections=0,total_pairs=0,total_prep_bytes=0,total_preparations=0,total_reuses=0;
    Mode candidate=paired?Mode::paired:shared?Mode::shared:Mode::ordered;
    // Three paired rounds to reduce timing noise. Stock is always the
    // teacher for that round. Windowed control uses the same allowlist;
    // reverse candidate/control order on the middle round.
    for(unsigned round=0;round<(shared?1u:3u);++round){
        Compare window_cmp,native_cmp;Counters count;
        double stock_ms=0,window_ms=0,native_ms=0;unsigned timed=0;
        for(const char* prompt:prompts){
            auto stock=run(model,prompt,steps,Mode::stock,nullptr);
            Trial window,native;
            if(round%2){
                native=run(model,prompt,steps,candidate,&stock,0,&policy);
                window=run(model,prompt,steps,Mode::windowed,&stock,0,&policy);
            }else{
                window=run(model,prompt,steps,Mode::windowed,&stock,0,&policy);
                native=run(model,prompt,steps,candidate,&stock,0,&policy);
            }
            window_cmp.add(stock,window);native_cmp.add(stock,native);count.merge(native.count);
            need(stock.timed_steps==window.timed_steps&&stock.timed_steps==native.timed_steps,"policy timing counts");
            stock_ms+=stock.decode_ms;window_ms+=window.decode_ms;native_ms+=native.decode_ms;timed+=stock.timed_steps;
        }
        need(timed&&stock_ms>0&&window_ms>0&&native_ms>0,"policy timing");
        bool control_exact=window_cmp.total_logits&&window_cmp.exact_logits==window_cmp.total_logits;
        bool logits_exact=native_cmp.total_logits&&native_cmp.exact_logits==native_cmp.total_logits;
        bool coverage=count.projections>0&&count.stream_fallback==0;
        for(unsigned type:types)if(!count.by_type.contains(type))coverage=false;
        if(shared)coverage&=count.preparation_launches+count.preparation_reuses==count.projections&&count.preparation_reuses<=count.adjacent_pairs;
        double kl=native_cmp.kl/native_cmp.steps;
        bool pass=control_exact&&logits_exact&&coverage&&native_cmp.matches==native_cmp.steps&&kl<=1e-4;
        quality&=pass;
        stock_times.push_back(stock_ms/timed);window_times.push_back(window_ms/timed);native_times.push_back(native_ms/timed);
        total_projections+=count.projections;total_pairs+=count.adjacent_pairs;total_prep_bytes+=count.potential_preparation_bytes;
        total_preparations+=count.preparation_launches;total_reuses+=count.preparation_reuses;
        std::cout<<"rax_policy_round="<<round<<" teacher_tokens="<<native_cmp.steps
            <<" stock_tps="<<1000*timed/stock_ms<<" matched_window_tps="<<1000*timed/window_ms
            <<" native_tps="<<1000*timed/native_ms<<" top1_agreement="<<double(native_cmp.matches)/native_cmp.steps
            <<" mean_kl="<<kl<<" max_abs_logit_diff="<<native_cmp.max_diff
            <<" exact_logits="<<native_cmp.exact_logits<<" total_logits="<<native_cmp.total_logits
            <<" matched_window_exact="<<(control_exact?"yes":"no")<<" native_projections="<<count.projections
            <<" stream_fallbacks="<<count.stream_fallback<<" potential_adjacent_reuse="<<count.adjacent_pairs
            <<" preparation_launches="<<count.preparation_launches<<" preparation_reuses="<<count.preparation_reuses
            <<" quality="<<(pass?"pass":"fail")<<std::endl;
        for(auto [type,n]:count.by_type)std::cout<<"rax_policy_coverage round="<<round<<" type="<<type<<" projections="<<n<<'\n';
    }
    double stock=median(stock_times),window=median(window_times),native=median(native_times);
    bool faster=stock/native>=1.03;
    std::cout<<"rax_policy_result="<<(quality?(faster?"quality_and_speed_pass":"quality_pass_stock_faster_or_within_margin"):"quality_fail")
        <<" candidate_types="<<types.size()<<" candidate_shapes="<<policy.size()
        <<" median_stock_tps="<<1000/stock<<" median_matched_window_tps="<<1000/window
        <<" median_native_tps="<<1000/native<<" speedup_vs_stock="<<stock/native
        <<" speedup_vs_matched_window="<<window/native<<" native_projections="<<total_projections
        <<" potential_adjacent_reuse="<<total_pairs<<" potential_preparation_bytes="<<total_prep_bytes
        <<" route="<<label(candidate)<<" preparation_launches="<<total_preparations
        <<" preparation_reuses="<<total_reuses<<" preparation_reused="<<(total_reuses?"yes":"no")
        <<" timing_rounds="<<(shared?1:3)<<" production_enabled=no"<<std::endl;
    return 0;
}
static int qualify_moe_native(llama_model* model,unsigned steps,const MoePolicy& policy){
    const char* prompts[]={
        "Explain how a river delta forms, in three concise sentences.",
        "Write a small example of binary search and explain its loop invariant."
    };
    Compare control,result;
    MoeExecution windows,native;
    double stock_ms=0,window_ms=0,native_ms=0;unsigned timed=0;
    for(const char* prompt:prompts){
        auto stock=run(model,prompt,steps,Mode::stock,nullptr);
        auto window=run(model,prompt,steps,Mode::moe_windowed,&stock,0,nullptr,&policy);
        auto routed=run(model,prompt,steps,Mode::moe_native,&stock,0,nullptr,&policy);
        control.add(stock,window);result.add(stock,routed);
        windows.merge(window.moe_execution);native.merge(routed.moe_execution);
        need(stock.timed_steps==window.timed_steps&&stock.timed_steps==routed.timed_steps,"MoE timing counts");
        stock_ms+=stock.decode_ms;window_ms+=window.decode_ms;native_ms+=routed.decode_ms;timed+=stock.timed_steps;
    }
    auto exact_logits=[](const Compare& c){
        return c.steps&&c.total_logits&&c.exact_logits==c.total_logits&&c.matches==c.steps;
    };
    bool matched=exact_logits(control),quality=exact_logits(result);
    bool coverage=native.native_nodes&&native.windows==native.native_nodes&&native.fallbacks==0&&
        native.slots==native.checked_slots&&native.coverage==windows.coverage&&
        native.windows==windows.windows&&windows.native_nodes==0;
    for(const auto& key:policy)if(!native.coverage.contains(key))coverage=false;
    need(timed&&stock_ms>0&&window_ms>0&&native_ms>0,"MoE timing");
    for(const auto& [key,n]:native.coverage){
        auto [type,rows,cols,experts,slots,vectors]=key;
        std::cout<<"rax_moe_native_coverage type="<<type<<" rows="<<rows<<" cols="<<cols
            <<" resident_experts="<<experts<<" selected_slots="<<slots<<" input_vectors="<<vectors
            <<" candidate_windows="<<n<<'\n';
    }
    bool pass=matched&&quality&&coverage;
    std::cout<<"rax_moe_native_result="<<(pass?"exact_decoder_candidate":"not_qualified")
        <<" teacher_tokens="<<result.steps<<" top1_agreement="<<double(result.matches)/result.steps
        <<" mean_kl="<<result.kl/result.steps<<" max_abs_logit_diff="<<result.max_diff
        <<" exact_logits="<<result.exact_logits<<" total_logits="<<result.total_logits
        <<" matched_window_exact="<<(matched?"yes":"no")<<" coverage_exact="<<(coverage?"yes":"no")
        <<" native_nodes="<<native.native_nodes<<" matched_stock_windows="<<windows.windows
        <<" fallbacks="<<native.fallbacks<<" selected_slots="<<native.slots<<" checked_slots="<<native.checked_slots
        <<" preparation_launches="<<native.native_nodes<<" projection_launches="<<native.native_nodes
        <<" selected_matrix_bytes="<<native.selected_bytes
        <<" stock_tps="<<1000*timed/stock_ms<<" matched_window_tps="<<1000*timed/window_ms
        <<" native_tps="<<1000*timed/native_ms<<" speedup_vs_stock="<<stock_ms/native_ms
        <<" speedup_vs_matched_window="<<window_ms/native_ms
        <<" timing_rounds=1 status_read_per_token=yes production_enabled=no"<<std::endl;
    return pass?0:2;
}
static int qualify_moe_shadow(llama_model* model,unsigned steps,const char* const* prompts,bool execute=false){
    Compare window_control,shadow_control,ordinary_control;
    MoeTrace trace;
    unsigned calibration_steps=execute?2:steps;
    for(unsigned j=0;j<2;++j){
        auto stock=run(model,prompts[j],calibration_steps,Mode::stock,nullptr);
        auto window=run(model,prompts[j],calibration_steps,Mode::moe_windowed,&stock);
        auto shadow=run(model,prompts[j],calibration_steps,Mode::moe_shadow,&stock);
        window_control.add(stock,window);
        ordinary_control.add(stock,shadow);
        shadow_control.add(window,shadow);
        trace.merge(shadow.moe);
    }
    auto identical=[](const Compare& c){return c.total_logits&&c.exact_logits==c.total_logits&&c.matches==c.steps;};
    bool windows_exact=identical(window_control),shadow_exact=identical(shadow_control),stock_exact=identical(ordinary_control);
    std::uint64_t values=0,exact_values=0,exact_nodes=0,nodes=0,selected_bytes=0,unique_bytes=0,resident_bytes=0;
    for(const auto& [key,st]:trace.shapes){
        auto [type,rows,cols,experts,slots,vectors]=key;
        const auto& e=st.error;
        values+=e.total_values;exact_values+=e.exact_values;exact_nodes+=e.exact_nodes;nodes+=e.total_nodes;
        selected_bytes+=st.selected_bytes;unique_bytes+=st.unique_selected_bytes;resident_bytes+=st.resident_bytes;
        std::cout<<"rax_moe_shadow_shape type="<<type<<" rows="<<rows<<" cols="<<cols<<" resident_experts="<<experts
            <<" selected_slots="<<slots<<" input_vectors="<<vectors
            <<" exact_projections="<<e.exact_nodes<<" total_projections="<<e.total_nodes
            <<" exact_values="<<e.exact_values<<" total_values="<<e.total_values
            <<" relative_l2="<<e.rel()<<" max_abs="<<e.max_abs<<" worst_tensor="<<e.worst_tensor
            <<" selected_slots_total="<<st.selected_slots<<" unique_experts_total="<<st.distinct_experts
            <<" selected_matrix_bytes="<<st.selected_bytes<<" unique_selected_matrix_bytes="<<st.unique_selected_bytes
            <<" all_resident_matrix_bytes="<<st.resident_bytes
            <<" candidate="<<(windows_exact&&shadow_exact&&stock_exact&&!trace.skipped&&exact(e)?"yes":"no")<<std::endl;
    }
    for(const auto& [key,n]:trace.rejected)
        std::cout<<"rax_moe_rejected type="<<key.first<<" reason="<<key.second<<" nodes="<<n<<'\n';
    for(const auto& [name,h]:trace.hits){
        std::cout<<"rax_moe_expert_trace tensor="<<name<<" unique_ids="<<h.size()<<" hits=";
        bool first=true;for(auto [id,n]:h){if(!first)std::cout<<',';first=false;std::cout<<id<<':'<<n;}
        std::cout<<'\n';
    }
    bool pass=windows_exact&&shadow_exact&&stock_exact&&trace.compared&&
        trace.skipped==0&&trace.eligible==trace.compared&&nodes==trace.compared&&exact_nodes==nodes&&values==exact_values;
    std::cout<<"rax_moe_shadow_result="<<(pass?"exact_candidate":!trace.compared?"no_eligible_observations":"not_qualified")
        <<" observed_cuda_moe_nodes="<<trace.observed<<" eligible="<<trace.eligible
        <<" compared="<<trace.compared<<" skipped="<<trace.skipped
        <<" exact_projections="<<exact_nodes<<" total_projections="<<nodes
        <<" exact_values="<<exact_values<<" total_values="<<values
        <<" window_control_exact="<<(windows_exact?"yes":"no")
        <<" shadow_control_exact="<<(shadow_exact?"yes":"no")
        <<" ordinary_stock_logits_exact="<<(stock_exact?"yes":"no")
        <<" exact_decoder_logits="<<ordinary_control.exact_logits<<" total_decoder_logits="<<ordinary_control.total_logits
        <<" selected_matrix_bytes="<<selected_bytes<<" unique_selected_matrix_bytes="<<unique_bytes
        <<" all_resident_matrix_bytes="<<resident_bytes<<" physical_traffic_measured=no"
        <<" downstream_stock=yes native_graph_outputs=0 production_enabled=no"<<std::endl;
    if(execute){
        // Conservative admission: all observed eligible nodes and both
        // controls must match, with at least two observations per shape.
        MoePolicy policy;
        if(pass)for(const auto& [key,st]:trace.shapes)
            if(exact(st.error)&&st.error.total_nodes>=2)policy.insert(key);
        if(policy.empty()){
            std::cout<<"rax_moe_native_result=not_qualified reason=no_exact_calibration_policy production_enabled=no"<<std::endl;
            return 2;
        }
        return qualify_moe_native(model,steps,policy);
    }
    // A diagnostic mismatch is a result rather than a process error.
    return 0;
}
static int capture_moe_access(llama_model* model,unsigned steps,const char* const* prompts,
        const std::filesystem::path& model_path,const std::filesystem::path& destination){
    need(!std::filesystem::exists(destination),"trace output exists; choose a new filename");
    auto file_bytes=std::filesystem::file_size(model_path);
    Compare parity;std::array<std::vector<ExpertAccess>,2> records;
    unsigned skipped=0,other=0;
    std::uint64_t observed_cuda=0,observed_cpu=0,count=0,captured_cpu=0;
    bool per_prompt_complete=true;
    for(unsigned j=0;j<2;++j){
        auto stock=run(model,prompts[j],steps,Mode::stock,nullptr);
        auto trace=run(model,prompts[j],steps,Mode::moe_access,&stock);
        parity.add(stock,trace);
        skipped+=trace.access_skipped;other+=trace.access_other_device;
        observed_cuda+=trace.count.expert_stock;observed_cpu+=trace.access_cpu_nodes;
        auto cpu_count=std::count_if(trace.accesses.begin(),trace.accesses.end(),[](const ExpertAccess& a){return a.cpu;});
        captured_cpu+=cpu_count;count+=trace.accesses.size();
        per_prompt_complete&=std::uint64_t(cpu_count)==trace.access_cpu_nodes&&
            trace.accesses.size()-std::size_t(cpu_count)==trace.count.expert_stock;
        records[j]=std::move(trace.accesses);
    }
    bool exact=parity.total_logits&&parity.total_logits==parity.exact_logits&&parity.matches==parity.steps;
    bool coverage=count&&count==observed_cuda+observed_cpu&&captured_cpu==observed_cpu&&
        count-captured_cpu==observed_cuda&&per_prompt_complete&&!skipped&&!other;
    for(const auto& seq:records){
        std::set<unsigned> tokens;for(const auto& a:seq)tokens.insert(a.step);
        coverage&=tokens.size()==steps;
    }
    std::cout<<"rax_moe_access_result="<<(exact&&coverage?"validated":"not_qualified")
        <<" records="<<count<<" observed_cuda_nodes="<<observed_cuda<<" observed_cpu_nodes="<<observed_cpu
        <<" captured_cuda_nodes="<<count-captured_cpu<<" captured_cpu_nodes="<<captured_cpu<<" skipped="<<skipped
        <<" other_device_nodes="<<other<<" exact_logits="<<parity.exact_logits
        <<" total_logits="<<parity.total_logits<<" prompts=2 steps="<<steps
        <<" physical_traffic_measured=no downstream_stock=yes"<<std::endl;
    if(!exact||!coverage)return 2;
    need(std::filesystem::file_size(model_path)==file_bytes,"model extent changed");
    // The final marker is required by the replay parser. A failed or
    // truncated write cannot be interpreted as a complete trace.
    need(!std::filesystem::exists(destination),"trace output already exists");
    std::ofstream out(destination,std::ios::binary);
    need(bool(out),"open trace output");
    out<<"RMT1\t"<<file_bytes<<'\t'<<steps<<"\t2\n";
    for(unsigned j=0;j<2;++j)for(const auto& a:records[j]){
        out<<"A\t"<<j<<'\t'<<a.step<<'\t'<<a.name<<'\t'<<a.type<<'\t'<<a.cols<<'\t'<<a.rows
            <<'\t'<<a.experts<<'\t'<<a.vectors<<'\t'<<a.expert_bytes;
        for(auto id:a.ids)out<<'\t'<<id;
        out<<'\n';
    }
    out<<"END\t"<<count<<"\tstock_exact\n";
    out.close();need(bool(out),"write trace");
    std::cout<<"rax_moe_access_written=yes records="<<count<<" source_identity=extent_and_geometry_only production_enabled=no"<<std::endl;
    return 0;
}
#include "live-moe-page.h"
int main(int argc,char** argv)try{
    need(argc>=2&&argc<=6,"usage: rax-live-probe model.gguf [gpu_layers=24] [steps=8] [--require-quality | --diagnose | --shadow | --compat | --ordered | --qualified | --shared | --paired | --moe-shadow | --moe-native | --moe-trace output.rmt | --moe-page tensor-name | FIRST-LAST@GPU_MiB[~REFERENCE_LAYERS][+warm|+mapped|+async|+workers]]");
    unsigned layers=argc>=3?arg_uint(argv[2],1,256):24;
    unsigned steps=argc>=4?arg_uint(argv[3],2,32):8;
    std::string_view option=argc>=5?argv[4]:"";
    bool strict=option=="--require-quality",paired_policy=option=="--paired",shared_policy=option=="--shared"||paired_policy,qualified_policy=option=="--qualified"||shared_policy,ordered=option=="--ordered",compat=option=="--compat"||ordered,
        diagnose=option=="--diagnose"||compat,shadow=option=="--shadow"||qualified_policy;
    Mode candidate=ordered?Mode::ordered:compat?Mode::compat:Mode::residual;
    bool moe_native=option=="--moe-native",moe_shadow=option=="--moe-shadow"||moe_native;
    bool moe_trace=option=="--moe-trace",moe_page=option=="--moe-page";
    need((moe_trace||moe_page)?argc==6:argc<=5,"trace/page modes require one extra argument");
    need(argc<5||strict||diagnose||shadow||moe_shadow||moe_trace||moe_page,"unknown option");
    llama_log_set([](ggml_log_level l,const char* s,void*){if(l==GGML_LOG_LEVEL_ERROR||l==GGML_LOG_LEVEL_WARN)std::fputs(s,stderr);},nullptr);
    llama_backend_init();struct Guard{~Guard(){llama_backend_free();}}guard;
    ck(cudaSetDevice(0));
    auto mp=llama_model_default_params();
    ggml_backend_dev_t devices[]={ggml_backend_dev_by_name("CUDA0"),nullptr};
    need(devices[0]&&ggml_backend_dev_type(devices[0])==GGML_BACKEND_DEVICE_TYPE_GPU,"CUDA0 unavailable");
    mp.devices=devices;mp.split_mode=LLAMA_SPLIT_MODE_NONE;mp.main_gpu=0;mp.n_gpu_layers=int(layers);
    mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;mp.use_extra_bufts=false;
    if(moe_page)return roots_rax_moe_page(argv[1],mp,steps,argv[5]);
    auto start=Clock::now();
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
    need(bool(model),"model load failed");
    std::size_t free=0,total=0;ck(cudaMemGetInfo(&free,&total));
    std::cout<<"rax_live_model=yes requested_gpu_layers="<<layers<<" model_bytes="<<llama_model_size(model.get())
        <<" load_ms="<<elapsed(start)<<" gpu_free_bytes="<<free<<" gpu_total_bytes="<<total<<std::endl;
    const char* prompts[]={"Explain why metal expands when heated.","Give a short example of how a hash table handles collisions."};
    if(moe_trace)return capture_moe_access(model.get(),steps,prompts,argv[1],argv[5]);
    if(moe_shadow)return qualify_moe_shadow(model.get(),steps,prompts,moe_native);
    std::vector<Trial> teacher;
    double stock_ms=0;unsigned stock_timed=0;
    // One untimed ordinary decode before baseline to warm backend kernels.
    (void)run(model.get(),"Describe the parts of a sailboat.",2,Mode::stock,nullptr);
    for(const char* p:prompts){
        teacher.push_back(run(model.get(),p,steps,Mode::stock,nullptr));
        stock_ms+=teacher.back().decode_ms;stock_timed+=teacher.back().timed_steps;
    }
    need(stock_ms>0&&stock_timed,"stock timing");
    std::cout<<"rax_decoder mode=stock teacher_tokens="<<2*steps<<" timed_tokens="<<stock_timed
        <<" decode_ms="<<stock_ms<<" tokens_per_second="<<1000*stock_timed/stock_ms<<std::endl;
    if(diagnose||shadow){
        Compare control;ShadowStats stats;ShapeStats shapes;unsigned skipped=0;
        for(unsigned j=0;j<2;++j){
            // Only the first decode token is instrumented. The second
            // verifies ordinary stock continuation; no shadow TPS claims.
            auto t=run(model.get(),prompts[j],2,Mode::shadow,&teacher[j]);
            Trial first;first.steps.assign(teacher[j].steps.begin(),teacher[j].steps.begin()+2);
            control.add(first,t);
            for(auto& [type,s]:t.shadow)stats[type].merge(s);
            for(auto& [key,e]:t.ordered_shapes)shapes[key].merge(e);
            skipped+=t.shadow_skipped;
        }
        need(!stats.empty(),"no shadow projections");
        // We must not change stock outputs or the resulting decoder logits.
        need(control.matches==control.steps&&control.max_diff==0.0,"shadow changed stock decoder");
        unsigned nodes=0;
        for(const auto& [type,s]:stats){
            nodes+=s.nodes;
            std::cout<<"rax_shadow type="<<type<<" projections="<<s.nodes<<" outputs="<<s.outputs
                <<" math_rows="<<s.math_rows<<" stock_vs_math_max_normalized="<<s.stock_math_max
                <<" fp32_vs_math_max_normalized="<<s.native_math_max<<std::endl;
            for(unsigned k=0;k<5;++k){
                if(k>=3&&!s.compat_nodes)continue;
                const auto& e=s.error[k];
                std::cout<<"rax_shadow_route type="<<type<<" route="<<digit_label(k)
                    <<" relative_l2_vs_stock="<<e.rel()<<" max_abs_vs_stock="<<e.max_abs
                    <<" exact_values="<<e.exact_values<<" total_values="<<e.total_values
                    <<" exact_projections="<<e.exact_nodes<<" total_projections="<<e.total_nodes
                    <<" worst_projection_l2="<<e.worst_l2<<" worst_tensor="<<e.worst_tensor<<std::endl;
            }
        }
        std::cout<<"rax_shadow_validated=yes stock_logits_identical=yes projections="<<nodes
            <<" skipped="<<skipped<<" downstream_stock=yes production_enabled=no"<<std::endl;
        if(qualified_policy)return qualify_policy(model.get(),steps,stats,shapes,skipped,shared_policy,paired_policy);
        if(shadow)return 0;
        // Change one weight type at a time using the requested numerical
        // policy. The all-windowed control is an additional baseline, not
        // an identical partition for per-type trials.
        double wms=0;unsigned wt=0;Compare wc;
        for(unsigned j=0;j<2;++j){
            auto t=run(model.get(),prompts[j],steps,Mode::windowed,&teacher[j]);
            wc.add(teacher[j],t);wms+=t.decode_ms;wt+=t.timed_steps;
        }
        need(wc.matches==wc.steps&&wc.max_diff==0.0&&wms>0&&wt,"ablation stock control");
        unsigned quality=0,faster=0;
        for(const auto& [type,s]:stats){
            if(compat&&!s.compat_nodes)continue;
            Compare comp;Counters cnt;double ms=0;unsigned timed=0;
            for(unsigned j=0;j<2;++j){
                auto t=run(model.get(),prompts[j],steps,candidate,&teacher[j],type);
                comp.add(teacher[j],t);cnt.merge(t.count);ms+=t.decode_ms;timed+=t.timed_steps;
            }
            need(cnt.projections&&comp.steps&&ms>0&&timed,"ablation did not execute");
            double agreement=double(comp.matches)/comp.steps,kl=comp.kl/comp.steps;
            bool pass=agreement==1.0&&kl<=1e-4;
            bool speed=ms<stock_ms*0.97;
            quality+=pass;faster+=pass&&speed;
            std::cout<<"rax_ablation type="<<type<<" mode="<<label(candidate)<<" teacher_tokens="<<comp.steps
                <<" top1_agreement="<<agreement<<" mean_kl="<<kl<<" max_abs_logit_diff="<<comp.max_diff
                <<" tokens_per_second="<<1000*timed/ms<<" speedup_vs_stock="<<stock_ms/ms
                <<" speedup_vs_all_windowed="<<wms/ms<<" native_projections="<<cnt.projections
                <<" smoke_quality="<<(pass?"pass":"fail")
                <<" faster_than_stock_3pct="<<(speed?"yes":"no")<<std::endl;
        }
        std::cout<<"rax_ablation_complete=yes qualified_types="<<quality<<" faster_qualified_types="<<faster
            <<" production_enabled=no"<<std::endl;
        if(compat){
            Compare comp;Counters cnt;double ms=0;unsigned timed=0;
            for(unsigned j=0;j<2;++j){
                auto t=run(model.get(),prompts[j],steps,candidate,&teacher[j]);
                if(ordered){
                    for(unsigned i=0;i<steps;++i){
                        Trial a,b;a.steps.push_back(teacher[j].steps[i]);b.steps.push_back(t.steps[i]);
                        Compare one;one.add(a,b);
                        std::cout<<"rax_ordered_step prompt="<<j<<" token="<<i<<" top1_match="<<one.matches
                            <<" kl="<<one.kl<<" max_abs_logit_diff="<<one.max_diff<<std::endl;
                    }
                }
                comp.add(teacher[j],t);cnt.merge(t.count);ms+=t.decode_ms;timed+=t.timed_steps;
            }
            need(cnt.projections&&comp.steps&&timed&&ms>0,"combined compat coverage");
            double agreement=double(comp.matches)/comp.steps,kl=comp.kl/comp.steps;
            bool pass=agreement==1.0&&kl<=1e-4;
            std::cout<<"rax_compat_combined=yes route="<<label(candidate)<<" teacher_tokens="<<comp.steps
                <<" top1_agreement="<<agreement<<" mean_kl="<<kl<<" max_abs_logit_diff="<<comp.max_diff
                <<" teacher_nll_delta="<<comp.nll_delta/comp.steps
                <<" tokens_per_second="<<1000*timed/ms<<" speedup_vs_stock="<<stock_ms/ms
                <<" native_projections="<<cnt.projections<<" smoke_quality="<<(pass?"pass":"fail")
                <<" production_enabled=no"<<std::endl;
        }
        return 0;
    }
    double window_ms=0;bool qualified=false;
    for(Mode m:{Mode::windowed,Mode::fp32,Mode::residual}){
        Compare compare;Counters count;double ms=0;unsigned timed=0;
        for(unsigned j=0;j<2;++j){
            auto t=run(model.get(),prompts[j],steps,m,&teacher[j]);
            compare.add(teacher[j],t);count.merge(t.count);ms+=t.decode_ms;timed+=t.timed_steps;
        }
        need(compare.steps&&timed&&ms>0,"candidate timing");
        need(count.windowed>0,"no eligible CUDA matvecs; check GPU offload or model format");
        if(m==Mode::windowed)window_ms=ms;
        else need(count.projections>0,"native runtime did not execute");
        double agreement=double(compare.matches)/compare.steps,mean_kl=compare.kl/compare.steps;
        // Strict smoke-test criterion, not a model-wide quality guarantee.
        // Windowed control is reported separately rather than hiding any
        // graph fragmentation effects in the stock baseline.
        bool pass=agreement==1.0&&mean_kl<=1e-4;
        if(m!=Mode::windowed&&pass)qualified=true;
        std::cout<<"rax_decoder mode="<<label(m)<<" teacher_tokens="<<compare.steps
            <<" top1_agreement="<<agreement<<" mean_kl="<<mean_kl
            <<" teacher_nll_delta="<<compare.nll_delta/compare.steps<<" max_abs_logit_diff="<<compare.max_diff
            <<" max_logit_relative_l2="<<compare.relative_l2<<" timed_tokens="<<timed<<" decode_ms="<<ms
            <<" tokens_per_second="<<1000*timed/ms<<" speedup_vs_stock="<<stock_ms/ms
            <<" speedup_vs_windowed="<<window_ms/ms<<" native_projections="<<count.projections
            <<" source_bytes_dispatched="<<count.source_bytes<<" eligible_windows="<<count.windowed
            <<" stock_moe_nodes="<<count.expert_stock<<" stream_fallbacks="<<count.stream_fallback
            <<" smoke_quality="<<(pass?"pass":"fail")<<std::endl;
        for(auto [type,n]:count.by_type)std::cout<<"rax_decoder_coverage mode="<<label(m)<<" type="<<type<<" projections="<<n<<'\n';
    }
    std::cout<<"rax_live_decoder_validated=yes smoke_quality_candidate="<<(qualified?"yes":"no")
        <<" production_enabled=no full_model_original_weights=yes prefill_stock=yes moe_stock=yes"<<std::endl;
    return strict&&!qualified?2:0;
}catch(const std::exception& e){std::cerr<<"rax-live-probe: "<<e.what()<<'\n';return 1;}
