// Included by the generated pinned GGML CUDA dispatcher, after backend
// definitions. Keep graph admission separate from RAX projection hooks.
#include "roots-rax-attention-hook.h"
#include "roots-rax-backend-hook.h"
#include "../rax-reference/attention-evaluation.cuh"
#include "../rax-reference/kv-mesh.cuh"
#include "../rax-reference/kv-mesh-tma.cuh"
#include <cstdlib>
#include <climits>
#include <cstring>

// The allocation owner lives later in the generated ggml CUDA source.
// Its optional diagnostics pointer is stable for the graph's lifetime.
static roots::rax2::kv_mesh::tma::Counters* roots_kv_vmm_tma_counters(const ggml_tensor*);
static roots::rax2::kv_mesh::tma::Residency roots_kv_tma_residency(const ggml_tensor*);
static roots::rax2::kv_mesh::memo::Trace* roots_kv_vmm_head_trace(const ggml_tensor*,const ggml_tensor*,const roots::rax2::kv_mesh::Params&);
<<<<<<< HEAD
static roots::rax2::kv_mesh::memo::RowCache roots_kv_vmm_row_cache(const ggml_tensor*,const ggml_tensor*,const roots::rax2::kv_mesh::Params&,unsigned,cudaStream_t);
=======
static roots::rax2::kv_mesh::memo::RowCache roots_kv_vmm_row_cache(const ggml_tensor*,const ggml_tensor*,const roots::rax2::kv_mesh::Params&,unsigned);
static roots_rax_runtime_policy roots_runtime_policy{};
extern "C" void roots_rax_runtime_policy_set(roots_rax_runtime_policy p) noexcept {roots_runtime_policy=p;}
extern "C" roots_rax_runtime_policy roots_rax_runtime_policy_get() noexcept {return roots_runtime_policy;}
>>>>>>> 24b4682ab200a43be762cfabf10fc8d36224621b
static thread_local bool roots_attention_recursive=false;
static thread_local roots_rax_attention_stats roots_attention_stats{};
static thread_local roots::rax2::kv_mesh::memo::Table roots_mesh_memo{};
extern "C" roots::rax2::kv_mesh::memo::Table roots_rax_mesh_memo_set(roots::rax2::kv_mesh::memo::Table table) noexcept {
    const auto old=roots_mesh_memo;roots_mesh_memo=table;return old;
}
extern "C" bool roots_rax_attention_set(bool recursive) noexcept {
    const bool old=roots_attention_recursive;
    roots_attention_recursive=recursive;
    return old;
}
extern "C" bool roots_rax_attention_enabled() noexcept {return roots_attention_recursive;}
extern "C" bool roots_rax_attention_mesh_enabled() noexcept {
    return roots_attention_recursive&&roots_runtime_policy.attention==2;
}
extern "C" roots_rax_attention_stats roots_rax_attention_query() noexcept {return roots_attention_stats;}

// Shared attention service: the mesh borrows the same graph-owned operands,
// with native-format tile supply instead of a second cache or dispatcher.
static bool roots_mesh_view(const ggml_tensor* t,roots::rax2::kv_mesh::View& out) {
    namespace mesh=roots::rax2::kv_mesh;
    if(!t||!t->data||t->nb[0]!=ggml_type_size(t->type))return false;
    mesh::Format f;
    switch(t->type){
        case GGML_TYPE_F16:f=mesh::Format::f16;break;
        case GGML_TYPE_F32:f=mesh::Format::f32;break;
        case GGML_TYPE_Q8_0:
            static_assert(sizeof(block_q8_0)==mesh::q8_block_bytes,"Q8_0 storage ABI");
            if(t->ne[0]%32)return false;
            f=mesh::Format::q8_0;break;
        default:return false;
    }
    const auto align=f==mesh::Format::f32?4u:2u;
    const auto row=ggml_row_size(t->type,t->ne[0]);
    if(t->nb[1]<row||(t->ne[2]>1&&t->nb[2]<row)||
       reinterpret_cast<std::uintptr_t>(t->data)%align||t->nb[1]%align||t->nb[2]%align)return false;
    out={static_cast<const char*>(t->data),t->nb[1],t->nb[2],f};
    return true;
}
static int roots_rax_mesh_submit(ggml_backend_cuda_context& ctx,ggml_tensor* dst,bool parallel=false) {
    namespace mesh=roots::rax2::kv_mesh;
    const auto shape_stock=[](){++roots_attention_stats.mesh_shape_stock;return 0;};
    auto* q=dst->src[0];auto* k=dst->src[1];auto* v=dst->src[2];auto* mask=dst->src[3];auto* sinks=dst->src[4];
    if(!q||!k||!v||!mask||q->type!=GGML_TYPE_F32||
       mask->type!=GGML_TYPE_F16||dst->type!=GGML_TYPE_F32||
       q->ne[1]<1||q->ne[1]>(roots_rax_batch_active()?32:1)||q->ne[3]!=1||k->ne[3]!=1||v->ne[3]!=1||mask->ne[3]!=1||
       mask->ne[1]<q->ne[1]||k->ne[1]!=v->ne[1]||mask->ne[0]!=k->ne[1]||
       q->ne[0]!=k->ne[0]||dst->ne[0]!=v->ne[0]||dst->ne[1]!=q->ne[2]||
       dst->ne[2]!=q->ne[1]||dst->ne[3]!=1||!ggml_is_contiguous(dst)||
       q->nb[0]!=sizeof(float)||mask->nb[0]!=sizeof(__half))return shape_stock();
    const auto bt=ggml_backend_cuda_buffer_type(ctx.device);
    for(const auto* t:{static_cast<const ggml_tensor*>(q),static_cast<const ggml_tensor*>(k),
                       static_cast<const ggml_tensor*>(v),static_cast<const ggml_tensor*>(mask),
                       static_cast<const ggml_tensor*>(dst),static_cast<const ggml_tensor*>(sinks)}){
        if(!t)continue;
        if(!t->data||!t->buffer||ggml_backend_buffer_get_type(t->buffer)!=bt)return shape_stock();
        for(int i=0;i<4;++i)if(t->ne[i]<=0||t->ne[i]>INT_MAX)return shape_stock();
    }
    if(q->ne[0]>512||v->ne[0]>512||q->ne[2]>65535||k->ne[1]>INT_MAX-4||
       q->ne[2]%k->ne[2]||q->ne[2]%v->ne[2]||q->ne[2]%mask->ne[2]||
       q->nb[2]%sizeof(float)||q->nb[2]<std::size_t(q->ne[0])*sizeof(float)||
       mask->nb[2]%sizeof(__half)||(mask->ne[2]>1&&mask->nb[2]<std::size_t(k->ne[1])*sizeof(__half))||
       reinterpret_cast<std::uintptr_t>(q->data)%sizeof(float)||
       reinterpret_cast<std::uintptr_t>(mask->data)%sizeof(__half)||
       (sinks&&(sinks->type!=GGML_TYPE_F32||sinks->ne[0]!=q->ne[2]||
           ggml_nelements(sinks)!=q->ne[2]||!ggml_is_contiguous(sinks))))return shape_stock();
    float params[3]{};
    std::memcpy(params,dst->op_params,sizeof(params));
    const auto precision=ggml_flash_attn_ext_get_prec(dst);
    if(params[1]!=0||!std::isfinite(params[0])||!std::isfinite(params[2])||params[2]<0||
       (precision!=GGML_PREC_DEFAULT&&precision!=GGML_PREC_F32))return shape_stock();
    mesh::Params p{};
    if(!roots_mesh_view(k,p.k)||!roots_mesh_view(v,p.v))return shape_stock();
    p.query=static_cast<const char*>(q->data);p.mask=static_cast<const char*>(mask->data);
    p.sinks=sinks?static_cast<const float*>(sinks->data):nullptr;
    p.output=static_cast<float*>(dst->data);
    p.query_head_stride=q->nb[2];p.output_head_stride=dst->nb[1];p.mask_head_stride=mask->nb[2];
    p.dk=int(q->ne[0]);p.dv=int(v->ne[0]);p.tokens=int(k->ne[1]);p.heads=int(q->ne[2]);
    p.key_heads=int(k->ne[2]);p.value_heads=int(v->ne[2]);p.mask_heads=int(mask->ne[2]);
    p.scale=params[0];p.softcap=params[2];
    (void)parallel; // merged test-only launch_parallel is now mesh::launch
    const bool requested=roots_rax_attention_tma_requested();
    const bool automatic=roots_rax_attention_tma_auto();
    // Very short decode and multi-row prefill use the stock CUDA dispatch.
    // The mesh launches one query row at a time, and no host-side timing
    // or device synchronization belongs inside a captured graph.
    const bool memo_tail=roots_mesh_memo.records&&roots_mesh_memo.enabled&&
        roots_mesh_memo.device==ctx.device&&q->ne[1]==1;
    if(!memo_tail&&roots::rax2::mesh_dispatch::prefer_stock(roots_rax_attention_mesh_mode(),p.tokens,int(q->ne[1]))){
        ++roots_attention_stats.mesh_short_stock;return 0;
    }
    mesh::tma::Plan tma_plan{};
    const auto before=mesh::tma::map_stats();
    // SM120 measurements favor MMA for F16 128/256, not 512. Auto is
    // deliberately shape-specific and keeps other geometries scalar.
    const bool mma=roots_rax_attention_tma_mma_requested()||
        (roots_rax_attention_tma_mma_auto()&&roots::rax2::mesh_dispatch::mma_geometry(p.dk,p.heads,p.key_heads));
    const bool use_tma=requested&&mesh::tma::prepare(p,tma_plan,mma,
        roots_rax_attention_value_early()?2048u:4096u);
    if(use_tma&&roots_rax_attention_tma_residency_requested()){
        tma_plan.key_residency=roots_kv_tma_residency(k);
        tma_plan.value_residency=roots_kv_tma_residency(v);
    }
    const auto after=mesh::tma::map_stats();
    roots_attention_stats.tma_map_hits+=after.hits-before.hits;
    roots_attention_stats.tma_map_encodes+=after.encodes-before.encodes;
    if(requested&&!use_tma){
        ++roots_attention_stats.tma_fallback_nodes;
        // In automatic mode never replace an optimized stock operation
        // with the old barrier-heavy scalar mesh on unsupported hardware,
        // layouts or quantization. Explicit controls retain old behavior.
        if(automatic){++roots_attention_stats.mesh_tma_stock;return 0;}
    }
    // Grouped query heads reduce CTA count, not the number of partial
    // states. Charge scratch against ALL query heads, not the CTA groups.
    p.segments=int(roots::rax2::mesh::services::segments(
        {unsigned(p.tokens),unsigned(p.heads),unsigned(p.key_heads),unsigned(p.dk),unsigned(p.dv)},
        unsigned(use_tma?p.heads/tma_plan.group:p.heads),
        unsigned(ggml_cuda_info().devices[ctx.device].nsm)*2,128,0,64,16u*1024u*1024u));
    const auto count=mesh::scratch_floats(p);
    ggml_cuda_pool_alloc<float> scratch(ctx.pool());
    if(count)scratch.alloc(count);
    using VisibilityRange=roots::rax2::mesh::services::VisibilityRange;
    ggml_cuda_pool_alloc<VisibilityRange> visibility(ctx.pool());
    if(use_tma&&roots::rax2::mesh::services::share_visibility(unsigned(p.tokens),
        unsigned(p.heads/tma_plan.group),unsigned(p.segments))){
        visibility.alloc(p.segments);p.visibility=visibility.get();
    }
    auto* trace=use_tma?roots_kv_vmm_head_trace(k,v,p):nullptr;
    const auto table=(roots_mesh_memo.device<0||roots_mesh_memo.device==ctx.device)?
        roots_mesh_memo:mesh::memo::Table{};
    // Disjoint segments of one query group execute on the serial stream.
    const auto row_cache=use_tma&&(table.records||trace)&&ctx.curr_stream_no==0?
        roots_kv_vmm_row_cache(k,v,p,unsigned(p.heads/tma_plan.group),ctx.stream()):mesh::memo::RowCache{};
    for(int64_t row=0;row<q->ne[1];++row){
        p.query=static_cast<const char*>(q->data)+row*q->nb[1];
        p.mask=static_cast<const char*>(mask->data)+row*mask->nb[1];
        p.output=reinterpret_cast<float*>(static_cast<char*>(dst->data)+row*dst->nb[2]);
        if(use_tma){
            CUDA_CHECK(mesh::tma::launch(p,tma_plan,count?scratch.get():nullptr,ctx.stream(),
                roots_kv_vmm_tma_counters(k),table,trace,row_cache));
            ++roots_attention_stats.tma_nodes;
            if(tma_plan.mma)++roots_attention_stats.tma_mma_nodes;
        }else CUDA_CHECK(mesh::launch(p,count?scratch.get():nullptr,ctx.stream()));
        ++roots_attention_stats.submitted_nodes;
        roots_attention_stats.submitted_pages+=std::uint64_t(1+(p.tokens-1)/int(roots::rax2::attention::page_tokens))*p.heads;
        ++roots_attention_stats.mesh_nodes;
        roots_attention_stats.mesh_segments+=std::uint64_t(p.segments)*p.heads;
    }
    return 1;
}

// 0 means not admitted, 1 means submitted. CUDA launch errors are fatal,
// never a reason to execute the same node twice.
static int roots_rax_attention_submit(ggml_backend_cuda_context& ctx,ggml_tensor* dst,
        bool mesh=roots_rax_attention_mesh_enabled()) {
    namespace attention=roots::rax2::attention;
    const auto fallback=[](){++roots_attention_stats.fallback_nodes;return 0;};
    if(mesh)return roots_rax_mesh_submit(ctx,dst)?1:fallback();
    auto* q=dst->src[0];auto* k=dst->src[1];auto* v=dst->src[2];auto* mask=dst->src[3];
    if(!q||!k||!v||!mask||dst->src[4]||q->type!=GGML_TYPE_F32||
       k->type!=GGML_TYPE_F16||v->type!=GGML_TYPE_F16||mask->type!=GGML_TYPE_F16||
       dst->type!=GGML_TYPE_F32||q->ne[1]!=1||q->ne[3]!=1||
       k->ne[3]!=1||v->ne[3]!=1||mask->ne[3]!=1||
       mask->ne[1]<1||k->ne[1]!=v->ne[1]||mask->ne[0]!=k->ne[1]||
       q->ne[0]!=k->ne[0]||dst->ne[0]!=v->ne[0]||dst->ne[1]!=q->ne[2]||
       dst->ne[2]!=1||dst->ne[3]!=1||!ggml_is_contiguous(dst)||
       q->nb[0]!=sizeof(float)||k->nb[0]!=sizeof(__half)||
       v->nb[0]!=sizeof(__half)||mask->nb[0]!=sizeof(__half))return fallback();
    // This phase is intentionally device-local. The scheduler has already
    // inserted any needed copies; unsupported/mapped/split views stay stock.
    const auto bt=ggml_backend_cuda_buffer_type(ctx.device);
    for(const auto* t:{static_cast<const ggml_tensor*>(q),static_cast<const ggml_tensor*>(k),
                       static_cast<const ggml_tensor*>(v),static_cast<const ggml_tensor*>(mask),
                       static_cast<const ggml_tensor*>(dst)}){
        if(!t->data||!t->buffer||ggml_backend_buffer_get_type(t->buffer)!=bt)return fallback();
        for(int i=0;i<4;++i)if(t->ne[i]<=0||t->ne[i]>INT_MAX)return fallback();
    }
    float params[3]{};
    std::memcpy(params,dst->op_params,sizeof(params));
    // Nonzero max_bias is architecture-specific ALiBi. Do not approximate it.
    if(params[1]!=0)return fallback();
    const auto precision=ggml_flash_attn_ext_get_prec(dst);
    if(precision!=GGML_PREC_DEFAULT&&precision!=GGML_PREC_F32)return fallback();
    attention::Plan p;
    p.tokens=int(k->ne[1]);p.query_heads=int(q->ne[2]);
    p.key_heads=int(k->ne[2]);p.value_heads=int(v->ne[2]);p.mask_heads=int(mask->ne[2]);
    p.key_dims=int(q->ne[0]);p.value_dims=int(v->ne[0]);
    p.query_head_stride=q->nb[2];p.key_token_stride=k->nb[1];p.key_head_stride=k->nb[2];
    p.value_token_stride=v->nb[1];p.value_head_stride=v->nb[2];p.mask_head_stride=mask->nb[2];
    p.scale=params[0];p.softcap=params[2];
    if(!p.valid())return fallback();
    // Scratch uses the same stream-local allocator and graph lifetime
    // discipline as stock flash attention. It contains partial states only.
    const auto scratch_count=p.workspace_floats();
    ggml_cuda_pool_alloc<float> scratch(ctx.pool());
    if(scratch_count)scratch.alloc(scratch_count);
    attention::Operands a{static_cast<const float*>(q->data),static_cast<const __half*>(k->data),
        static_cast<const __half*>(v->data),static_cast<const __half*>(mask->data),
        static_cast<float*>(dst->data)};
    CUDA_CHECK(attention::submit(p,a,scratch_count?scratch.get():nullptr,scratch_count,ctx.stream()));
    ++roots_attention_stats.submitted_nodes;
    roots_attention_stats.submitted_pages+=std::uint64_t(p.pages())*std::uint64_t(p.query_heads);
    return 1;
}
