// Included by the generated pinned GGML CUDA dispatcher, after backend
// definitions. Keep graph admission separate from RAX projection hooks.
#include "roots-rax-attention-hook.h"
#include "../rax-reference/attention-evaluation.cuh"
#include <climits>
#include <cstring>

static thread_local bool roots_attention_recursive=false;
static thread_local roots_rax_attention_stats roots_attention_stats{};
extern "C" bool roots_rax_attention_set(bool recursive) noexcept {
    const bool old=roots_attention_recursive;
    roots_attention_recursive=recursive;
    return old;
}
extern "C" bool roots_rax_attention_enabled() noexcept {return roots_attention_recursive;}
extern "C" roots_rax_attention_stats roots_rax_attention_query() noexcept {return roots_attention_stats;}

// 0 means not admitted, 1 means submitted. CUDA launch errors are fatal,
// never a reason to execute the same node twice.
static int roots_rax_attention_submit(ggml_backend_cuda_context& ctx,ggml_tensor* dst) {
    namespace attention=roots::rax2::attention;
    const auto fallback=[](){++roots_attention_stats.fallback_nodes;return 0;};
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
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(),p.workspace_floats());
    attention::Operands a{static_cast<const float*>(q->data),static_cast<const __half*>(k->data),
        static_cast<const __half*>(v->data),static_cast<const __half*>(mask->data),
        static_cast<float*>(dst->data)};
    CUDA_CHECK(attention::submit(p,a,scratch.get(),p.workspace_floats(),ctx.stream()));
    ++roots_attention_stats.submitted_nodes;
    roots_attention_stats.submitted_pages+=std::uint64_t(p.pages())*std::uint64_t(p.query_heads);
    return 1;
}
