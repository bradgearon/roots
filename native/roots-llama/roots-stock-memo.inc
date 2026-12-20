// Included only in the generated pinned mmvq.cu.
#include "roots-stock-memo-hook.h"
#include "../rax-reference/generic-operation-memo.cuh"
#include <climits>
static thread_local roots_stock_memo_hook* roots_stock_memo_current=nullptr;
static thread_local const uint32_t* roots_stock_memo_state=nullptr;
extern "C" roots_stock_memo_hook* roots_stock_memo_set(roots_stock_memo_hook* next) noexcept {
    auto* old=roots_stock_memo_current;roots_stock_memo_current=next;return old;
}
struct roots_stock_memo_scope {
    const uint32_t* previous;
    explicit roots_stock_memo_scope(const uint32_t* s):previous(roots_stock_memo_state){roots_stock_memo_state=s;}
    ~roots_stock_memo_scope(){roots_stock_memo_state=previous;}
};
static bool roots_stock_overlap(const ggml_tensor* a,const ggml_tensor* b){
    const auto x=reinterpret_cast<std::uintptr_t>(a->data),y=reinterpret_cast<std::uintptr_t>(b->data);
    return x<=y?y-x<ggml_nbytes(a):x-y<ggml_nbytes(b);
}
static roots_stock_memo_binding roots_stock_memo_begin(ggml_backend_cuda_context& ctx,
    const ggml_tensor* w,const ggml_tensor* x,const ggml_tensor* ids,ggml_tensor* y,bool fused){
    auto* hook=roots_stock_memo_current;
    if(!hook||!hook->bind||ids||fused||ctx.device!=0||ctx.curr_stream_no!=0||
       !w||!x||!y||y->op!=GGML_OP_MUL_MAT||!roots_stock_memo_type(w->type)||
       x->type!=GGML_TYPE_F32||y->type!=GGML_TYPE_F32||
       w->ne[2]!=1||w->ne[3]!=1||x->ne[1]!=1||x->ne[2]!=1||x->ne[3]!=1||
       y->ne[1]!=1||y->ne[2]!=1||y->ne[3]!=1||w->ne[0]!=x->ne[0]||w->ne[1]!=y->ne[0]||
       x->ne[0]<=0||y->ne[0]<=0||x->ne[0]>INT_MAX||y->ne[0]>INT_MAX)return {};
    const auto bt=ggml_backend_cuda_buffer_type(ctx.device);
    for(const auto* t:{w,x,static_cast<const ggml_tensor*>(y)})
        if(!t->data||!t->buffer||ggml_backend_buffer_get_type(t->buffer)!=bt||!ggml_is_contiguous(t))return {};
    if(w->view_src||ggml_backend_buffer_get_usage(w->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS||
       roots_stock_overlap(w,y)||roots_stock_overlap(x,y))return {};
    auto result=hook->bind(hook->user,w,ctx.stream());
    const auto nx=unsigned(x->ne[0]),ny=unsigned(y->ne[0]);
    if(!result.id||!result.view.eligible(nx,ny))return {};
    result.op=roots_stock_memo_operation(w->type);
    CUDA_CHECK(roots::rax2::generic_memo::lookup(result.view,result.id,result.op,
        static_cast<const float*>(x->data),nx,static_cast<float*>(y->data),ny,ctx.stream()));
    return result;
}
static void roots_stock_memo_finish(roots_stock_memo_binding binding,const ggml_tensor* x,
    const ggml_tensor* y,cudaStream_t stream){
    if(!binding.id)return;
    CUDA_CHECK(roots::rax2::generic_memo::save(binding.view,binding.id,binding.op,
        static_cast<const float*>(x->data),unsigned(x->ne[0]),static_cast<const float*>(y->data),unsigned(y->ne[0]),stream));
}
