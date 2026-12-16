#pragma once
// Shared, allocation-free projection ingress for model adapters.
// The existing model owner owns weights, memo records, identity and lifetime.
// No speech/model-specific cache, network transport, or new kernel here.
#include "rax-plan.h"
#include "generic-operation-memo.h"
#include <cstdint>
#include <cstddef>

namespace roots::rax2::projection {
enum class Choice { stock, rax, rax_memo };
struct Binding {
    runtime::Plan plan{};
    // ID unique for immutable tensor + arithmetic policy within the owner.
    // New weights, route, or numerical build require a fresh memo scope.
    unsigned tensor_id=0;
    const void* weights=nullptr;
    std::size_t weight_bytes=0;
    bool qualified=false;
};
struct Call {
    const float* input=nullptr;
    std::size_t input_bytes=0;
    float* output=nullptr;
    std::size_t output_bytes=0;
    void* workspace=nullptr;
    std::size_t workspace_bytes=0;
    std::size_t vectors=1;
};
inline bool span(const void* p,std::size_t n,std::size_t alignment=1) noexcept {
    if(!n)return true;
    const auto a=reinterpret_cast<std::uintptr_t>(p);
    return a&&a%alignment==0&&n<=UINTPTR_MAX-a;
}
inline bool overlap(const void* a,std::size_t an,const void* b,std::size_t bn) noexcept {
    if(!an||!bn)return false;
    const auto x=reinterpret_cast<std::uintptr_t>(a),y=reinterpret_cast<std::uintptr_t>(b);
    return x<=y?y-x<an:x-y<bn;
}
inline bool memo_route(runtime::Route r) noexcept {
    return r==runtime::Route::q8_1_ordered||runtime::plan_shared_policy(r);
}
// Scope belongs to one immutable model and numerical backend. The caller
// must prove that the view is from that scope and exclusive to this stream.
// A caller that cannot prove this may still use qualified uncached RAX.
inline Choice choose(const Binding& b,const Call& c,const generic_memo::View& memo={},
                     bool exclusive_memo=false) noexcept {
    const auto& p=b.plan;
    runtime::Plan canonical;
    if(!b.qualified||c.vectors!=1||p.experts!=1||
       !runtime::prepare_plan(canonical,p.type,p.rows,p.cols,p.experts,p.route)||canonical!=p)
        return Choice::stock;
    const auto nx=std::size_t(p.cols)*sizeof(float),ny=std::size_t(p.rows)*sizeof(float);
    const auto nw=p.weight_bytes,ns=p.workspace_bytes;
    if(b.weight_bytes<nw||c.input_bytes<nx||c.output_bytes<ny||c.workspace_bytes<ns||
       !span(b.weights,nw,p.route==runtime::Route::q8_1_paired?4:1)||
       !span(c.input,nx,alignof(float))||!span(c.output,ny,alignof(float))||
       !span(c.workspace,ns,runtime::plan_q8_policy(p.route)?8:4)||
       overlap(c.output,ny,b.weights,nw)||overlap(c.output,ny,c.input,nx)||
       overlap(c.workspace,ns,b.weights,nw)||overlap(c.workspace,ns,c.input,nx)||
       overlap(c.workspace,ns,c.output,ny))
        return Choice::stock;
    return exclusive_memo&&b.tensor_id&&memo_route(p.route)&&memo.eligible(p.cols,p.rows)
        ?Choice::rax_memo:Choice::rax;
}
// Backend-independent handoff. Stock is selected before any launch.
// Once a qualified backend is entered, propagate its status; do not retry
// stock after a partial asynchronous launch or mask a native failure.
template<class Stock,class Rax>
decltype(auto) dispatch(Choice choice,Stock&& stock,Rax&& rax) {
    if(choice==Choice::stock)return stock();
    return rax(choice==Choice::rax_memo);
}
} // namespace roots::rax2::projection
