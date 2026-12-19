#pragma once
// Shared native runtime geometry, independent of the diagnostic executable.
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

static bool cuda0(ggml_backend_t b){
    auto d=ggml_backend_get_device(b);
    return d&&std::string_view(ggml_backend_dev_name(d))=="CUDA0";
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
static const char* moe_eligibility(ggml_backend_t b,const ggml_tensor* t,rt::RoutedPlan& p,bool diagnostic_buffers=true){
    if(!cuda0(b)||!t||t->op!=GGML_OP_MUL_MAT_ID)return "not_cuda_moe";
    const auto* w=t->src[0];const auto* x=t->src[1];const auto* ids=t->src[2];
    if(!w||!x||!ids)return "missing_source";
    if(!rt::routed_quant_supported(unsigned(w->type)))return "unsupported_type";
    if(x->type!=GGML_TYPE_F32||t->type!=GGML_TYPE_F32||ids->type!=GGML_TYPE_I32)return "unsupported_activation_or_id_type";
    for(unsigned i=3;i<GGML_MAX_SRC;++i)if(t->src[i])return "extra_source";
    if(w->ne[0]<=0||w->ne[0]>65536||w->ne[1]<=0||w->ne[1]>65536||
       w->ne[2]<=0||w->ne[2]>rt::max_routed_experts||w->ne[3]!=1||
       x->ne[0]!=w->ne[0]||x->ne[2]!=1||x->ne[3]!=1||
       ids->ne[0]<=0||ids->ne[0]>w->ne[2]||ids->ne[1]!=1||ids->ne[2]!=1||ids->ne[3]!=1||
       t->ne[0]!=w->ne[1]||t->ne[1]!=ids->ne[0]||t->ne[2]!=1||t->ne[3]!=1)
        return "not_supported_single_token_shape";
    if(x->ne[1]!=1&&x->ne[1]!=ids->ne[0])return "unsupported_broadcast";
    if(!ggml_is_contiguous(w)||!ggml_is_contiguous(x)||!ggml_is_contiguous(ids)||!ggml_is_contiguous(t))
        return "noncontiguous";
    if(!rt::prepare_routed(p,unsigned(w->type),unsigned(w->ne[1]),unsigned(w->ne[0]),
                           unsigned(w->ne[2]),unsigned(ids->ne[0]),unsigned(x->ne[1]),rt::routed_quant_route(unsigned(w->type))))
        return "invalid_routed_plan";
    if(diagnostic_buffers&&(p.workspace_bytes>moe_workspace_cap||p.output_bytes>moe_output_cap||p.slots>moe_status_cap))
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
