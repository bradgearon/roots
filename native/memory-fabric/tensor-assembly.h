#pragma once
// Typed, dense tensor assembly v0.1. No wire format or native handles.
// The trusted owner resolves and retains every object through completion.
#include "compute-operations.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
namespace roots::memory::compute::tensor {
inline constexpr size_t max_registers=256,max_batch_registers=16384,max_instructions=8192;
inline constexpr uint64_t max_work=uint64_t(1)<<28;
inline constexpr uint16_t none=UINT16_MAX;
enum class dtype { f32, u32, f16, q4_k, q2_k, q3_k, q5_k, q6_k, q8_0, q4_0, q4_1, q5_0, q5_1 };
struct quant_format { uint32_t bits,values,bytes;const char* name; };
inline bool is_quantized(dtype t) noexcept {
    return t==dtype::q2_k||t==dtype::q3_k||t==dtype::q4_k||t==dtype::q5_k||t==dtype::q6_k||t==dtype::q8_0||t==dtype::q4_0||t==dtype::q4_1||t==dtype::q5_0||t==dtype::q5_1;
}
inline quant_format format_of(dtype t){
    switch(t){
    case dtype::q2_k:return {2,256,84,"Q2_K"};
    case dtype::q3_k:return {3,256,110,"Q3_K"};
    case dtype::q4_k:return {4,256,144,"Q4_K"};
    case dtype::q5_k:return {5,256,176,"Q5_K"};
    case dtype::q6_k:return {6,256,210,"Q6_K"};
    case dtype::q8_0:return {8,32,34,"Q8_0"};
    case dtype::q4_0:return {4,32,18,"Q4_0"};
    case dtype::q4_1:return {4,32,20,"Q4_1"};
    case dtype::q5_0:return {5,32,22,"Q5_0"};
    case dtype::q5_1:return {5,32,24,"Q5_1"};
    default:throw std::invalid_argument("not a supported quantized format");
    }
}
inline constexpr uint64_t q4_k_values=256,q4_k_bytes=144;
// Alignment, not scalar element size, for packed formats.
inline uint64_t element_bytes(dtype t){return t==dtype::f16||is_quantized(t)?2:4;}
inline uint64_t storage_bytes(dtype t,uint64_t n){
    if(is_quantized(t)){
        auto f=format_of(t);
        if(n%f.values||n/f.values>UINT64_MAX/f.bytes)throw std::invalid_argument("quantized storage extent");
        return n/f.values*f.bytes;
    }
    if(t!=dtype::f32&&t!=dtype::u32&&t!=dtype::f16)throw std::invalid_argument("unknown dtype");
    if(n>UINT64_MAX/element_bytes(t))throw std::length_error("storage extent");
    return n*element_bytes(t);
}
struct view {
    range address;
    dtype type=dtype::f32;
    uint8_t rank=1;
    std::array<uint64_t,4> shape{};
    uint64_t elements() const {
        if(rank<1||rank>shape.size()||(type!=dtype::f32&&type!=dtype::u32&&type!=dtype::f16&&!is_quantized(type)))
            throw std::invalid_argument("invalid tensor type or rank");
        uint64_t n=1;
        for(size_t i=0;i<shape.size();++i){
            if(i>=rank){if(shape[i])throw std::invalid_argument("unused tensor dimension");continue;}
            if(!shape[i]||shape[i]>max_work/n)throw std::invalid_argument("tensor extent limit");
            n*=shape[i];
        }
        address.validate(element_bytes(type));
        if(is_quantized(type)&&(rank!=2||shape[1]%format_of(type).values))
            throw std::invalid_argument("quantized tensor requires complete packed blocks in each row");
        if(address.bytes!=storage_bytes(type,n))throw std::invalid_argument("tensor range must match dense shape");
        return n;
    }
};
inline bool same_view(const view& a,const view& b) noexcept {
    return a.address.object==b.address.object&&a.address.offset==b.address.offset&&
           a.address.bytes==b.address.bytes&&a.type==b.type&&a.rank==b.rank&&a.shape==b.shape;
}
inline bool same_shape(const view& a,const view& b) noexcept {
    return a.type==b.type&&a.rank==b.rank&&a.shape==b.shape;
}
enum class op { copy, fill, add, sub, mul, div, scale, exp, log, rsqrt, relu, sum, sum_parallel, matmul, silu, rmsnorm, softmax, rope, dequant_q4_k, matmul_q4_k, matmul_f32, matmul_f32_t, matmul_quantized, dequant_quantized, gelu, tanh, rope_split, sin, kv_store, attention_window, argmax_token, token_gather, window_pack, matmul_f16_weight, transpose_f32, channel_store, predictor_sample };
struct instruction {
    op code;
    uint16_t dst=none,a=none,b=none;
    float imm=0;
    assembly::matrix_route matrix=assembly::matrix_route::automatic;
};
// The trusted owner may explicitly authorize a larger bounded work budget.
// The original default remains unchanged, and tensor extents stay bounded.
inline constexpr uint64_t max_program_work=uint64_t(1)<<41;
struct program { std::vector<view> registers;std::vector<instruction> code;uint64_t work_budget=max_work;size_t register_budget=max_registers; };
inline bool unary(op o) noexcept {
    return o==op::scale||o==op::exp||o==op::log||o==op::rsqrt||o==op::relu||o==op::silu||o==op::gelu||o==op::tanh||o==op::sin;
}
inline bool binary(op o) noexcept {return o==op::add||o==op::sub||o==op::mul||o==op::div;}
inline const view& reg(const program& p,uint16_t r) {
    if(r>=p.registers.size())throw std::invalid_argument("invalid tensor register");
    return p.registers[r];
}
inline std::vector<operand> accesses(const program& p,const instruction& i) {
    const auto& d=reg(p,i.dst);
    std::vector<operand> out{{d.address,i.code==op::kv_store?access::read_write:access::write}};
    if(i.a!=none)out.push_back({reg(p,i.a).address,access::read});
    if(i.b!=none)out.push_back({reg(p,i.b).address,access::read});
    return out;
}
inline assembly::matrix_shape matrix_geometry(const program& p,const instruction& i){
    const auto& a=reg(p,i.a);const auto& b=reg(p,i.b);const auto& d=reg(p,i.dst);
    if(a.type!=dtype::f16||b.type!=dtype::f16||d.type!=dtype::f32||
       a.rank!=2||b.rank!=2||d.rank!=2||a.shape[1]!=b.shape[0]||
       d.shape[0]!=a.shape[0]||d.shape[1]!=b.shape[1]||
       a.shape[0]>16384||a.shape[1]>16384||b.shape[1]>16384||
       overlaps(d.address,a.address)||overlaps(d.address,b.address))
        throw std::invalid_argument("matrix shape, dtype or output alias");
    assembly::matrix_shape s{uint32_t(a.shape[0]),uint32_t(b.shape[1]),uint32_t(a.shape[1])};
    s.validate();
    if(i.matrix!=assembly::matrix_route::automatic&&i.matrix!=assembly::matrix_route::tensor&&i.matrix!=assembly::matrix_route::scalar)
        throw std::invalid_argument("invalid matrix route");
    if(i.matrix==assembly::matrix_route::tensor&&!s.tensor_aligned())
        throw std::invalid_argument("matrix tile alignment");
    return s;
}
inline bool quantized_matmul(op o){return o==op::matmul_q4_k||o==op::matmul_quantized;}
inline bool quantized_dequant(op o){return o==op::dequant_q4_k||o==op::dequant_quantized;}
inline bool transformer(op o){
    return o==op::predictor_sample||o==op::transpose_f32||o==op::channel_store||o==op::matmul_f16_weight||o==op::window_pack||o==op::token_gather||o==op::argmax_token||o==op::attention_window||o==op::kv_store||o==op::rmsnorm||o==op::softmax||o==op::rope||o==op::rope_split||quantized_dequant(o)||quantized_matmul(o)||o==op::matmul_f32||o==op::matmul_f32_t;
}
struct q4_geometry {uint32_t m,n,k;};
inline q4_geometry quant_geometry(const program& p,const instruction& i){
    const auto& d=reg(p,i.dst);const auto& a=reg(p,i.a);const auto& b=reg(p,i.b);
    if(d.type!=dtype::f32||a.type!=dtype::f32||!is_quantized(b.type)||(i.code==op::matmul_q4_k&&b.type!=dtype::q4_k)||
       d.rank!=2||a.rank!=2||b.rank!=2||a.shape[1]!=b.shape[1]||
       d.shape[0]!=a.shape[0]||d.shape[1]!=b.shape[0]||
       overlaps(d.address,a.address)||overlaps(d.address,b.address))
        throw std::invalid_argument("Q4_K projection geometry or alias");
    return {uint32_t(a.shape[0]),uint32_t(b.shape[0]),uint32_t(a.shape[1])};
}
inline q4_geometry f32_geometry(const program& p,const instruction& i){
    const auto& d=reg(p,i.dst);const auto& a=reg(p,i.a);const auto& b=reg(p,i.b);
    bool transposed=i.code==op::matmul_f32_t||i.code==op::matmul_f16_weight;
    if(d.type!=dtype::f32||a.type!=dtype::f32||b.type!=(i.code==op::matmul_f16_weight?dtype::f16:dtype::f32)||
       d.rank!=2||a.rank!=2||b.rank!=2||a.shape[1]!=b.shape[transposed?1:0]||
       d.shape[0]!=a.shape[0]||d.shape[1]!=b.shape[transposed?0:1]||
       overlaps(d.address,a.address)||overlaps(d.address,b.address))
        throw std::invalid_argument("F32 matrix geometry or alias");
    return {uint32_t(a.shape[0]),uint32_t(d.shape[1]),uint32_t(a.shape[1])};
}
inline uint64_t transformer_work(const program& p,const instruction& i){
    const auto& d=reg(p,i.dst);const auto& a=reg(p,i.a);
    if(i.matrix!=assembly::matrix_route::automatic||d.type!=dtype::f32||d.rank!=2)
        throw std::invalid_argument("transformer output/policy");
    if(i.code==op::transpose_f32){
        if(i.b!=none||i.imm!=0||a.type!=dtype::f32||a.rank!=2||
           a.shape[0]!=d.shape[1]||a.shape[1]!=d.shape[0]||overlaps(a.address,d.address))
            throw std::invalid_argument("transpose geometry");
        return d.elements();
    }
    if(i.code==op::channel_store){
        if(i.b!=none||a.type!=dtype::f32||a.rank!=2||a.shape[0]!=d.shape[0]||
           !std::isfinite(i.imm)||i.imm<0||i.imm>16777216||std::floor(i.imm)!=i.imm||
           a.shape[1]>d.shape[1]||uint64_t(i.imm)>d.shape[1]-a.shape[1]||overlaps(a.address,d.address))
            throw std::invalid_argument("channel store geometry");
        return a.elements();
    }
    if(i.code==op::window_pack){
        const auto count=a.elements();
        if(i.b!=none||a.type!=dtype::f32||!std::isfinite(i.imm)||i.imm<1||
           i.imm>16777216||std::floor(i.imm)!=i.imm||d.shape[1]>count||
           d.shape[0]-1>(count-d.shape[1])/uint64_t(i.imm)||overlaps(d.address,a.address))
            throw std::invalid_argument("window pack geometry");
        return d.elements();
    }
    if(i.code==op::token_gather){
        const auto& id=reg(p,i.b);
        if(i.imm!=0||d.shape[0]!=1||a.type!=dtype::f32||a.rank!=2||a.shape[1]!=d.shape[1]||
           a.shape[0]>65536||id.type!=dtype::f32||id.elements()!=1||
           overlaps(d.address,a.address)||overlaps(d.address,id.address))
            throw std::invalid_argument("token gather geometry");
        return d.elements();
    }
    if(i.code==op::predictor_sample){
        const auto& params=reg(p,i.b);
        if(i.imm!=0||d.elements()!=1||a.type!=dtype::f32||a.rank!=2||a.shape[0]!=1||a.shape[1]!=2048||
           params.type!=dtype::u32||params.elements()!=4||params.address.offset%8||
           overlaps(d.address,a.address)||overlaps(d.address,params.address))
            throw std::invalid_argument("predictor sample geometry");
        return 2048*66;
    }
    if(i.code==op::argmax_token){
        if(i.b!=none||i.imm!=0||d.elements()!=1||a.type!=dtype::f32||a.rank!=2||
           a.shape[0]!=1||a.shape[1]>65536||overlaps(d.address,a.address))
            throw std::invalid_argument("token argmax geometry");
        return a.elements();
    }
    if(i.code==op::attention_window){
        if(a.type!=dtype::f32||a.rank!=2||a.shape[0]<=d.shape[0]||(a.shape[0]-d.shape[0])%2!=0||
           a.shape[1]!=d.shape[1]||d.shape[0]>2048||(a.shape[0]-d.shape[0])/2>2048||!std::isfinite(i.imm)||i.imm<1||
           i.imm>64||std::floor(i.imm)!=i.imm||d.shape[1]%uint64_t(i.imm)!=0||
           overlaps(d.address,a.address))throw std::invalid_argument("window attention geometry");
        if(i.b!=none){
            const auto& pos=reg(p,i.b);
            if(d.shape[0]!=1||pos.type!=dtype::f32||pos.elements()!=1||overlaps(d.address,pos.address))
                throw std::invalid_argument("dynamic attention position");
        }
        return d.shape[0]*(a.shape[0]-d.shape[0])*d.shape[1];
    }
    if(i.code==op::kv_store){
        const auto& pos=reg(p,i.b);
        if(i.imm!=0||a.type!=dtype::f32||a.rank!=2||a.shape[0]!=1||a.shape[1]!=d.shape[1]||
           d.shape[0]>1048576||pos.type!=dtype::f32||pos.elements()!=1||overlaps(d.address,a.address)||overlaps(d.address,pos.address))
            throw std::invalid_argument("dynamic KV store geometry");
        return a.elements();
    }
    if(i.code==op::matmul_f32||i.code==op::matmul_f32_t||i.code==op::matmul_f16_weight){
        if(i.imm!=0)throw std::invalid_argument("F32 matrix immediate");
        auto s=f32_geometry(p,i);return uint64_t(s.m)*s.n*s.k;
    }
    if(quantized_matmul(i.code)){
        if(i.imm!=0)throw std::invalid_argument("quantized matrix immediate");
        auto s=quant_geometry(p,i);
        return uint64_t(s.m)*s.n*s.k;
    }
    if(i.code!=op::rmsnorm&&i.imm!=0)throw std::invalid_argument("transformer immediate");
    if(quantized_dequant(i.code)){
        if(i.b!=none||!is_quantized(a.type)||(i.code==op::dequant_q4_k&&a.type!=dtype::q4_k)||a.rank!=2||a.shape!=d.shape||overlaps(d.address,a.address))
            throw std::invalid_argument("Q4_K dequant geometry");
        return d.elements();
    }
    if(!same_shape(d,a)||(overlaps(d.address,a.address)&&!same_view(d,a)))
        throw std::invalid_argument("transformer input shape or partial alias");
    if(i.code==op::rmsnorm){
        if(!std::isfinite(i.imm)||i.imm<=0)throw std::invalid_argument("RMSNorm epsilon");
        if(i.b!=none){
            const auto& w=reg(p,i.b);
            if(w.type!=dtype::f32||w.rank!=1||w.shape[0]!=d.shape[1]||overlaps(d.address,w.address))
                throw std::invalid_argument("RMSNorm weights");
        }
    }else if(i.code==op::rope||i.code==op::rope_split){
        const auto& table=reg(p,i.b);
        if(d.shape[1]%2||!same_shape(d,table)||overlaps(d.address,table.address))
            throw std::invalid_argument("RoPE requires disjoint per-row interleaved cos/sin table");
    }else if(i.b!=none)throw std::invalid_argument("unexpected transformer operand");
    return d.elements()*(i.code==op::softmax?3:i.code==op::rmsnorm?2:1);
}
inline bool reduction(op o){return o==op::sum||o==op::sum_parallel;}
inline uint64_t validate(const program& p) {
    if(p.registers.empty()||p.register_budget<max_registers||p.register_budget>max_batch_registers||p.registers.size()>p.register_budget||
       p.code.empty()||p.code.size()>max_instructions)
        throw std::invalid_argument("tensor program size");
    for(const auto& v:p.registers)(void)v.elements();
    if(!p.work_budget||p.work_budget>max_program_work)throw std::invalid_argument("tensor program budget");
    uint64_t work=0;
    for(const auto& i:p.code){
        const auto& d=reg(p,i.dst);
        if(transformer(i.code)){
            auto cost=transformer_work(p,i);
            if(cost>p.work_budget-work)throw std::length_error("tensor work budget");
            work+=cost;continue;
        }
        if(i.code==op::matmul){
            if(i.imm!=0)throw std::invalid_argument("matrix immediate");
            auto cost=matrix_geometry(p,i).macs();
            if(cost>p.work_budget-work)throw std::length_error("tensor work budget");
            work+=cost;continue;
        }
        if(i.matrix!=assembly::matrix_route::automatic)throw std::invalid_argument("unexpected matrix policy");
        const bool bi=binary(i.code),un=unary(i.code),cp=i.code==op::copy,
            sum=reduction(i.code),fill=i.code==op::fill;
        if(!bi&&!un&&!cp&&!sum&&!fill)throw std::invalid_argument("unknown tensor opcode");
        if((i.a!=none)!=!fill||(i.b!=none)!=bi||
           ((i.code!=op::scale&&!fill)&&i.imm!=0))
            throw std::invalid_argument("tensor operand count or unexpected immediate");
        if(!cp&&d.type!=dtype::f32)throw std::invalid_argument("arithmetic requires f32");
        auto cost=d.elements();
        if(!fill){
            const auto& a=reg(p,i.a);
            if(sum){
                if(a.type!=dtype::f32||d.rank!=1||d.shape[0]!=1||overlaps(d.address,a.address))
                    throw std::invalid_argument("sum requires distinct f32 scalar output");
                cost=a.elements();
            }else if(!same_shape(d,a))throw std::invalid_argument("tensor shape or type mismatch");
            if(overlaps(d.address,a.address)&&!same_view(d,a))
                throw std::invalid_argument("partial output alias");
        }
        if(bi){
            const auto& b=reg(p,i.b);
            if(!same_shape(d,b))throw std::invalid_argument("tensor shape or type mismatch");
            if(overlaps(d.address,b.address)&&!same_view(d,b))
                throw std::invalid_argument("partial output alias");
        }
        if(cost>p.work_budget-work)throw std::length_error("tensor work budget");
        work+=cost;
    }
    return work;
}
struct pass { size_t first,count; };
struct execution_plan { std::vector<pass> passes;uint64_t work=0; };
// Fuse exact in-place unary and eligible binary consumers. No reordering,
// cross-register speculation, matrix epilogue or reduction fusion.
inline execution_plan compile(const program& p,bool fuse=true) {
    execution_plan out;out.work=validate(p);
    for(size_t i=0;i<p.code.size();){
        size_t end=i+1;
        const auto& first=p.code[i];
        if(fuse&&!reduction(first.code)&&!transformer(first.code)&&first.code!=op::matmul&&reg(p,first.dst).type==dtype::f32){
            while(end<p.code.size()){
                const auto& next=p.code[end];
                if(next.dst!=first.dst||next.a!=first.dst)break;
                // A binary consumer may reuse the current value as both operands,
                // or the original independent RHS (loaded once per element).
                const bool self=binary(next.code)&&same_view(reg(p,next.b),reg(p,first.dst));
                const bool rhs=binary(next.code)&&first.b!=none&&next.b==first.b&&
                    !overlaps(reg(p,first.b).address,reg(p,first.dst).address);
                if(!unary(next.code)&&!self&&!rhs)break;
                ++end;
            }
        }
        out.passes.push_back({i,end-i});i=end;
    }
    return out;
}
// Explicit host-reference provider only. These local pointers are never encoded
// in assembly or sent across the mesh. The caller guarantees initialized inputs,
// exclusive access and live bindings; all ranges are checked before any writes.
struct host_binding { uint64_t object;unsigned char* data;uint64_t bytes;bool writable=true; };
inline std::vector<unsigned char*> resolve(const program& p,const std::vector<host_binding>& bindings) {
    if(bindings.size()>p.register_budget)throw std::length_error("host binding limit");
    for(size_t i=0;i<bindings.size();++i){
        const auto& b=bindings[i];
        const auto ptr=reinterpret_cast<uintptr_t>(b.data);
        if(!b.object||!b.data||!b.bytes||b.bytes>UINTPTR_MAX-ptr)
            throw std::invalid_argument("invalid host binding");
        for(size_t j=0;j<i;++j){
            const auto& a=bindings[j];const auto q=reinterpret_cast<uintptr_t>(a.data);
            if(a.object==b.object||(ptr<=q?q-ptr<b.bytes:ptr-q<a.bytes))
                throw std::invalid_argument("duplicate or aliased host objects");
        }
    }
    std::vector<unsigned char*> out;out.reserve(p.registers.size());
    std::vector<bool> writable;writable.reserve(p.registers.size());
    for(const auto& v:p.registers){
        const host_binding* found=nullptr;
        for(const auto& b:bindings)if(b.object==v.address.object){found=&b;break;}
        if(!found||v.address.offset>found->bytes||v.address.bytes>found->bytes-v.address.offset)
            throw std::invalid_argument("tensor outside bound object");
        out.push_back(found->data+static_cast<size_t>(v.address.offset));writable.push_back(found->writable);
    }
    for(const auto& i:p.code)if(!writable[i.dst])throw std::invalid_argument("read-only tensor destination");
    return out;
}
inline float read_f32(const unsigned char* p,uint64_t i) noexcept {
    float v;std::memcpy(&v,p+i*4,4);return v;
}
inline void write_f32(unsigned char* p,uint64_t i,float v) noexcept {std::memcpy(p+i*4,&v,4);}
// Retain each primitive's f32 rounding boundary; no reassociation or implicit FMA.
inline float rounded(float v) noexcept {volatile float x=v;return x;}
inline float evaluate(op o,float a,float b,float imm) {
    switch(o){
    case op::copy:return a;
    case op::fill:return imm;
    case op::add:return rounded(a+b);
    case op::sub:return rounded(a-b);
    case op::mul:return rounded(a*b);
    case op::div:return rounded(a/b);
    case op::scale:return rounded(a*imm);
    case op::exp:return rounded(std::exp(a));
    case op::log:return rounded(std::log(a));
    case op::rsqrt:return rounded(1.0f/std::sqrt(a));
    case op::relu:return a<0.0f?0.0f:a;
    case op::silu:return rounded(a/(1.0f+std::exp(-a)));
    case op::gelu:return rounded(0.5f*a*(1.0f+std::tanh(0.7978845608028654f*a*(1.0f+0.044715f*a*a))));
    case op::tanh:return rounded(std::tanh(a));
    case op::sin:return rounded(std::sin(a));
    default:throw std::invalid_argument("not a pointwise opcode");
    }
}
inline float read_f16(const unsigned char* p,uint64_t i){
    uint16_t x;std::memcpy(&x,p+i*2,2);
    unsigned e=(x>>10)&31,m=x&1023;
    float v=e==31?(m?std::numeric_limits<float>::quiet_NaN():std::numeric_limits<float>::infinity()):
        e?std::ldexp(float(1024+m),int(e)-25):std::ldexp(float(m),-24);
    return x&0x8000?-v:v;
}
// GGML b11960 block_q4_K: half d,dmin; 12 packed scale/min bytes;
 // 128 nibbles in four 64-value groups, low half then high half.
inline float read_q4_k(const unsigned char* src,uint64_t index){
    auto* b=src+(index/256)*144;
    unsigned k=unsigned(index%256),g=k/32;
    auto* s=b+4;unsigned sc,m;
    if(g<4){sc=s[g]&63;m=s[g+4]&63;}
    else{sc=(s[g+4]&15)|((s[g-4]>>6)<<4);m=(s[g+4]>>4)|((s[g]>>6)<<4);}
    unsigned q=b[16+(k/64)*32+k%32];
    q=(k&32)?q>>4:q&15;
    return rounded(rounded(rounded(read_f16(b,0)*float(sc))*float(q))-rounded(read_f16(b,1)*float(m)));
}
// Packed formats are selected by the weight view, never by a bare bit width.
inline float read_quantized(dtype type,const unsigned char* src,uint64_t index){
    if(type==dtype::q4_k)return read_q4_k(src,index);
    auto f=format_of(type);auto* b=src+(index/f.values)*f.bytes;
    unsigned i=unsigned(index%f.values);
    auto signed8=[](unsigned x){return int(x)-(x>=128?256:0);};
    if(type==dtype::q8_0)return rounded(read_f16(b,0)*float(signed8(b[2+i])));
    if(type==dtype::q4_0||type==dtype::q4_1||type==dtype::q5_0||type==dtype::q5_1){
        bool five=type==dtype::q5_0||type==dtype::q5_1,affine=type==dtype::q4_1||type==dtype::q5_1;
        unsigned prefix=affine?4:2,qs=prefix+(five?4:0);
        unsigned q=(b[qs+i%16]>>((i/16)*4))&15;
        if(five)q|=((b[prefix+i/8]>>(i%8))&1)<<4;
        if(affine)return rounded(rounded(read_f16(b,0)*float(q))+read_f16(b,1));
        return rounded(read_f16(b,0)*float(int(q)-(five?16:8)));
    }
    if(type==dtype::q6_k){
        unsigned h=i/128,g=(i%128)/32,l=i%32;
        unsigned lo=(b[h*64+(g%2)*32+l]>>((g/2)*4))&15;
        unsigned hi=(b[128+h*32+l]>>(g*2))&3;
        return rounded(rounded(read_f16(b,104)*float(signed8(b[192+i/16])))*float(int(lo|(hi<<4))-32));
    }
    if(type==dtype::q5_k){
        unsigned g=i/32;auto* s=b+4;
        unsigned sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
        unsigned mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
        unsigned q=(b[48+(i/64)*32+i%32]>>((g%2)*4))&15;
        q|=((b[16+i%32]>>g)&1)<<4;
        return rounded(rounded(rounded(read_f16(b,0)*float(sc))*float(q))-rounded(read_f16(b,1)*float(mn)));
    }
    unsigned g=i/16,shift=((i/32)%4)*2,qindex=(i/128)*32+i%32;
    if(type==dtype::q2_k){
        unsigned sc=b[g],q=(b[16+qindex]>>shift)&3;
        return rounded(rounded(rounded(read_f16(b,40)*float(sc&15))*float(q))-rounded(read_f16(b,41)*float(sc>>4)));
    }
    if(type==dtype::q3_k){
        unsigned sc=((b[96+g%8]>>((g/8)*4))&15)|(((b[104+g%4]>>((g/4)*2))&3)<<4);
        int q=int((b[32+qindex]>>shift)&3)-(((b[i%32]>>(i/32))&1)?0:4);
        return rounded(rounded(read_f16(b,54)*float(int(sc)-32))*float(q));
    }
    throw std::invalid_argument("unsupported quantized decoder");
}
inline void transformer_reference(const program& p,const instruction& i,const std::vector<unsigned char*>& ptr){
    const auto& v=reg(p,i.dst);auto* d=ptr[i.dst];auto* a=ptr[i.a];
    if(i.code==op::transpose_f32){
        const auto& src=reg(p,i.a);
        for(uint64_t row=0;row<src.shape[0];++row)for(uint64_t col=0;col<src.shape[1];++col)
            write_f32(d,col*src.shape[0]+row,read_f32(a,row*src.shape[1]+col));
        return;
    }
    if(i.code==op::channel_store){
        const auto& src=reg(p,i.a);
        for(uint64_t row=0;row<src.shape[0];++row)
            std::memcpy(d+(row*v.shape[1]+uint64_t(i.imm))*4,a+row*src.shape[1]*4,src.shape[1]*4);
        return;
    }
    if(i.code==op::window_pack){
        const uint64_t stride=uint64_t(i.imm),width=v.shape[1];
        for(uint64_t row=0;row<v.shape[0];++row)
            std::memcpy(d+row*width*4,a+row*stride*4,width*4);
        return;
    }
    if(i.code==op::token_gather){
        float id=read_f32(ptr[i.b],0);
        const auto& table=reg(p,i.a);
        if(!std::isfinite(id)||id<0||id>=table.shape[0]||std::floor(id)!=id)
            throw std::invalid_argument("invalid token gather index");
        std::memcpy(d,a+uint64_t(id)*v.shape[1]*4,v.shape[1]*4);return;
    }
    if(i.code==op::predictor_sample){
        double uniform,temp;const auto* params=ptr[i.b];std::memcpy(&uniform,params,8);std::memcpy(&temp,params+8,8);
        if(!std::isfinite(uniform)||uniform<0||uniform>=1||!std::isfinite(temp)||temp<0||temp>10){write_f32(d,0,-1);return;}
        std::array<uint32_t,2048> ids{};for(uint32_t j=0;j<2048;++j){ids[j]=j;if(!std::isfinite(read_f32(a,j))){write_f32(d,0,-1);return;}}
        std::partial_sort(ids.begin(),ids.begin()+50,ids.end(),[&](auto x,auto y){float vx=read_f32(a,x),vy=read_f32(a,y);return vx>vy||(vx==vy&&x<y);});
        if(temp==0){write_f32(d,0,float(ids[0]));return;}
        double weights[50]{},sum=0;
        for(size_t j=0;j<50;++j){weights[j]=std::exp((double(read_f32(a,ids[j]))-read_f32(a,ids[0]))/temp);sum+=weights[j];}
        double threshold=uniform*sum;size_t j=0;
        for(;j<49;++j){threshold-=weights[j];if(threshold<0)break;}
        write_f32(d,0,float(ids[j]));return;
    }
    if(i.code==op::argmax_token){
        const auto count=reg(p,i.a).elements();
        float best=-std::numeric_limits<float>::infinity();uint64_t index=0;
        for(uint64_t j=0;j<count;++j){
            float value=read_f32(a,j);
            if(!std::isfinite(value)){write_f32(d,0,-1);return;}
            if(value>best){best=value;index=j;}
        }
        write_f32(d,0,float(index));return;
    }
    if(i.code==op::attention_window){
        const uint64_t rows=v.shape[0],width=v.shape[1],heads=uint64_t(i.imm),dh=width/heads,plane=rows*width,
            kvrows=(reg(p,i.a).shape[0]-rows)/2,kvplane=kvrows*width;
        uint64_t active=kvrows;
        if(i.b!=none){
            const float pos=read_f32(ptr[i.b],0);
            if(!std::isfinite(pos)||pos<0||pos>=kvrows||std::floor(pos)!=pos)
                throw std::invalid_argument("dynamic attention position out of range");
            active=uint64_t(pos)+1;
        }
        std::vector<float> prob(active);
        const float scale=1.f/std::sqrt(float(dh));
        for(uint64_t r=0;r<rows;++r)for(uint64_t h=0;h<heads;++h){
            const auto off=h*dh;
            float mx=-std::numeric_limits<float>::infinity();
            for(uint64_t k=0;k<active;++k){
                float dot=0;
                for(uint64_t c=0;c<dh;++c)dot=std::fma(read_f32(a,r*width+off+c),read_f32(a,plane+k*width+off+c),dot);
                prob[k]=dot*scale;mx=std::max(mx,prob[k]);
            }
            float sum=0;for(auto& x:prob){x=std::exp(x-mx);sum+=x;}
            for(auto& x:prob)x/=sum;
            for(uint64_t c=0;c<dh;++c){
                float value=0;
                for(uint64_t k=0;k<active;++k)value=std::fma(prob[k],read_f32(a,plane+kvplane+k*width+off+c),value);
                write_f32(d,r*width+off+c,value);
            }
        }
        return;
    }
    if(i.code==op::kv_store){
        float pos=read_f32(ptr[i.b],0);
        if(!std::isfinite(pos)||pos<0||pos>=v.shape[0]||std::floor(pos)!=pos)throw std::invalid_argument("dynamic KV position");
        std::memcpy(d+uint64_t(pos)*v.shape[1]*4,a,v.shape[1]*4);return;
    }
    if(quantized_dequant(i.code)){
        for(uint64_t k=0;k<v.elements();++k)write_f32(d,k,read_quantized(reg(p,i.a).type,a,k));return;
    }
    if(i.code==op::matmul_f32||i.code==op::matmul_f32_t||i.code==op::matmul_f16_weight){
        auto s=f32_geometry(p,i);auto* b=ptr[i.b];bool half=i.code==op::matmul_f16_weight,transposed=half||i.code==op::matmul_f32_t;
        for(uint32_t row=0;row<s.m;++row)for(uint32_t col=0;col<s.n;++col){
            float acc=0;
            for(uint32_t k=0;k<s.k;++k)acc=std::fma(read_f32(a,uint64_t(row)*s.k+k),
                half?read_f16(b,uint64_t(col)*s.k+k):read_f32(b,transposed?uint64_t(col)*s.k+k:uint64_t(k)*s.n+col),acc);
            write_f32(d,uint64_t(row)*s.n+col,acc);
        }
        return;
    }
    if(quantized_matmul(i.code)){
        auto s=quant_geometry(p,i);auto* b=ptr[i.b];
        for(uint32_t row=0;row<s.m;++row)for(uint32_t col=0;col<s.n;++col){
            float acc=0;
            for(uint32_t k=0;k<s.k;++k)acc=std::fma(read_f32(a,uint64_t(row)*s.k+k),read_quantized(reg(p,i.b).type,b,uint64_t(col)*s.k+k),acc);
            write_f32(d,uint64_t(row)*s.n+col,acc);
        }
        return;
    }
    const auto width=v.shape[1];
    for(uint64_t row=0;row<v.shape[0];++row){
        auto base=row*width;
        if(i.code==op::rope||i.code==op::rope_split){
            for(uint64_t k=0;k<width/2;++k){
                auto j=i.code==op::rope?2*k:k;
                auto l=i.code==op::rope?2*k+1:k+width/2;
                auto x=read_f32(a,base+j),y=read_f32(a,base+l);
                auto c=read_f32(ptr[i.b],base+2*k),s=read_f32(ptr[i.b],base+2*k+1);
                write_f32(d,base+j,rounded(rounded(x*c)-rounded(y*s)));
                write_f32(d,base+l,rounded(rounded(x*s)+rounded(y*c)));
            }
        }else if(i.code==op::rmsnorm){
            float sum=0;for(uint64_t k=0;k<width;++k){auto x=read_f32(a,base+k);sum=rounded(sum+rounded(x*x));}
            float inv=rounded(1.0f/std::sqrt(rounded(rounded(sum/float(width))+i.imm)));
            for(uint64_t k=0;k<width;++k){
                float x=rounded(read_f32(a,base+k)*inv);
                if(i.b!=none)x=rounded(x*read_f32(ptr[i.b],k));
                write_f32(d,base+k,x);
            }
        }else{
            float mx=-std::numeric_limits<float>::infinity();
            for(uint64_t k=0;k<width;++k){float x=read_f32(a,base+k);if(x>mx)mx=x;}
            float sum=0;for(uint64_t k=0;k<width;++k)sum=rounded(sum+std::exp(rounded(read_f32(a,base+k)-mx)));
            for(uint64_t k=0;k<width;++k)write_f32(d,base+k,rounded(std::exp(rounded(read_f32(a,base+k)-mx))/sum));
        }
    }
}
inline uint32_t reduction_blocks(uint64_t n){return uint32_t(n>262144?1024:(n+255)/256);}
template<class Read> inline float tree_block(uint64_t n,uint32_t blocks,uint32_t block,Read read){
    std::array<float,256> lane{};
    for(uint32_t t=0;t<256;++t)
        for(uint64_t k=uint64_t(block)*256+t;k<n;k+=uint64_t(blocks)*256)
            lane[t]=rounded(lane[t]+read(k));
    for(unsigned stride=128;stride;stride/=2)
        for(unsigned t=0;t<stride;++t)lane[t]=rounded(lane[t]+lane[t+stride]);
    return lane[0];
}
inline float parallel_reference(const unsigned char* src,uint64_t n){
    auto blocks=reduction_blocks(n);std::vector<float> partial(blocks);
    for(uint32_t b=0;b<blocks;++b)partial[b]=tree_block(n,blocks,b,[&](uint64_t k){return read_f32(src,k);});
    return tree_block(blocks,1,0,[&](uint64_t k){return partial[k];});
}
struct execution_stats { size_t instructions,passes;uint64_t work; };
inline execution_stats execute_reference(const program& p,const std::vector<host_binding>& bindings,bool fuse=true) {
    static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559,"IEEE f32 required");
    auto plan=compile(p,fuse);
    auto ptr=resolve(p,bindings);
    for(auto pass:plan.passes){
        const auto& i=p.code[pass.first];auto* d=ptr[i.dst];
        if(transformer(i.code)){transformer_reference(p,i,ptr);continue;}
        if(i.code==op::matmul){
            auto s=matrix_geometry(p,i);
            for(uint32_t row=0;row<s.m;++row)for(uint32_t col=0;col<s.n;++col){
                float acc=0;
                for(uint32_t k=0;k<s.k;++k)acc=std::fma(read_f16(ptr[i.a],uint64_t(row)*s.k+k),
                    read_f16(ptr[i.b],uint64_t(k)*s.n+col),acc);
                write_f32(d,uint64_t(row)*s.n+col,acc);
            }
            continue;
        }
        if(i.code==op::sum_parallel){
            write_f32(d,0,parallel_reference(ptr[i.a],reg(p,i.a).elements()));continue;
        }
        if(i.code==op::sum){
            float total=0;
            for(uint64_t k=0;k<reg(p,i.a).elements();++k)total=rounded(total+read_f32(ptr[i.a],k));
            write_f32(d,0,total);continue;
        }
        const auto n=reg(p,i.dst).elements();
        if(i.code==op::copy&&pass.count==1){
            if(d!=ptr[i.a])std::memcpy(d,ptr[i.a],static_cast<size_t>(reg(p,i.dst).address.bytes));
            continue;
        }
        for(uint64_t k=0;k<n;++k){
            float a=i.a==none?0:read_f32(ptr[i.a],k);
            float b=i.b==none?0:read_f32(ptr[i.b],k);
            float value=evaluate(i.code,a,b,i.imm);
            for(size_t j=1;j<pass.count;++j){
                const auto& next=p.code[pass.first+j];
                float rhs=binary(next.code)?(same_view(reg(p,next.b),reg(p,next.dst))?value:read_f32(ptr[next.b],k)):0;
                value=evaluate(next.code,value,rhs,next.imm);
            }
            write_f32(d,k,value);
        }
    }
    return {p.code.size(),plan.passes.size(),plan.work};
}
}
