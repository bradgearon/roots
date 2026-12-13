#pragma once
// Typed, dense tensor assembly v0.1. No wire format or native handles.
// The trusted owner resolves and retains every object through completion.
#include "compute-operations.h"
#include <cmath>
#include <cstring>
#include <cstdint>
namespace roots::memory::compute::tensor {
inline constexpr size_t max_registers=256,max_instructions=8192;
inline constexpr uint64_t max_work=uint64_t(1)<<28;
inline constexpr uint16_t none=UINT16_MAX;
enum class dtype { f32, u32 };
struct view {
    range address;
    dtype type=dtype::f32;
    uint8_t rank=1;
    std::array<uint64_t,4> shape{};
    uint64_t elements() const {
        if(rank<1||rank>shape.size()||(type!=dtype::f32&&type!=dtype::u32))
            throw std::invalid_argument("invalid tensor type or rank");
        uint64_t n=1;
        for(size_t i=0;i<shape.size();++i){
            if(i>=rank){if(shape[i])throw std::invalid_argument("unused tensor dimension");continue;}
            if(!shape[i]||shape[i]>max_work/n)throw std::invalid_argument("tensor extent limit");
            n*=shape[i];
        }
        address.validate(4);
        if(address.bytes!=n*4)throw std::invalid_argument("tensor range must match dense shape");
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
enum class op { copy, fill, add, sub, mul, div, scale, exp, log, rsqrt, relu, sum };
struct instruction {
    op code;
    uint16_t dst=none,a=none,b=none;
    float imm=0;
};
struct program { std::vector<view> registers;std::vector<instruction> code; };
inline bool unary(op o) noexcept {
    return o==op::scale||o==op::exp||o==op::log||o==op::rsqrt||o==op::relu;
}
inline bool binary(op o) noexcept {return o==op::add||o==op::sub||o==op::mul||o==op::div;}
inline const view& reg(const program& p,uint16_t r) {
    if(r>=p.registers.size())throw std::invalid_argument("invalid tensor register");
    return p.registers[r];
}
inline std::vector<operand> accesses(const program& p,const instruction& i) {
    const auto& d=reg(p,i.dst);
    std::vector<operand> out{{d.address,access::write}};
    if(i.a!=none)out.push_back({reg(p,i.a).address,access::read});
    if(i.b!=none)out.push_back({reg(p,i.b).address,access::read});
    return out;
}
inline uint64_t validate(const program& p) {
    if(p.registers.empty()||p.registers.size()>max_registers||
       p.code.empty()||p.code.size()>max_instructions)
        throw std::invalid_argument("tensor program size");
    for(const auto& v:p.registers)(void)v.elements();
    uint64_t work=0;
    for(const auto& i:p.code){
        const auto& d=reg(p,i.dst);
        const bool bi=binary(i.code),un=unary(i.code),cp=i.code==op::copy,
            sum=i.code==op::sum,fill=i.code==op::fill;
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
        if(cost>max_work-work)throw std::length_error("tensor work budget");
        work+=cost;
    }
    return work;
}
struct pass { size_t first,count; };
struct execution_plan { std::vector<pass> passes;uint64_t work=0; };
// Only fuse an adjacent pointwise producer and exact same-register unary
// consumers. No reordering, cross-register speculation or reduction fusion.
inline execution_plan compile(const program& p,bool fuse=true) {
    execution_plan out;out.work=validate(p);
    for(size_t i=0;i<p.code.size();){
        size_t end=i+1;
        const auto& first=p.code[i];
        if(fuse&&first.code!=op::sum&&reg(p,first.dst).type==dtype::f32){
            while(end<p.code.size()){
                const auto& next=p.code[end];
                if(!unary(next.code)||next.dst!=first.dst||next.a!=first.dst)break;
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
    if(bindings.size()>max_registers)throw std::length_error("host binding limit");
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
    default:throw std::invalid_argument("not a pointwise opcode");
    }
}
struct execution_stats { size_t instructions,passes;uint64_t work; };
inline execution_stats execute_reference(const program& p,const std::vector<host_binding>& bindings,bool fuse=true) {
    static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559,"IEEE f32 required");
    auto plan=compile(p,fuse);
    auto ptr=resolve(p,bindings);
    for(auto pass:plan.passes){
        const auto& i=p.code[pass.first];auto* d=ptr[i.dst];
        if(i.code==op::sum){
            float total=0;
            for(uint64_t k=0;k<reg(p,i.a).elements();++k)total=rounded(total+read_f32(ptr[i.a],k));
            write_f32(d,0,total);continue;
        }
        const auto n=reg(p,i.dst).elements();
        if(i.code==op::copy&&pass.count==1){
            if(d!=ptr[i.a])std::memcpy(d,ptr[i.a],static_cast<size_t>(n*4));
            continue;
        }
        for(uint64_t k=0;k<n;++k){
            float a=i.a==none?0:read_f32(ptr[i.a],k);
            float b=i.b==none?0:read_f32(ptr[i.b],k);
            float value=evaluate(i.code,a,b,i.imm);
            for(size_t j=1;j<pass.count;++j){
                const auto& next=p.code[pass.first+j];value=evaluate(next.code,value,0,next.imm);
            }
            write_f32(d,k,value);
        }
    }
    return {p.code.size(),plan.passes.size(),plan.work};
}
}
